"""Cross-process sweep-claim protocol for ``KernelTuningCache``: INPROGRESS marker publication,
stale-claim stealing, and the ``_claim_sweep`` context manager.

Split out of ``cache_class.py``; mixed into the class there, so every method keeps its original
``self.<attr>`` semantics and stays reachable as ``KernelTuningCache._<name>``.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
from pyutilz.core import jsonlib
import os
import platform
import threading
import time
from typing import Optional

from ._common import _CacheState, logger
from .cache_base import _NO_CODE_VERSION, _pid_alive, _sweep_budget_seconds, hw_fingerprint


@functools.lru_cache(maxsize=1)
def _pid_scope() -> str:
    """Names the set of processes among which a pid means something: this machine since it was started and, on Linux, this container.

    ``hw_fingerprint`` does not: two machines or containers of the same make share it, and a shared folder brings their markers together."""
    parts = [platform.node()]
    for read in (lambda: _first_line("/proc/sys/kernel/random/boot_id"), lambda: os.readlink("/proc/self/ns/pid")):
        try:
            parts.append(read())
        except (OSError, AttributeError):  # noqa: PERF203  # swallow-ok: not Linux; the name of the machine has to do
            continue
    return "|".join(parts)


def _first_line(path: str) -> str:
    """The first line of a text file, without its end."""
    with open(path, encoding="ascii") as f:
        return f.readline().strip()


class _CacheSweepClaimMixin(_CacheState):
    """Singleton-without-blocking sweep ownership (O_EXCL markers + stale-owner steal)."""

    def _marker_path(self, kernel_name: str, code_version: Optional[str]) -> str:
        """Path to the per-(kernel, code_version) INPROGRESS sweep marker. Callers must have
        already guarded on ``self._path is not None`` (in-memory caches have no marker path)."""
        assert self._path is not None, "_marker_path() requires a non-in-memory cache"
        cv = str(code_version or _NO_CODE_VERSION)  # audit-exempt: default_via_or -- empty code_version means none recorded; the sentinel is intended
        digest = hashlib.blake2b(f"{kernel_name}\0{cv}".encode(), digest_size=8).hexdigest()
        return os.path.join(self._path, f"{digest}.INPROGRESS")

    @contextlib.contextmanager
    def _claim_sweep(self, kernel_name: str, code_version: Optional[str], hooks):
        """Singleton-without-blocking: yield True iff THIS process owns the sweep
        for ``(kernel, code_version)``, False if another live process already does.

        Atomically create the INPROGRESS marker via ``os.open(O_CREAT|O_EXCL)``.
        Win -> own it (marker removed on exit). ``EEXIST`` -> read the marker's
        ``pid`` + ``start_ts``: if the owner pid is dead OR the start_ts is older
        than the max-sweep budget, STEAL it (unlink + recreate) and own; else give
        up (yield False) immediately -- no filelock, no timeout, no 900s wedge. A
        crashed sweeper self-heals after at most one budget window. No-op (yields
        True) for in-memory caches."""
        if self._in_memory or self._path is None:
            yield True
            return
        marker = self._marker_path(kernel_name, code_version)
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        owns = self._try_create_marker(marker)
        if not owns:
            owns = self._maybe_steal_marker(marker, kernel_name, hooks)
        try:
            yield owns
        finally:
            if owns:
                with contextlib.suppress(OSError):
                    os.remove(marker)

    def _try_create_marker(self, marker: str) -> bool:
        """Atomically PUBLISH the marker WITH its content, stamping pid + start_ts.
        Returns True on success, False if it already exists.

        The marker must never be observable in an EMPTY state: the old code did
        ``os.open(O_CREAT|O_EXCL)`` then a SEPARATE ``os.write`` of the payload, so
        between those two syscalls a concurrent loser could read a zero-byte marker,
        parse ``{}`` -> ``pid=0`` (``_pid_alive(0)`` is False) + ``start_ts=0``
        (``age=inf > budget``), judge it STALE, and STEAL it -> two sweepers run. The
        window is sub-microsecond on an idle host but the OS scheduler widens it on a
        contended runner (observed only on the 2-core CI box: "expected one sweep,
        got 2"). Fix: write the payload to a per-attempt temp file, then ``os.link``
        it into place -- an atomic, exclusive publish (fails if the marker exists), so
        the marker is only ever visible fully-formed."""
        payload = jsonlib.dumps_bytes({"pid": os.getpid(), "start_ts": time.time(), "host": hw_fingerprint(), "pid_scope": _pid_scope()})
        # Staging path must be UNIQUE per concurrent claimer: same-process THREADS share os.getpid(), and
        # time.time_ns() can collide on a coarse-resolution clock (Windows), so (pid, tid, ns) -- tid disambiguates
        # concurrent threads, ns disambiguates a thread's sequential retries -- guarantees no two live claimers
        # pick the same tmp (a collision would make the loser's O_EXCL fail and the degrade-path wrongly own).
        tmp = f"{marker}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
        try:
            fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # audit-exempt: resource_handle_safety -- raw fd is closed in the enclosing finally block of this function
        except OSError as e:  # audit-exempt: non_neutral_except_fallback -- cannot stage the claim marker; sweeping proceeds as owner, the documented degrade mode
            logger.debug("kernel_tuning_cache: marker tmp create failed (%s); sweeping without claim", e)
            return True  # can't stage -> behave as owner (degrade to no-singleton, never wedge)
        try:
            os.write(fd, payload)
        except OSError:  # swallow-ok: the marker file's existence is the claim; its payload is informational
            pass
        finally:
            os.close(fd)
        try:
            # Atomic exclusive publish: link() fails with FileExistsError if the marker already exists,
            # giving the same single-winner guarantee as O_EXCL but with the content already in place.
            os.link(tmp, marker)
            return True
        except FileExistsError as exc:  # audit-exempt: non_neutral_except_fallback -- marker already claimed by another process; False is the lock-predicate answer
            logger.debug("_try_create_marker: claim marker already held by another process: %s: %s", type(exc).__name__, exc)
            return False
        except OSError as e:  # audit-exempt: non_neutral_except_fallback -- hardlinks unsupported on this filesystem; logged, falls back to the O_EXCL path
            # Hardlinks unsupported on this fs (rare): fall back to the legacy O_EXCL-then-write path,
            # which still serialises winners; the empty-marker steal window reappears only there.
            logger.warning("kernel_tuning_cache: marker link unsupported (%s); O_EXCL fallback", e)
            try:
                fd2 = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # audit-exempt: resource_handle_safety -- raw fd is closed in the enclosing finally block of this function
            except FileExistsError as exc:  # audit-exempt: non_neutral_except_fallback -- lost the race to another process holding the claim; False is the answer
                logger.debug("_try_create_marker: fallback claim held by another process: %s: %s", type(exc).__name__, exc)
                return False
            except OSError as exc:  # audit-exempt: non_neutral_except_fallback -- cannot create the fallback marker; treated as owner, the documented degrade mode
                logger.warning("_try_create_marker: fallback marker cannot be created, treated as owner: %s: %s", type(exc).__name__, exc)
                return True
            try:
                os.write(fd2, payload)
            except OSError:  # swallow-ok: the marker file's existence is the claim; its payload is informational
                pass
            finally:
                os.close(fd2)
            return True
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)

    def _decide_steal(self, path: str) -> tuple[bool, int, float, bool, float]:
        """Read a claim/marker JSON file at ``path`` and decide whether it's stealable.

        Returns ``(should_steal, pid, age, owner_dead, budget)``. Steal (True) iff the owning
        pid is dead OR the claim/marker is older than the max-sweep budget; else give up
        (False). INCOMPLETE-MARKER GUARD: a marker/claim missing pid/start_ts is either a peer
        caught mid-creation (the legacy O_EXCL-then-write fallback's empty-file window) or a
        process that crashed between create and write. Do NOT steal it on the empty-payload
        heuristic alone (pid=0 -> _pid_alive False; start_ts=0 -> age=inf > budget) -- that is
        exactly the double-sweep race. Fall back to the file mtime as the age: a FRESH
        incomplete marker (within budget) means a live peer is publishing -> give up; only an
        mtime-stale one is a genuine crash to steal.
        """
        try:
            with open(path, encoding="utf-8") as f:
                info = jsonlib.loads(f.read())
        except (OSError, ValueError):
            info = {}
        pid = int(info.get("pid", 0) or 0)
        start_ts = float(info.get("start_ts", 0.0) or 0.0)
        budget = _sweep_budget_seconds()
        if pid <= 0 or start_ts <= 0.0:
            try:
                age = time.time() - os.path.getmtime(path)
            except OSError as exc:
                logger.warning("sweep marker %s cannot be dated (%s), treating it as stale", path, exc)
                age = float("inf")
            if age <= budget:
                return False, pid, age, False, budget  # a peer is mid-creation -> let it finish
        else:
            age = time.time() - start_ts
        # Only trust the pid-liveness probe for a marker/claim written where this pid can be looked up. One that names the hardware but no scope is from an
        # earlier version and may be of a twin machine: it is left to the budget.
        same_scope = info["pid_scope"] == _pid_scope() if "pid_scope" in info else info.get("host") is None
        owner_dead = same_scope and not _pid_alive(pid)
        if not (owner_dead or age > budget):
            return False, pid, age, owner_dead, budget  # a live, in-budget owner -> give up
        return True, pid, age, owner_dead, budget

    def _maybe_steal_marker(self, marker: str, kernel_name: str, hooks) -> bool:
        """An existing marker was found. Steal it (return True) iff the owning pid
        is dead OR start_ts is older than the max-sweep budget; else give up
        (False). Stealing is itself racy-safe: we remove the stale marker and
        re-create via O_EXCL; if a third process beats us to the recreate, we lose
        the claim (return False) -- correct, exactly one sweeper wins."""
        should_steal, pid, age, owner_dead, budget = self._decide_steal(marker)
        if not should_steal:
            return False
        logger.info(
            "kernel_tuning_cache: stealing stale sweep marker for %s " "(pid=%s alive=%s age=%.0fs budget=%.0fs)", kernel_name, pid, not owner_dead, age, budget
        )
        hooks.concurrent_sweep_detected(kernel_name)
        # Removing and re-creating let two stealers both win. A rename succeeds for one of them only.
        aside = f"{marker}.stale.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
        try:
            os.replace(marker, aside)
        except OSError as e:
            logger.warning("kernel_tuning_cache: the stale sweep marker %s cannot be taken: %s: %s", marker, type(e).__name__, e)
            return False
        stale = self._decide_steal(aside)[0]
        if not stale:  # another stealer was faster and this is its new marker: give it back
            try:
                os.link(aside, marker)
            except OSError as e:
                logger.warning("kernel_tuning_cache: the sweep marker %s of another process cannot be put back: %s: %s", marker, type(e).__name__, e)
        with contextlib.suppress(OSError):
            os.remove(aside)
        if not stale:
            return False
        return self._try_create_marker(marker)
