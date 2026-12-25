"""Storage layer of ``KernelTuningCache``: immutable per-kernel file IO, legacy-monolith migration,
remote read-through / write-through, and per-kernel directory garbage collection.

Split out of ``cache_class.py``; mixed into the class there, so every method keeps its original
``self.<attr>`` semantics and stays reachable as ``KernelTuningCache._<name>``.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
from pyutilz.core import jsonlib
from concurrent.futures import ThreadPoolExecutor
import os
import random
import re
import time
from typing import Any, Optional, cast

from ._common import _CacheState, logger
from .cache_base import (
    SCHEMA_VERSION,
    _NO_CODE_VERSION,
    _build_provenance,
    _kernel_dir,
    _legacy_kernel_dir,
    _slug,
    cache_path,
    hw_fingerprint,
    provenance_changed,
)

_HASHED_KERNEL_DIR = re.compile(r"-[0-9a-f]{16}$")  # the digest suffix of ``_kernel_dir``


def _json_files(directory: str) -> list:
    """The ``*.json`` files of ``directory``, none when it is missing. Not ``glob``, to which a "[" in the path is a pattern."""
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return []
    return [os.path.join(directory, name) for name in names if name.endswith(".json") and not name.startswith(".")]


class _CachePersistenceMixin(_CacheState):
    """Disk + remote persistence for ``KernelTuningCache`` (v3 immutable per-kernel files)."""

    # Re-announce at WARNING every this-many consecutive failures (not just the first) so a
    # long-lived process doesn't go silent again after the initial warning.
    _REMOTE_FAILURE_WARN_INTERVAL = 20

    def _log_remote_failure(self, op: str, exc: Exception) -> None:
        """Log a remote-backend failure, escalating to WARNING on the first failure after a run
        of successes and periodically thereafter (every ``_REMOTE_FAILURE_WARN_INTERVAL``
        consecutive failures); every other occurrence stays at DEBUG so a backend failing on
        EVERY call doesn't flood the log."""
        self._remote_consecutive_failures += 1
        n = self._remote_consecutive_failures
        if n == 1 or n % self._REMOTE_FAILURE_WARN_INTERVAL == 0:
            logger.warning("kernel_tuning_cache: remote %s failed (%d consecutive failure(s)): %s", op, n, exc)
        else:
            logger.debug("kernel_tuning_cache: remote %s failed: %s", op, exc)

    def _note_remote_success(self) -> None:
        """Reset the consecutive-failure counter; if recovering from a run of failures, log the
        recovery at WARNING too -- otherwise an operator who saw the earlier warning has no
        signal that the remote backend is working again."""
        if self._remote_consecutive_failures > 0:
            logger.warning("kernel_tuning_cache: remote operations recovered after %d consecutive failure(s)", self._remote_consecutive_failures)
        self._remote_consecutive_failures = 0

    # ----- I/O (v3 immutable per-kernel files) -----

    @staticmethod
    def _atomic_write_json(final_path: str, payload: dict, *, retries: int = 3, backoff: float = 0.05) -> bool:
        """Write ``payload`` to ``final_path`` via tempfile + ``os.replace``,
        with a bounded retry around the rename (D3: Windows AV / share-delete
        without FILE_SHARE_DELETE can make ``os.replace`` transiently raise
        ``OSError`` errno 5/13). Returns True on success, False on persistent
        failure (logged at WARNING -- a failed cache write must never break
        dispatch); the same for a payload that JSON cannot hold and for a folder
        that cannot be made. Each attempt writes a FRESH uniquely-named temp file so a
        concurrent writer never collides on the temp name."""
        try:
            body = jsonlib.dumps(payload, indent=True, sort_keys=True)
        except (TypeError, ValueError) as e:
            logger.warning("kernel_tuning_cache: %s is not written, its content is not JSON: %s", final_path, e)
            return False
        last_err: Optional[Exception] = None
        for attempt in range(max(1, retries)):
            tmp = f"{final_path}.{os.getpid()}.{random.randrange(1 << 30):x}.tmp"  # nosec B311 - unique-ish temp filename suffix to avoid concurrent-writer collisions, not security/cryptographic use
            try:
                os.makedirs(os.path.dirname(final_path), exist_ok=True)
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(body)
                os.replace(tmp, final_path)
                return True
            except OSError as e:
                last_err = e
            finally:
                with contextlib.suppress(OSError):  # it is gone already when it has become the target
                    os.remove(tmp)
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
        # WARNING, not DEBUG: the caller keeps the tuning in memory only, so a lost write reads as "the sweep persisted nothing" on the next start.
        logger.warning("kernel_tuning_cache: atomic write of %s failed after %d tries: %s", final_path, retries, last_err)
        return False

    def _migrate_legacy(self) -> None:
        """One-time split of a legacy monolithic ``<fp>.json`` into per-kernel
        immutable files, under a claim marker so only one process migrates.
        After a successful split the monolith is renamed aside (``.migrated``) so
        it is found-once but never re-read. Backward compatible: existing caches
        keep working transparently. Idempotent + crash-safe (a partial migration
        just re-runs; immutable writes can't corrupt).

        The claim marker uses the SAME pid+start_ts+steal pattern as the sweep
        INPROGRESS markers (``_try_create_marker``/pid-liveness + budget staleness
        check below) rather than a bare O_EXCL empty file -- a bare claim has no
        way to tell "a live peer is migrating" from "a process crashed after
        claiming and before removing it," so an orphaned claim from a killed
        process (OOM-killer, kill -9, container eviction) would otherwise disable
        migration on this host FOREVER (every subsequent process's O_EXCL fails
        and just returns, with no retry and no steal logic)."""
        if self._in_memory or self._path is None or self._migrated:
            return
        self._migrated = True  # at most one attempt per process
        legacy = cache_path()
        if not os.path.isfile(legacy):
            return
        claim = os.path.join(self._path, ".migrate.INPROGRESS")
        os.makedirs(self._path, exist_ok=True)  # audit-exempt: uncached_constant_cost_probe -- runs once, behind the _migrated flag
        owns = self._try_create_marker(claim)
        if not owns:
            owns = self._maybe_steal_migration_claim(claim)
        if not owns:
            return  # a live peer is migrating; its result will be read on next _load
        try:
            with open(legacy, encoding="utf-8") as f:
                data = jsonlib.loads(f.read())
            # Only import kernels from a SCHEMA- and FINGERPRINT-compatible
            # monolith (CURRENT schema only, matching host). Pre-v4 tunings are deliberately NOT
            # accepted any more: they were recorded by an unsynchronized ``time_backend`` and so
            # carry launch-only GPU wall_ms (see SCHEMA_VERSION's note). A schema-999 / foreign /
            # corrupt monolith is treated exactly as the old _load did -- as a
            # miss -- so it is renamed aside WITHOUT importing anything (no
            # accidental resurrection of an invalid cache).
            compatible = data.get("schema_version") == SCHEMA_VERSION and data.get("hw_fingerprint") == hw_fingerprint()
            kernels = (data.get("kernels", {}) or {}) if compatible else {}
            prov = data.get("provenance")
            for name, entry in kernels.items():
                if not isinstance(entry, dict):
                    continue
                # Carry provenance into each split file so the staleness check
                # behaves exactly as it did against the monolith.
                self._persist_kernel(name, dict(entry), provenance=prov, remote=False)
            os.replace(legacy, legacy + ".migrated")
            logger.info("kernel_tuning_cache: migrated %d kernels from legacy %s (compatible=%s)", len(kernels), legacy, compatible)
        except (OSError, ValueError) as e:
            logger.debug("kernel_tuning_cache: legacy migration failed: %s", e)
        finally:
            with contextlib.suppress(OSError):
                os.remove(claim)

    def _load(self) -> Optional[dict]:
        """Build the in-memory ``{schema_version, hw_fingerprint, kernels}`` view
        by resolving every kernel directory to its newest immutable file. Pure
        read, NO lock. On an empty local store, reads through to the shared remote
        (if any) and caches the pulled kernels locally as immutable files before
        resolving. Returns None when nothing is found (so ``_ensure_loaded``
        installs an empty stub)."""
        if self._in_memory or self._path is None:
            return None
        self._migrate_legacy()
        kernels: dict = self._scan_local_kernels(self._path)
        if self._remote is not None:
            self._pull_remote_kernels(self._remote, kernels)
        if not kernels:
            return None
        return {
            "schema_version": SCHEMA_VERSION,
            "hw_fingerprint": hw_fingerprint(),
            "kernels": kernels,
        }

    def _scan_local_kernels(self, host_dir: str) -> dict:
        """Newest record per kernel name across every kernel directory under ``host_dir`` (empty if absent)."""
        kernels: dict = {}
        if not os.path.isdir(host_dir):
            return kernels
        try:
            kernel_dirs = [d for d in os.scandir(host_dir) if d.is_dir()]
        except OSError:
            kernel_dirs = []
        # Every record carries its canonical kernel_name. A directory may hold several kernels (the pre-2026-09-26
        # lossy-slug layout) and one kernel may span two directories (its legacy one plus its current hashed one),
        # so group by the stored name and keep the newest record per kernel across ALL directories.
        best: dict = {}
        # The directories are independent small-file reads (stat / open / read release the GIL): a warm host holds about 860, which one thread read in 0.48 s; a pool reads them side by side.
        if len(kernel_dirs) > 16:
            with ThreadPoolExecutor(max_workers=min(8, len(kernel_dirs))) as pool:
                per_dir = list(pool.map(lambda d: self._read_kernel_dir_all(d.path), kernel_dirs))
        else:
            per_dir = [self._read_kernel_dir_all(d.path) for d in kernel_dirs]
        for found in per_dir:
            for name, (key, entry) in found.items():
                if name not in best or key > best[name][0]:
                    best[name] = (key, entry)
        for name, (_key, entry) in best.items():
            kernels[name] = entry
        return kernels

    def _pull_remote_kernels(self, remote: Any, kernels: dict) -> None:
        """Read-through: pull this host's shared payload into ``kernels`` (local copies win), caching each kernel locally."""
        # Read-through: pull this host's payload from the shared store + cache each kernel
        # as an immutable local file, then they resolve normally. Gated PER-KERNEL (any
        # remote kernel not already in the local view), not on the local store being
        # entirely empty -- a host that already has ANY locally-tuned kernel would otherwise
        # never learn about kernels tuned only by a peer sharing the same hw_fingerprint,
        # and its next write-through (which serializes only its own local view) would then
        # permanently overwrite/delete those peer-only kernels from the shared object.
        try:
            remote_data = remote.read(hw_fingerprint())
            self._note_remote_success()
        except Exception as e:
            self._log_remote_failure("read", e)
            remote_data = None
        if not remote_data or remote_data.get("schema_version") != SCHEMA_VERSION:
            return
        prov = remote_data.get("provenance")
        live_prov = _build_provenance()
        if prov and provenance_changed(prov, live_prov):
            return
        for name, entry in (remote_data.get("kernels", {}) or {}).items():
            if name in kernels:
                continue  # local copy already resolved (possibly newer); don't shadow it
            if isinstance(entry, dict):
                self._persist_kernel(name, dict(entry), provenance=prov, remote=False)
                kernels[name] = entry

    @staticmethod
    def _record_sort_key(entry: Optional[dict], path: str) -> tuple:
        """``(tuned_utc, mtime)``: the ONE recency order used by the readers and by GC (ISO-8601 strings sort
        chronologically; mtime breaks ties; an unreadable record has ``tuned_utc`` "" and sorts oldest)."""
        ts = (entry.get("tuned_utc") or "") if isinstance(entry, dict) else ""
        try:
            mtime = os.path.getmtime(path)
        except OSError:  # audit-exempt: non_neutral_except_fallback -- file vanished between listing and stat; mtime 0.0 sorts it oldest, which is the intent
            mtime = 0.0
        return (ts, mtime)

    def _read_kernel_dir_all(self, kdir: str) -> dict:
        """Every valid kernel record in ``kdir``, grouped by the ``kernel_name`` stored IN the record:
        ``{kernel_name: (sort_key, entry)}`` keeping the newest per name. Pure read, no lock."""
        files = _json_files(kdir)
        out: dict = {}
        if not files:
            return out
        live_prov = _build_provenance()
        fp = hw_fingerprint()
        for p in files:
            try:
                with open(p, encoding="utf-8") as f:
                    rec = jsonlib.loads(f.read())
            except (OSError, ValueError):  # swallow-ok: a foreign or partial entry file is not a cache hit; the next read tunes afresh
                continue
            if not isinstance(rec, dict) or rec.get("schema_version") != SCHEMA_VERSION:
                continue
            if rec.get("hw_fingerprint") != fp:
                continue
            saved_prov = rec.get("provenance")
            if saved_prov and provenance_changed(saved_prov, live_prov):
                continue  # driver/cupy/numba bump since this tuning -> ignore (structural staleness)
            entry = rec.get("entry")
            name = rec.get("kernel_name")
            if not isinstance(entry, dict) or not name:
                continue
            key = self._record_sort_key(entry, p)
            if name not in out or key > out[name][0]:
                out[name] = (key, entry)
        return out

    def _read_kernel_dir_by_path(self, kdir: str) -> Optional[tuple]:
        """``(kernel_name, entry)`` of the newest record in ``kdir`` regardless of kernel, or None. Kept for callers
        that expect one kernel per directory; ``_load`` uses ``_read_kernel_dir_all``, which returns every kernel."""
        found = self._read_kernel_dir_all(kdir)
        if not found:
            return None
        name = max(found, key=lambda n: found[n][0])
        return (name, found[name][1])

    def _persist_kernel(self, kernel_name: str, entry: dict, *, provenance: Optional[dict] = None, remote: bool = True) -> None:
        """Write ONE immutable per-kernel tuning file (no read-modify-write, no
        lock). Filename: ``<code_version>.<salt>.<pid>.<ts>.<rand>.json`` so every
        write is unique and prior tunings are never overwritten (a reader picks
        the newest). Best-effort remote write-through happens AFTER the local
        write; a caller that holds the cache lock passes ``remote=False`` and calls
        :meth:`_write_remote` once it has let go of it, so a slow store stalls nobody.
        """
        if self._in_memory or self._path is None:
            return
        cv = entry.get("code_version") or _NO_CODE_VERSION  # audit-exempt: default_via_or -- empty code_version means none recorded; the sentinel is intended
        salt = entry.get("salt", 0)
        ts = time.time()
        fname = f"{_slug(str(cv), maxlen=70)}.{int(salt)}.{os.getpid()}.{int(ts * 1000)}.{random.randrange(1 << 24):x}.json"  # nosec B311 - unique cache-record filename suffix to avoid collisions between concurrent writers, not security/cryptographic use
        self._lazy_entries.pop(kernel_name, None)
        kdir = _kernel_dir(self._path, kernel_name)
        final_path = os.path.join(kdir, fname)
        record = {
            "schema_version": SCHEMA_VERSION,
            "hw_fingerprint": hw_fingerprint(),
            "kernel_name": kernel_name,
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "provenance": provenance if provenance is not None else _build_provenance(),
            "entry": entry,
        }
        if self._atomic_write_json(final_path, record):
            logger.info("kernel_tuning_cache: saved %s", final_path)
            self._gc_kernel_dir(kdir)
        if remote:
            self._write_remote()

    def _write_remote(self, exclude: Optional[str] = None) -> None:
        """Merge the local kernels into the shared object and write it. Call it without the cache lock.

        Nothing is written when the object cannot be read first: the write would drop the kernels that only other machines tuned.
        """
        if self._in_memory or self._remote is None:
            return
        with self._remote_lock:  # one writer at a time, so that an older view does not land on a newer one
            try:
                payload = self._remote_payload(exclude=exclude)
            except Exception as e:
                self._log_remote_failure("read (pre-write merge)", e)
                return
            try:
                if self._remote.write(hw_fingerprint(), payload) is False:
                    self._log_remote_failure("write", OSError("the backend reported a failed write"))
                    return
                self._note_remote_success()
            except Exception as e:
                self._log_remote_failure("write", e)

    def _remote_payload(self, exclude: Optional[str] = None) -> dict:
        """Assemble the legacy-shaped monolithic payload (all kernels) for the
        remote store, so the remote object stays one-per-fingerprint and a peer's
        read-through repopulates every kernel.

        Merges in any kernel present on the CURRENT remote object but absent from this
        process's local view before writing -- a plain "serialize only what I have locally"
        write would otherwise overwrite/delete kernels tuned only by a peer host sharing the
        same hw_fingerprint that this process never loaded (e.g. tuned by that peer AFTER this
        process's own _load() ran). Local entries always win over remote ones for the same name.
        """
        kernels = dict((self._loaded or {}).get("kernels", {}) if self._loaded else {})
        remote_data = self._remote.read(hw_fingerprint()) if self._remote is not None else None
        if remote_data and remote_data.get("schema_version") == SCHEMA_VERSION:
            for name, entry in (remote_data.get("kernels", {}) or {}).items():
                if name not in kernels and name != exclude and isinstance(entry, dict):  # an evicted one must not come back
                    kernels[name] = entry
        return {
            "schema_version": SCHEMA_VERSION,
            "hw_fingerprint": hw_fingerprint(),
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "provenance": _build_provenance(),
            "kernels": kernels,
        }

    def _gc_kernel_dir(self, kdir: str, keep: int = 4) -> None:
        """Lazily garbage-collect a kernel directory, keeping the newest ``keep`` immutable
        files. "Newest" uses the SAME ``(tuned_utc, mtime)`` key the readers
        (``_read_kernel_dir_all`` via ``_record_sort_key``) use to pick the current tuning
        -- NOT raw mtime alone.

        Regression fix (2026-07-21 audit round 2, MEDIUM): GC previously sorted purely by mtime
        (write order). ``update()`` accepts an explicit ``tuned_utc`` override; whenever that's
        set non-monotonically w.r.t. wall-clock write order (importing/replaying
        historically-timestamped tunings, or merging tunings recorded on a different host/
        clock), the entry the reader would pick as logically newest could have an OLDER mtime
        than several others and get silently, permanently deleted here before ever being read.
        Unreadable/corrupt files sort as oldest (empty ``tuned_utc``) and are evicted first --
        consistent with the readers, which skip them entirely anyway.

        Negligible space + never blocks; best-effort (a failed unlink is harmless -- the reader
        always picks the newest of whatever remains).
        """
        try:
            files = _json_files(kdir)
        except OSError as exc:
            logger.debug("_gc_kernel_dir: kernel directory cannot be listed, GC skipped: %s: %s", type(exc).__name__, exc)
            return
        if len(files) <= keep:
            return
        candidates: list[tuple] = []  # (sort_key, path)
        for p in files:
            entry = None
            try:
                with open(p, encoding="utf-8") as f:
                    rec = jsonlib.loads(f.read())
                entry = rec.get("entry") if isinstance(rec, dict) else None
            except (OSError, ValueError):  # swallow-ok: an unreadable entry sorts as oldest and is evicted first, which is the intended outcome
                pass  # unreadable -- sorts as oldest (ts=""), evicted first
            candidates.append((self._record_sort_key(entry, p), p))
        candidates.sort(key=lambda c: c[0])
        for _key, p in candidates[:-keep]:
            with contextlib.suppress(OSError):
                os.remove(p)

    def _kernel_entry(self, kernel_name: str) -> Optional[dict]:
        """The entry of one kernel, reading only that kernel's directory until the full payload is loaded.

        The full scan reads every kernel directory (about 280 on a warm host); a process that consults a few kernels pays
        for all of them. Before the full load a lookup reads the one hashed directory of ``kernel_name`` and keeps the result
        in ``_lazy_entries`` (dropped on every write or eviction of that kernel). The full load still runs when a legacy
        monolith exists, a remote store is configured, or the host directory holds a directory outside the hashed layout.
        """
        loaded = self._loaded
        if loaded is not None:
            return cast("Optional[dict]", loaded.get("kernels", {}).get(kernel_name))
        if self._in_memory or self._path is None or self._remote is not None or not self._lazy_layout_ok():
            return cast("Optional[dict]", self._ensure_loaded().get("kernels", {}).get(kernel_name))
        with self._lock:
            if kernel_name in self._lazy_entries:
                return cast("Optional[dict]", self._lazy_entries[kernel_name])
        # the directory is read OUTSIDE the lock: the first read also builds the provenance (a CUDA probe, about a second), and a fit's pool threads asking about other kernels
        # queued behind it; two threads reading the same kernel get the same entry, and the first one published wins
        from .cache_class import WRITE_EPOCH

        epoch = WRITE_EPOCH[0]
        found = self._read_kernel_dir_all(_kernel_dir(self._path, kernel_name)).get(kernel_name)
        entry = found[1] if found else None
        with self._lock:
            if WRITE_EPOCH[0] != epoch:  # a tuning was written or evicted during the read: this entry may predate it, so it is returned but not kept
                return cast("Optional[dict]", self._lazy_entries.get(kernel_name, entry))
            return cast("Optional[dict]", self._lazy_entries.setdefault(kernel_name, entry))

    def _lazy_layout_ok(self) -> bool:
        """True when a per-kernel read sees the whole cache: no legacy monolith and only hashed kernel directories."""
        with self._lock:
            if self._lazy_layout is None:
                ok = not os.path.isfile(cache_path())
                if ok and self._path is not None and os.path.isdir(self._path):
                    ok = all(_HASHED_KERNEL_DIR.search(d.name) for d in os.scandir(self._path) if d.is_dir())
                self._lazy_layout = ok
            return bool(self._lazy_layout)

    def _ensure_loaded(self) -> dict:
        """Return the live cache payload (loaded once per process). On
        miss returns an empty stub so subsequent updates can populate it."""
        # Lock-free fast path. Once loaded, ``self._loaded`` is only ever REBOUND (never torn), and
        # reading one attribute is atomic under the GIL, so taking the RLock to hand back a
        # already-present dict is pure overhead on the hottest path in the module (measured ~0.7-0.9
        # us of a ~2.2 us lookup). The locked slow path below still does the double-check.
        loaded = self._loaded
        if loaded is not None:
            return loaded
        with self._lock:
            if self._loaded is not None:
                return self._loaded
            loaded_state = self._load()
            self._loaded = (
                loaded_state
                if loaded_state is not None
                else {
                    "schema_version": SCHEMA_VERSION,
                    "hw_fingerprint": "in_memory" if self._in_memory else hw_fingerprint(),
                    "kernels": {},
                }
            )
            return self._loaded

    def _delete_kernel_files(self, kernel_name: str) -> None:
        """Remove all immutable files for a kernel on disk (used by evict). No-op
        for in-memory caches. Best-effort; a failed unlink degrades to a stale
        file the newest-wins reader still resolves correctly after a re-tune."""
        if self._in_memory or self._path is None:
            return
        self._lazy_entries.pop(kernel_name, None)
        kdir = _kernel_dir(self._path, kernel_name)
        for p in _json_files(kdir):
            with contextlib.suppress(OSError):
                os.remove(p)
        # The pre-2026-09-26 directory may be shared with other kernels: remove only records naming THIS kernel, or
        # the evicted tuning would be resurrected from there by the next ``_load``.
        legacy = _legacy_kernel_dir(self._path, kernel_name)
        for p in _json_files(legacy):
            try:
                with open(p, encoding="utf-8") as f:
                    rec = jsonlib.loads(f.read())
            except (OSError, ValueError):  # swallow-ok: an unreadable record is not this kernel's tuning; leave it
                continue
            if isinstance(rec, dict) and rec.get("kernel_name") == kernel_name:
                with contextlib.suppress(OSError):
                    os.remove(p)
