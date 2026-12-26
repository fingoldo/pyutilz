"""Storage layer of ``KernelTuningCache``: the in-memory view of the host's journal
and remote read-through / write-through. The file itself is the business of ``journal``.

Split out of ``cache_class.py``; mixed into the class there, so every method keeps its original
``self.<attr>`` semantics and stays reachable as ``KernelTuningCache._<name>``.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Optional, cast

from . import journal
from ._common import _CacheState, logger
from .cache_base import (
    SCHEMA_VERSION,
    _build_provenance,
    cache_dir,
    host_cache_dir,
    hw_fingerprint,
    provenance_changed,
)
from .old_layout import import_old_layout


class _CachePersistenceMixin(_CacheState):
    """Disk + remote persistence for ``KernelTuningCache``."""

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

    # ----- I/O (one journal per host, see ``journal``) -----

    def _load(self) -> Optional[dict]:
        """Build the in-memory ``{schema_version, hw_fingerprint, kernels}`` view: the newest usable tuning of every kernel in the journal, which is read
        without a lock. Records of earlier layouts are imported first (once per host), and a shared remote store is read through.
        Returns None when nothing is found (so ``_ensure_loaded`` installs an empty stub)."""
        if self._in_memory or self._path is None:
            return None
        if self._path == host_cache_dir():  # a cache in a folder of the caller's choice has nothing to do with what older versions left in the usual one
            import_old_layout(self._path, cache_dir(), hw_fingerprint())
        self._journal_seen = journal.version(self._path)  # before the read: a write in between is then seen as new
        kernels: dict = self._local_kernels(self._path)
        if self._remote is not None:
            self._pull_remote_kernels(self._remote, kernels)
        if not kernels:
            return None
        return {
            "schema_version": SCHEMA_VERSION,
            "hw_fingerprint": hw_fingerprint(),
            "kernels": kernels,
        }

    @staticmethod
    def _local_kernels(host_dir: str) -> dict:
        """``{kernel_name: entry}`` with the newest record of each kernel that was made on this hardware, with this schema and in this software environment."""
        records = journal.read_tunings(host_dir)
        if not records:
            return {}
        best: dict = {}
        live_prov = _build_provenance()
        fp = hw_fingerprint()
        for record in records:
            if record.get("schema_version") != SCHEMA_VERSION or record.get("hw_fingerprint") != fp:
                continue
            saved_prov = record.get("provenance")
            if saved_prov and provenance_changed(saved_prov, live_prov):
                continue  # driver/cupy/numba bump since this tuning -> ignore (structural staleness)
            name, tuned = record["kernel_name"], journal.recency(record)
            if name not in best or tuned >= best[name][0]:  # of two made at the same time the later line is the newer
                best[name] = (tuned, record["entry"])
        return {name: entry for name, (_tuned, entry) in best.items()}

    def _pull_remote_kernels(self, remote: Any, kernels: dict) -> None:
        """Read-through: pull this host's shared payload into ``kernels`` (local copies win), caching each kernel locally."""
        # Read-through: pull this host's payload from the shared store + add each kernel
        # to the local journal, then they resolve normally. Gated PER-KERNEL (any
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

    def _persist_kernel(self, kernel_name: str, entry: dict, *, provenance: Optional[dict] = None, remote: bool = True) -> None:
        """Append one tuning to the journal of this host; earlier ones stay until the file is compacted, and a reader picks the newest.

        Best-effort remote write-through happens AFTER the local write; a caller that holds the cache lock passes ``remote=False`` and calls
        :meth:`_write_remote` once it has let go of it, so a slow store stalls nobody.
        """
        if self._in_memory or self._path is None:
            return
        record = {
            "schema_version": SCHEMA_VERSION,
            "hw_fingerprint": hw_fingerprint(),
            "kernel_name": kernel_name,
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "provenance": provenance if provenance is not None else _build_provenance(),
            "entry": entry,
        }
        if journal.append(self._path, [record]):
            logger.info("kernel_tuning_cache: saved %s in %s", kernel_name, journal.journal_path(self._path))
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

    def _kernel_entry(self, kernel_name: str) -> Optional[dict]:
        """The entry of one kernel. The first question loads the whole journal, one read of one file; every later one is a dict lookup.

        For a kernel without a tuning the journal is read again when it has changed: another process, or another cache in this one, may have tuned it since."""
        entry = self._ensure_loaded().get("kernels", {}).get(kernel_name)
        if entry is None and self._path is not None and not self._in_memory and journal.version(self._path) != self._journal_seen:
            self._add_new_kernels(self._path)
            entry = self._ensure_loaded().get("kernels", {}).get(kernel_name)
        return cast("Optional[dict]", entry)

    def _add_new_kernels(self, host_dir: str) -> None:
        """Take over the kernels that got their first tuning since the journal was read; what this cache knows already stays as it is."""
        seen = journal.version(host_dir)
        found = self._local_kernels(host_dir)
        with self._lock:
            kernels = self._ensure_loaded()["kernels"]
            for name, entry in found.items():
                kernels.setdefault(name, entry)
            self._journal_seen = seen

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
        """Make the stored tunings of a kernel void (used by evict). No-op for in-memory caches; best-effort."""
        if not self._in_memory and self._path is not None:
            journal.evict(self._path, kernel_name)
