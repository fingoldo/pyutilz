"""Carries over the tunings that earlier versions kept in thousands of files: ``<cache_dir>/<hw_fingerprint>/<kernel>/<record>.json``, and before that
``<cache_dir>/<hw_fingerprint>.json``.

A host's records are imported at its first load and the import is noted in the journal, so it happens once. The old files are only read.
:func:`convert_old_layout` does it for every host directory in the cache at once and, when asked to, removes what has been carried over.

Other programs keep files of their own directly in :func:`host_cache_dir`. Those are copied into the new directory, and they are never deleted
unless the copy there is the same.
"""

from __future__ import annotations

import contextlib
import filecmp
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

from pyutilz.core import jsonlib
from pyutilz.core._log_throttle import ONCE, log_throttle

from . import journal
from ._common import logger

_ADOPTION_MARKER = ".adopted_legacy_entries.json"  # left by the version that copied the records of the older key into the directory of the newer one
_OLD_KEY_NOTE = "key before 2026-11-25"
_KEY_WITH_CORES = re.compile(r"_p[0-9x]+l[0-9x]+_")  # the physical and logical core counts, which the key has since 2026-11-25


def _json_file(path: str) -> Any:
    """The content of a JSON file, None when it cannot be read."""
    try:
        with open(path, "rb") as f:
            return jsonlib.loads(f.read())
    except (OSError, ValueError) as e:
        logger.debug("kernel_tuning_cache: %s is not imported: %s: %s", path, type(e).__name__, e)
        return None


def _records_below(directory: str, fingerprint: str, new_fingerprint: str, since: float = -1.0) -> Tuple[List[Dict[str, Any]], float]:
    """The records of ``fingerprint`` in the files below ``directory`` that readers still accept, oldest file first, made out to ``new_fingerprint``.

    Only files written after ``since`` count. The second value is the time of the newest file among them, ``since`` when there is none."""
    from .cache_base import SCHEMA_VERSION

    found = []
    for root, _dirs, files in os.walk(directory):  # walk-ok: a kernel-tuning host directory holds only its own json records, no source tree or worktree
        for name in files:
            if not name.endswith(".json") or name.startswith("."):
                continue
            path = os.path.join(root, name)
            try:
                written = os.path.getmtime(path)
            except OSError:  # audit-exempt: non_neutral_except_fallback -- the file has vanished since the directory was listed: there is nothing to import
                continue
            if written <= since:
                continue
            record = _json_file(path)
            if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION or record.get("hw_fingerprint") != fingerprint:
                continue
            if not isinstance(record.get("entry"), dict) or not record.get("kernel_name"):
                continue
            if fingerprint != new_fingerprint:
                record = {**record, "hw_fingerprint": new_fingerprint, "adopted_from_fingerprint": fingerprint}
            found.append((written, path, record))
    found.sort(key=lambda item: item[:2])
    return [record for _written, _path, record in found], found[-1][0] if found else since


def _records_of_monolith(path: str, fingerprint: str) -> List[Dict[str, Any]]:
    """The tunings in a file that holds all kernels of a host, as records; none when it is of another schema or host."""
    from .cache_base import SCHEMA_VERSION

    data = _json_file(path)
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or data.get("hw_fingerprint") != fingerprint:
        return []
    kernels = data.get("kernels")
    return [
        {"schema_version": SCHEMA_VERSION, "hw_fingerprint": fingerprint, "kernel_name": name, "provenance": data.get("provenance"), "entry": entry}
        for name, entry in (kernels.items() if isinstance(kernels, dict) else ())
        if isinstance(entry, dict)
    ]


def _import(host_dir: str, source: str, records: List[Dict[str, Any]], until: float = 0.0, *, again: bool = False) -> bool:
    """Append ``records`` with the note that ``source`` has been imported up to ``until``; unless ``again``, only when no other process was faster."""
    done = journal.append(host_dir, [*records, {"imported": source, "until": max(until, 0.0)}], unless_imported=None if again else source)
    if done and records:
        logger.info("kernel_tuning_cache: imported %d tunings of %s into %s", len(records), source, host_dir)
    return done


def _foreign_files(directory: str) -> List[str]:
    """The names of the files of other programs directly in an old host directory: no records, markers, temporary or hidden files."""
    try:
        with os.scandir(directory) as listing:
            names = [entry.name for entry in listing if entry.is_file()]
    except OSError as e:
        logger.debug("kernel_tuning_cache: %s cannot be listed: %s", directory, e)
        return []
    return [name for name in names if not name.startswith(".") and not name.endswith((".tmp", ".INPROGRESS"))]


def _copy_foreign(directory: str, host_dir: str) -> None:
    """Copy what other programs kept in an old host directory to the new one, where they look for it now. A file that is there already stays."""
    for name in _foreign_files(directory):
        target = os.path.join(host_dir, name)
        if os.path.exists(target):
            continue
        temporary = f"{target}.{os.getpid()}.tmp"
        try:
            os.makedirs(host_dir, exist_ok=True)
            shutil.copy2(os.path.join(directory, name), temporary)
            os.replace(temporary, target)
        except OSError as e:
            if log_throttle(f"kernel_tuning_old_layout:copy:{target}", ONCE):
                logger.warning("kernel_tuning_cache: %s cannot be copied to %s: %s", name, host_dir, e)
        finally:
            with contextlib.suppress(OSError):  # swallow-ok: gone already when it has become the target
                os.remove(temporary)


def _is_record(path: str) -> bool:
    """True for a tuning file of this cache, of any schema."""
    record = _json_file(path) if path.endswith(".json") else None
    return isinstance(record, dict) and "kernel_name" in record and "entry" in record


def _remove_carried(directory: str, host_dir: str) -> None:
    """Delete from an old host directory the records and markers of the cache and the files of other programs that the new directory holds unchanged.

    What is left stays, with the directories that hold it."""
    for root, _dirs, files in os.walk(directory, topdown=False):  # walk-ok: a kernel-tuning host directory holds only cache files, no source tree or worktree
        for name in files:
            path = os.path.join(root, name)
            copy = os.path.join(host_dir, name)
            ours = name == _ADOPTION_MARKER or name.endswith(".INPROGRESS") or _is_record(path)
            try:
                if ours or (root == directory and os.path.isfile(copy) and filecmp.cmp(path, copy, shallow=False)):
                    os.remove(path)
            except OSError as e:
                if log_throttle(f"kernel_tuning_old_layout:remove:{directory}", ONCE):
                    logger.warning("kernel_tuning_cache: %s cannot be removed, nor perhaps others like it: %s", path, e)
        with contextlib.suppress(OSError):  # swallow-ok: not empty, so something in it is kept
            os.rmdir(root)
    if os.path.isdir(directory):
        logger.info("kernel_tuning_cache: %s keeps files that are not tunings of this cache", directory)


def import_old_layout(host_dir: str, root: str, fingerprint: str) -> None:
    """Take the records that earlier versions left for ``fingerprint`` below ``root`` into the journal of ``host_dir``, once."""
    from .cache_base import _GPU_UNKNOWN, legacy_hw_fingerprint

    try:
        with os.scandir(root) as listing:
            old = {entry.name for entry in listing if entry.name.startswith("cpu_") and not entry.name.endswith(".migrated")}
    except OSError as e:
        logger.debug("kernel_tuning_cache: %s cannot be listed for older records: %s", root, e)
        return
    if not old:
        return
    if fingerprint in old:
        _copy_foreign(os.path.join(root, fingerprint), host_dir)
    done = journal.imported_sources(host_dir)
    monolith = f"{fingerprint}.json"
    if monolith in old and monolith not in done:
        _import(host_dir, monolith, _records_of_monolith(os.path.join(root, monolith), fingerprint))
    # Oldest key first. The key before 2026-11-25 is only worked out while old files are there (its probes take about two seconds), and not for a host whose GPU probe failed.
    if _OLD_KEY_NOTE not in done and _GPU_UNKNOWN not in fingerprint:
        old_key = legacy_hw_fingerprint()
        copied_before = os.path.exists(os.path.join(root, fingerprint, _ADOPTION_MARKER))
        wanted = old_key in old and old_key != fingerprint and not copied_before
        _import(host_dir, _OLD_KEY_NOTE, *(_records_below(os.path.join(root, old_key), old_key, fingerprint) if wanted else ([], 0.0)))
    if fingerprint in old and fingerprint not in done:
        _import(host_dir, fingerprint, *_records_below(os.path.join(root, fingerprint), fingerprint, fingerprint))


def convert_old_layout(root: Optional[str] = None, *, remove: bool = False) -> Dict[str, int]:
    """Carry the records of every old host directory below ``root`` over to its journal, whichever host runs this.

    Args:
        root: The cache directory; by default the one of :func:`cache_dir`.
        remove: Delete from each old directory whose records are all in the journal those records, and the directory when nothing else is left in it.

    Returns:
        The number of records carried over from each old directory by this call; those that were imported before do not count. A directory named by the key before 2026-11-25 is left alone and not listed: which host it
        belongs to only that host can tell, and it imports the records itself.
    """
    from .cache_base import cache_dir, host_dir_of

    if root is None:
        root = cache_dir()
    counts = {}
    for name in sorted(os.listdir(root)):
        directory = os.path.join(root, name)
        if not (name.startswith("cpu_") and _KEY_WITH_CORES.search(name) and os.path.isdir(directory)):
            continue
        host_dir = host_dir_of(root, name)
        imported_until = journal.imported_sources(host_dir).get(name)
        # A process with the older code may have written there since the import.
        records, until = _records_below(directory, name, name, -1.0 if imported_until is None else imported_until)
        counts[name] = len(records)
        stored = _import(host_dir, name, records, until, again=imported_until is not None) if records or imported_until is None else True
        _copy_foreign(directory, host_dir)
        if stored and remove:
            _remove_carried(directory, host_dir)
    return counts
