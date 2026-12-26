"""The one file in which a host keeps its tunings: ``<cache_dir>/h-<digest>/tunings.jsonl``, one JSON record per line.

A write appends one line under an operating-system lock on the file ``tunings.lock`` beside it. The system releases that lock when its owner dies, so a
crashed writer blocks nobody. A read takes no lock: a line that is damaged or half written is skipped and costs that one tuning.

Three kinds of lines: a tuning (``kernel_name`` + ``entry``), an eviction (``evicted``: the name of a kernel whose earlier lines are void) and an import note
(``imported``: a source of older records that has been carried over, ``until``: when the newest file of it was written). The first line says how large the file was after it was last compacted.
"""

from __future__ import annotations

import contextlib
import errno
import os
import random
import time
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Optional, Tuple

from pyutilz.core import jsonlib
from pyutilz.core._log_throttle import ONCE, log_throttle
from pyutilz.core.env_number import finite_float

from ._common import logger

JOURNAL_NAME = "tunings.jsonl"
LOCK_NAME = "tunings.lock"

#: How many tunings of one kernel stay for each software environment when the file is compacted.
KEEP_PER_ENVIRONMENT = 4
#: A file below this size is not worth compacting; above it, it is compacted when it has doubled since the last time.
_MIN_COMPACT_BYTES = 1 << 20
_LOCK_TIMEOUT_S = 10.0
_LOCK_POLL_S = 0.005
# What a lock attempt raises while somebody else holds the lock; every other error means that this file system has no locks.
_LOCK_HELD_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK})


def journal_path(host_dir: str) -> str:
    """The path of the journal in ``host_dir``."""
    return os.path.join(host_dir, JOURNAL_NAME)


def _try_lock(f: BinaryIO) -> None:
    """Lock ``f`` for this open file alone, or raise ``OSError`` at once."""
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined,unused-ignore]  # Windows only
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined,unused-ignore]  # POSIX only


def _unlock(f: BinaryIO) -> None:
    """Release the lock of :func:`_try_lock`. Said aloud and not left to ``close``: a forked child may hold a copy of the open file."""
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined,unused-ignore]  # Windows only
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined,unused-ignore]  # POSIX only


@contextlib.contextmanager
def _locked(host_dir: str) -> Iterator[bool]:
    """Hold the writers' lock of ``host_dir``.

    Args:
        host_dir: The directory of the journal; it is made when it is missing.

    Yields:
        bool: False where the file system has no locks (some network shares), so nobody is kept out.

    Raises:
        TimeoutError: another writer has kept the lock for ``_LOCK_TIMEOUT_S`` seconds.
    """
    os.makedirs(host_dir, exist_ok=True)
    with open(os.path.join(host_dir, LOCK_NAME), "a+b") as f:
        deadline = time.monotonic() + _LOCK_TIMEOUT_S
        owned = False
        while not owned:
            try:
                _try_lock(f)
                owned = True
            except OSError as e:  # noqa: PERF203 - the answer of one attempt
                if e.errno not in _LOCK_HELD_ERRNOS:
                    if log_throttle(f"kernel_tuning_journal:no_locks:{host_dir}", ONCE):
                        logger.warning(
                            "kernel_tuning_cache: %s cannot be locked (%s); tunings are appended without a lock and the file is never compacted", host_dir, e
                        )
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(errno.ETIMEDOUT, f"another process has kept the lock for {_LOCK_TIMEOUT_S:.0f} s", host_dir) from e
                time.sleep(_LOCK_POLL_S)
        try:
            yield owned
        finally:
            if owned:
                with contextlib.suppress(OSError):  # swallow-ok: closing the file releases it as well
                    _unlock(f)


def _parsed(data: bytes) -> List[Dict[str, Any]]:
    """The records in ``data``, without the lines that are none."""
    out = []
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        try:
            record = jsonlib.loads(line)
        except ValueError:  # swallow-ok: a half-written or damaged line is one lost tuning, which is made again
            continue
        if isinstance(record, dict):
            out.append(record)
    return out


def _read_bytes(path: str, retries: int = 5, backoff: float = 0.01) -> bytes:
    """The content of ``path``, empty when there is none. On Windows the file cannot be opened in the instant in which it is replaced, hence the retries."""
    for attempt in range(retries):
        try:
            with open(path, "rb") as f:
                return f.read()
        except FileNotFoundError:  # noqa: PERF203 - the answer of one attempt
            return b""
        except OSError as e:
            if attempt == retries - 1:
                logger.warning("kernel_tuning_cache: %s cannot be read, its tunings are not used: %s", path, e)
            else:
                time.sleep(backoff * (attempt + 1))
    return b""


def read_tunings(host_dir: str) -> List[Dict[str, Any]]:
    """Every tuning in the journal of ``host_dir`` that is not evicted, in the order in which they were written."""
    return _live_tunings(_parsed(_read_bytes(journal_path(host_dir))))


def _live_tunings(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The tunings among ``records``, without those that an eviction after them has made void."""
    by_kernel: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for position, record in enumerate(records):
        evicted, name = record.get("evicted"), record.get("kernel_name")
        if isinstance(evicted, str):
            by_kernel.pop(evicted, None)
        elif isinstance(name, str) and name and isinstance(record.get("entry"), dict):
            by_kernel.setdefault(name, []).append((position, record))
    return [record for _position, record in sorted((pair for pairs in by_kernel.values() for pair in pairs), key=lambda pair: pair[0])]


def version(host_dir: str) -> Tuple[int, int]:
    """Size and time of the journal of ``host_dir``, which differ after every write; (0, 0) when there is none."""
    try:
        found = os.stat(journal_path(host_dir))
    except FileNotFoundError:  # best-effort: no journal yet; the first write makes one, and with it another answer
        return 0, 0
    except OSError as e:  # audit-exempt: non_neutral_except_fallback -- the answer differs from every real one, so the caller reads the journal again
        logger.warning("kernel_tuning_cache: %s cannot be looked at: %s", journal_path(host_dir), e)
        return 0, 0
    return found.st_size, found.st_mtime_ns


def imported_sources(host_dir: str) -> Dict[str, float]:
    """The sources of older records that this journal has taken over already, each with the time of the newest file that was in it then."""
    notes = b"\n".join(line for line in _read_bytes(journal_path(host_dir)).split(b"\n") if b'"imported"' in line)  # the few that matter, before any is parsed
    return {str(r["imported"]): finite_float(r.get("until")) or 0.0 for r in _parsed(notes) if "imported" in r}


def recency(record: Dict[str, Any]) -> str:
    """When the tuning was made (ISO-8601, sorts as text), the one order that readers and compaction share; of equal ones the later line is the newer."""
    return str(record["entry"].get("tuned_utc") or "")


def _environment(record: Dict[str, Any]) -> Tuple[Any, ...]:
    """What readers compare before they trust a tuning, so that the records of one environment never push out those of another."""
    from .cache_base import MATERIAL_PROVENANCE_KEYS

    provenance = record.get("provenance") or {}
    return tuple(str(provenance.get(key)) for key in MATERIAL_PROVENANCE_KEYS)


def _worth_keeping(records: List[Dict[str, Any]], keep: int) -> List[Dict[str, Any]]:
    """The import notes, and of the live tunings the newest ``keep`` of every kernel in every environment, in their old order."""
    groups: Dict[Tuple[Any, ...], List[Tuple[str, int]]] = {}
    tunings = _live_tunings(records)
    for position, record in enumerate(tunings):
        groups.setdefault((record["kernel_name"], record.get("schema_version"), _environment(record)), []).append((recency(record), position))
    kept = {position for group in groups.values() for _tuned, position in sorted(group)[-keep:]}
    return [r for r in records if "imported" in r] + [r for position, r in enumerate(tunings) if position in kept]


def _lines(records: Iterable[Dict[str, Any]]) -> bytes:
    """``records`` as journal lines."""
    return b"".join(jsonlib.dumps_bytes(record, sort_keys=True) + b"\n" for record in records)


def _header(size: int) -> bytes:
    """The first line of a journal that had ``size`` bytes when it was last compacted."""
    return _lines([{"journal": 1, "compacted_bytes": size}])


def _compacted_bytes(first_line: bytes) -> int:
    """The size that the first line of a journal names, 0 when it names none."""
    found = _parsed(first_line)
    size = found[0].get("compacted_bytes") if found else 0
    return size if isinstance(size, int) else 0


def _compact(path: str, keep: int = KEEP_PER_ENVIRONMENT, *, retries: int = 3, backoff: float = 0.05) -> bool:
    """Rewrite the journal without evicted and outlived tunings. Call it with the lock held. False when it stays as it was, which harms nothing."""
    body = _lines(_worth_keeping(_parsed(_read_bytes(path)), keep))
    tmp = f"{path}.{os.getpid()}.{random.randrange(1 << 30):x}.tmp"  # nosec B311 - a name for a temporary file, no secret
    try:
        with open(tmp, "wb") as f:
            f.write(_header(len(body)) + body)
        for attempt in range(retries):
            try:
                os.replace(tmp, path)
                return True
            except OSError as e:  # noqa: PERF203  # on Windows while a reader has the file open
                logger.debug("kernel_tuning_cache: %s is in use, it is compacted another time: %s", path, e)
                time.sleep(backoff * (attempt + 1))
    except OSError as e:
        logger.warning("kernel_tuning_cache: %s cannot be compacted: %s", path, e)
    finally:
        with contextlib.suppress(OSError):  # gone already when it has become the journal
            os.remove(tmp)
    return False


def append(host_dir: str, records: Iterable[Dict[str, Any]], *, unless_imported: Optional[str] = None) -> bool:
    """Add ``records`` to the journal of ``host_dir`` in one write. Never raises for a disk or a value that refuses: a failed cache write must not break dispatch.

    With ``unless_imported`` nothing is written when that source is noted as imported by the time the lock is held.
    Returns whether the records are in the journal now.
    """
    path = journal_path(host_dir)
    try:
        blob = _lines(records)
        with _locked(host_dir) as owned:
            if unless_imported is not None and unless_imported in imported_sources(host_dir):
                return True
            with open(path, "a+b") as f:
                size = f.seek(0, os.SEEK_END)
                compacted = 0
                if size == 0:
                    blob = _header(0) + blob
                else:
                    f.seek(0)
                    compacted = _compacted_bytes(f.readline())
                    f.seek(size - 1)
                    if f.read(1) != b"\n":  # a writer died in the middle of its line
                        blob = b"\n" + blob
                f.write(blob)
            if owned and size + len(blob) > max(_MIN_COMPACT_BYTES, 2 * compacted):
                _compact(path)
        return True
    except (OSError, TypeError, ValueError) as e:
        # WARNING, not DEBUG: the caller keeps the tuning in memory only, so a lost write reads as "the sweep persisted nothing" on the next start.
        logger.warning("kernel_tuning_cache: nothing was written to %s: %s: %s", path, type(e).__name__, e)
        return False


def evict(host_dir: str, kernel_name: str) -> bool:
    """Make every tuning of ``kernel_name`` that is in the journal so far void, in all environments."""
    if not os.path.exists(journal_path(host_dir)):
        return True
    return append(host_dir, [{"evicted": kernel_name}])
