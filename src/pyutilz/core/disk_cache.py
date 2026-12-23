"""Content-addressable disk cache for repeated heavy computations.

Fits a specific niche: a deterministic transform of (large numpy/pandas inputs, params) whose cost
dominates a single call, invoked repeatedly across hyperparam sweeps / ablations / incremental data
updates where the inputs recur exactly or near-exactly. Caching the result amortises the cost
across re-calls with zero correctness loss. NOT a replacement for ``functools.lru_cache``
(in-process, hash-keyed by identity-of-args) or ``joblib.Memory`` (persists pickled function
arguments, slow for large arrays) -- this is content-addressable, content-hashed, multi-process
safe, and built for numpy/pandas-shaped inputs specifically.

Ported from a downstream ML project's own shared cache module (used across two independent
consumers there). Design:

* Content-addressable, NOT path-keyed. Two processes writing the same key end up with
  bit-identical bytes (last-writer-wins via atomic rename), so no locking is needed across
  processes. A payload and its checksum are two files, though: a reader in another process that comes
  between them waits a moment, and at worst takes the entry for damaged and drops it. A lost entry is
  computed again; a wrong value is never returned.

* Hashing covers the full content. :func:`hash_array_summary` (name kept for compatibility) hashes
  shape, dtype and every byte of the array with a fixed-leaf blake2b tree, parallel across leaves.
  :func:`hash_object` takes tables, their index, names and types included, and any object that can be
  pickled. What has no content to read (a function, an open file) raises TypeError.

* Atomic writes: write to ``tmp_<uuid>.pkl``, ``os.replace`` to the final path. ``os.replace`` is
  atomic on both POSIX and Windows (when source and destination share a filesystem); a crash
  mid-write leaves the orphan ``tmp_`` file but never a truncated final file.

* LRU eviction by file mtime when total size exceeds ``max_size_bytes``. Eviction is best-effort
  (no global lock) and only triggered on ``put``; worst case a parallel ``put`` race leaves the
  cache transiently over cap. The size is kept as a running total, and the directory is listed again
  now and then to see what other processes wrote.

* Only files that the cache wrote are ever removed: ``<name>.pkl`` with its ``.sha256`` beside it.
  Other files in the directory are neither counted nor deleted.

* Pickle protocol 5 + numpy buffer protocol for fast (de)serialisation of numpy arrays (zero-copy
  where possible). Every entry is verified against a ``pyutilz.core.safe_pickle`` sha256 sidecar on
  load -- fails CLOSED by default (a payload with no sidecar is refused, not silently unpickled);
  see that module's ``PYUTILZ_ALLOW_UNVERIFIED_PICKLE`` env var for the opt-out.

* Cache miss is silent (just return None and the caller computes). Cache hit logs at DEBUG so
  production logs stay quiet but ``-v`` shows the speedup.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import pickle  # nosec B403 - pickle used only for trusted same-process/dev-local round-trips, see call sites in this file
import re
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Union

import numpy as np

from pyutilz.core._hash_parts import array_parts, parts_of, prints_in_full, table_types
from pyutilz.core.atomic_write import replace_with_retry
from pyutilz.core.safe_pickle import PickleVerificationError, _HashingWriter, _write_sidecar_digest, safe_load


class _KeyLockEntry:
    """A per-key lock plus a count of callers currently holding/waiting on it."""

    __slots__ = ("lock", "refcount")

    def __init__(self) -> None:
        self.lock = threading.Lock()  # audit-exempt: unpicklable_resource_state -- _KeyLockEntry is never pickled: DiskCache.__getstate__ drops _key_locks
        self.refcount = 0

logger = logging.getLogger(__name__)

__all__ = [
    "DiskCache",
    "hash_array_summary",
    "hash_object",
    "compose_key",
]


# Former head/tail row count of the (retired, v<=3) summary hash. Kept only as the default of the ignored
# ``n_summary_rows`` parameter so existing callers keep working.
_DEFAULT_SUMMARY_ROWS = 64

# Default cache cap: ~1 GB.
_DEFAULT_MAX_SIZE_BYTES = 1_000_000_000

# Pickle protocol. 5 (PEP 574) supports out-of-band buffers for numpy arrays.
_PICKLE_PROTOCOL = 5

# Hash backend. blake2b is faster than sha256 and collision-resistant for the summary-bytes
# regime; outputs are truncated to 32 hex chars (128 bits) which is plenty for content addressing.
_HASH_DIGEST_BYTES = 16

# Version tag mixed into every array-summary digest. Bump whenever the SUMMARY RECIPE changes so
# pre-existing on-disk entries miss cleanly instead of silently colliding with a differently-derived
# key. This is a cache KEY, not a persisted value, so a one-time full miss is the correct migration.
#   v2 (2026-09-02): per-column sum/min/max moved to a fused numba pass (sequential accumulation
#   differs from numpy's pairwise summation in the last ulp) and the up-front whole-array
#   ``ascontiguousarray`` copy was dropped.
#   v3 (2026-09-03): non-numeric dtypes are no longer summarised by head/tail bytes alone --
#   bool/datetime64/timedelta64 get exact integer column reductions, string/void dtypes hash their
#   full buffer, and object dtype hashes element values instead of heap pointers.
#   v4 (2026-09-26): every non-object dtype hashes its FULL buffer (leaf-tree blake2b); the head/tail + sum/min/max
#   summary collided on middle-row swaps and on any change in a column containing a NaN.
#   Still v4 (2026-12-23): an array that its bytes or its repr do not describe in full (a masked or structured one, objects
#   that hold arrays) is hashed through its parts, because one digest stood for several contents. The digests of all other
#   arrays, and the entries under them, stay valid.
_HASH_VERSION = 4

# A key that is also a good file name on every system: lower case, because Windows takes "Key" and "key" for one file, and
# neither the prefix of a temporary file nor a device name (NUL.pkl is the null device). Other keys go by their digest.
_FILE_NAME_KEY = re.compile(r"(?!tmp_|(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$))[a-z0-9_][a-z0-9_.-]{0,127}")

# The directory is listed again after this many puts (more in a large cache) and after this many seconds.
_PUTS_PER_SCAN = 64
_SECONDS_PER_SCAN = 60.0

# How long a reader waits, and for how fresh an entry, when the checksum does not fit yet: another process may be writing it.
_SETTLE_SECONDS = (0.01, 0.05, 0.2)
_FRESH_SECONDS = 10.0


def _hasher() -> Any:
    """New blake2b hasher truncated to ``_HASH_DIGEST_BYTES``."""
    return hashlib.blake2b(digest_size=_HASH_DIGEST_BYTES)


def _buffer(arr: np.ndarray) -> memoryview:
    """The bytes of *arr* in C order, WITHOUT copying them.

    ``arr.tobytes()`` allocates a second full copy of the array purely to feed a hash. This is the
    cache-KEY computation, so that copy is paid on every lookup including the hits -- on the frames
    this library is used with, it can cost more than the work being cached.

    The digest is unchanged: ``tobytes()`` serialises in C order, which is exactly what
    ``ascontiguousarray`` guarantees, and every dtype in the suite is pinned to its pre-existing
    hex digest in the tests.

    The ``uint8`` view is not decoration. ``.data`` on a datetime64 or timedelta64 array raises
    ``ValueError: cannot include dtype 'M' in a buffer`` -- those dtypes have no buffer-protocol
    format -- so the plain copy-free form breaks on exactly the two dtypes this function goes out of
    its way to reduce correctly. Viewing the contiguous buffer as raw bytes first works for every
    dtype including 0-d, empty, structured and fixed-width string arrays.
    """
    # ``reshape(-1)``: a 2-D array gives a 2-D memoryview whose slices are ROWS, not bytes; the leaf hasher slices bytes.
    return np.ascontiguousarray(arr).view(np.uint8).reshape(-1).data


# Full-content hashing: the buffer is cut into fixed-size leaves, each leaf is blake2b-hashed (in a thread pool when there
# is more than one leaf; hashlib releases the GIL on large updates), and the leaf digests are hashed in order. The leaf
# size is a constant, never derived from the core count, so the digest is identical on every machine. Measured on 20M
# float64 (160 MB): one serial blake2b pass 0.83 s, the leaf tree about 0.2 s on 8 threads.
_LEAF_BYTES = 8 << 20
_MAX_HASH_THREADS = 8

# A smaller or a shorter table is hashed on the calling thread. Measured: 20000 rows x 100 float64 columns 71 ms on one thread
# and 31 ms on eight, 200 rows x 5000 columns 295 ms and 723 ms, because short columns are spent in Python code.
_CELLS_PER_POOL = 1_000_000
_ROWS_PER_POOL = 10_000


def _feed_full_buffer(h: Any, arr: np.ndarray) -> None:
    """Feed a digest of EVERY byte of *arr* (C order) into *h*: single pass for one leaf, leaf tree otherwise.

    A leaf is a whole number of elements (``_LEAF_BYTES // itemsize``), so a strided input can be hashed leaf by leaf
    through ``arr.flat[i:j]`` (a C-order copy of just that leaf) instead of materialising a contiguous duplicate of the
    whole array, and still produce exactly the digest of its contiguous copy.
    """
    n_elems = int(arr.size)
    itemsize = int(arr.dtype.itemsize)
    h.update(struct.pack("<Q", n_elems * itemsize))
    leaf_elems = max(1, _LEAF_BYTES // max(1, itemsize))
    contiguous = bool(arr.flags["C_CONTIGUOUS"])
    if n_elems <= leaf_elems:
        h.update(_buffer(arr))
        return
    flat_buf = _buffer(arr) if contiguous else None

    def _leaf_digest(start: int) -> bytes:
        """blake2b digest of the leaf starting at element ``start`` (the last leaf may be shorter)."""
        stop = min(start + leaf_elems, n_elems)
        if flat_buf is not None:
            chunk = flat_buf[start * itemsize : stop * itemsize]
        else:
            chunk = _buffer(arr.flat[start:stop])
        return hashlib.blake2b(chunk, digest_size=_HASH_DIGEST_BYTES).digest()

    starts = range(0, n_elems, leaf_elems)
    n_workers = min(_MAX_HASH_THREADS, len(starts), os.cpu_count() or 1)
    if n_workers <= 1:
        digests = [_leaf_digest(st) for st in starts]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            digests = list(pool.map(_leaf_digest, starts))
    h.update(b"T")
    for d in digests:
        h.update(d)


def hash_array_summary(arr: Any, n_summary_rows: int = _DEFAULT_SUMMARY_ROWS) -> str:
    """Stable content hash of an ndarray (or of anything ``np.asarray`` takes) over its FULL content.

    Hash inputs (in order, length-tagged so concatenation can't collide):
      1. ``_HASH_VERSION``
      2. shape tuple
      3. dtype.str (e.g. ``'<f8'``)
      4. every byte of the array in C order (object arrays: the ``repr`` of their element values)

    An array that this does not describe in full is hashed by its parts: a masked one by its data and its mask, a
    structured one by its field names too, objects one by one when their ``repr`` leaves something out (a long array
    prints as ``[0 1 ... 8 9]``). A pandas or polars table goes to :func:`hash_object`, since the array made from it has
    lost the names, the index and the types.

    Until ``_HASH_VERSION`` 4 this was a summary (head/tail rows plus per-column sum/min/max), which gave the same key for
    two arrays differing only in the order of middle rows, or anywhere in a column containing a NaN (sum/min/max all
    NaN), so ``DiskCache`` returned results computed for different data. The summary pass already read every element,
    so it was never sub-O(N); the full hash costs a constant factor more and is exact.

    ``n_summary_rows`` is accepted for backward compatibility and ignored. Returns a 32-character hex string.
    """
    del n_summary_rows
    if isinstance(arr, table_types()):
        return hash_object(arr)
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    parts = array_parts(arr)
    if parts is not None:
        return hash_object(parts)
    arr = np.asarray(arr)
    h = _hasher()
    h.update(struct.pack("<I", _HASH_VERSION))
    h.update(struct.pack("<I", len(arr.shape)))
    for dim in arr.shape:
        h.update(struct.pack("<q", int(dim)))
    dtype_bytes = arr.dtype.str.encode("ascii")
    h.update(struct.pack("<I", len(dtype_bytes)))
    h.update(dtype_bytes)
    if arr.size == 0:
        return str(h.hexdigest())
    if arr.dtype.kind == "O":
        # ``tobytes()`` on an object array serialises PyObject* ADDRESSES, which differ in every process -- hash the
        # element VALUES instead.
        h.update(repr(arr.tolist()).encode("utf-8", "backslashreplace"))
    else:
        _feed_full_buffer(h, arr)
    return str(h.hexdigest())


def hash_object(obj: Any) -> str:
    """Deterministic hash of the full content of ``obj``: parameter dicts, arrays, pandas and polars tables, any object.

    Dict keys are sorted so hash order doesn't depend on dict-insertion order. A table is hashed with its column names,
    types and index. An object of any other class is hashed by its class name and the state pickle would store; the code of
    the class is not part of it. Raises TypeError for what has no content to read (a function, a lock, an open file) and
    for an object that contains itself: put a name or a version of it into the key instead.
    """
    h = _hasher()
    try:
        _feed(h, obj)
    except RecursionError:
        raise TypeError(f"hash_object: a {type(obj).__qualname__} that contains itself, or is nested too deep, cannot be hashed") from None
    return str(h.hexdigest())


def _feed_leaf(h: Any, obj: Any) -> bool:
    """Feed a None, bool, int, float, bytes-like or str; False when ``obj`` is none of those."""
    if obj is None:
        h.update(b"N\0")
    elif isinstance(obj, bool):
        h.update(b"B" + (b"\x01" if obj else b"\x00"))
    elif isinstance(obj, int):
        h.update(b"I")
        # Variable-length signed encoding so arbitrary-size python ints hash without raising
        # OverflowError. Length-prefixed so concatenation cannot collide.
        n = int(obj)
        nbytes = max(1, (n.bit_length() + 8) // 8)
        h.update(struct.pack("<I", nbytes))
        h.update(n.to_bytes(nbytes, "little", signed=True))
    elif isinstance(obj, float):
        h.update(b"F")
        h.update(struct.pack("<d", obj))
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        b = bytes(obj)
        h.update(b"b" + struct.pack("<Q", len(b)) + b)
    elif isinstance(obj, str):
        b = obj.encode("utf-8", "surrogatepass")  # half of a surrogate pair turns up in file names and in scraped text
        h.update(b"s" + struct.pack("<Q", len(b)) + b)
    else:
        return False
    return True


def _feed_container(h: Any, obj: Any) -> bool:
    """Feed a dict, list, tuple, set, frozenset, ndarray or numpy scalar; False otherwise."""
    if isinstance(obj, dict):
        h.update(b"D" + struct.pack("<Q", len(obj)))
        for k in sorted(obj, key=lambda x: repr(x)):
            _feed(h, k)
            _feed(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        tag = b"L" if isinstance(obj, list) else b"T"
        h.update(tag + struct.pack("<Q", len(obj)))
        for item in obj:
            _feed(h, item)
    elif isinstance(obj, (set, frozenset)):
        # frozenset is NOT a set subclass, so without it here a frozenset fell through to the
        # repr() last resort, whose iteration order varies with PYTHONHASHSEED -- a different
        # cache key in every process for the same content.
        h.update((b"S" if isinstance(obj, set) else b"Z") + struct.pack("<Q", len(obj)))
        for item in sorted(obj, key=lambda x: repr(x)):
            _feed(h, item)
    elif isinstance(obj, np.ndarray):
        # Defer to the array hasher so a nested array contributes a fixed-width digest, not its raw bytes.
        h.update(b"A")
        h.update(hash_array_summary(obj).encode("ascii"))
    elif isinstance(obj, (np.longdouble, np.clongdouble)):
        _feed(h, (obj.dtype.str, str(obj)))  # Python has no such number, and not all of its bytes mean something
    elif isinstance(obj, np.generic):
        # np.int64(5) is 5; a time is hashed as an array of one, because the plain number has lost the unit.
        _feed(h, obj.tolist() if obj.dtype.kind in "biufcSU" else np.asarray(obj))
    else:
        return False
    return True


def _digest_columns(values_of: Callable[[Any], Any], columns: Iterable[Any], rows: int) -> List[str]:
    """The digest of ``values_of(column)`` for every column of a table with ``rows`` rows, on several threads when it is large.

    A column is dropped as soon as its digest is known, so a table of text is never held as Python objects whole.
    """
    columns = list(columns)
    n_workers = min(_MAX_HASH_THREADS, len(columns), os.cpu_count() or 1)
    # A column longer than one leaf is hashed on several threads by itself.
    if n_workers <= 1 or rows < _ROWS_PER_POOL or rows * len(columns) < _CELLS_PER_POOL or rows * 8 > _LEAF_BYTES:
        return [hash_object(values_of(column)) for column in columns]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(lambda column: hash_object(values_of(column)), columns))


def _feed(h: Any, obj: Any) -> None:
    """Recursively feed an object into the hasher with a stable byte encoding."""
    if _feed_leaf(h, obj) or _feed_container(h, obj):
        return
    if prints_in_full(obj):  # a date, a Decimal, a path, a dtype
        h.update(b"R")
        h.update(repr(obj).encode("utf-8", errors="replace"))
    else:
        h.update(b"P")
        _feed(h, parts_of(obj, _digest_columns))


def compose_key(*parts: Any) -> str:
    """Compose multiple hash parts into one stable cache key.

    Joins with a length-prefix so parts of different cardinality can't collide via
    concatenation, then re-hashes so the final filename is fixed-width regardless of how many
    parts (or how long) went in. A part that is not text counts as its text, or as its
    ``hash_object`` when the text would leave something out (an array, a table).
    """
    if not parts:
        raise ValueError("compose_key requires at least one part")
    h = _hasher()
    for p in parts:
        text = str(p) if isinstance(p, str) or prints_in_full(p) else hash_object(p)
        b = text.encode("utf-8", "surrogatepass")
        h.update(struct.pack("<Q", len(b)))
        h.update(b)
    return str(h.hexdigest())


def _scan_cache_entries(cache_dir: Path) -> Optional[tuple[Dict[Path, int], Dict[Path, int], Dict[Path, float]]]:
    """``(payload_sizes, sidecar_sizes, mtimes)`` for the cache directory; None when the directory cannot be listed.

    Sidecars are keyed by the payload path they belong to, so a payload and its sidecar share one key. Files with other
    names than the cache gives are left out.
    """
    payload_sizes: Dict[Path, int] = {}
    sidecar_sizes: Dict[Path, int] = {}
    mtimes: Dict[Path, float] = {}
    try:
        with os.scandir(cache_dir) as it:
            for entry in it:
                if entry.name.startswith("tmp_") or not entry.name.endswith((".pkl", ".pkl.sha256")) or not entry.is_file():
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                path = Path(entry.path)
                if entry.name.endswith(".sha256"):
                    sidecar_sizes[Path(str(path)[: -len(".sha256")])] = st.st_size
                else:
                    payload_sizes[path] = st.st_size
                    mtimes[path] = st.st_mtime
    except OSError as exc:
        logger.warning("disk_cache: cache entry scan failed, reporting it as unavailable: %s: %s", type(exc).__name__, exc)
        return None
    return payload_sizes, sidecar_sizes, mtimes


def _live_cache_bytes(payload_sizes: Dict[Path, int], sidecar_sizes: Dict[Path, int]) -> int:
    """Total bytes the cache occupies, sweeping any orphan sidecar whose payload is already gone."""
    total = sum(payload_sizes.values())
    failed_unlink_bytes = 0  # an orphan sidecar that cannot be removed still occupies its bytes, so it is counted
    for owner, size in sidecar_sizes.items():
        if owner in payload_sizes or owner.exists():  # it may have been written since the listing began
            total += size
            continue
        try:
            Path(str(owner) + ".sha256").unlink()
        except OSError:
            failed_unlink_bytes += size
    return total + failed_unlink_bytes


def _entry_bytes(path: Path) -> int:
    """Bytes of the payload at ``path`` and of its sidecar, whichever of them exist."""
    total = 0
    for name in (str(path), f"{path}.sha256"):
        with contextlib.suppress(OSError):
            total += os.stat(name).st_size
    return total


def _load_settled(path: Path) -> Any:
    """``safe_load``, tried again for a moment while the entry is fresh and its sidecar does not fit.

    Another process that is writing the entry puts the payload in place first and the sidecar right after it.
    """
    for wait in _SETTLE_SECONDS:
        if abs(time.time() - path.stat().st_mtime) > _FRESH_SECONDS:
            break
        if os.path.exists(f"{path}.sha256"):
            with contextlib.suppress(PickleVerificationError):
                return safe_load(str(path))
        time.sleep(wait)
    return safe_load(str(path))


class DiskCache:
    """Content-addressable disk cache with LRU eviction.

    All entries live under ``cache_dir`` as files named ``<key>.pkl``, or ``@<digest of the key>.pkl``
    when the key is not a safe file name on every system (upper case, spaces, a ``tmp_`` prefix, too
    long). Hits use ``pickle.load`` with protocol 5 buffer support; misses return ``None`` (the caller
    is responsible for the actual compute + ``put``).

    Eviction is best-effort: on ``put``, if the total size of the entries exceeds ``max_size_bytes``
    after the write, the oldest ones (by mtime) are removed until the cap is met. Two parallel
    writers may transiently push the cache over cap; it is reclaimed when the directory is listed
    again, after a number of puts or a minute. Files that the cache did not write stay.

    ``put`` for the SAME key is safe across threads in this process: the payload's ``os.replace``
    and the write of its sidecar are serialized per-key (see ``_key_locks``), so a thread's stale
    digest can never land after a later thread's payload replace (which would otherwise make
    ``get`` intermittently raise ``PickleVerificationError`` for an entry that was, in fact,
    written correctly by the last writer). Mirrors ``pyutilz.core.safe_pickle.safe_dump``'s
    per-path lock. Across processes the contract is unchanged: atomic rename means a partial write
    never wins.

    Creates (or reuses) a disk cache rooted at ``cache_dir`` with an LRU cap of ``max_size_bytes``.

    Args:
        cache_dir: Directory the cache lives in; created when missing.
        max_size_bytes: Total size cap in bytes; the oldest entries are evicted to stay under it.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = int(max_size_bytes)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.put_failures = 0
        # Per-key locks so a (payload replace, sidecar write) pair is atomic as a unit across
        # threads sharing this instance -- see the class docstring.
        self._key_locks: Dict[str, "_KeyLockEntry"] = {}
        self._key_locks_guard = threading.Lock()  # guards the running total below as well
        # Bytes of all entries: what the last listing of the directory found plus this instance's own puts. None: not
        # known, so the next put lists the directory, which sets the two fields below.
        self._tracked_bytes: Optional[int] = None
        self._puts_until_scan: int = 0
        self._next_scan_at: float = 0.0

    def __getstate__(self) -> Dict[str, Any]:
        """Excludes the unpicklable ``threading.Lock`` objects (``_key_locks`` holds per-key locks
        too); ``__setstate__`` rebuilds both fresh, and has the copy look at the directory again."""
        state = self.__dict__.copy()
        del state["_key_locks"]
        del state["_key_locks_guard"]
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update({**state, "_tracked_bytes": None})
        self._key_locks = {}
        self._key_locks_guard = threading.Lock()

    @contextlib.contextmanager
    def _get_key_lock(self, key: str) -> Iterator[None]:
        """Serialize (payload replace + sidecar write) for ``key`` across threads of this process.

        Reference-counted exactly like ``safe_pickle._get_path_lock``: cache keys are content
        digests, so they are effectively unique per call and a plain dict would grow one
        ``threading.Lock`` per key EVER written for the life of the process. A plain LRU bound is
        unsafe here (evicting an entry another thread is still blocked on would hand a later caller
        for the same key a different Lock), so entries are dropped only when nobody holds or waits
        on them -- keeping ``_key_locks`` proportional to keys currently in flight.
        """
        with self._key_locks_guard:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = _KeyLockEntry()
                self._key_locks[key] = entry
            entry.refcount += 1
        try:
            with entry.lock:
                yield
        finally:
            with self._key_locks_guard:
                entry.refcount -= 1
                if entry.refcount == 0:
                    del self._key_locks[key]

    def _key_path(self, key: str) -> Path:
        """File path under ``cache_dir`` for ``key``.

        ``key`` is meant to be a content-addressable hash (per the module docstring:
        "Content-addressable, NOT path-keyed"), and a digest is its own file name. ``get``/``put`` accept an
        arbitrary ``str`` from any caller, though: one that is not a safe file name everywhere goes by its
        digest, so no key can reach a file outside ``cache_dir`` or the file of another key.
        """
        if not key or os.sep in key or (os.altsep and os.altsep in key) or "/" in key:
            # Most likely a path passed by mistake: say so instead of caching under a name nobody will look for.
            raise ValueError(f"DiskCache: key {key!r} must not be empty or contain a path separator.")
        if _FILE_NAME_KEY.fullmatch(key):
            return self.cache_dir / f"{key}.pkl"
        # "@" cannot start a key that is its own name, so the two kinds of names never meet.
        return self.cache_dir / f"@{hashlib.blake2b(key.encode('utf-8', 'surrogatepass'), digest_size=_HASH_DIGEST_BYTES).hexdigest()}.pkl"

    def get(self, key: str, default: Any = None) -> Any:
        """Return the cached value for ``key``, or ``default`` (``None``) on miss.

        ``None`` is a perfectly legal cached VALUE, so a bare ``None`` return cannot be read as a
        miss: ``put(k, None)`` followed by ``get(k)`` is a HIT (and is counted as one). Callers
        that need to tell the two apart must pass their own sentinel as ``default`` and compare
        with ``is``, e.g. ``MISS = object(); v = cache.get(k, MISS); if v is MISS: ...``.

        On hit, the file's mtime is touched (best-effort) so LRU eviction considers it
        recently-used. Touch failure is non-fatal.
        """
        path = self._key_path(key)
        # Hold the per-key lock for the whole read (audit C-07): put() replaces the payload and then
        # writes the sidecar under the same lock, so an unlocked reader could see a payload without
        # its sidecar (or the old sidecar) and drop the entry that put() had just written.
        with self._get_key_lock(key):
            return self._read_locked(key, path, default)

    def _read_locked(self, key: str, path: Path, default: Any) -> Any:
        """Body of :meth:`get`; the caller holds the per-key lock."""
        if not path.exists():
            self.misses += 1
            return default
        try:
            # Fail CLOSED by default: a cache file with no .sha256 sidecar is refused. The sidecar is
            # INTEGRITY ONLY (it is not keyed), so it does not stop a writer who can write both the
            # payload and its sidecar into cache_dir (audit X-04). cache_dir must therefore be private
            # to the owning user; see pyutilz.core.safe_pickle's allow-unverified env var for the opt-in.
            value = _load_settled(path)
        except PickleVerificationError as exc:
            self.misses += 1
            if os.path.exists(f"{path}.sha256"):
                # Sidecar digest mismatch -- payload bytes diverged from the hash recorded at
                # put-time. Treat as a corrupt cache entry (third-party tampering, mid-rename crash on
                # a non-atomic FS, or just a truncated copy) and drop both files so the next put
                # rebuilds cleanly.
                logger.warning("DiskCache: sidecar verification failed for %s: %s; removing", path, exc)
                self._drop_corrupt_entry(path)
            elif path.exists():  # it may be a file of somebody else, so it stays
                logger.warning("DiskCache: %s has no sidecar, so it is not loaded; the next put replaces it", path)
            return default
        except (pickle.UnpicklingError, EOFError) as exc:
            # The bytes are not a pickle. Drop the file so the next put rebuilds cleanly.
            logger.warning("DiskCache: corrupt entry %s (%s); removing", path, exc)
            self._drop_corrupt_entry(path)
            self.misses += 1
            return default
        except FileNotFoundError:  # another process evicted it just now
            self.misses += 1
            return default
        except Exception as exc:
            # The bytes are the ones that were stored, but the class was renamed, moved or is not installed here, and
            # making the object can raise anything. The entry stays: another process may be able to load it.
            logger.warning("DiskCache: %s cannot be loaded here (%s: %s); treating it as a miss", path, type(exc).__name__, exc)
            self.misses += 1
            return default
        try:
            os.utime(path, None)
        except OSError:
            pass
        try:
            # The sidecar shares the entry's fate during eviction, so its mtime must track the
            # payload's; otherwise a frequently-read entry's sidecar looks like the oldest file in
            # the directory and gets evicted out from under its own payload.
            os.utime(str(path) + ".sha256", None)
        except OSError:
            pass
        self.hits += 1
        logger.debug("DiskCache: hit key=%s", key)
        return value

    def _forget_total(self) -> None:
        """Have the next put list the directory, because files were removed without counting them."""
        with self._key_locks_guard:
            self._tracked_bytes = None

    def _drop_corrupt_entry(self, path: Path) -> None:
        """Best-effort removal of a corrupt cache entry's payload and sidecar."""
        self._forget_total()
        try:
            path.unlink()
        except OSError:
            pass
        try:
            Path(str(path) + ".sha256").unlink()
        except OSError:
            pass

    def put(self, key: str, value: Any) -> bool:
        """Atomically write ``value`` under ``key`` and LRU-evict if over cap.

        Write strategy:
          1. Pickle to a ``tmp_<uuid>.pkl`` file in the same directory.
          2. ``os.replace`` to the final ``<key>.pkl``. Atomic on POSIX and on Windows when source
             + destination share the filesystem.

        If the size of all entries exceeds the cap, oldest entries (by mtime) are removed
        until back under cap. The just-written entry is protected from eviction in the same call.

        Never raises: a write failure (unpicklable value, full volume) is logged at WARNING and
        counted in ``put_failures``; the value is simply not cached.

        Returns True when the entry was stored and its sidecar written, False otherwise (audit
        S-10), so a caller can tell a cached value from a dropped one without polling
        ``put_failures``.
        """
        path = self._key_path(key)
        tmp_name = f"tmp_{uuid.uuid4().hex}.pkl"
        tmp_path = self.cache_dir / tmp_name
        stored = False
        with self._get_key_lock(key):
            replaced_bytes = _entry_bytes(path)
            try:
                # 0o600 at creation (not open()'s default 0o666 & ~umask): os.replace carries the
                # mode onto the entry, and cache entries routinely hold API results / scraped pages.
                with os.fdopen(os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "wb") as f:
                    hashing = _HashingWriter(f)  # the sidecar needs no second pass over the file, and follows at once
                    pickle.dump(value, hashing, protocol=_PICKLE_PROTOCOL)
                replace_with_retry(str(tmp_path), str(path))
                try:
                    _write_sidecar_digest(str(path), hashing.hexdigest())
                    stored = True
                except OSError as exc:
                    # A payload with no sidecar is refused (fail-closed) by the very next get(),
                    # so this is a real cache failure, not a cosmetic one. Nothing would evict it either.
                    self.put_failures += 1
                    logger.warning("DiskCache: sidecar write failed for %s: %s", path, exc)
                    self._drop_corrupt_entry(path)
            except Exception as exc:
                # Deliberately broad: an unpicklable payload raises TypeError (locks, sockets,
                # generators), AttributeError or RecursionError at least as often as
                # PicklingError, and any of those escaping here would strand the tmp_ file, which
                # neither eviction nor total_size() accounts for.
                self.put_failures += 1
                logger.warning("DiskCache: put failed for key=%s: %s", key, exc)
                return False
            finally:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            added_bytes = _entry_bytes(path) - replaced_bytes
        if self._is_scan_due(added_bytes):
            self._evict_if_needed(protect=path)
        return stored

    def _is_scan_due(self, added_bytes: int) -> bool:
        """Add one put to the running total. True when the total is not known, is over the cap, or is due for a check."""
        with self._key_locks_guard:
            if self._tracked_bytes is None:
                return True
            self._tracked_bytes += added_bytes
            self._puts_until_scan -= 1
            return self._tracked_bytes > self.max_size_bytes or self._puts_until_scan <= 0 or time.monotonic() >= self._next_scan_at

    def _evict_if_needed(self, protect: Optional[Path] = None) -> None:
        """LRU-evict by payload mtime until total size <= max_size_bytes.

        A cache entry is the indivisible pair ``(<key>.pkl, <key>.pkl.sha256)``: the sidecar is
        never an eviction candidate in its own right, its size counts towards the owning payload,
        and both files are unlinked together. A sidecar whose payload is already gone is an orphan
        that no lookup can ever revive, so it is swept unconditionally. A ``.pkl`` file without a
        sidecar is not an entry: it can be somebody else's, so it is neither counted nor removed.
        """
        scanned = _scan_cache_entries(self.cache_dir)
        if scanned is None:
            return
        payload_sizes, sidecar_sizes, mtimes = scanned
        payload_sizes = {path: size for path, size in payload_sizes.items() if path in sidecar_sizes}
        total = self._evict_oldest(_live_cache_bytes(payload_sizes, sidecar_sizes), payload_sizes, sidecar_sizes, mtimes, protect)
        with self._key_locks_guard:
            self._tracked_bytes = total
            self._puts_until_scan = max(_PUTS_PER_SCAN, len(payload_sizes) // 4)
            self._next_scan_at = time.monotonic() + _SECONDS_PER_SCAN

    def _evict_oldest(
        self, total: int, payload_sizes: Dict[Path, int], sidecar_sizes: Dict[Path, int], mtimes: Dict[Path, float], protect: Optional[Path]
    ) -> int:
        """Remove entries, the oldest first, until ``total`` is within the cap; returns the bytes that are left."""
        for fpath in sorted(payload_sizes, key=lambda p: mtimes[p]):
            if total <= self.max_size_bytes:
                break
            if protect is not None and fpath.name == protect.name:
                continue
            size = payload_sizes[fpath] + sidecar_sizes.get(fpath, 0)
            try:
                fpath.unlink()
            except OSError:
                continue
            try:
                Path(str(fpath) + ".sha256").unlink()
            except OSError:
                pass
            total -= size
            self.evictions += 1
        return total

    def clear(self) -> None:
        """Remove every entry in the cache directory, and what an interrupted ``put`` left there.

        Does not touch the directory itself, so the instance stays valid for subsequent puts. Files that the cache did
        not write stay. A folder that cannot be listed is logged and left as it is.
        """
        scanned = _scan_cache_entries(self.cache_dir)
        if scanned is None:
            return
        payload_sizes, sidecar_sizes, _ = scanned
        doomed = [path for path in payload_sizes if path in sidecar_sizes] + [Path(f"{path}.sha256") for path in sidecar_sizes]
        for pattern in ("tmp_" + "[0-9a-f]" * 32 + ".pkl", "*.pkl.sha256.tmp.*"):
            doomed.extend(self.cache_dir.glob(pattern))
        for path in doomed:
            with contextlib.suppress(OSError):
                path.unlink()
        self._forget_total()

    def total_size(self) -> int:
        """Bytes of all entries with their sidecars: what ``max_size_bytes`` limits. Other files are left out. 0 when the folder cannot be listed, which is logged."""
        scanned = _scan_cache_entries(self.cache_dir)
        if scanned is None:
            return 0
        payload_sizes, sidecar_sizes, _ = scanned
        return sum(size + sidecar_sizes[path] for path, size in payload_sizes.items() if path in sidecar_sizes)
