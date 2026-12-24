"""Filesystem-facing helpers: path/name sanitising, object dump/load, shelve, stream redirection.

Split out of the historical flat ``pyutilz.core.pythonlib`` module; re-exported from the
package ``__init__`` to preserve the public import surface.
"""

import contextlib
import errno
import inspect
import os
import re
import shelve
import sys
from typing import Callable, Iterable, Optional, Union
from collections.abc import Sized as SizedABC
from os.path import abspath, exists, join
from contextlib import contextmanager
from ._common import logger
import io
import threading
from typing import Any, Iterator, Literal

# ----------------------------------------------------------------------------------------------------------------------------
# Filesystem
# ----------------------------------------------------------------------------------------------------------------------------


def get_partitioned_filepath(fname: str, depth: int = 2, replace_char: str = "_") -> str:
    """Returns optimized filepath derived from the first N (depth) chars of the filename, to view them manually in a more optimized form
    Instead of an enormously huge chunk of files in a single dir.
    Chars are lowercased and replaced with a safe symbol if needed, to stcik to the names allowed by a filesystem.
    """
    from os import sep

    if not fname or depth <= 0:
        # ``sep.join([]) + sep`` is a bare separator, i.e. an ABSOLUTE prefix: os.path.join then
        # discards every component before it and the file lands at the filesystem root.
        return ""
    folders = []
    for char in fname[:depth].lower():
        if char.isalnum():
            folders.append(char)
        else:
            folders.append(replace_char)
    return sep.join(folders) + sep


def ensure_valid_filename(name: str, max_length: int = 255) -> str:
    """
    Replace invalid characters on Linux/Windows/MacOS with underscores.
    List from https://stackoverflow.com/a/31976060/819417
    Trailing spaces & periods are ignored on Windows.
    >>> ensure_valid_filename("  COM1  ")
    '_ COM1 _'
    >>> ensure_valid_filename("COM10")
    'COM10'
    >>> ensure_valid_filename("COM1,")
    'COM1,'
    >>> ensure_valid_filename("COM1.txt")
    '_.txt'
    >>> all('_' == ensure_valid_filename(chr(i)) for i in list(range(32)))
    True
    """
    return re.sub(
        r'[/\\:|<>"?*\0-\x1f]|^(AUX|COM[1-9]|CON|LPT[1-9]|NUL|PRN)(?![^.])|^\s|[\s.]$',
        "_",
        _cut_to_bytes(name, max_length),
        flags=re.IGNORECASE,
    )


#: An ending this short, in bytes, is kept when a name is cut: longer ones are part of a sentence rather than an extension.
_LONGEST_EXTENSION_BYTES = 16


def _cut_to_bytes(name: str, limit: int) -> str:
    """``name`` in at most ``limit`` bytes of UTF-8 (file systems count bytes), with its extension when that is short."""
    if len(name.encode("utf-8", "surrogatepass")) <= limit:
        return name
    stem, extension = os.path.splitext(name)
    kept = len(extension.encode("utf-8", "surrogatepass"))
    if kept > _LONGEST_EXTENSION_BYTES or kept >= limit:
        stem, extension, kept = name, "", 0
    return stem.encode("utf-8", "surrogatepass")[: max(limit - kept, 0)].decode("utf-8", "ignore") + extension


def _read_verified_pickle(fpath: str, allow_unverified: Optional[bool]) -> bytes:
    """Read ``fpath`` once and return its bytes only if its sha256 sidecar matches them (audit finding X-05)."""
    from pyutilz.core.safe_pickle import PickleVerificationError, _verify_sidecar

    with open(fpath, "rb") as f:
        payload = f.read()
    if not _verify_sidecar(fpath, allow_unverified=allow_unverified, payload=payload):
        raise PickleVerificationError(
            f"load_file: refusing to unpickle {fpath!r}; sha256 sidecar missing or mismatch. "
            "Run write_sidecar(path) on a trusted copy, or pass allow_unverified=True for a legacy file."
        )
    return payload


def load_file(fpath: str, unpickle_to_pd: bool = True, *, allow_unverified: Optional[bool] = None, **kwargs: Any) -> Any:
    """
    Load plicked object, dataframe, Catboost model, based on file presence and name.

    ``kwargs`` go to the reader of the file type; a type whose reader takes none raises ``TypeError`` for them.

    ``.joblib`` and ``.pckl`` files are pickles, so by default their ``.sha256`` sidecar must match before any byte is
    unpickled (audit finding X-05); a missing or mismatched sidecar raises ``PickleVerificationError``. Pass
    ``allow_unverified=True`` (or set the ``PYUTILZ_ALLOW_UNVERIFIED_PICKLE`` environment variable, as ``safe_load`` does)
    to load a legacy file that has no sidecar yet. The bytes are read once, verified, then unpickled, so another process
    cannot swap the file in between.
    """
    fpath = abspath(fpath)
    # No try here: an error from the existence check (permissions, invalid path) must reach the caller as itself,
    # not be reported as a FileNotFoundError for a file that may well exist.
    if not exists(fpath):
        logger.warning("File %s not found!", fpath)
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), fpath)
    else:
        if kwargs and fpath.lower().endswith((".joblib", ".bin")):
            raise TypeError(f"load_file: {', '.join(sorted(kwargs))} cannot be used with {os.path.splitext(fpath)[1]} files")
        if fpath.lower().endswith(".joblib"):
            import joblib

            return joblib.load(io.BytesIO(_read_verified_pickle(fpath, allow_unverified)))  # deserialize-ok: verified by _read_verified_pickle  # nosec B301 - sidecar verified in _read_verified_pickle
        elif fpath.lower().endswith(".pckl"):
            if unpickle_to_pd:
                # Imported here, not at function entry: only this branch needs pandas, and a
                # top-level import made load_file("m.joblib") fail outright wherever joblib is
                # installed but pandas is not -- the same lazy-import reasoning the catboost
                # branch below already documents.
                import pandas as pd

                payload = _read_verified_pickle(fpath, allow_unverified)
                if not payload.startswith(b"\x80"):  # no plain pickle: what ObjectsDumper writes is compressed by joblib
                    import joblib

                    return joblib.load(io.BytesIO(payload), **kwargs)  # deserialize-ok: verified above  # nosec B301 - sidecar verified in _read_verified_pickle
                return pd.read_pickle(io.BytesIO(payload), **kwargs)  # deserialize-ok: the bytes come from _read_verified_pickle, which checks the sha256 sidecar first  # nosec B301 - sidecar verified in _read_verified_pickles deserializing a named local file
            from pyutilz.core.safe_pickle import safe_load

            return safe_load(fpath, allow_unverified=allow_unverified, **kwargs)
        elif fpath.lower().endswith(".bin"):
            # Lazy import: catboost is only needed for this branch, not for .joblib/.pckl
            # callers, who should not be forced to have it installed (found 2026-07-09 deptry
            # triage: the module-level import made catboost a hard dependency of this function).
            from catboost import CatBoostClassifier

            clf = CatBoostClassifier()
            return clf.load_model(fpath)
        else:
            # Falling off the end returned None for a file that exists but has an unknown
            # extension, which the caller only discovered far away as AttributeError on None.
            raise ValueError(f"load_file: unsupported extension for {fpath}")


def _is_empty(obj: Any) -> bool:
    """Whether there is nothing to save. An array or a table has no truth value, so their length is asked."""
    if obj is None or getattr(obj, "ndim", None) == 0:
        return obj is None
    if isinstance(obj, SizedABC):
        return len(obj) == 0
    return not obj


class ObjectsAndFilesProcessor:
    """Container objects processing via interacting with the filesystem."""

    def process_objects(
        self,
        objects_names: Optional[Union[str, Iterable]] = None,
        container: Optional[dict] = None,
        names_sep: str = " ",
        path: str = "",
        namespace: str = "",
        namespace_sep: str = "_",
        file_extension: str = ".pckl",
        verbose: bool = True,
    ) -> int:
        """Walks over all сontainer's (dict-like) objects associated with files (one file per object), applies subclass-specific processing.

        If container is not specified, globals of the calling module are used.
        Objects names must be given exactly.

        Args:
            objects_names: list of object names to be populated. If it's a string, names_sep parameter is used to split it.
                If empty, all keys are processed.
            container: dictionary to be populated with objects names as keys, objects as values.
            names_sep: objects names separator.
            path: relative or absolute directory where the files are located.
            namespace: optional prefix added to files names.
            namespace_sep: separator of the namespace and file name.
            file_extension: default files extension to look for.
            verbose: whether to show or hide warnings in the log.

        Returns:
            number of successfully processed files.
        """
        nprocessed = 0
        fpath = abspath(path)

        # Split names if needed
        if isinstance(objects_names, str):
            objects_names = [name for name in objects_names.split(sep=names_sep) if name]

        # Get caller globals is no container specified
        if container is None:
            caller_globals = inspect.stack()[1][0].f_globals
            container = caller_globals

        if not objects_names:
            objects_names = container.keys()

        for obj_name in objects_names:

            file_name = f"{obj_name}{file_extension}"
            if namespace:
                file_name = namespace + namespace_sep + file_name
            file_name = join(fpath, file_name)

            if self._process_object(container=container, obj_name=obj_name, file_name=file_name, verbose=verbose):
                nprocessed += 1
            else:
                if verbose:
                    logger.warning("Skipped object %s.", obj_name)  # audit-exempt: unthrottled_hot_loop_log -- verbose-only notice, one line per skipped object of one walk
        return nprocessed

    def _process_object(self, container: dict, obj_name: str, file_name: str, verbose: bool = True) -> bool:
        """Processes a single object/file pair, returning True when it did something. Must be overridden in subclasses."""
        # This method should be overridden in the subclasses
        raise NotImplementedError


class ObjectsDumper(ObjectsAndFilesProcessor):
    """Dumps container to disk.

    Usage Example:
        >>> ObjectsDumper().process_objects("discovered_fields required_arguments nested_fields", path="vars")  # doctest: +SKIP
        3
    """

    def __init__(self, process_fcn: Optional[Callable] = None, process_kwargs: Optional[dict] = None, rewrite_existing: bool = True):
        if process_kwargs is None:
            process_kwargs = {"compress": 9}
        if process_fcn is None:
            import joblib

            process_fcn = joblib.dump
        self.process_fcn: Callable = process_fcn
        self.process_kwargs = process_kwargs
        self.rewrite_existing = rewrite_existing

    def _process_object(self, container: dict, obj_name: str, file_name: str, verbose: bool = True) -> bool:  # unused-ok: Interface conformance: ObjectsAndFilesProcessor._process_object declares verbose and process_objects() passes it to ever
        """Dumps `container[obj_name]` to `file_name` via `process_fcn`, if the object is neither None nor empty and (rewrite_existing or the file doesn't already exist).

        True when the dump happened, False otherwise -- ``process_objects`` counts the True results.
        """
        # Do not rewrite existing non-empty objects/keys, warn instead.
        obj = container.get(obj_name)
        if not _is_empty(obj):
            if self.rewrite_existing or not exists(file_name):
                self.process_fcn(obj, file_name, **self.process_kwargs)
                if exists(file_name):  # load_file and ObjectsLoader check the sidecar
                    from pyutilz.core.safe_pickle import write_sidecar

                    write_sidecar(file_name)
                return True
        return False


def _refuse_a_changed_file(file_name: str) -> None:
    """Raise when the file has a sha256 sidecar that does not match it. One without a sidecar, saved by an earlier version, is loaded with a warning."""
    from pyutilz.core.safe_pickle import PickleVerificationError, _verify_sidecar

    if not exists(file_name + ".sha256"):
        logger.warning("%s has no sha256 sidecar, so it is loaded unverified", file_name)  # audit-exempt: unthrottled_hot_loop_log -- one line per file of one walk
    elif not _verify_sidecar(file_name, allow_unverified=False):
        raise PickleVerificationError(f"refusing to load {file_name!r}: it does not match its sha256 sidecar")


class ObjectsLoader(ObjectsAndFilesProcessor):
    """Populates container from disk.

    Usage Example:
        >>> ObjectsLoader(rewrite_existing=True).process_objects("discovered_fields required_arguments nested_fields", path="vars")  # doctest: +SKIP
        3
    """

    def __init__(self, process_fcn: Optional[Callable] = None, process_kwargs: Optional[dict] = None, rewrite_existing: bool = False):
        if process_kwargs is None:
            process_kwargs = {}
        if process_fcn is None:
            import joblib

            process_fcn = joblib.load
        self.process_fcn: Callable = process_fcn
        self.process_kwargs = process_kwargs
        self.rewrite_existing = rewrite_existing

    def _process_object(self, container: dict, obj_name: str, file_name: str, verbose: bool = True) -> bool:  # unused-ok: Interface conformance: same abstract signature as ObjectsDumper._process_object; the verbose logging lives in the.
        """Loads `file_name` via `process_fcn` into `container[obj_name]` if the file exists and the target is either absent, empty, or rewrite_existing is set.

        True when the load happened, False otherwise -- ``process_objects`` counts the True results.
        """
        if exists(file_name):
            if not self.rewrite_existing:
                # Do not rewrite existing non-empty objects/keys, warn instead.
                obj = container.get(obj_name)
                proceed = obj is None or (isinstance(obj, SizedABC) and len(obj) == 0)
            else:
                proceed = True

            if proceed:
                _refuse_a_changed_file(file_name)
                container[obj_name] = self.process_fcn(file_name, **self.process_kwargs)
                return True
        return False


def get_human_readable_set_size(set_size: int, rounding: int = 1) -> str:
    """Converts integer number of records into something human-redable

    >>> get_human_readable_set_size(100500)
    '100.5K'

    """
    letters = {0: "", 3: "K", 6: "M", 9: "B"}
    power = next((power for power in (9, 6, 3) if set_size >= 10**power), 0)
    value = round(set_size / 10**power if power else set_size, rounding)
    while value >= 1000 and power < 9:  # 999999 is 1.0M and not 1000.0K
        power += 3
        value = round(set_size / 10**power, rounding)
    return str(value) + letters[power]


class HashableDict(dict):
    """A dict subclass that is hashable, based on its sorted (key, value) items. The dict must not be mutated while used as a hash key."""

    def __hash__(self):  # type: ignore[override]  # intentional: dict.__hash__ is None (unhashable); this recipe makes it hashable
        return hash(frozenset(self.items()))  # equal dicts hash alike: 1 and 1.0 are one key, and nothing has to be put in order


@contextlib.contextmanager
def open_safe_shelve(
    db_path: str, flag: Literal["r", "w", "c", "n"] = "c", protocol: Optional[int] = None, writeback: bool = False, timeout: int = 10
) -> Iterator[shelve.Shelf]:
    """Context manager opening `db_path` as a shelve db, guarded by a file lock to prevent concurrent access.

    On exit, closes/syncs the shelve database, then flushes the lock file and fsyncs it to disk
    before releasing the lock -- both run even if the caller's `with`-block body raises.
    """
    # Imported here, not from _common: the top-level import would pull redis (via portalocker) into every pythonlib import.
    import portalocker

    with portalocker.Lock(f"{db_path}.lock", "wb", timeout=timeout) as fh:
        db = shelve.open(db_path, flag=flag, protocol=protocol, writeback=writeback)  # nosec B301 - db_path is caller-supplied (this context manager's whole purpose is a locked local shelve db)  # audit-exempt: resource_handle_safety -- the @contextmanager finally block closes the shelve  # deserialize-ok: the caller names and owns this local db, the helper only locks it
        try:
            yield db
        finally:
            # db.close() commits/syncs the underlying dbm backend (e.g. dbm.sqlite3 needs an
            # explicit close/commit before a subsequent open can see the writes; writeback=True
            # additionally never flushes its in-memory cache without this). Must happen before
            # the lock-file flush/fsync below and before the portalocker.Lock releases.
            db.close()
            fh.flush()
            os.fsync(fh.fileno())


class _Silence:
    """What all open :func:`suppress_stdout_stderr` blocks share: the streams are one pair for the whole process, so only the last block to leave restores them."""

    lock = threading.Lock()
    depth = 0
    devnull: Any = None
    real_stdout: Any = None
    real_stderr: Any = None


@contextmanager
def suppress_stdout_stderr() -> Iterator[None]:
    """Context manager that redirects stdout and stderr to os.devnull for the duration of the block, restoring them afterwards.

    Blocks may overlap in any order, also in different threads: output stays hidden until the last one has left. What is hidden is hidden for every thread.
    """
    with _Silence.lock:
        if _Silence.depth == 0:
            _Silence.devnull = open(os.devnull, "w", encoding="utf-8")  # pylint: disable=consider-using-with  # lock-io-ok: opening os.devnull does not block  # audit-exempt: resource_handle_safety -- closed by the last block
            _Silence.real_stdout, _Silence.real_stderr = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = _Silence.devnull
        _Silence.depth += 1
    try:
        yield
    finally:
        with _Silence.lock:
            _Silence.depth -= 1
            if _Silence.depth == 0:
                # a stream that somebody else has put in the place of ours since is theirs to restore
                if sys.stdout is _Silence.devnull:
                    sys.stdout = _Silence.real_stdout
                if sys.stderr is _Silence.devnull:
                    sys.stderr = _Silence.real_stderr
                _Silence.devnull.close()
                _Silence.devnull = _Silence.real_stdout = _Silence.real_stderr = None
