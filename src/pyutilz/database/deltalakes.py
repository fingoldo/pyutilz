"""Helpers for safely reading/writing Delta Lake tables, including local-path detection and file-locked writes."""

import os
import tempfile
import hashlib
import logging
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import url2pathname

FileLock: Any
Timeout: Any
try:
    from filelock import FileLock, Timeout  # type: ignore[no-redef]
except ImportError:
    FileLock = None
    Timeout = None

logger = logging.getLogger(__name__)


def is_local_path(path: str) -> bool:
    """Determine whether a path points to a local filesystem location rather than a remote store (e.g. s3://, azure://)."""
    parsed = urlparse(path)
    # If there's no scheme or it's explicitly "file"
    if parsed.scheme in ("", "file"):
        return not path.startswith(("s3://", "azure://"))

    # Special case: Windows drive letter (e.g., "R:\...")
    if os.name == "nt" and len(parsed.scheme) == 1 and parsed.scheme.isalpha():
        return True

    return False


def _table_directory(path: str) -> str:
    """One spelling for the directory of a local table, whichever way ``path`` names it.

    A ``file://`` URI becomes a path, a relative path an absolute one, and links are followed. normcase() is a no-op on POSIX; NTFS is
    case-insensitive, so on Windows ``C:\\Data\\orders`` and ``c:\\data\\ORDERS`` are one table too.
    """
    uri = urlparse(path)
    if uri.scheme == "file":
        path = url2pathname(uri.path if uri.netloc in ("", "localhost") else f"//{uri.netloc}{uri.path}")
    return os.path.normcase(os.path.realpath(path))


def _run_operation(path: str, delta_op_func: Callable[[], Any]) -> Any:
    """Call the operation; an error is logged with the path of the table and raised unchanged."""
    try:
        return delta_op_func()
    except Exception as e:
        logger.exception("Delta operation failed on %s: %s", path, e)
        raise


def _lock_dir() -> str:
    """Per-user directory for lock files, created mode 0700 under the temp dir (X-12).

    A predictable lock name directly in the shared temp dir let another local user pre-create it as a
    symlink or hold it to block writers. On POSIX the directory must be owned by the current user and
    must not be a symlink, otherwise a RuntimeError is raised rather than locking inside a foreign dir.
    """
    if hasattr(os, "getuid"):
        suffix = str(os.getuid())  # type: ignore[attr-defined]  # POSIX only, guarded by hasattr
    else:
        suffix = os.environ.get("USERNAME", "user")
    base = os.path.join(tempfile.gettempdir(), f"pyutilz-delta-locks-{suffix}")
    os.makedirs(base, mode=0o700, exist_ok=True)  # audit-exempt: uncached_constant_cost_probe -- the temp directory can be cleaned between writes
    if os.path.islink(base):
        raise RuntimeError(f"safe_delta_write: lock directory {base!r} is a symlink; refusing to lock inside it")
    if hasattr(os, "getuid"):
        st = os.stat(base)
        if st.st_uid != os.getuid():  # type: ignore[attr-defined]  # POSIX only, guarded by hasattr
            raise RuntimeError(f"safe_delta_write: lock directory {base!r} is owned by another user; refusing to use it")
        os.chmod(base, 0o700)
    return base


def safe_delta_write(path: str, delta_op_func: Callable[[], Any], *, lock_timeout: int = 1200, lock_suffix: str = ".lock") -> Any:
    """
    Wraps any Delta Lake operation (write_deltalake, merge+execute) with local file locking.

    Lock files live in a per-user, mode-0700 directory under ``tempfile.gettempdir()``.

    Args:
        path: Delta table path.
        delta_op_func: A function that performs the actual Delta operation.
        lock_timeout: Seconds to wait for the lock. When it expires, a ``TimeoutError`` is raised
            (the operation is not run); no value is returned in that case.
        lock_suffix: Suffix for the lock filename.

    Returns:
        Whatever ``delta_op_func`` returns.

    Raises:
        ImportError: ``path`` is local and the optional ``filelock`` package is not installed.
        TimeoutError: the lock was not acquired within ``lock_timeout`` seconds (A-04).
        Exception: any exception raised by ``delta_op_func`` is re-raised unchanged.

    Examples:
        🔁 For .merge().when_not_matched_insert_all().execute():

        def merge_ads_static():
            return DeltaTable(ADS_STATIC_PATH).merge(
                static_df,
                predicate="t.id = s.id",
                source_alias="s",
                target_alias="t",
                writer_properties=DELTALAKE_OPTIONS.get("writer_properties")
            ).when_not_matched_insert_all().execute()

        safe_delta_write(ADS_STATIC_PATH, merge_ads_static)

        📝 For write_deltalake() appends:

        def write_market_ads():
            return write_deltalake(
                MARKET_ADS_PATH,
                market_df,
                mode="append",
                partition_by=["date"],
                **DELTALAKE_OPTIONS
            )

        safe_delta_write(MARKET_ADS_PATH, write_market_ads)
    """
    if is_local_path(path):
        if FileLock is None:
            raise ImportError("safe_delta_write on a local path requires the 'filelock' package; pip install filelock")

        # The name comes from the whole path: tables that only share their last folder name (/data/region-us/orders and
        # /data/region-eu/orders) must not wait for each other, and all spellings of one table must take the same lock, or two
        # writers commit to one Delta log at the same time.
        path_hash = hashlib.sha256(_table_directory(path).encode("utf-8")).hexdigest()
        lock_file = os.path.join(_lock_dir(), f"{path_hash}{lock_suffix}")
        try:
            held = FileLock(lock_file).acquire(timeout=lock_timeout)
        except Timeout:
            # Raised, not returned as None: write_deltalake() returns None after a success, so the caller could not tell a skipped
            # write from a completed one. Only the wait for the lock is in this try block, because the operation can raise a
            # Timeout of a lock of its own after it has done a part of its work.
            logger.warning("Timeout while waiting for lock on %s. Skipping operation.", path)
            raise TimeoutError(f"safe_delta_write: could not acquire lock for {path!r} within {lock_timeout}s; operation was skipped") from None
        with held:
            logger.debug("Acquired lock for local Delta path: %s", path)
            return _run_operation(path, delta_op_func)
    logger.warning("Delta operation on non-local path: %s. Proceeding without lock.", path)
    return _run_operation(path, delta_op_func)
