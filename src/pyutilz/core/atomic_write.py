"""Replacing a file in one step: whoever reads it finds the old content or all of the new one, and a write that fails leaves the old one as it was.

* :func:`replace_content` is for a file that people or other programs use as well (settings, a dump, a checkpoint kept in git): what may be done with the
  file, and by whom, stays as it is.
* :func:`atomic_write_bytes` is for a file of the program itself (a cache entry, pickled state): it is private to its owner.
* :func:`put_in_place` and :func:`replace_with_retry` are their last steps, for code that makes its temporary file itself.
"""

from __future__ import annotations

import contextlib
import errno
import itertools
import logging
import os
import shutil
import stat
import sys
import time
import uuid
from typing import Any, Callable, Union

logger = logging.getLogger(__name__)

# Monotonic counter for the atomic-write temp-file name suffix. Combined with PID + an 8-byte uuid
# hex this gives a unique name without paying mkstemp's O_EXCL retry loop, which on Windows is
# roughly 30x slower than a direct os.open due to Defender / filesystem-filter-driver intercepts
# on the secure-name-generation probe.
_ATOMIC_WRITE_COUNTER = itertools.count(0)


def _atomic_write_counter() -> int:
    """Next value of the monotonic counter used (with PID + a uuid suffix) to name atomic-write
    temp files uniquely, avoiding ``mkstemp``'s much slower O_EXCL retry loop on Windows."""
    return next(_ATOMIC_WRITE_COUNTER)


def _retrying(replace: Callable[[], Any], attempts: int = 10, base_delay: float = 0.01) -> None:
    """Call ``replace`` until it is no longer refused with ``PermissionError``, at most ``attempts`` times."""
    for attempt in range(attempts):
        try:
            replace()
            return
        except PermissionError:  # noqa: PERF203 -- per-attempt retry loop; the try/except IS the retry mechanism
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay * (attempt + 1))


def replace_with_retry(src: str, dst: str, *, attempts: int = 10, base_delay: float = 0.01) -> None:
    """``os.replace(src, dst)`` retrying transient Windows sharing-violation ``PermissionError``.

    Windows refuses to replace a file while somebody has it open: a reader, a virus scanner, another writer in the same instant. Only
    ``PermissionError`` is retried (the concurrent-replace race); any other exception propagates
    immediately on the first attempt.
    """
    _retrying(lambda: os.replace(src, dst), attempts, base_delay)


def can_be_replaced(path: str) -> bool:
    """False for what can only be written into: a device or a pipe, a file that is mounted by itself, a file in a folder that takes no new ones."""
    return os.path.isfile(path) and not os.path.ismount(path) and os.access(os.path.dirname(path) or os.curdir, os.W_OK)


def put_in_place(part: str, path: str) -> None:
    """Make the finished file ``part``, which has to be on the same disk, the file ``path``. ``part`` itself is gone after that.

    A file that is there already keeps its permissions and its owner, which ``os.replace`` alone would change to those of ``part``: settings that one
    account may read would be open to everybody who can look into the folder. When it cannot be replaced (it belongs to another account, or somebody keeps
    it open on Windows), its content is overwritten instead.
    """
    if not os.path.exists(path):
        replace_with_retry(part, path)
        return
    try:
        _replace_keeping_rights(part, path)
    except OSError as e:
        logger.info("%s cannot be replaced, its content is overwritten: %s", path, e)
        shutil.copyfile(part, path)
        _remove_quietly(part)


def _replace_keeping_rights(part: str, path: str) -> None:
    """Put ``part`` in the place of ``path``, with the permissions and the owner of ``path``; raises OSError when that is not possible."""
    if sys.platform == "win32":
        import ctypes

        # What an account may do with a file is not in its mode there. ReplaceFileW is the call that leaves the file its access rights.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        def _replace() -> None:
            """One attempt."""
            if not kernel32.ReplaceFileW(ctypes.c_wchar_p(path), ctypes.c_wchar_p(part), None, 0, None, None):
                raise ctypes.WinError(ctypes.get_last_error())

        _retrying(_replace)
    else:
        old, new = os.stat(path), os.stat(part)
        if (new.st_uid, new.st_gid) != (old.st_uid, old.st_gid):
            os.chown(part, old.st_uid, old.st_gid)
        os.chmod(part, stat.S_IMODE(old.st_mode))
        os.replace(part, path)


def _write_beside(target: str, writer_fn: Callable[[Any], Any], mode: int, fsync: bool) -> str:
    """Let ``writer_fn`` write a new file in the folder of ``target`` and return its path. When that fails or is interrupted, the file is removed."""
    target_dir = os.path.dirname(target) or "."  # audit-exempt: default_via_or -- empty dirname means the current directory; the dot names the same directory
    _tmp_basename = f"{os.path.basename(target)}.tmp.{os.getpid()}.{_atomic_write_counter():d}.{uuid.uuid4().hex[:8]}"
    tmp_path = os.path.join(target_dir, _tmp_basename)
    fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, mode)  # audit-exempt: resource_handle_safety -- fd is adopted by os.fdopen; the failure window is documented in the comment block below
    # fd ownership: passed to os.fdopen -> the resulting BufferedWriter takes ownership and closes
    # on context exit. But if os.fdopen itself raises (rare: MemoryError during buffer alloc, or
    # an invalid-mode TypeError after a future refactor), the raw fd is never adopted and Python
    # leaks it -- under sustained write pressure this exhausts the process fd ceiling. Track
    # adoption via a flag and explicitly close in the except branch when adoption never happened.
    _fd_adopted = False
    try:
        with os.fdopen(fd, "wb") as f:
            _fd_adopted = True  # BufferedWriter now owns fd; on with-exit it closes.
            writer_fn(f)
            if fsync:
                # fsync inside the with-block: pickle.dump/dill.dump/numpy.save only flush their
                # own buffers, not the OS page cache. Without an explicit fsync, a power loss
                # between rename and writeback can publish a visible filename whose contents are
                # still dirty pages.
                f.flush()
                os.fsync(f.fileno())
    except BaseException:
        if not _fd_adopted:
            with contextlib.suppress(OSError):
                os.close(fd)
        _remove_quietly(tmp_path)
        raise
    return tmp_path


def _remove_quietly(path: str) -> None:
    """Remove the file if that is possible; the error that is on its way to the caller matters more."""
    with contextlib.suppress(OSError):
        os.remove(path)


def atomic_write_bytes(target_path: str, writer_fn: Callable[[Any], None], *, fsync: bool = False) -> None:
    """Atomically write to ``target_path`` via write-tmp-then-rename.

    A plain ``with open(target_path, "wb") as f: ...`` lets two parallel writers truncate each
    other mid-write -- a subsequent load then raises an opaque ``UnpicklingError``/``EOFError``,
    with no way to tell corruption from a legitimate version mismatch.

    This helper:
      1. Creates a temp file in the SAME directory (``os.replace`` across filesystems isn't
         atomic; same-FS is).
      2. Invokes ``writer_fn(fileobj)`` -- the caller owns the bytes.
      3. ``os.replace()`` atomically renames tmp -> target (works on both POSIX and Windows since
         Python 3.3; ``os.rename`` on Windows would fail when the target already exists). While
         somebody has the target open, Windows refuses that; it is tried again for half a second.
      4. Cleans up the tmp file on any exception, an interruption included, so a failed write
         doesn't leak a ``target.xyz.tmp`` file alongside the real one.

    The atomicity guarantee: a concurrent reader either sees the complete pre-write file or the
    complete post-write file, never a partial one. Concurrent writers still race (last writer
    wins), but neither produces corruption.

    The file is readable by its owner only, whatever the permissions of an older one were; see :func:`replace_content` for a file that others use too.

    ``fsync``: when True, calls ``f.flush()`` + ``os.fsync(fd)`` before the rename so the new
    contents survive a power loss BEFORE the OS page-cache commits. This is the dominant cost on
    Windows (``FlushFileBuffers`` blocks until the disk write cache is committed -- measured
    ~400ms per call on commodity SSDs even for ~1MB files), so it defaults to False: the atomic
    write-tmp-then-rename semantics still hold WITHOUT fsync (concurrent readers never see a
    partial file), only the post-rename DURABILITY window is shortened (the OS flushes the page
    cache to physical disk within a few seconds; a power loss in that window may leave a
    freshly-renamed file with its contents only on RAM-side pages). Pass ``fsync=True`` explicitly
    when writing state that must survive a crash immediately after the call returns.
    """
    # Explicit 0o600: without a mode argument the file is created 0o666 & ~umask (world-readable
    # under a typical umask), and os.replace carries that mode onto the target -- so pickled state,
    # cached API responses and scraped pages written through here would be readable by every local
    # user on a shared host. The sha256 sidecars protect integrity, not confidentiality.
    tmp_path = _write_beside(target_path, writer_fn, 0o600, fsync)
    try:
        replace_with_retry(tmp_path, target_path)
    except BaseException:
        _remove_quietly(tmp_path)
        raise


def replace_content(path: Union[str, "os.PathLike[str]"], data: bytes, *, fsync: bool = False) -> None:
    """``open(path, "wb").write(data)``, but a write that fails leaves the old content, and nobody sees half of the new one.

    All else is as with ``open``: the permissions and the owner of a file that is there stay, a write-protected one is refused with ``PermissionError``, a
    new one gets the usual permissions, and a symbolic link goes on pointing to its file. Where a file cannot be replaced (see :func:`can_be_replaced` and
    :func:`put_in_place`) it is written in place, and then the promise above does not hold.

    ``fsync`` as in :func:`atomic_write_bytes`.
    """

    def _write(f: Any) -> None:
        """The whole content at once."""
        f.write(data)

    target = os.path.realpath(path) if os.path.islink(path) else os.fspath(path)
    exists = os.path.exists(target)
    if exists and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), target)
    tmp_path = None
    if not exists or can_be_replaced(target):
        try:
            # Until it has taken the place of a file with narrower permissions, the new one is for the owner only.
            tmp_path = _write_beside(target, _write, 0o600 if exists else 0o666, fsync)
        except PermissionError:  # on Windows a folder shows only when it is asked that it takes no new files
            if not exists:
                raise
    if tmp_path is None:
        with open(target, "wb") as f:  # atomic-ok: the folder takes no new file, or the file cannot be replaced
            _write(f)
        return
    try:
        put_in_place(tmp_path, target)
    except BaseException:
        _remove_quietly(tmp_path)
        raise
