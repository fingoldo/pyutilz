"""Process/session memory-usage measurement and cleanup helpers (RAM reporting, working-set trim, tracemalloc)."""

#!$ pip install pympler psutil gpu-info pylspci gputil py-cpuinfo
#!$ pip install pycuda

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any as _Any, Optional

# pandas is imported INSIDE the one function that returns a DataFrame. `pyutilz/system/__init__.py`
# eagerly imports this package for its lightweight psutil helpers, so a module-level pandas here made
# EVERY `pyutilz.system.*` import depend on pandas - and therefore on dateutil, which no optional-dep
# group declares. Measured by `test_leaf_submodule_imports_with_only_its_own_group_installed`.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
import psutil
import platform, sys
import os

import gc
import ctypes
import tracemalloc
import ctypes.wintypes
from functools import lru_cache

# ----------------------------------------------------------------------------------------------------------------------------
# Memory
# ----------------------------------------------------------------------------------------------------------------------------


_LAST_OWN_MEMORY_USAGE_GB: float = 0.0
# Whether the reading before was the implausibly low one that get_own_memory_usage did not pass on yet.
_DROP_NOT_CONFIRMED: bool = False
_IS_WINDOWS: bool = platform.system() == "Windows"


def get_own_memory_usage() -> "Optional[float]":
    """Return RAM usage of our own Python process in gigabytes, or
    ``None`` if psutil raises AND we have no prior successful reading
    to fall back on.

    Windows-specific measurement (2026-04-23 fix): on Windows we use
    ``memory_info().private`` (private commit charge) instead of ``.rss``.
    Rationale: ``rss`` on Windows is the *working set* (pages currently
    resident in physical RAM). ``clean_ram()`` calls
    ``SetProcessWorkingSetSizeEx(..., QUOTA_LIMITS_HARDWS_MIN_DISABLE)``
    to release freed pandas / libc pages back to the OS, which
    deliberately evicts working-set pages to the pagefile — so ``rss``
    plunges to near-zero right after ``clean_ram()`` even though the
    process still has the same committed memory. The old mitigation
    logged ``"psutil reported rss=0.003GB after previous 58.6GB; likely
    transient reporting glitch"`` on every training run, obscuring real
    RAM usage in the log. ``private`` (a.k.a. Private Bytes) reflects
    committed memory, unaffected by working-set trim; verified
    empirically 2026-04-23 (rss: 27MB→1MB after trim, private:
    331MB→331MB unchanged).

    Linux keeps the historical ``rss`` semantics — there's no
    SetProcessWorkingSetSizeEx analogue, and ``malloc_trim`` only
    releases heap back to libc without forcing page eviction.

    Contract for exceptional paths:
      * If ``psutil.Process(...)`` raises AND there is NO prior cached
        reading (module-level cache still at its init value ``0.0``),
        return ``None``. Preserves the original sentinel for "measurement
        never succeeded".
      * If there IS a prior cached reading, return it — a transient
        failure shouldn't discard a known-good reading and show 0 GB.

    A fall from above 1 GB to below 0.1 GB in one step is reported only when the next reading confirms it.
    """
    global _LAST_OWN_MEMORY_USAGE_GB, _DROP_NOT_CONFIRMED
    try:
        pid = os.getpid()
        py = psutil.Process(pid)
        mi = py.memory_info()
        if _IS_WINDOWS and hasattr(mi, "private"):
            memory_usage = mi.private / 2.0**30  # committed memory, stable across trim
        else:
            memory_usage = mi.rss / 2.0**30
    except Exception as e:
        logger.exception(e)
        if _LAST_OWN_MEMORY_USAGE_GB > 0.0:
            return _LAST_OWN_MEMORY_USAGE_GB
        return None

    # Safety net retained for Linux — on rare occasions psutil still
    # reports implausibly low rss after large Arrow/Polars frees there.
    # On Windows this branch should now never trigger since ``private``
    # doesn't exhibit the working-set-trim plunge.
    # Such a glitch is gone with the next reading. A second low one means that the process really gave the memory back.
    if _LAST_OWN_MEMORY_USAGE_GB > 1.0 and memory_usage < 0.1 and not _DROP_NOT_CONFIRMED:
        _DROP_NOT_CONFIRMED = True
        logger.warning(
            "psutil reported memory=%.3fGB after previous %.1fGB; likely a transient glitch, returning the previous value until a second reading confirms it.",
            memory_usage,
            _LAST_OWN_MEMORY_USAGE_GB,
        )
        return _LAST_OWN_MEMORY_USAGE_GB

    _DROP_NOT_CONFIRMED = False
    _LAST_OWN_MEMORY_USAGE_GB = memory_usage
    return float(memory_usage)  # float(): psutil ships no stubs, so its memory_info() reading is Any


# The right that SetProcessWorkingSetSizeEx needs on the process, and its flag that lets Windows go below the lower limit.
_PROCESS_SET_QUOTA = 0x0100
_QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x00000002


@lru_cache(maxsize=1)
def _kernel32() -> _Any:
    """The functions of Windows that trim_windows_process_memory needs, with their types. A library object of our own: the types set on ``ctypes.windll`` would
    hold for everybody else in the process who uses it."""
    HANDLE, DWORD, BOOL = ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD, ctypes.wintypes.BOOL
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]  # absent on the Linux CI runner
    kernel32.GetCurrentProcess.restype = HANDLE
    kernel32.OpenProcess.argtypes, kernel32.OpenProcess.restype = [DWORD, BOOL, DWORD], HANDLE
    kernel32.CloseHandle.argtypes, kernel32.CloseHandle.restype = [HANDLE], BOOL
    kernel32.SetProcessWorkingSetSizeEx.argtypes = [HANDLE, ctypes.c_size_t, ctypes.c_size_t, DWORD]
    kernel32.SetProcessWorkingSetSizeEx.restype = BOOL
    return kernel32


def _windows_error() -> int:
    """The error code of the last call through :func:`_kernel32` in this thread."""
    return int(ctypes.get_last_error())  # type: ignore[attr-defined]  # absent on the Linux CI runner


def trim_windows_process_memory(pid: Optional[int] = None) -> bool:
    """Causes effect similar to malloc_trim on -nix. A no-op returning False off Windows, where ctypes.windll does not exist.

    Args:
        pid: The process whose memory is trimmed, our own by default. Windows allows it for processes of the same user, others need administrator rights.

    Returns:
        True when Windows did it, False (with an ERROR in the log) when it refused.
    """
    if platform.system() != "Windows":
        return False

    kernel32 = _kernel32()
    if pid is None:
        process = kernel32.GetCurrentProcess()  # stands for this process and is not closed
    else:
        process = kernel32.OpenProcess(_PROCESS_SET_QUOTA, False, pid)
        if not process:
            logger.error("Process %s cannot be opened to trim its memory, error code: %s", pid, _windows_error())
            return False
    try:
        # The highest number there is, as both limits, asks for as much as possible to be taken out of the working set.
        no_limit = ctypes.c_size_t(-1).value
        if kernel32.SetProcessWorkingSetSizeEx(process, no_limit, no_limit, _QUOTA_LIMITS_HARDWS_MIN_DISABLE):
            return True
        logger.error("SetProcessWorkingSetSizeEx failed with error code: %s", _windows_error())
        return False
    finally:
        if pid is not None:
            kernel32.CloseHandle(process)


def clean_ram() -> None:
    """Forces python garbage collection.
    Most importantly, calls malloc_trim/SetProcessWorkingSetSizeEx, which fixes pandas/libc (?) memory leak.

    Windows RSS-reporting side-effect (important for RAM-monitoring callers):
        ``trim_windows_process_memory()`` (called below) invokes
        ``SetProcessWorkingSetSizeEx(pid, (SIZE_T)-1, (SIZE_T)-1,
        QUOTA_LIMITS_HARDWS_MIN_DISABLE)``. The `-1, -1` pair sets both min
        and max working set to the "no limit" sentinel, and
        ``QUOTA_LIMITS_HARDWS_MIN_DISABLE`` removes the hard minimum so
        Windows is free to shrink the working set aggressively. The
        immediate practical effect is that the OS evicts currently-resident
        pages from the process working set to the pagefile.

        Because ``psutil.Process.memory_info().rss`` on Windows is the
        *working set size* (resident pages in physical RAM), ``rss``
        **plunges to near-zero right after this call** — even though the
        process still holds the same committed memory and will page it
        back in on next access. ``memory_info().private`` (Private Bytes,
        committed memory) is **unaffected** by the trim.

        Empirical confirmation (2026-04-23):
            BEFORE trim:  rss=0.027 GB, private=0.331 GB
            AFTER  trim:  rss=0.001 GB, private=0.331 GB

        Downstream monitoring code (e.g. ``get_own_memory_usage``) that
        wants a stable reading across ``clean_ram()`` on Windows must
        read ``private``, not ``rss``. ``get_own_memory_usage`` in this
        module does this automatically; if you call ``memory_info()``
        directly, be aware of the trade-off.
    """

    gc.collect()
    if platform.system() == "Windows":
        trim_windows_process_memory()
    else:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)  # audit-exempt: uncached_constant_cost_probe -- handle lookup is negligible beside gc.collect
        except Exception:
            logger.error("malloc_trim attempt failed")


def show_biggest_session_objects(session: dict, N: int = 5, min_size_bytes: int = 1) -> "pd.DataFrame":
    """

    Then reports own process RAM usage & the mnost RAM consuming objects.
    """

    clean_ram()

    own_ram = get_own_memory_usage()
    # get_own_memory_usage() documents returning None when psutil fails and there is no prior
    # reading; "%.2f" then raised TypeError out of a pure diagnostic helper.
    if own_ram is None:
        logger.info("Own process RAM usage: unavailable")
    else:
        logger.info("Own process RAM usage: %.2f GB", own_ram)

    # Retrieve all objects from the current Python session
    res = []
    for obj in session.values():
        try:
            size = sys.getsizeof(obj)
        except Exception:  # noqa: PERF203 -- per-iteration fault isolation is intentional (skip this object, keep scanning the rest)
            logger.warning(
                "stumbled on object of type %s", type(obj)
            )  # audit-exempt: unthrottled_hot_loop_log -- one diagnostic per unsizeable object type-scan failure, bounded by distinct failures
            pass
        else:
            if size >= min_size_bytes:
                res.append(dict(type=type(obj), size_gb=size / 1024**3))
    import pandas as pd

    return pd.DataFrame(res).sort_values("size_gb", ascending=False).head(N) if res else pd.DataFrame()


def show_tracemalloc_snapshot(N: int = 10) -> tracemalloc.Snapshot:
    """Take a snapshot of memory usage and display top N lines.

    The snapshot has what was allocated while tracemalloc was running, so call ``tracemalloc.start()`` before the code you want to know about. When it is not
    running, it is started for the length of this call, and the snapshot shows next to nothing (a warning says so). A trace that the caller started goes on.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        logger.warning("tracemalloc was not running, so the snapshot has only what this call itself allocates; start it before the code you want to know about")
        tracemalloc.start()
    try:
        # Take a snapshot of memory usage
        snapshot = tracemalloc.take_snapshot()
        top_stats = snapshot.statistics("lineno")

        logger.info("Top %s memory-consuming lines:", N)
        for stat in top_stats[:N]:
            logger.info("%s", stat)

        return snapshot
    finally:
        if not was_tracing:
            tracemalloc.stop()
