"""Miscellaneous system utilities: IPython detection, progress bars, OS/Python/library version info, process counting, resource-idle monitoring, locale settings, and audible beeps."""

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

from typing import Any as _Any
from typing import Iterator as _Iterator, List as _List, Optional, Sequence, Tuple as _Tuple, Union

import locale
import math as _math
import sys as _sys
import threading as _threading
import time as _time
import tqdm
import psutil
import tracemalloc
from pympler import asizeof
import platform, sys, importlib
from datetime import timezone, datetime

from pyutilz.core._log_throttle import log_throttle as _log_throttle

# ----------------------------------------------------------------------------------------------------------------------------
# IPython
# ----------------------------------------------------------------------------------------------------------------------------


# interval between load checks while waiting for idle devices.
_IDLE_POLL_SECONDS = 1

# Seconds that the first load check covers. psutil's documentation asks for at least 0.1.
_FIRST_CPU_INTERVAL_S = 0.1


def run_from_ipython() -> bool:
    """Return True if the current process is running inside an IPython/Jupyter session, False otherwise."""
    try:
        return bool(__IPYTHON__)  # type: ignore[name-defined]  # IPython-injected global, only exists inside an IPython/Jupyter session
    except NameError as exc:
        logger.debug("run_from_ipython: not running under IPython: %s: %s", type(exc).__name__, exc)
        return False


# ----------------------------------------------------------------------------------------------------------------------------
# Progressbars
# ----------------------------------------------------------------------------------------------------------------------------


def tqdmu(*args: _Any, **kwargs: _Any) -> _Any:
    """Create a tqdm progress bar, using the notebook widget variant (``tqdm_notebook``) when running under IPython/Jupyter and falling back to the plain console bar otherwise."""

    if run_from_ipython():
        try:
            res = tqdm.tqdm_notebook(*args, **kwargs)
        except Exception:
            res = tqdm.tqdm(*args, **kwargs)
        return res
    else:
        return tqdm.tqdm(*args, **kwargs)


def tqdmu_lazy_start(iterable: _Any, *, min_total: int = 2, **kwargs: _Any) -> _Iterator[_Any]:
    """Drop-in for ``tqdmu(iterable, **kwargs)`` that starts the elapsed
    timer at the FIRST iteration, not at bar construction.

    Motivation: the plain ``tqdmu(xs, desc=...)`` sets ``start_t`` at
    construction. If the caller interleaves heavy work (data conversion,
    I/O, another training phase) between building the iterable and the
    first pull, the bar displays that idle wall-clock as elapsed — e.g.
    a ``target_type: 0/1 [6:27:44<?]`` line sitting on the log for hours
    before the first real tick. The lazy variant defers ``reset()`` until
    the iterable actually yields its first item, so elapsed tracks real
    work only.

    Single-item loops (``min_total`` default 2): the bar is suppressed
    entirely when ``len(iterable) <= 1``. Reason — for an iterable of one,
    tqdm displays ``0/1 [HH:MM:SS<?]`` for the entire body of the first
    (and only) iteration, never reaching the post-yield ``update(1)``
    until the caller exits its outer loop. On long single-item loops
    this is more confusing than informative (looks like progress is
    stuck). Pass ``min_total=1`` to restore the old "always show a bar"
    behaviour.

    Minor trade-off: the bar is created with an empty underlying iterator
    and driven manually via ``.update(1)`` per yield, so indeterminate
    iterables lose their auto-total inference; pass ``total=...``
    explicitly in that case.
    """
    # Best-effort extract total so the progress percentage still works.
    if "total" not in kwargs:
        try:
            kwargs["total"] = len(iterable)
        except TypeError:
            pass

    # Suppress single-item bars when ``min_total>1`` — the caller doesn't
    # benefit from a 0/1 progress display that never updates until the
    # outer loop ends.
    _total = kwargs.get("total")
    if _total is not None and _total < min_total:
        for item in iterable:
            yield item
        return

    bar = tqdmu(iter([]), **kwargs)
    try:
        first = True
        for item in iterable:
            if first:
                bar.reset(total=kwargs.get("total"))
                first = False
            yield item
            bar.update(1)
    finally:
        bar.close()


# ----------------------------------------------------------------------------------------------------------------------------
# Software info
# ----------------------------------------------------------------------------------------------------------------------------


def get_os_info() -> dict:
    """Get detailed OS information.

    Returns:
        dict: OS system, machine, version, platform, architecture, edition (Windows)
    """
    info = {}

    current_system = platform.system()
    info["system"] = current_system
    info["machine"] = platform.machine()
    info["version"] = platform.version()
    info["platform"] = platform.platform()

    architecture: _Any = platform.architecture()
    if isinstance(architecture, tuple):
        architecture = ", ".join(architecture)

    info["architecture"] = architecture
    if current_system == "Windows":
        info["edition"] = platform.win32_edition()

    return info


def get_python_info() -> dict:
    """Get Python implementation and version details.

    Returns:
        dict: Python implementation, version, sys_version
    """
    res = {}
    res["implementation"] = platform.python_implementation()
    res["version"] = platform.python_version()
    res["sys_version"] = sys.version

    return res


def get_libs_versions(libs: Union[Sequence, str] = "numpy pandas numba", sep: str = " ") -> dict:
    """Return a dict mapping each requested module name to its ``__version__`` string.

    Modules that fail to import or lack a ``__version__`` attribute are silently skipped.

    Args:
        libs: Space-separated string (or sequence) of module names to check.
        sep: Separator used to split ``libs`` when it is a string.

    Returns:
        Dict mapping each module name that imported and exposed ``__version__`` to that version string.
    """
    if isinstance(libs, str):
        libs = libs.split(sep)

    res = {}

    for modulename in libs:
        try:
            importlib.import_module(modulename)  # audit-exempt: uncached_constant_cost_probe -- importing the listed names is the job here
            version = sys.modules[modulename].__version__
            res[modulename] = version
        except Exception as e:  # nosec B110 - best-effort version probe across an arbitrary list of libs; missing/unimportable/version-less modules are expected and skipped, not a hidden bug  # noqa: PERF203 -- per-iteration fault isolation is intentional
            logger.debug("Could not determine version for %s: %s", modulename, e)
    return res


def get_max_affordable_workers_count(reservedCores: int = 1, ram_per_worker_gb: Optional[float] = None) -> int:
    """Return how many worker processes can run side by side here, at least 1.

    Args:
        reservedCores: Physical cores that stay free for other use; every other one gets a worker.
        ram_per_worker_gb: The memory that one worker needs, in GB. It limits the number to what the memory that is free now can hold;
            without it only the cores count.

    Returns:
        The number of workers.
    """
    import psutil

    if ram_per_worker_gb is not None and not ram_per_worker_gb > 0:
        raise ValueError(f"ram_per_worker_gb must be above 0, not {ram_per_worker_gb!r}")
    detected = psutil.cpu_count(logical=False)  # None on platforms without the info (e.g. restricted containers)
    n = (detected if detected and detected > 0 else 1) - reservedCores
    if ram_per_worker_gb is not None:
        n = min(n, int(psutil.virtual_memory().available / (ram_per_worker_gb * 2**30)))
    return max(n, 1)


def count_app_instances(processname: Optional[str] = None, cmdline: Optional[str] = None) -> int:
    """Count currently running processes matching the given name and/or command-line substring.

    Args:
        processname: If given, only count processes whose name equals this exactly.
        cmdline: If given, only count processes whose command line contains this string.

    Returns:
        Number of matching running processes.
    """
    import psutil

    n = 0
    # Iterate over all running process
    for proc in psutil.process_iter():
        if processname is not None:
            try:
                if processname != proc.name():
                    continue
            except Exception as e:  # nosec B112 - transient psutil access errors (process exited / no access) on a single proc while iterating all processes; skip that proc and keep counting
                logger.debug("Could not read name for process %s: %s", proc, e)
                continue
        if cmdline is not None:
            try:
                # Join first: ``cmdline not in proc.cmdline()`` tested list-ELEMENT equality
                # against a live argv like ['python.exe', 'worker/scraper.py', '--id', '3'], so a
                # documented substring such as "scraper.py" never matched and a duplicate-instance
                # guard silently admitted unlimited duplicates.
                if cmdline not in " ".join(proc.cmdline()):
                    continue
            except Exception as e:  # nosec B112 - transient psutil access errors (process exited / no access) on a single proc while iterating all processes; skip that proc and keep counting
                logger.debug("Could not read cmdline for process %s: %s", proc, e)
                continue
        n = n + 1
    return n


def get_script_file(file: Optional[str] = __file__) -> str:
    """Return the base filename (no directory) of the given path, defaulting to this module's own file."""
    import os

    return os.path.basename(file or __file__)


def report_large_objects(min_size_mb: int = 200, initial_memory_snapshot: Optional[tracemalloc.Snapshot] = None, namespace: Optional[dict] = None) -> None:
    """Log any module-level global object whose deep size exceeds ``min_size_mb``.

    ``namespace`` is the mapping to scan; it defaults to the CALLER's module globals. A bare
    ``globals()`` here scanned THIS module's own namespace, so the diagnostic reported "no large
    objects" on the very run it was added to debug (and the tracemalloc comparison below, guarded
    by ``nbig > 0``, never ran either).

    If ``initial_memory_snapshot`` is given, also computes and prints a ``tracemalloc``
    comparison between the current memory state and that snapshot to help locate growth.
    """
    if namespace is None:
        namespace = _sys._getframe(1).f_globals
    report = "Large objects in RAM:"
    nbig = 0
    for name, obj in namespace.items():
        if name != "asizeof":
            size_mb = round(asizeof.asizeof(obj) / 1024 / 1024, 1)
            if size_mb > min_size_mb:
                nbig += 1
                report = report + "\n" + f"{name}: {size_mb:,} MB".replace(",", "_")
    if nbig > 0:
        logger.info(report)
        if initial_memory_snapshot:
            try:
                current_snapshot = tracemalloc.take_snapshot()
                top_stats = current_snapshot.compare_to(initial_memory_snapshot, "lineno")
                logger.info("Top stats:\n")
                logger.info("%s", top_stats)
            except Exception as e:  # audit-exempt: log_only_except -- the failure is logged and the fallback is the documented answer
                logger.exception(e)


# ----------------------------------------------------------------------------------------------------------------------------
# Resource Monitoring
# ----------------------------------------------------------------------------------------------------------------------------


def _idle_wait_deadline(wait_started_at: float, max_wait_seconds: Optional[float]) -> float:
    """Absolute time at which ensure_idle_devices gives up; infinity when no bound was requested."""
    if max_wait_seconds is None:
        return float("inf")
    return wait_started_at + float(max_wait_seconds)


def _warn_if_still_waiting(waited: float, now: float, last_warned_at: float, every_seconds: float = 60.0) -> float:
    """Log a WARNING at most every ``every_seconds`` while waiting; returns the new last-warned time.

    At DEBUG only (the previous behaviour), an unbounded wait looked exactly like a hang at default
    log levels.
    """
    if now - last_warned_at < every_seconds:
        return last_warned_at
    logger.warning("ensure_idle_devices: still waiting for idle devices after %.0f s.", waited)
    return now


def _cpu_initial_conditions_ok(min_cpu_free_ram_gb: float) -> bool:
    """Verify the requested minimum free CPU RAM does not exceed total installed RAM."""
    total_cpu_ram_gb = psutil.virtual_memory().total / (1024**3)
    if min_cpu_free_ram_gb > total_cpu_ram_gb:
        logger.warning("Requested CPU free RAM (%s GB) exceeds total available RAM (%.2f GB)", min_cpu_free_ram_gb, total_cpu_ram_gb)
        return False
    return True


def _watched_gpus(gpu_ids: list) -> _List[_Tuple[_Any, _Any]]:
    """``(id, GPU)`` for every GPU to look at, with the readings that GPUtil has now: those of ``gpu_ids`` that exist, or all of them when it is empty.

    The ids are the numbers that CUDA gives the GPUs in this process, as everywhere else in this package; GPUtil has those of nvidia-smi.

    Args:
        gpu_ids: The CUDA ids to look at; empty means all.

    Returns:
        The ``(id, GPU)`` pairs.

    Raises:
        ImportError: GPUtil is not installed.
    """
    import GPUtil

    gpus = GPUtil.getGPUs()
    if not gpu_ids:
        return [(gpu.id, gpu) for gpu in gpus]
    from pyutilz.system.gpu_dispatch import _gputil_to_cuda_ids  # here, because that module imports this package

    numbered = _gputil_to_cuda_ids([{"id": gpu.id, "uuid": gpu.uuid, "gpu": gpu} for gpu in gpus])
    return [(entry["id"], entry["gpu"]) for entry in numbered if entry["id"] in gpu_ids]


def _gpu_initial_conditions_ok(min_gpu_free_ram_gb: float, gpu_ids: list) -> bool:
    """Whether the GPUs can meet the request at all: each of ``gpu_ids`` exists, and none of those to look at has less RAM than has to be free."""
    if min_gpu_free_ram_gb <= 0 and not gpu_ids:
        return True  # no minimum and no GPU by name: there is nothing to verify
    try:
        gpus = _watched_gpus(gpu_ids)
    except ImportError as exc:
        logger.warning(
            "GPUtil not available, so the requested GPUs (%s) and their free RAM (%s GB) cannot be verified: %s: %s",
            gpu_ids if gpu_ids else "All",
            min_gpu_free_ram_gb,
            type(exc).__name__,
            exc,
        )
        return False

    missing = sorted(set(gpu_ids) - {gpu_id for gpu_id, _ in gpus})
    if missing:
        logger.warning("ensure_idle_devices: there is no GPU %s here, so it is never idle", ", ".join(map(str, missing)))
        return False
    for gpu_id, gpu in gpus:
        total_gpu_ram_gb = gpu.memoryTotal / 1024
        if min_gpu_free_ram_gb > total_gpu_ram_gb:
            logger.warning("Requested GPU %s free RAM (%s GB) exceeds total available RAM (%.2f GB)", gpu_id, min_gpu_free_ram_gb, total_gpu_ram_gb)
            return False
    return True


def _cpu_conditions_met(max_cpu_load_percent: float, min_cpu_free_ram_gb: float) -> bool:
    """Return True if current CPU load and free RAM satisfy the configured thresholds, logging a debug message when they don't."""
    cpu_load_percent = psutil.cpu_percent(percpu=False)
    cpu_free_ram_gb = psutil.virtual_memory().available / (1024**3)
    mes = ""
    if cpu_load_percent > max_cpu_load_percent:
        mes += f"CPU load too high: {cpu_load_percent:.2f}% > {max_cpu_load_percent:.2f}%"
    if cpu_free_ram_gb < min_cpu_free_ram_gb:
        if mes:
            mes += " "
        mes += f"CPU free RAM too low: {cpu_free_ram_gb:.2f} GB < {min_cpu_free_ram_gb:.2f} GB"
    if mes:
        logger.debug(mes)
    return bool(cpu_load_percent <= max_cpu_load_percent and cpu_free_ram_gb >= min_cpu_free_ram_gb)


def _gpu_conditions_met(max_gpu_load_percent: float, min_gpu_free_ram_gb: float, gpu_ids: list) -> bool:
    """Return True if current GPU load and free RAM satisfy the configured thresholds for every monitored GPU, logging a debug message when they don't."""
    try:
        gpus = _watched_gpus(gpu_ids)
    except ImportError as exc:
        if gpu_ids or min_gpu_free_ram_gb > 0:
            logger.debug("_gpu_conditions_met: GPUtil not available, so nothing is known about the requested GPUs: %s", exc)
            return False
        if _log_throttle("ensure_idle_devices:no_gputil"):
            logger.warning("_gpu_conditions_met: GPUtil not available, GPU conditions skipped: %s: %s", type(exc).__name__, exc)
        return True  # Skip GPU checks if GPUtil not available

    all_conditions_met = {gpu_id for gpu_id, _ in gpus} >= set(gpu_ids)  # a GPU can also vanish while we wait
    for gpu_id, gpu in gpus:
        problems = _gpu_problems(gpu_id, gpu, max_gpu_load_percent, min_gpu_free_ram_gb)
        if problems:
            logger.debug(" ".join(problems))
            all_conditions_met = False
    return all_conditions_met


def _gpu_problems(gpu_id: _Any, gpu: _Any, max_gpu_load_percent: float, min_gpu_free_ram_gb: float) -> _List[str]:
    """What keeps one GPU from being idle. A value that the GPU does not report (GPUtil says NaN) cannot be held against a limit; that is said in a WARNING."""
    gpu_load_percent = gpu.load * 100
    gpu_free_ram_gb = gpu.memoryFree / 1024
    unknown = [
        name
        for name, value, is_limited in (("load", gpu_load_percent, max_gpu_load_percent < 100), ("free RAM", gpu_free_ram_gb, min_gpu_free_ram_gb > 0))
        if is_limited and _math.isnan(value)
    ]
    if unknown and _log_throttle(f"ensure_idle_devices:unknown:{gpu_id}"):
        logger.warning("GPU %s does not report its %s, so the limit for it cannot be checked", gpu_id, " and ".join(unknown))
    problems = []
    if gpu_load_percent > max_gpu_load_percent:
        problems.append(f"GPU {gpu_id} load too high: {gpu_load_percent:.2f}% > {max_gpu_load_percent:.2f}%")
    if gpu_free_ram_gb < min_gpu_free_ram_gb:
        problems.append(f"GPU {gpu_id} free RAM too low: {gpu_free_ram_gb:.2f} GB < {min_gpu_free_ram_gb:.2f} GB")
    return problems


def _validate_load_limits(max_cpu_load_percent: float, max_gpu_load_percent: float) -> None:
    """Raise ValueError when either load limit falls outside the 0-100 percent range."""
    if not (0 <= max_cpu_load_percent <= 100):
        raise ValueError("max_cpu_load_percent must be between 0 and 100")
    if not (0 <= max_gpu_load_percent <= 100):
        raise ValueError("max_gpu_load_percent must be between 0 and 100")


def _log_idle_request(
    duration_seconds: int,
    max_cpu_load_percent: float,
    min_cpu_free_ram_gb: float,
    max_gpu_load_percent: float,
    min_gpu_free_ram_gb: float,
    gpu_ids: list,
) -> None:
    """Log the idle-device conditions that ensure_idle_devices is about to enforce."""
    logger.info("Ensuring idle devices for %s seconds with the following conditions:", duration_seconds)
    logger.info(
        "  Max CPU load: %s%%, Min CPU free RAM: %s GB, Max GPU load: %s%%, Min GPU free RAM: %s GB. GPU IDs to check: %s.",
        max_cpu_load_percent,
        min_cpu_free_ram_gb,
        max_gpu_load_percent,
        min_gpu_free_ram_gb,
        gpu_ids if gpu_ids else "All",
    )


def _devices_idle(
    max_cpu_load_percent: float,
    min_cpu_free_ram_gb: float,
    max_gpu_load_percent: float,
    min_gpu_free_ram_gb: float,
    gpu_ids: list,
) -> bool:
    """Return True when the CPU and every monitored GPU currently satisfy the idle thresholds."""
    return _cpu_conditions_met(max_cpu_load_percent, min_cpu_free_ram_gb) and _gpu_conditions_met(max_gpu_load_percent, min_gpu_free_ram_gb, gpu_ids)


def _start_measuring_cpu_load() -> None:
    """Give the first load check a time to look back on: psutil measures since the call before, and the first call of a thread, which has none, gives 0.0."""
    psutil.cpu_percent(percpu=False)
    _time.sleep(_FIRST_CPU_INTERVAL_S)


def ensure_idle_devices(
    duration_seconds: int = 5,
    max_cpu_load_percent: float = 10.0,
    min_cpu_free_ram_gb: float = 1.0,
    max_gpu_load_percent: float = 15.0,
    min_gpu_free_ram_gb: float = 1.0,
    gpu_ids: Optional[list] = None,
    max_wait_seconds: Optional[float] = None,
) -> bool:
    """Ensure CPU and GPU devices are idle before running benchmarks.

    Monitors system resources and waits until all conditions are met for the specified
    duration. If conditions are violated, resets the timer and starts counting again.

    Args:
        duration_seconds: How long conditions must be met (seconds)
        max_cpu_load_percent: Maximum allowed CPU utilization (0-100%)
        min_cpu_free_ram_gb: Minimum required free CPU RAM (GB)
        max_gpu_load_percent: Maximum allowed GPU utilization (0-100%)
        min_gpu_free_ram_gb: Minimum required free GPU RAM (GB)
        gpu_ids: The GPUs to monitor, by the numbers that CUDA gives them in this process (empty = all GPUs that nvidia-smi lists)
        max_wait_seconds: Give up and return False when the devices are busy after this many seconds of waiting. An idle time that
            began before is watched to its end, so 0 asks for the state of this moment. ``None`` waits forever, which is the
            historical behaviour -- a permanently busy device then hangs the caller, with a WARNING once a minute as the only sign.

    Returns:
        bool: True if conditions met, False if the request cannot be met at all (more RAM than there is, a GPU that does not
        exist, no GPUtil to ask about the GPUs) or the wait timed out
    """
    if gpu_ids is None:
        gpu_ids = []

    _validate_load_limits(max_cpu_load_percent, max_gpu_load_percent)
    _log_idle_request(duration_seconds, max_cpu_load_percent, min_cpu_free_ram_gb, max_gpu_load_percent, min_gpu_free_ram_gb, gpu_ids)

    if not _cpu_initial_conditions_ok(min_cpu_free_ram_gb) or not _gpu_initial_conditions_ok(min_gpu_free_ram_gb, gpu_ids):
        return False

    # Monotonic: the wall clock can step, for example after the machine slept, and would then end the idle time or prolong the wait by that step.
    wait_started_at = idle_since = last_warned_at = _time.monotonic()
    # The deadline and the periodic warning are computed by module-level helpers so this already
    # complex function gains no further branches (tests/test_meta/test_complexity_ratchet.py).
    deadline = _idle_wait_deadline(wait_started_at, max_wait_seconds)
    _start_measuring_cpu_load()

    while True:
        now = _time.monotonic()
        if _devices_idle(max_cpu_load_percent, min_cpu_free_ram_gb, max_gpu_load_percent, min_gpu_free_ram_gb, gpu_ids):
            if now - idle_since >= duration_seconds:
                logger.info("Devices are idle and ready for benchmarking")
                return True
        elif now >= deadline:
            logger.warning("ensure_idle_devices: devices still busy after %.0f s; giving up.", now - wait_started_at)
            return False
        else:
            idle_since = now

        last_warned_at = _warn_if_still_waiting(now - wait_started_at, now, last_warned_at)
        _time.sleep(_IDLE_POLL_SECONDS)


# ----------------------------------------------------------------------------------------------------------------------------
# Locales, Date/Time, etc.
# ----------------------------------------------------------------------------------------------------------------------------


def get_utc_unix_timestamp() -> int:
    """Return the current UTC time as a Unix timestamp (integer seconds since epoch)."""
    return int(datetime.now(tz=timezone.utc).timestamp())


_locale_lock = _threading.Lock()


def get_locale_settings(locale_name: str = "", only_fields: Optional[tuple] = None) -> dict:
    """Return a dict of locale params.

    :param str locale_name: Desired locale name, or empty string for OS default locale.
    :param tuple only_fields: Desired locale fields, or None for all fields.

    The example queries the "C" locale because it is the one locale name the C library is required
    to provide everywhere; a named locale such as "en_US.utf8" is only present if the OS has that
    locale generated, which the Linux CI images do not -- so the previous example failed there.

    >>> get_locale_settings(locale_name="C", only_fields=("decimal_point", "thousands_sep"))
    {'decimal_point': '.', 'thousands_sep': ''}

    WARNING: ``locale.setlocale`` mutates PROCESS-WIDE C-library locale state (not thread-local)
    and the CPython ``locale`` module is documented upstream as not thread-safe for concurrent
    ``setlocale`` calls. This function serializes its own set+read under a module-level lock, but
    it cannot protect unrelated code elsewhere in the process doing locale-sensitive formatting/
    parsing (number formatting, strftime, decimal-point interpretation) at the same moment -- avoid
    calling this from worker threads that also do locale-sensitive work concurrently.
    """
    with _locale_lock:
        previous = locale.setlocale(locale.LC_ALL)
        try:
            locale.setlocale(locale.LC_ALL, locale_name)
            settings: _Any = locale.localeconv()
            if settings:
                if only_fields:
                    settings = {field: value for field, value in settings.items() if field in only_fields}
        finally:
            # A diagnostic READ must not leave LC_ALL changed for the rest of the process: every
            # later strftime and every LC_NUMERIC consumer (float formatting's decimal separator
            # included) would silently follow the queried locale.
            try:
                locale.setlocale(locale.LC_ALL, previous)
            except locale.Error as exc:
                logger.warning("get_locale_settings: could not restore previous locale %r: %s", previous, exc)
    return settings  # type: ignore[no-any-return]  # untyped upstream source (locale.localeconv()); return value verified correct at runtime


# ----------------------------------------------------------------------------------------------------------------------------
# Sounds
# ----------------------------------------------------------------------------------------------------------------------------


def beep() -> None:
    """Play a short audible beep on Windows via ``winsound``; silently does nothing if unavailable."""
    frequency = 2500  # Set Frequency To 2500 Hertz
    duration = 1000  # Set Duration To 1000 ms == 1 second
    try:
        import winsound

        winsound.Beep(frequency, duration)  # type: ignore[attr-defined]  # Windows-only: the winsound module does not exist on the Linux CI runner
    except Exception as e:  # nosec B110 - best-effort audible notification; winsound is Windows-only/optional and beep failure must never break the caller
        logger.debug("Could not play beep sound: %s", e)
