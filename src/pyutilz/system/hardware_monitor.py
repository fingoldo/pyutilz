"""Background CPU/RAM (and optionally GPU) utilization monitor for profiling long-running jobs."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import re
import psutil
import threading
import time
from collections import deque

import numpy as np

from pyutilz.core._log_throttle import ONCE, log_throttle
from pyutilz.system.gpu_dispatch import _gputil_to_cuda_ids
from pyutilz.system.system import get_own_memory_usage, get_nvidia_smi_info
from pyutilz.system.psutil_compat import get_cpu_freq_current_mhz, missing_psutil_functions
from typing import Any as _Any, Deque as _Deque, Dict as _Dict, List as _List, Optional, Tuple as _Tuple

# Samples kept per series. At the default 1 Hz this is about 28 hours; older samples are dropped so a monitor that runs for
# weeks no longer grows without bound. Statistics then cover the most recent max_samples samples.
DEFAULT_MAX_SAMPLES = 100_000

# Seconds that the first sample of a run covers. psutil's documentation asks for at least 0.1.
_FIRST_CPU_INTERVAL_S = 0.1

# The number at the start of a reading of nvidia-smi: "1024 MiB", "35 %", "99.01 W".
_NUMBER = re.compile(r"\s*([+-]?\d+(?:\.\d+)?)")

# Series of the monitor -> the places, as (block, field), in which nvidia-smi may give the reading of a GPU; the first one with a number counts. Newer drivers
# have a block of its own for the power and tell the average from the value of the moment.
_GPU_READINGS: _Dict[str, _Tuple[_Tuple[str, str], ...]] = {
    "mean_gpu_ram_free": (("fb_memory_usage", "free"),),
    "mean_gpu_ram_used": (("fb_memory_usage", "used"),),
    "mean_gpu_clocks": (("clocks", "sm_clock"),),
    "mean_gpu_utilizaton": (("utilization", "gpu_util"),),
    "mean_gpu_power_draw": (
        ("power_readings", "power_draw"),
        ("gpu_power_readings", "power_draw"),
        ("gpu_power_readings", "average_power_draw"),
        ("gpu_power_readings", "instant_power_draw"),
    ),
    "mean_gpu_temp": (("temperature", "gpu_temp"),),
}


def _gpu_reading(gpu: dict, places: _Tuple[_Tuple[str, str], ...]) -> Optional[float]:
    """The first number that the answer about one GPU holds in one of ``places``. None when the GPU does not report it: a zero would pass for a measurement."""
    for block, field in places:
        fields = gpu.get(block)
        number = _NUMBER.match(str(fields.get(field))) if isinstance(fields, dict) else None
        if number:
            return float(number.group(1))
    return None

# ----------------------------------------------------------------------------------------------------------------------------
# Hardware Utilization Monitor
# ----------------------------------------------------------------------------------------------------------------------------


class UtilizationMonitor:
    """Background thread monitor for CPU/GPU/RAM utilization.

    Continuously monitors hardware utilization in a background thread:
    - CPU: load %, clock frequency
    - RAM: total used/free, own process usage
    - GPU: load %, VRAM used/free, temperature, power draw, clock frequency

    Example:
        >>> monitor = UtilizationMonitor(gpu_ids=[0])
        >>> monitor.start()
        >>> # ... run your code ...
        >>> monitor.stop()
        >>> avg_util = monitor.get_average_utilization()
        >>> bool(avg_util['cpu_utilizaton_percent'] >= 0)
        True

    Initialize the utilization monitor.

    Args:
        sleep_interval_seconds: Sampling interval (default 1.0 second)
        gpu_ids: The GPUs to monitor, by the numbers that CUDA gives them in this process (empty = all GPUs that nvidia-smi lists)
        max_samples: Maximum samples retained per series (default DEFAULT_MAX_SAMPLES); the oldest are dropped first.
    """

    def __init__(
        self,
        sleep_interval_seconds: float = 1.0,
        gpu_ids: Optional[list] = None,
        max_samples: int = DEFAULT_MAX_SAMPLES,
    ):
        if gpu_ids is None:
            gpu_ids = []
        if max_samples < 1:
            raise ValueError(f"max_samples must be >= 1, got {max_samples}")
        self.max_samples = max_samples
        # Bounded series: deque(maxlen=...) evicts the oldest sample on append, so memory stays flat for a long-running monitor.
        self.cpu_utilizaton: _Deque[_Any] = deque(maxlen=max_samples)
        self.cpu_clocks: _Deque[_Any] = deque(maxlen=max_samples)

        self.own_ram_used: _Deque[_Any] = deque(maxlen=max_samples)
        self.total_ram_used: _Deque[_Any] = deque(maxlen=max_samples)
        self.total_ram_free: _Deque[_Any] = deque(maxlen=max_samples)

        self.mean_gpu_ram_free: _Deque[_Any] = deque(maxlen=max_samples)
        self.mean_gpu_ram_used: _Deque[_Any] = deque(maxlen=max_samples)

        self.mean_gpu_clocks: _Deque[_Any] = deque(maxlen=max_samples)
        self.mean_gpu_utilizaton: _Deque[_Any] = deque(maxlen=max_samples)

        self.mean_gpu_power_draw: _Deque[_Any] = deque(maxlen=max_samples)
        self.mean_gpu_temp: _Deque[_Any] = deque(maxlen=max_samples)

        self.gpu_ids = gpu_ids
        self.sleep_interval_seconds = sleep_interval_seconds
        self.n_samples = 0
        self.n_sampling_errors = 0
        self.stop_flag = threading.Event()
        # daemon=True (regression fix): if the code between start()/stop() raises -- the entire
        # reason someone wraps a benchmark in a monitor, to profile code that might fail --
        # stop() is skipped and stop_flag is never set. A non-daemon thread then runs its
        # infinite loop forever, and CPython refuses to exit the interpreter until every
        # non-daemon thread finishes -- not just "a thread leaks", the whole process hangs at
        # shutdown. A daemon thread no longer blocks interpreter exit either way.
        self.thread = threading.Thread(target=self.query_utilization, daemon=True)

    def __getstate__(self) -> dict:
        """Drop the unpicklable ``threading.Event``/``threading.Thread`` (fresh ones are created in
        ``__setstate__``) -- flagged by ``py_ci_shared.code_audit.unpicklable_resource_state``; this
        monitor isn't on any current pickling path, but the guard is cheap and matches the repo-wide
        convention. The restored instance is NOT running -- call ``start()`` again if needed."""
        state = self.__dict__.copy()
        state["stop_flag"] = None
        state["thread"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state and re-create the ``Event``/``Thread`` dropped by ``__getstate__``, in
        the same stopped (not-yet-started) state a fresh ``__init__`` would leave them in."""
        self.__dict__.update(state)
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self.query_utilization, daemon=True)

    def query_utilization(self, stop_flag: Optional[threading.Event] = None) -> None:
        """Background thread function that monitors hardware utilization, until ``stop_flag`` (the current one of the monitor by default) is set.

        Monitors CPU load %, clocks, RAM free/used.
        Also monitors per-GPU: load %, RAM free/used, temp, clocks, power draw.
        A run takes at least one sample, however short it is.
        """
        if stop_flag is None:
            stop_flag = self.stop_flag
        # psutil measures the load of the CPU since the call before in the same thread. The first call has none and gives 0.0, so it only starts the
        # measurement, and the first sample covers a short time of its own.
        psutil.cpu_percent(percpu=False)
        time.sleep(_FIRST_CPU_INTERVAL_S)
        while True:
            try:
                self._collect_sample()
            except Exception:
                # A single bad sample (nvidia-smi reporting "N/A" for power_draw, a malformed XML
                # payload) used to kill the thread outright, after which stop() still returned
                # cleanly and the truncated series was presented as a complete run profile.
                self.n_sampling_errors += 1
                logger.exception("Hardware utilization sampling failed; continuing with the next sample")
            # Waiting on the stop flag (rather than sleeping) lets stop() return immediately
            # instead of blocking for up to a full interval, and sampling BEFORE the wait means a
            # run shorter than one interval still yields data.
            if stop_flag.wait(self.sleep_interval_seconds):
                return

    def _collect_sample(self) -> None:
        """Take one CPU/RAM/GPU sample and append it to the accumulators."""
        self._sample_cpu()
        self._sample_ram()
        self._sample_gpus()
        # Counted at the END, not before the readings: they can raise (an nvidia-smi that hangs), and the caller then increments n_sampling_errors for the SAME
        # sample -- 100 consecutively-failing samples used to be reported as "100 of 200 failed".
        self.n_samples += 1

    def _sample_cpu(self) -> None:
        """Append the load of the CPU and, where the platform tells it, its clock."""
        self.cpu_utilizaton.append(psutil.cpu_percent(percpu=False))
        # CPU frequency is optional twice over: psutil has no cpu_freq attribute at all on some
        # platforms (macOS), and where it exists it can still return None on VMs/containers that
        # do not expose the counter. Both are handled absences, not sampling errors -- and neither
        # is recorded as 0.0, which would be averaged in later as a real "CPU ran at 0 MHz"
        # reading. A sample with no clock simply contributes no clock, and get_average_utilization
        # reports cpu_clocks_mhz=None plus the unavailable-metric list.
        cpu_clock_mhz = get_cpu_freq_current_mhz(psutil_module=psutil)
        if cpu_clock_mhz is not None:
            self.cpu_clocks.append(cpu_clock_mhz)

    def _sample_ram(self) -> None:
        """Append the RAM used by this process and the used and free RAM of the machine."""
        # get_own_memory_usage() documents returning None if psutil raises AND there's no
        # prior successful reading to fall back on (e.g. psutil fails on the very first
        # sample) -- appending it unfiltered would make every later np.mean() over this list
        # raise TypeError, so skip the sample instead of recording a None.
        own_ram = get_own_memory_usage()
        if own_ram is not None:
            self.own_ram_used.append(own_ram)
        mem = psutil.virtual_memory()
        self.total_ram_used.append(mem.used)
        self.total_ram_free.append(mem.free)

    def _sample_gpus(self) -> None:
        """Append the mean of every reading over the watched GPUs that report it. What none of them reports adds nothing to its series."""
        gpus = self._watched_gpus()
        for series, places in _GPU_READINGS.items():
            readings = [reading for reading in (_gpu_reading(gpu, places) for gpu in gpus) if reading is not None]
            if readings:
                getattr(self, series).append(sum(readings) / len(readings))

    def _watched_gpus(self) -> _List[dict]:
        """What nvidia-smi says about each of the GPUs to monitor."""
        answer = get_nvidia_smi_info(include_ids=bool(self.gpu_ids), include_stats=True)
        gpus: _List[dict] = (answer or {}).get("gpu", [])
        if not self.gpu_ids:
            return gpus
        # nvidia-smi lists the GPUs in the order of their PCI addresses and knows nothing of CUDA_VISIBLE_DEVICES: the place in the list is not the number.
        numbered = _gputil_to_cuda_ids([{"id": place, "uuid": gpu.get("uuid"), "stats": gpu} for place, gpu in enumerate(gpus)])
        missing = [gpu_id for gpu_id in self.gpu_ids if gpu_id not in [gpu["id"] for gpu in numbered]]
        if missing and log_throttle(f"hardware_monitor:no_such_gpu:{missing}", ONCE):
            logger.warning("The monitor was asked for the GPUs %s, but there is no such GPU as %s here", self.gpu_ids, missing)
        return [gpu["stats"] for gpu in numbered if gpu["id"] in self.gpu_ids]

    def start(self) -> None:
        """Start the background monitoring thread.

        The Thread object is (re)created here rather than in ``__init__``, so the same instance
        can be started, stopped and started again -- including reuse as a context manager, which
        otherwise raised "threads can only be started once" on the second ``with``.
        """
        if self.thread is not None and self.thread.is_alive() and not self.stop_flag.is_set():
            logger.debug("Hardware utilization monitoring already running")
            return
        # Every run has an Event of its own. After stop(timeout) the thread before may still be busy with its last sample; it has to end with that one, whatever
        # is started meanwhile.
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self.query_utilization, args=(self.stop_flag,), daemon=True)
        self.thread.start()
        logger.info("Hardware utilization monitoring started")

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the background monitoring thread and wait for it to finish."""
        self.stop_flag.set()
        # ``is_alive()``, not just ``is not None``: __init__ already assigns an UNSTARTED Thread, so
        # stop() on a never-started monitor raised "cannot join thread before it is started" --
        # which, from a try/finally, masked the caller's real exception.
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout)
        logger.info("Hardware utilization monitoring stopped")

    def __enter__(self) -> "UtilizationMonitor":
        """``with UtilizationMonitor(...) as monitor:`` -- guarantees stop() runs via __exit__
        even when the wrapped code raises, so a benchmark exception never skips cleanup."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def get_average_utilization(self, ndigits: int = 3):
        """Calculate average utilization across all samples.

        Args:
            ndigits: Number of decimal places for rounding

        Returns:
            dict: Average utilization metrics for CPU, RAM, and GPU; None for what the machine does not report
        """
        if self.n_sampling_errors:
            logger.warning(
                "get_average_utilization: %d of %d samples failed; the averages below cover only the successful ones",
                self.n_sampling_errors, self.n_samples + self.n_sampling_errors,
            )
        if self.cpu_utilizaton:
            return dict(
                n_samples=len(self.cpu_utilizaton),
                n_sampling_errors=self.n_sampling_errors,
                unavailable_metrics=missing_psutil_functions(psutil),
                cpu_utilizaton_percent=round(np.mean(self.cpu_utilizaton), ndigits),
                cpu_clocks_mhz=round(np.mean(self.cpu_clocks), ndigits) if self.cpu_clocks else None,
                # ``if <series> else None``, like every sibling field below: np.mean([]) is nan,
                # and a consumer skipping None-valued metrics silently averaged that nan in.
                own_ram_used_gb=round(np.mean(self.own_ram_used), ndigits) if self.own_ram_used else None,
                total_ram_used_gb=round(np.mean(self.total_ram_used) / 1024**3, ndigits) if self.total_ram_used else None,
                total_ram_free_gb=round(np.mean(self.total_ram_free) / 1024**3, ndigits) if self.total_ram_free else None,
                gpu_ram_free_gb=round(np.mean(self.mean_gpu_ram_free) / 1024, ndigits) if self.mean_gpu_ram_free else None,
                gpu_ram_used_gb=round(np.mean(self.mean_gpu_ram_used) / 1024, ndigits) if self.mean_gpu_ram_used else None,
                gpu_clocks_mhz=round(np.mean(self.mean_gpu_clocks), ndigits) if self.mean_gpu_clocks else None,
                gpu_utilizaton_percent=round(np.mean(self.mean_gpu_utilizaton), ndigits) if self.mean_gpu_utilizaton else None,
                gpu_power_draw_watt=round(np.mean(self.mean_gpu_power_draw), ndigits) if self.mean_gpu_power_draw else None,
                gpu_temp_celsius=round(np.mean(self.mean_gpu_temp), ndigits) if self.mean_gpu_temp else None,
            )
        else:
            return dict(
                n_samples=0,
                n_sampling_errors=self.n_sampling_errors,
                unavailable_metrics=missing_psutil_functions(psutil),
                cpu_utilizaton_percent=None,
                cpu_clocks_mhz=None,
                own_ram_used_gb=None,
                total_ram_used_gb=None,
                total_ram_free_gb=None,
                gpu_ram_free_gb=None,
                gpu_ram_used_gb=None,
                gpu_clocks_mhz=None,
                gpu_utilizaton_percent=None,
                gpu_power_draw_watt=None,
                gpu_temp_celsius=None,
            )
