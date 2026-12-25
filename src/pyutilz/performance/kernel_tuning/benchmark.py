"""Realistic backend timing for kernel-tuning sweeps.

The naive ``for _ in range(n): t0=...; fn(X); dt=...`` loop most sweeps hand-roll systematically
MIS-RANKS GPU backends, because it grants two luxuries a production caller never gets:

1. **Warm-buffer reuse.** Reusing the SAME input array across iterations lets the cupy memory pool
   serve a hot, already-resident block -- hiding the per-call ``cudaMalloc`` + H2D upload a real
   caller pays for every FRESH input (e.g. a newly-engineered feature column). Measured gap on a
   GTX 1050 Ti: a batched plug-in-MI GPU kernel timed ~36ms under reuse but cost ~746ms/call in the
   real feature-engineering pipeline at n=100k -- a 20x under-count that flipped the dispatch to the
   wrong (GPU) backend.

2. **Solo execution.** Timing one call at a time gives the kernel the whole device, hiding the
   serialization a real thread/worker pool inflicts when many callers hit ONE GPU at once.

:func:`time_backend` measures under BOTH realistic conditions -- fresh inputs per call (via a
``make_inputs`` factory) and a configurable ``concurrency`` -- with an untimed warmup to absorb
JIT / cupy compile. It returns the median per-call wall time in milliseconds so a sweep can pick the
backend that actually wins in production, not the one that wins a warm solo microbenchmark.

Note the residual limit, by construction: an isolated per-kernel benchmark still cannot reproduce
*whole-pipeline* effects (other kernels interleaved on the same device, an outer thread pool's
scheduling, allocator fragmentation across a long run). When the end-to-end measurement disagrees
with even a realistic micro-measurement, trust the end-to-end one.
"""
from __future__ import annotations

import functools
import logging
import statistics
import threading
import time
from typing import Callable, Optional, Sequence

from pyutilz.core.env_number import env_number

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hardware-busy gate (shared by the async-sweep deferral and the per-iteration
# sweep gate). A sweep that runs while the CPU *or* GPU it needs is loaded both
# contends with the real workload AND records contended timings as this host's
# "optimum" -- so we only ever benchmark on genuinely idle hardware.
# ---------------------------------------------------------------------------

# Default load fraction (0..1) above which a device counts as busy. A kernel
# sweep is short and bursty, so 0.40 lets light background activity through
# while still deferring under a real concurrent fit. Env-overridable; > 1 disables.
DEFAULT_HW_BUSY_THRESHOLD = 0.40

_HW_BUSY_CACHE: "Optional[tuple[float, tuple[float, bool, bool], bool]]" = None  # (sampled_at, (threshold, check_cpu, check_gpu), busy)
_HW_BUSY_LOCK = threading.Lock()
_HW_BUSY_TTL = 1.0


def _busy_threshold(threshold: Optional[float]) -> float:
    """Resolve the effective busy threshold: `threshold` if given, else the ``PYUTILZ_KERNEL_SWEEP_HW_BUSY`` env var, else the default."""
    if threshold is not None:
        return float(threshold)
    return env_number("PYUTILZ_KERNEL_SWEEP_HW_BUSY", DEFAULT_HW_BUSY_THRESHOLD)


def hardware_busy(threshold: Optional[float] = None, *, check_cpu: bool = True, check_gpu: bool = True, timer: Callable[[], float] = time.perf_counter) -> bool:
    """True iff the CPU OR any GPU is loaded above ``threshold`` (fraction 0..1).

    CPU load via ``psutil``, GPU load via ``GPUtil``. A missing dependency or an
    absent device for a kind simply does not trip that kind -- we never block on
    hardware we cannot measure (so a no-psutil / no-GPU host behaves as before).
    ``threshold`` defaults to ``PYUTILZ_KERNEL_SWEEP_HW_BUSY`` (else 0.40); a
    value > 1 disables the gate. The verdict is TTL-cached process-wide (1s) so a
    burst of checks (many kernels spawning sweeps at once) shares one poll."""
    thr = _busy_threshold(threshold)
    if thr > 1.0:
        return False  # gate disabled
    global _HW_BUSY_CACHE
    now = timer()
    cached = _HW_BUSY_CACHE
    if cached is not None and cached[1] == (thr, check_cpu, check_gpu) and (now - cached[0]) < _HW_BUSY_TTL:
        return cached[2]
    with _HW_BUSY_LOCK:
        cached = _HW_BUSY_CACHE
        if cached is not None and cached[1] == (thr, check_cpu, check_gpu) and (timer() - cached[0]) < _HW_BUSY_TTL:
            return cached[2]
        busy = False
        if check_gpu:
            try:
                import GPUtil  # optional dep -> lazy

                busy = any(g.load > thr for g in GPUtil.getGPUs())
            except (ImportError, OSError, RuntimeError, ValueError):
                pass  # no GPUtil / no GPU / poll failed -> cannot tell, don't trip
        if not busy and check_cpu:
            try:
                import psutil  # optional dep -> lazy

                # interval=0.1 -> a real sample (cpu_percent(None) returns 0.0 on first call);
                # off the hot path (sweep thread), so a 100ms poll is fine.
                busy = (psutil.cpu_percent(interval=0.1) / 100.0) > thr
            except (ImportError, OSError, RuntimeError, ValueError):
                pass  # no psutil / poll failed -> cannot tell, don't trip
        _HW_BUSY_CACHE = (timer(), (thr, check_cpu, check_gpu), busy)
        return busy


def wait_for_idle_hardware(threshold: Optional[float] = None, *, poll: float = 0.5,
                           max_wait: float = 30.0, check_cpu: bool = True,
                           check_gpu: bool = True, sleep: Callable[[float], None] = time.sleep,
                           timer: Callable[[], float] = time.perf_counter) -> bool:
    """Block until the CPU/GPU drop below ``threshold`` or ``max_wait`` seconds elapse.

    Returns True if the hardware became idle, False if it timed out still busy.
    Used to hold off the NEXT sweep iteration while the device is in use."""
    deadline = timer() + max(0.0, float(max_wait))
    while hardware_busy(threshold, check_cpu=check_cpu, check_gpu=check_gpu, timer=timer):
        if timer() >= deadline:
            return False
        sleep(float(poll))
    return True


def _noop_sync() -> None:
    """Do nothing -- the sync hook used when GPU synchronization is switched off."""
    return None


def _resolve_gpu_sync(concurrency: int) -> Callable[[], None]:
    """Return the zero-arg device-synchronization hook to call before each timer stop.

    ``concurrency == 1`` reuses the shared ``pyutilz.dev.benchmarking.synchronize_gpu_if_available``
    primitive (a null-stream sync) rather than growing a second copy of it here. Under
    ``concurrency > 1`` a null-stream sync is the WRONG instrument: it blocks on every OTHER
    thread's pending work too, so each thread's sample absorbs its peers' kernels and the very
    contention the concurrent path exists to measure is smeared across all of them. There the honest
    primitive is a cupy ``Event`` recorded and waited on by the timing thread itself, which
    completes when the work submitted UP TO THAT POINT has finished. Falls back to the null-stream
    sync when cupy is absent (then it is a cheap no-op anyway)."""
    try:
        from pyutilz.dev.benchmarking import synchronize_gpu_if_available
    except Exception as e:  # pragma: no cover - defensive: the sibling module is always importable
        logger.debug("time_backend: could not import synchronize_gpu_if_available (%s), GPU timings will NOT be synchronized", e)
        return _noop_sync
    if concurrency <= 1:
        return synchronize_gpu_if_available
    try:
        import cupy as _cp
    except Exception as exc:
        logger.debug("_resolve_gpu_sync: cupy unavailable, using the supplied synchronize: %s: %s", type(exc).__name__, exc)
        return synchronize_gpu_if_available

    def _event_sync() -> None:
        """Block the CALLING thread until the device work it has submitted so far completes."""
        try:
            ev = _cp.cuda.Event()
            ev.record()
            ev.synchronize()
        except Exception as e:  # nosec B110 - a sync helper must never fail the benchmark it guards
            logger.debug("time_backend: per-thread cuda Event sync failed (%s), sample may be launch-only", e)

    return _event_sync


def time_backend(
    fn: Callable,
    make_inputs: Callable[[], Sequence],
    *,
    concurrency: int = 1,
    n_iters: int = 2,
    warmup: int = 2,
    fresh_inputs_per_call: bool = True,
    hw_idle_gate: bool = False,
    hw_idle_threshold: Optional[float] = None,
    hw_idle_poll: float = 0.5,
    hw_idle_max_wait: float = 30.0,
    synchronize_gpu: bool = True,
    timer: Callable[[], float] = time.perf_counter,
) -> float:
    """Median per-call wall time (ms) of ``fn(*make_inputs())`` under realistic conditions.

    Parameters
    ----------
    fn
        The backend callable under test; invoked as ``fn(*args)`` where ``args`` is the tuple
        returned by ``make_inputs()``.
    make_inputs
        Zero-arg factory returning the argument tuple for ``fn``. Called afresh per timed call when
        ``fresh_inputs_per_call`` (the default) so each call allocates NEW inputs -- this is what
        exposes the per-call alloc / H2D-transfer cost a warm reused buffer would hide. Inputs are
        pre-built OUTSIDE the timed region, so the factory's own (host-side) allocation is not timed;
        only ``fn`` is.
    concurrency
        Number of threads that hammer ``fn`` simultaneously, each with its OWN fresh inputs -- models
        a worker pool contending on one shared device. ``1`` (default) is the legacy solo path.
    n_iters
        Timed calls per thread (>=1). Default 2 (was 5): the median of 2 is enough to pick a backend in a
        one-time per-host tuning sweep, and halving the timed calls roughly halves the (multi-minute) grid
        sweep wall -- callers that want a more stable median can pass a higher value explicitly.
    warmup
        Untimed calls (on throwaway fresh inputs) before timing, to absorb JIT / cupy-compile cost.
    fresh_inputs_per_call
        When ``True`` (default) every timed call gets new inputs from ``make_inputs``; when ``False``
        a single input set is built once and reused (the legacy warm-buffer behaviour -- kept only
        for explicit A/B of the reuse bias).
    synchronize_gpu
        When ``True`` (the DEFAULT) the device is synchronized inside the timed region, immediately
        before the timer stops, so an asynchronous cupy / numba.cuda kernel is timed at COMPLETION
        rather than at LAUNCH. Without it a GPU backend's ``wall_ms`` is pure Python launch overhead
        and the GPU wins every sweep unconditionally -- measured on this repo's box with a cupy
        4000x4000 float32 matmul: 0.0366 ms unsynchronized vs 69.42 ms synchronized, a 1894x
        under-count, which is then PERSISTED into the on-disk tuning cache and reused forever. The
        warmup loop is synchronized too (an unsynchronized warmup can return before the first launch
        has executed, so it absorbs no JIT / cupy-compile cost at all). Turn off only when timing
        code that provably never touches a GPU and the (microsecond, empty-stream) sync shows up.
    timer
        Monotonic timer; overridable for tests.

    Returns
    -------
    float
        Median per-call time across all threads x iters, in milliseconds. ``inf`` if nothing ran.
    """
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")
    concurrency = max(1, int(concurrency))
    _gpu_sync = _resolve_gpu_sync(concurrency) if synchronize_gpu else _noop_sync

    try:
        for _ in range(max(0, int(warmup))):
            fn(*make_inputs())
        # Synchronize AFTER the warmup loop: an unsynchronized warmup can return before the first
        # launch has even executed, so it absorbs none of the JIT / cupy-compile cost it exists for
        # and that cost lands in the first TIMED sample instead.
        _gpu_sync()
    except Exception:
        # A raising backend (GPU OOM, unsupported compute capability, an under-provisioned
        # block size) must not poison the whole sweep -- callers rely on the OTHER backends'
        # measurements still being usable. Log loud (WARNING, not DEBUG) so a human notices the
        # broken variant instead of the kernel being silently stuck on the fallback forever.
        logger.warning("time_backend: %r raised during warmup -- treating as inf (excluded from this sweep).", fn, exc_info=True)
        return float("inf")

    timed = functools.partial(
        _time_inputs,
        gpu_sync=_gpu_sync,
        hw_idle_gate=hw_idle_gate,
        hw_idle_threshold=hw_idle_threshold,
        hw_idle_poll=hw_idle_poll,
        hw_idle_max_wait=hw_idle_max_wait,
        timer=timer,
    )
    try:
        if concurrency == 1:
            samples: list[float] = []
            timed(fn, _prebuild_inputs(make_inputs, n_iters, fresh_inputs_per_call), samples)
            return _median_ms(samples)

        return _median_ms(_timed_on_threads(timed, fn, make_inputs, concurrency, n_iters, fresh_inputs_per_call))
    except Exception:  # audit-exempt: log_only_except -- inf is the failure: the sweep excludes the variant
        logger.warning("time_backend: %r raised during timed run -- treating as inf (excluded from this sweep).", fn, exc_info=True)
        return float("inf")


def _timed_on_threads(timed: Callable, fn: Callable, make_inputs: Callable[[], Sequence], concurrency: int, n_iters: int, fresh_inputs_per_call: bool) -> list[float]:
    """Time ``fn`` on ``concurrency`` threads at once and pool the samples; the first thread's error is raised."""
    # Pre-build every thread's inputs (host-side) before starting, so the timed region is purely
    # ``fn`` -- including, for a GPU backend, its own H2D upload of the fresh buffer.
    per_thread_inputs = [_prebuild_inputs(make_inputs, n_iters, fresh_inputs_per_call) for _ in range(concurrency)]
    results: list[list[float]] = [[] for _ in range(concurrency)]
    errors: list = []

    def run(i: int) -> None:
        """Time the calls of thread ``i``, keeping what it raised."""
        try:
            timed(fn, per_thread_inputs[i], results[i])
        except Exception as e:  # raised again below: a backend that fails on some threads must not be ranked on the others
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return [s for r in results for s in r]


def _prebuild_inputs(make_inputs: Callable[[], Sequence], count: int, fresh_inputs_per_call: bool) -> list:
    """Build ``count`` argument tuples via ``make_inputs``: fresh per entry, or one shared tuple repeated."""
    if fresh_inputs_per_call:
        return [tuple(make_inputs()) for _ in range(count)]
    shared = tuple(make_inputs())
    return [shared] * count


def _median_ms(samples: list[float]) -> float:
    """Median of ``samples`` (seconds) in milliseconds, or ``inf`` when there are none."""
    return float(statistics.median(samples) * 1000.0) if samples else float("inf")


def _time_inputs(
    fn: Callable,
    inputs_list: list,
    out: list,
    *,
    gpu_sync: Callable[[], None],
    hw_idle_gate: bool,
    hw_idle_threshold: Optional[float],
    hw_idle_poll: float,
    hw_idle_max_wait: float,
    timer: Callable[[], float],
) -> None:
    """Time ``fn(*args)`` for each prebuilt ``args`` in ``inputs_list`` (optionally gating on idle hardware first) and append the elapsed seconds to ``out``."""
    local = []
    for args in inputs_list:
        # Don't START the next iteration while the device we need is busy: a contended
        # sample is a wrong measurement. Wait (bounded) for the hardware to free up first.
        if hw_idle_gate:
            wait_for_idle_hardware(hw_idle_threshold, poll=hw_idle_poll, max_wait=hw_idle_max_wait, timer=timer)
        t0 = timer()
        fn(*args)
        # INSIDE the timed region, before the close: a CUDA launch returns immediately, so a
        # timer stopped here without a device sync measures the launch, not the compute.
        gpu_sync()
        local.append(timer() - t0)
    out.extend(local)


def benchmark_backends(
    backends: dict,
    make_inputs: Callable[[], Sequence],
    **kwargs,
) -> dict:
    """Time several competing backends under the same realistic conditions.

    ``backends`` maps name -> callable. Returns ``{name: median_ms}`` (see :func:`time_backend` for
    the timing semantics and kwargs). The caller picks ``min(result, key=result.get)`` -- the
    backend that wins under fresh-input, contended timing, not a warm solo loop.
    """
    return {name: time_backend(fn, make_inputs, **kwargs) for name, fn in backends.items()}
