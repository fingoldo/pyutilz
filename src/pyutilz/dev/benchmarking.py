"""Live benchmarking."""

from __future__ import annotations

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import contextvars
import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import sys
from dataclasses import dataclass as _dataclass, field as _field
from typing import Any, Callable, Optional
import numpy as np
from timeit import default_timer as timer

from pyutilz.core._function_kinds import name_of
from pyutilz.system.system import tqdmu

# ----------------------------------------------------------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------------------------------------------------------


def _cupy_has_context(cp: Any) -> bool:
    """True when this thread already has a current CUDA context (so a sync cannot be what creates one). May raise when
    there is no driver; the caller treats that as nothing to wait for."""
    # ``cudaGetDeviceCount`` initialises the driver WITHOUT creating a context; ``cuCtxGetCurrent`` before driver
    # initialisation segfaults (reproduced with cupy 13 on Windows), so the order matters.
    if int(cp.cuda.runtime.getDeviceCount()) <= 0:
        return False
    return bool(cp.cuda.driver.ctxGetCurrent())


def _numba_cuda_initialised() -> bool:
    """True when numba.cuda's driver has already been initialised in this process (never initialises it). May raise;
    the caller treats that as nothing to wait for."""
    from numba.cuda.cudadrv import driver as _drv  # only reached when numba.cuda is already imported

    return bool(getattr(_drv.driver, "is_initialized", False))


def synchronize_gpu_if_available() -> None:
    """Block until ALL pending GPU work of this process completes: every cupy stream and every numba.cuda stream.

    GPU kernels launch ASYNCHRONOUSLY: a cupy/cuda call returns a device handle
    immediately and the kernel runs later. Timing such a call with a wall-clock
    timer therefore measures the LAUNCH, not the compute, and a fast-looking
    "win" can be pure launch overhead. (Real incident 2026-06-05: an unsynced
    measurement showed a cupy kernel beating numba 16x; with a per-call
    synchronize it actually LOST.) Call this immediately before stopping the
    timer so the measured interval includes the device compute.

    Device-wide, not a null-stream wait: ``cupy.cuda.Stream.null.synchronize()`` (the previous body) did not wait for
    work on other cupy streams or under ``CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1``, and nothing waited for numba.cuda
    at all, so those backends were timed at launch and the kernel-tuning cache stored launch times. Now:

    * cupy (only if already imported and this thread has a CUDA context): ``cupy.cuda.runtime.deviceSynchronize()``;
    * numba.cuda (only if already imported and its driver initialised): ``numba.cuda.synchronize()``.

    Neither library is imported and no CUDA context is created here, so on a CPU-only run this stays a cheap no-op.
    Forcing a host copy of the result (``cp.asnumpy``) is an equivalent barrier.
    """
    synced = False
    cp = sys.modules.get("cupy")
    if cp is not None:
        try:
            if _cupy_has_context(cp):
                cp.cuda.runtime.deviceSynchronize()
                synced = True
        except Exception as e:
            # Legitimate best-effort: no driver / no device means nothing to wait for, and a sync helper must never
            # fail the benchmark it is called from.
            logger.debug("synchronize_gpu_if_available: cupy sync skipped (%s)", e)  # nosec B110
    numba_cuda = sys.modules.get("numba.cuda")
    if numba_cuda is not None:
        try:
            if _numba_cuda_initialised():
                numba_cuda.synchronize()
                synced = True
        except Exception as e:
            logger.debug("synchronize_gpu_if_available: numba.cuda sync skipped (%s)", e)  # nosec B110
    if not synced:
        logger.debug("synchronize_gpu_if_available: no-op (no initialised cupy / numba.cuda context)")


def _preserve_axis_value(value):
    """Return an axis value as ``int`` when it is integral, otherwise unchanged.

    ``axes`` is documented as ``{dim: [values]}`` with no integrality requirement, so a blanket
    ``int()`` silently truncated fractional axes (density 0.25 and 0.5 both became 0) and made the
    emitted ``<dim>_max`` bounds indistinguishable to the kernel_tuning_cache matcher.
    """
    try:
        if float(value) == int(value):  # non-finite-ok: int() raises for nan and inf, and the value is kept
            return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        logger.debug("_preserve_axis_value: axis value is not an int, keeping it unchanged: %s: %s", type(exc).__name__, exc)
        return value
    logger.warning("benchmarking: axis value %r is not integral; keeping it as-is in the emitted region bound.", value)
    return value


def benchmark_algos_by_runtime(
    implementations: list, algo_name: str = "", n_reps: int = 2, verbose: int = 0, synchronize_gpu: bool = True, **algo_kwargs
) -> tuple:
    """For a list of implementations on the same algorithm (accepting same inputs),
    repeats them n_reps times and sorts them by min runtime.
    n_reps>=2 means prewarm is possible (good for jit-compiled functions).

    ``synchronize_gpu`` (default True) forces a GPU sync after each call before
    the timer stops, so asynchronous cupy/cuda kernels are timed at COMPLETION,
    not launch -- see ``synchronize_gpu_if_available``. Leave on whenever any
    implementation may touch the GPU; the sync is a cheap no-op for CPU-only
    code and without cupy. Also benchmark DRAM-resident and VRAM-resident inputs
    separately when comparing a GPU backend: the optimal choice is
    residency-AND-HW-dependent (transfer cost vs on-device compute)."""

    if n_reps < 1:
        # With no repetition the min-tracking sentinel below was returned AS A TIMING: every backend
        # came back at 1e20 s and a dispatcher persisted that with an arbitrary argsort order.
        raise ValueError(f"benchmark_algos_by_runtime: n_reps must be >= 1, got {n_reps}")

    durations: Any = []
    if verbose > 1:
        mes_parts = []
        logger.info("Benchmarking %s implementations...", algo_name)

    for algo in tqdmu(implementations, desc=f"Comparing {algo_name} implementations", leave=False):
        min_duration = 1e20
        for _rep_id in range(n_reps):
            algo_start = timer()
            _ = algo(**algo_kwargs)
            if synchronize_gpu:
                # Block on any async GPU kernels so the timer captures compute,
                # not just launch (else a cupy kernel can post a phantom win).
                synchronize_gpu_if_available()
            duration = timer() - algo_start
            if duration < min_duration:
                min_duration = duration
        durations.append(min_duration)
        if verbose > 1:
            # Report the same min-over-reps estimator that is sorted and returned; the loop
            # variable `duration` holds only the LAST repetition and is unbound when n_reps == 0.
            mes_parts.append(f"{name_of(algo)}: {min_duration:.3f} sec.")

    if verbose > 1:
        logger.info("Benchmark timings: %s", ", ".join(mes_parts))

    durations = np.array(durations)
    indices = np.argsort(durations)

    sorted_implementations = [implementations[idx] for idx in indices]
    sorted_durations = durations[indices].tolist()

    return sorted_implementations, sorted_durations


def _real_vector(x: Any) -> np.ndarray:
    """``x`` as flat float64; of complex numbers both parts, so that a wrong imaginary part is a difference."""
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        arr = np.ascontiguousarray(arr.astype(np.complex128)).view(np.float64)
    return np.asarray(arr, dtype=np.float64).ravel()


def _rebuild(container: Any, items: Any) -> Any:
    """A tuple or list of the type of ``container`` holding ``items``; a named tuple takes them one by one."""
    return type(container)(*items) if hasattr(container, "_fields") else type(container)(items)


def _output_vector(x: Any) -> np.ndarray:
    """One flat float64 vector for a backend output: cupy arrays are pulled to host, and tuple / list / dict outputs
    (possibly ragged, e.g. a tuple of arrays with different shapes) are flattened part by part (dicts in sorted key
    order) and concatenated. Raises when a part cannot be read as numbers."""
    if isinstance(x, dict):
        parts = [x[k] for k in sorted(x, key=repr)]
        return np.concatenate([_output_vector(v) for v in parts]) if parts else np.zeros(0, dtype=np.float64)
    if isinstance(x, (tuple, list)):
        try:
            return _real_vector(x)
        except (TypeError, ValueError):  # swallow-ok: ragged / nested -> flatten each part below
            pass
        return np.concatenate([_output_vector(v) for v in x]) if x else np.zeros(0, dtype=np.float64)
    if hasattr(x, "get") and callable(x.get) and not isinstance(x, np.ndarray):
        x = x.get()
    return _real_vector(x)


def _output_scale(x: Any) -> float:
    """Largest finite ``|value|`` of an output (the rtol scale), 1.0 when there is none or it is 0 (all-zero or
    all-NaN reference). ``np.abs(...).max() or 1.0`` stayed NaN for a reference containing a NaN (NaN is truthy), which
    made every candidate fail the tolerance check."""
    v = _output_vector(x)
    finite = np.abs(v[np.isfinite(v)])
    if finite.size == 0:
        return 1.0
    m = float(finite.max())
    return m if m > 0.0 else 1.0


def _max_abs_diff(a: Any, b: Any) -> float:
    """Max abs elementwise difference between two outputs (host or device arrays, or tuple / list / dict of them).

    Non-finite values must sit at the same positions with the same value (NaN matches NaN, +inf matches +inf);
    a mismatch there, or a size mismatch, returns inf. The difference is taken over the finite positions only, so a NaN
    shared by both outputs no longer turns the result into NaN (which failed every tolerance check)."""
    try:
        va = _output_vector(a)
        vb = _output_vector(b)
        if va.shape != vb.shape:
            return float("inf")
        if va.size == 0:
            return 0.0
        fa = np.isfinite(va)
        fb = np.isfinite(vb)
        if not np.array_equal(fa, fb):
            return float("inf")
        nonfinite = ~fa
        if nonfinite.any():
            na, nb = va[nonfinite], vb[nonfinite]
            if not (np.array_equal(np.isnan(na), np.isnan(nb)) and np.array_equal(na[~np.isnan(na)], nb[~np.isnan(nb)])):
                return float("inf")
        if not fa.any():
            return 0.0
        return float(np.abs(va[fa] - vb[fa]).max())
    except Exception as e:
        logger.warning("_max_abs_diff: comparison failed (%s), treating as maximally different", e)
        return float("inf")


def sweep_backend_crossover(
    variants: "dict[str, Callable]",
    sizes: "list[int]",
    make_inputs: "Callable[[int], tuple]",
    primary_axis: str,
    *,
    reference: "Optional[str]" = None,
    extra_region_keys: "Optional[dict]" = None,
    repeats: int = 15,
    equiv_atol: float = 1e-6,
    equiv_rtol: float = 1e-6,
    synchronize_gpu: bool = True,
    decision_key: str = "backend_choice",
    ranking: str = "robust",
    verbose: int = 0,
) -> list:
    """Benchmark backend ``variants`` across a primary-size grid and return
    ``kernel_tuning_cache`` regions (fastest EQUIVALENT backend per size band).

    This is the generic form of the per_member / recursion sweeps, for kernels
    whose dispatch turns on a single size axis (n_samples / n_cells / arr_size).

    Args:
        variants: ``{"numpy": fn, "numba": fn, "cupy": fn, ...}``. Each is called
            as ``fn(*make_inputs(size))``. Order is preserved for tie-breaking
            (earlier = preferred on equal time).
        sizes: ascending primary-axis values to benchmark.
        make_inputs: ``size -> args tuple`` fed to every variant (same inputs,
            so timings + outputs are comparable).
        primary_axis: region key; emitted as ``"<primary_axis>_max"`` bands.
        reference: variant whose output defines correctness; others must match
            within tol or they are disqualified at that size (SURFACES a
            divergent-but-faster variant instead of silently picking it).
            Defaults to the first variant key.
        extra_region_keys: fixed keys merged into every region (e.g. other dims
            held constant for this sweep).
        repeats: timed reps per variant per size (a warmup pass precedes timing).
        equiv_atol: absolute tolerance for the reference-output equivalence check (see
            ``reference`` above).
        equiv_rtol: relative tolerance for the reference-output equivalence check.
        synchronize_gpu: sync the GPU before stopping each timer so async
            cupy/cuda kernels are timed at completion, not launch.
        decision_key: the dict key under which the winning variant's name is stored in
            each returned region (default ``"backend_choice"``).
        ranking: ``"robust"`` (default) interleaves candidates per rep + takes the
            per-candidate MIN over reps (contention-robust); ``"mean"`` is the legacy
            sequential per-candidate mean. See :func:`_rank_candidates`.
        verbose: 0 = silent; >0 increases logging detail of the sweep's progress.

    Returns:
        Region dicts ``[{"<axis>_max": int|None, decision_key: name,
        "max_abs_diff": float, "wall_ms": {name: ms}}, ...]`` ascending, with a
        catch-all (``"<axis>_max": None``) carrying the largest size's winner.
        Consecutive equal-winner sizes are collapsed into one band.
    """
    if not variants:
        return []
    names = list(variants)
    ref = reference or names[0]
    extra = dict(extra_region_keys or {})

    per_size_winner: list[tuple] = []  # (size, winner_name, max_diff_of_winner)
    for size in tqdmu(sizes, desc=f"sweep {primary_axis}", leave=False):
        args = make_inputs(size)
        try:
            ref_out = variants[ref](*args)
            synchronize_gpu_if_available() if synchronize_gpu else None
            # Largest finite |ref| (1.0 for an all-zero / all-NaN reference). Inside this try: a reference output that
            # cannot be read as numbers skips the size instead of aborting the whole sweep.
            ref_scale = _output_scale(ref_out) if ref_out is not None else 1.0
        except Exception as exc:
            # Without a (numeric) reference output there is nothing to gate candidates against, so every
            # candidate would record a fabricated max_abs_diff of 0.0 and a divergent-but-faster
            # backend could be persisted as a tuned decision. Skip the size instead.
            logger.warning("sweep %s=%s: reference variant %r raised (%s) -> size skipped (no equivalence gate possible)", primary_axis, size, ref, exc)  # audit-exempt: unthrottled_hot_loop_log -- each skipped size is a distinct equivalence failure the sweep must report
            continue
        best_name, best_ms, best_diff = None, float("inf"), 0.0
        # Pass 1: warm up + equivalence-gate; survivors go into the timed rank.
        survivors, diffs = _gate_size_survivors(
            variants, names, ref, ref_out, ref_scale, args,
            size=size, primary_axis=primary_axis, synchronize_gpu=synchronize_gpu,
            equiv_atol=equiv_atol, equiv_rtol=equiv_rtol, verbose=verbose,
        )
        # Pass 2: rank survivors (robust=interleaved min over reps; mean=legacy).
        timings = _rank_candidates(survivors, repeats=repeats, synchronize_gpu=synchronize_gpu, ranking=ranking)
        for name in names:  # declared order -> ties prefer the earlier (reference) variant
            if name not in timings:
                continue
            ms = timings[name]
            if ms < best_ms:
                best_name, best_ms, best_diff = name, ms, diffs[name]
        if best_name is None:
            best_name, best_diff = ref, 0.0
        per_size_winner.append((size, best_name, best_diff))
        if verbose:
            logger.info("sweep %s=%s -> %s (%.3f ms)", primary_axis, size, best_name, best_ms)

    return _collapse_winner_bands(per_size_winner, primary_axis, decision_key, extra)


def _gate_size_survivors(
    variants: "dict[str, Callable]",
    names: list,
    ref: str,
    ref_out: Any,
    ref_scale: float,
    args: tuple,
    *,
    size: int,
    primary_axis: str,
    synchronize_gpu: bool,
    equiv_atol: float,
    equiv_rtol: float,
    verbose: int,
) -> "tuple[dict, dict]":
    """Warm up each variant at one size and keep those that run and match the reference; return ``(survivors, diffs)``."""
    survivors: dict = {}
    diffs: dict = {}
    for name in names:
        fn = variants[name]
        try:
            fn(*args)  # warmup (jit / cudagraph / alloc)
            if synchronize_gpu:
                synchronize_gpu_if_available()
            out = fn(*args)
            if synchronize_gpu:
                synchronize_gpu_if_available()
            diff = 0.0 if (name == ref or ref_out is None) else _max_abs_diff(ref_out, out)
            # equivalence gate: a faster-but-divergent variant is a bug, not a winner
            if name != ref and not (diff <= equiv_atol + equiv_rtol * ref_scale):
                if verbose:
                    logger.info("sweep %s=%s: %s DIVERGES (maxdiff=%.2e) -> skip", primary_axis, size, name, diff)
                continue
        except Exception as e:
            if verbose:
                logger.info("sweep %s=%s: %s failed warmup (%s) -> skip", primary_axis, size, name, e)
            continue
        diffs[name] = diff
        survivors[name] = lambda _fn=fn, _a=args: _fn(*_a)
    return survivors, diffs


def _collapse_winner_bands(per_size_winner: list, primary_axis: str, decision_key: str, extra: dict) -> list:
    """Collapse consecutive equal-winner sizes into ``<axis>_max`` region bands (last band is the catch-all)."""
    regions: list = []
    i = 0
    while i < len(per_size_winner):
        j = i
        while j + 1 < len(per_size_winner) and per_size_winner[j + 1][1] == per_size_winner[i][1]:
            j += 1
        band_max = per_size_winner[j][0]
        is_last = j == len(per_size_winner) - 1
        worst_diff = max(d for _, _, d in per_size_winner[i : j + 1])
        # Axis values keep their own type: int() truncated a non-integer axis (density 0.25/0.5 both
        # became 0), so the kernel_tuning_cache matcher could not tell the measured cells apart and every
        # real value fell through to the catch-all entry.
        region = {f"{primary_axis}_max": None if is_last else _preserve_axis_value(band_max), decision_key: per_size_winner[i][1]}
        if np.isfinite(worst_diff):
            region["max_abs_diff"] = float(worst_diff)
        region.update(extra)
        regions.append(region)
        i = j + 1
    return regions


def _to_host(x: Any) -> Any:
    """Pull cupy arrays to host numpy (also inside a tuple / list / dict output); pass numpy / scalars through.
    ``dict.get`` must not be mistaken for cupy's ``.get()``."""
    if isinstance(x, dict):
        return {k: _to_host(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return _rebuild(x, [_to_host(v) for v in x])
    return x.get() if hasattr(x, "get") and not isinstance(x, np.ndarray) else x


def _rank_candidates(
    candidates: "dict[str, Callable]",
    *,
    repeats: int,
    synchronize_gpu: bool,
    ranking: str,
    drop_ratio: float = 0.0,
    drop_min_ms: float = 0.0,
) -> "dict[str, float]":
    """Time each already-equivalence-vetted candidate and return {name: ms}.

    ``drop_ratio`` > 0 (``"robust"`` ranking only): after the first rep, a candidate whose time is at least ``drop_ratio`` times the best one and at least
    ``drop_min_ms`` is not timed again - it cannot realistically win on later reps (its warmup already ran), and re-timing a call that takes seconds is
    what makes a sweep slow. Its first-rep time is reported.

    Two ranking modes:

    * ``"mean"`` (legacy) -- for each candidate run all ``repeats`` calls
      back-to-back and report the MEAN per-call ms. SEQUENTIAL per candidate: one
      candidate finishes all its reps before the next starts. This is fine on a
      QUIET device, but on a CONTENDED GPU (a concurrent process competing for the
      device) a candidate that happens to be measured during a contention SPIKE
      loses to one measured in a LULL -- the absolute timings interleave with the
      other process's kernels, so the sweep mis-ranks and can pin a SLOW config as
      "fastest". (Real incident: an MI-gate hist kernel proved 3.05x faster at 1024
      vs 128 threads in an isolated CUDA-event A/B, yet a contended mean-sweep
      picked 128 and the win never materialised -- ~1.28s left on the table.)

    * ``"robust"`` (default, contention-robust) -- for each rep, time ALL
      candidates back-to-back (INTERLEAVED), so within one rep every candidate sees
      the SAME contention weather. Then take, per candidate, the MIN over reps. min
      is the right estimator under contention because noise only ADDS time: the
      FASTEST observed call for a candidate approaches its true uncontended cost, so
      the candidate that is genuinely faster wins even while another process churns
      the GPU. On a quiet device min-of-interleaved-reps converges to the same pick
      as the legacy mean, so the ranking is unchanged where it was already correct.

    A per-candidate failure (exception) is recorded as ``inf`` (disqualified), never
    crashing the whole rank. Returns an empty dict if ``candidates`` is empty.
    """
    names = list(candidates)
    if not names:
        return {}
    reps = max(1, int(repeats))
    if ranking == "mean":
        return _rank_mean(candidates, names, reps, synchronize_gpu)
    return _rank_robust(candidates, names, reps, synchronize_gpu, drop_ratio, drop_min_ms)


def _rank_mean(candidates: "dict[str, Callable]", names: "list[str]", reps: int, synchronize_gpu: bool) -> "dict[str, float]":
    """Legacy sequential ranking: each candidate runs all reps back-to-back and reports its mean per-call ms."""
    out: dict[str, float] = {}
    for name in names:
        fn = candidates[name]
        try:
            t0 = timer()
            for _ in range(reps):
                fn()
            if synchronize_gpu:
                synchronize_gpu_if_available()
            out[name] = (timer() - t0) / reps * 1e3
        except Exception as exc:
            logger.warning("_rank_mean: candidate %r raised, scored as infinitely slow: %s: %s", name, type(exc).__name__, exc)  # audit-exempt: unthrottled_hot_loop_log -- one line per candidate of one ranking call; candidates are a short, caller-supplied list
            out[name] = float("inf")
    return out


def _rank_robust(
    candidates: "dict[str, Callable]",
    names: "list[str]",
    reps: int,
    synchronize_gpu: bool,
    drop_ratio: float,
    drop_min_ms: float,
) -> "dict[str, float]":
    """Contention-robust ranking: interleave candidates within each rep and keep the per-candidate min over reps."""
    best: dict[str, float] = {name: float("inf") for name in names}
    live = list(names)
    for _rep in range(reps):
        for name in live:
            ms = _timed_ms(candidates[name], synchronize_gpu)
            if ms < best[name]:
                best[name] = ms
        if drop_ratio > 0.0 and _rep == 0 and len(live) > 1:
            live = _drop_slow_candidates(best, live, drop_ratio, drop_min_ms)
    return best


def _timed_ms(fn: "Callable", synchronize_gpu: bool) -> float:
    """Time one call in ms, returning inf if the call raises (disqualifies the candidate)."""
    try:
        t0 = timer()
        fn()
        if synchronize_gpu:
            synchronize_gpu_if_available()
        return (timer() - t0) * 1e3
    except Exception as exc:
        logger.warning("_timed_ms: timed call raised, candidate scored as infinitely slow: %s: %s", type(exc).__name__, exc)
        return float("inf")


def _drop_slow_candidates(best: "dict[str, float]", live: "list[str]", drop_ratio: float, drop_min_ms: float) -> "list[str]":
    """Keep only candidates not already slower than ``drop_ratio`` x the best and at least ``drop_min_ms``."""
    fastest = min(best.values())
    return [n for n in live if not (best[n] >= drop_ratio * fastest and best[n] >= drop_min_ms)]


def _gate_grid_variants(variants, names, args, ref, ref_out, ref_scale, equiv_atol, equiv_rtol, synchronize_gpu, verbose, label):
    """Warm up every variant (absorbing jit / cudagraph / alloc / transfer-plan) and keep those whose output matches the reference within tolerance.

    Returns ``(survivors {name: zero-arg callable}, diffs {name: max abs diff})``; a variant that raises or diverges is dropped (logged when ``verbose``)."""
    survivors: dict = {}
    diffs: dict = {}
    for name in names:
        fn = variants[name]
        try:
            fn(*args)  # warmup
            if synchronize_gpu:
                synchronize_gpu_if_available()
            diff = 0.0 if (name == ref or ref_out is None) else _max_abs_diff(ref_out, fn(*args))
            if name != ref and not (diff <= equiv_atol + equiv_rtol * ref_scale):
                if verbose:
                    logger.info("%s: %s DIVERGES (%.2e) -> skip", label, name, diff)
                continue
        except Exception as e:
            if verbose:
                logger.info("%s: %s failed warmup (%s) -> skip", label, name, e)
            continue
        diffs[name] = diff
        survivors[name] = lambda _fn=fn, _a=args: _fn(*_a)
    return survivors, diffs


class _DominanceTracker:
    """Remembers the winner (and the timings) of every settled grid cell and says which later cells a variant already dominates from below.

    On every axis with a smaller neighbour the same variant must (1) win by at least ``ratio`` over EVERY rival, (2) with the slowest rival already costing
    ``min_ms`` and (3) with its lead not shrinking over the last two steps of that axis (so a rival that is flat or catching up - the approach to a crossover -
    is never skipped past). Two measured points on an axis are needed to see a trend; a neighbour that was itself skipped carries its trend with it.

    Sets the dominance thresholds.

    Args:
        ratio: Required lead over every rival.
        min_ms: Rival cost below which skipping is not worth it.
    """

    def __init__(self, ratio: float, min_ms: float) -> None:
        self.ratio = ratio
        self.min_ms = min_ms
        self._cells: dict = {}  # (axis-index tuple, residency) -> (winner, {variant: ms}) when measured, (winner, None) when skipped

    def record(self, idx: tuple, res: str, winner: str, timings: "Optional[dict]") -> None:
        """Store the outcome of a cell (``timings`` is None for a skipped one)."""
        self._cells[(idx, res)] = (winner, timings)

    @staticmethod
    def _lead(timings: dict, winner: str) -> float:
        """How many times slower the closest rival of ``winner`` is (inf when every rival failed)."""
        rivals = [ms for name, ms in timings.items() if name != winner]
        return min(rivals) / timings[winner] if rivals else float("inf")

    def _step(self, idx: tuple, res: str, axis: int, back: int):
        """The stored outcome ``back`` steps below ``idx`` along ``axis`` (None when unknown)."""
        return self._cells.get(((*idx[:axis], idx[axis] - back, *idx[axis + 1 :]), res))

    def _axis_winner(self, idx: tuple, res: str, axis: int):
        """The variant dominating along one axis ('' when the axis offers no evidence, None when it blocks pruning)."""
        i = idx[axis]
        prev = self._step(idx, res, axis, 1)
        if prev is None:
            return None
        winner, timings = prev
        if timings is None:
            return winner
        finite = [ms for name, ms in timings.items() if name != winner and ms != float("inf")]
        if (max(finite) if finite else 0.0) < self.min_ms or self._lead(timings, winner) < self.ratio or i < 2:
            return None
        prev2 = self._step(idx, res, axis, 2)
        if prev2 is None:
            return None
        if prev2[1] is not None and (prev2[0] != winner or self._lead(prev2[1], winner) > self._lead(timings, winner) * 1.0001):
            return None
        return winner

    def dominated_winner(self, idx: tuple, res: str):
        """The variant that dominates the cell at ``idx`` from below on every axis that has a smaller neighbour, or None."""
        winner = None
        for axis, i in enumerate(idx):
            if i == 0:
                continue
            w = self._axis_winner(idx, res, axis)
            if w is None or winner not in (None, w):
                return None
            winner = w
        return winner


def _grid_default_to_device(args):
    """Move any numpy-array arguments to a CuPy device array, leaving other argument types unchanged."""
    import cupy as cp

    return tuple(cp.asarray(a) if isinstance(a, np.ndarray) else a for a in args)


@_dataclass
class _GridSweepCtx:
    """Shared state of one ``sweep_backend_grid`` call, passed to its per-cell helpers."""

    variants: dict
    names: list
    ref: str
    dim_names: list
    residencies: tuple
    mover: Callable
    make_inputs: Callable
    decision_key: str
    prune_dominated: bool
    prune_ratio: float
    prune_min_ms: float
    repeats: int
    equiv_atol: float
    equiv_rtol: float
    synchronize_gpu: bool
    ranking: str
    verbose: int
    max_combo: tuple
    tracker: _DominanceTracker
    regions: list = _field(default_factory=list)
    catchall: dict = _field(default_factory=dict)


def _grid_region(ctx: _GridSweepCtx, dims: dict, res: str, decision: str) -> dict:
    """Build one region dict for ``dims`` (tagged with its residency when several are swept) carrying ``decision``."""
    region: dict = {f"{d}_max": _preserve_axis_value(dims[d]) for d in ctx.dim_names}
    if len(ctx.residencies) > 1:
        region["location_eq"] = res
    region[ctx.decision_key] = decision
    return region


def _measure_grid_cell(ctx: _GridSweepCtx, args: tuple, dims: dict, res: str) -> Optional[tuple]:
    """Gate, time and rank the variants for one cell and residency; None when the reference variant raised."""
    try:
        ref_out = _to_host(ctx.variants[ctx.ref](*args))
        if ctx.synchronize_gpu:
            synchronize_gpu_if_available()
        ref_scale = _output_scale(ref_out) if ref_out is not None else 1.0  # see sweep_backend_crossover
    except Exception as exc:
        # Same reasoning as sweep_backend_crossover: no reference output means no
        # equivalence gate, and an ungated winner must never be emitted as tuned.
        logger.warning("grid %s res=%s: reference variant %r raised (%s) -> combination skipped", dims, res, ctx.ref, exc)
        return None
    best_name, best_ms, best_diff = None, float("inf"), 0.0
    # Pass 1: warm up + equivalence-gate every variant; a divergent-but-faster variant is a bug, never a winner, so it is dropped BEFORE timing.
    survivors, diffs = _gate_grid_variants(
        ctx.variants,
        ctx.names,
        args,
        ctx.ref,
        ref_out,
        ref_scale,
        ctx.equiv_atol,
        ctx.equiv_rtol,
        ctx.synchronize_gpu,
        ctx.verbose,
        f"grid {dims} res={res}",
    )
    # Pass 2: rank survivors under the chosen metric (robust=interleaved min over reps,
    # which is contention-robust; mean=legacy sequential per-candidate mean).
    timings = _rank_candidates(
        survivors,
        repeats=ctx.repeats,
        synchronize_gpu=ctx.synchronize_gpu,
        ranking=ctx.ranking,
        drop_ratio=ctx.prune_ratio if ctx.prune_dominated else 0.0,
        drop_min_ms=ctx.prune_min_ms,
    )
    for name in ctx.names:  # iterate in declared order so ties prefer the earlier (e.g. reference) variant
        if name not in timings:
            continue
        ms = timings[name]
        if ms < best_ms:
            best_name, best_ms, best_diff = name, ms, diffs[name]
    return best_name, best_ms, best_diff, timings


def _record_pruned_cell(ctx: _GridSweepCtx, idx: tuple, combo: tuple, dims: dict, res: str, winner: str) -> None:
    """Record a cell that was skipped as dominated, taking the dominating variant as its decision."""
    ctx.tracker.record(idx, res, winner, None)
    ctx.regions.append(_grid_region(ctx, dims, res, winner))
    if combo == ctx.max_combo:
        ctx.catchall[res] = winner
    if ctx.verbose:
        logger.info("grid %s res=%s -> %s (skipped: dominated in every smaller neighbour)", dims, res, winner)


def _record_measured_cell(ctx: _GridSweepCtx, idx: tuple, combo: tuple, dims: dict, res: str, measured: tuple) -> None:
    """Record a measured cell's winner, its region, and the catch-all candidate when it is the all-max corner."""
    best_name, best_ms, best_diff, timings = measured
    if best_name is not None:
        ctx.tracker.record(idx, res, best_name, dict(timings))
    region = _grid_region(ctx, dims, res, best_name or ctx.ref)
    if np.isfinite(best_diff):
        region["max_abs_diff"] = float(best_diff)
    ctx.regions.append(region)
    if combo == ctx.max_combo:
        ctx.catchall[res] = region[ctx.decision_key]
    if ctx.verbose:
        logger.info("grid %s res=%s -> %s (%.3f ms)", dims, res, best_name, best_ms)


def _sweep_grid_cell(ctx: _GridSweepCtx, idx: tuple, combo: tuple, dims: dict) -> None:
    """Sweep one grid cell across every residency, appending its regions to ``ctx.regions``."""
    host_args = None
    for res in ctx.residencies:
        skipped = ctx.tracker.dominated_winner(idx, res) if ctx.prune_dominated else None
        if skipped is not None:
            _record_pruned_cell(ctx, idx, combo, dims, res, skipped)
            continue
        if host_args is None:
            host_args = ctx.make_inputs(dims)
        try:
            args = ctx.mover(host_args) if res == "device" else host_args
        except Exception as e:
            if ctx.verbose:
                logger.info("grid %s res=%s: to_device failed (%s) -> skip residency", dims, res, e)
            continue
        measured = _measure_grid_cell(ctx, args, dims, res)
        if measured is not None:
            _record_measured_cell(ctx, idx, combo, dims, res, measured)


#: The data placement a ``sweep_backend_grid`` call must time, set by ``kernel_tuning.registry`` around a tuner that declares no placements itself: ``{"in": "host"|"device", "used": bool}``.
#: When set, the sweep places the inputs on that side (outside the timing), runs every variant on them (a variant that cannot take device arrays is run on host copies, so its time carries the
#: read-back, a pessimistic time and never an error) and reads every result back to the host (the output side of such scenarios is the host).
GRID_PLACEMENT: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("pyutilz_grid_placement", default=None)


def _tree_to_host(value: Any) -> Any:
    """``value`` with every device array replaced by its host copy (tuples, lists and dicts are walked)."""
    if isinstance(value, (tuple, list)):
        return _rebuild(value, [_tree_to_host(v) for v in value])
    if isinstance(value, dict):
        return {k: _tree_to_host(v) for k, v in value.items()}
    if hasattr(value, "__cuda_array_interface__") and hasattr(value, "get"):
        return value.get()
    return value


def _placed_variant(fn: Callable, on_device: bool) -> Callable:
    """``fn`` for a placed sweep: tried on the arrays as placed, on host copies when it cannot take them, its result on the host."""

    def _run(*args: Any) -> Any:
        """One timed call of the variant in the placement of the sweep."""
        if on_device:
            try:
                return _tree_to_host(fn(*args))
            except Exception:  # nosec B110 - a host-only variant: it pays the read-back, which is what it costs on data that lives on the device
                logger.debug("placed sweep: variant failed on device arrays, retrying on host copies", exc_info=True)
            return _tree_to_host(fn(*_tree_to_host(args)))
        return _tree_to_host(fn(*args))  # host-in: the inputs as the sweep made them (a module whose inputs are device arrays by construction keeps them)

    return _run


def sweep_backend_grid(
    variants: "dict[str, Callable]",
    axes: "dict[str, list]",
    make_inputs: "Callable[[dict], tuple]",
    *,
    reference: "Optional[str]" = None,
    residencies: "tuple" = ("host",),
    to_device: "Optional[Callable]" = None,
    repeats: int = 15,
    equiv_atol: float = 1e-6,
    equiv_rtol: float = 1e-6,
    synchronize_gpu: bool = True,
    decision_key: str = "backend_choice",
    ranking: str = "robust",
    prune_dominated: bool = True,
    prune_ratio: float = 3.0,
    prune_min_ms: float = 1000.0,
    verbose: int = 0,
) -> list:
    """Full-grid, residency-aware backend sweep -> kernel_tuning_cache regions.

    Benchmarks every Cartesian combination of ``axes`` (not a 1-D crossover --
    every cell is measured) and, when ``residencies=("host","device")``, both
    DRAM-resident and VRAM-resident inputs. Emits ONE region per
    ``(grid cell × residency)`` keyed on ``<dim>_max`` for every dim (plus
    ``location_eq`` when measuring residency) carrying the fastest EQUIVALENT
    backend. The multi-axis matcher then selects the smallest region bounding the
    live dims at dispatch, so the full N-D surface is honoured exactly.

    Residency model (real transfer cost, not assumed):
      * ``variants`` must accept inputs in EITHER memory and pay the matching
        transfer themselves -- a GPU variant ``cp.asarray``-es host input (H2D),
        a CPU variant ``cp.asnumpy``-es device input (D2H) -- so the timed
        interval includes the residency-dependent transfer.
      * For ``residency="device"`` the host inputs from ``make_inputs`` are moved
        to VRAM via ``to_device`` OUTSIDE the timed region (default: ``cp.asarray``
        each ndarray), so only compute + any per-variant transfer is timed.

    Args:
        variants: ``{name: fn}``; ``fn(*make_inputs(dims))``. First key (or
            ``reference``) defines correctness; divergent variants are dropped.
        axes: ``{dim: [values]}`` -- the full Cartesian grid to sweep.
        make_inputs: ``dims_dict -> args tuple`` of HOST (numpy) arrays.
        reference: name of the variant treated as correctness ground truth; defaults to the
            first key in ``variants`` when omitted.
        residencies: subset of ``("host", "device")``.
        to_device: ``args -> args`` mover to VRAM (default ``cp.asarray`` ndarrays).
        repeats: timed reps per variant per cell (a warmup pass precedes timing).
        equiv_atol: absolute tolerance for the reference-output equivalence check (see
            ``reference`` above).
        equiv_rtol: relative tolerance for the reference-output equivalence check.
        synchronize_gpu: sync the GPU before stopping each timer so async
            cupy/cuda kernels are timed at completion, not launch.
        decision_key: the dict key under which the winning variant's name is stored in
            each returned region (default ``"backend_choice"``).
        ranking: how the per-cell timings are aggregated to pick the winner.
            ``"robust"`` (default) interleaves candidates within each rep and takes
            the per-candidate MIN over reps -- contention-robust, so a concurrent GPU
            process can't mis-rank the sweep (min approaches the uncontended cost
            since noise only adds time). ``"mean"`` is the legacy sequential
            per-candidate mean (kept for A/B; correct only on a quiet device). See
            :func:`_rank_candidates`.
        prune_dominated: skip the cells a variant has been winning "single-handedly" on the way up.
            Axes are swept ascending, and a cell is NOT timed when every smaller neighbour (one step down
            on each axis) was won by the same variant with every rival at least ``prune_ratio`` times
            slower AND the slowest rival already costing ``prune_min_ms`` or more (or was itself skipped
            on that basis), with that lead not shrinking over the last two steps of the axis (a rival that is flat
            or catching up - the approach to a crossover - is never skipped past). The skipped cell takes the
            dominating variant as its decision. It saves the
            sweep's most expensive calls (a CPU kernel at the largest sizes can take minutes per call) where
            the answer is already settled. Skipped cells are not equivalence-gated (the smaller cells were).
            ``False`` measures every cell.
        prune_ratio: how many times slower every rival must be, in each smaller neighbour, to count as dominated. Within a measured cell the same ratio
            (with ``prune_min_ms``) stops re-timing a candidate that was that much slower than the best on its first timed call.
        prune_min_ms: a rival must cost at least this much (ms) in a neighbour before skipping is worth the lost measurement.
        verbose: 0 = silent; >0 increases logging detail of the sweep's progress.

    Returns:
        Region dicts ``[{"<dim>_max": int, ..., "location_eq": "host"|"device",
        decision_key: name, "max_abs_diff": float}, ...]`` -- one per cell ×
        residency.
    """
    import itertools

    if not variants or not axes:
        return []
    placement = GRID_PLACEMENT.get()
    if placement is not None:  # a placed sweep (see ``GRID_PLACEMENT``): one residency, the variants made placement-tolerant
        placement["used"] = True
        residencies = (placement["in"],)
        variants = {k: _placed_variant(v, placement["in"] == "device") for k, v in variants.items()}
    names = list(variants)
    ref = reference or names[0]
    dim_names = list(axes)
    # Sort each axis ascending so (a) the matcher's first-match scan hits the
    # tightest enclosing band first and (b) the all-max corner is well-defined
    # for the catch-all below.
    axes = {d: sorted(axes[d]) for d in dim_names}
    _max_combo = tuple(axes[d][-1] for d in dim_names)

    # Decision at the all-max corner per residency -> emitted as a catch-all
    # (all caps None) so inputs LARGER than the swept grid still resolve to the
    # largest-measured winner instead of falling through to None (the heuristic).
    ctx = _GridSweepCtx(
        variants=variants,
        names=names,
        ref=ref,
        dim_names=dim_names,
        residencies=residencies,
        mover=to_device or _grid_default_to_device,
        make_inputs=make_inputs,
        decision_key=decision_key,
        prune_dominated=prune_dominated,
        prune_ratio=prune_ratio,
        prune_min_ms=prune_min_ms,
        repeats=repeats,
        equiv_atol=equiv_atol,
        equiv_rtol=equiv_rtol,
        synchronize_gpu=synchronize_gpu,
        ranking=ranking,
        verbose=verbose,
        max_combo=_max_combo,
        tracker=_DominanceTracker(prune_ratio, prune_min_ms),
    )

    cells = itertools.product(*(range(len(axes[d])) for d in dim_names))
    for idx in tqdmu(list(cells), desc="grid sweep", leave=False):
        combo = tuple(axes[d][i] for d, i in zip(dim_names, idx))
        _sweep_grid_cell(ctx, idx, combo, dict(zip(dim_names, combo)))

    # Catch-all per residency: all caps None -> matches any input beyond the
    # grid, carrying the largest-cell winner. Appended LAST so the specific
    # per-cell bands match first (the matcher returns the first match in order).
    for res in residencies:
        if res not in ctx.catchall:
            continue
        region = {f"{d}_max": None for d in dim_names}
        if len(residencies) > 1:
            region["location_eq"] = res
        region[decision_key] = ctx.catchall[res]
        ctx.regions.append(region)
    return ctx.regions
