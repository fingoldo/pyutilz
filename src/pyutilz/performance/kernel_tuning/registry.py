"""Kernel tuner registry: TunerSpec + kernel_tuner() registration + discovery.

A tuner spec defines a hot kernel's variants, how to measure them, what hardware
it targets, and how to gate the decision. A consumer registers its spec with a
single ``kernel_tuner(...)`` call at module top. Discovery walks a CONSUMER-NAMED
package (only when explicitly invoked, never at import time) and collects all
specs for batch tuning via retune_all() or the CLI. The package to walk is a
required argument: this is a general-purpose library, so it has no business
defaulting to any one downstream project's name -- a wrong default failed by
logging an error about an unknown package and returning an empty registry.
"""
from __future__ import annotations

import importlib
import logging
import pkgutil
import sys
import time
from collections import OrderedDict
import inspect
import os
import math
import contextlib
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, Optional

from pyutilz.core._log_throttle import ONCE, log_throttle

from .cache import KernelTuningCache
from .code_versioning import compute_code_version
from .residency import DEFAULT_SCENARIO, IN_KEY, OPERANDS_KEY, OUT_KEY, normalize_scenarios, operands_residency, scenario_suffix

logger = logging.getLogger(__name__)

__all__ = [
    "TunerSpec",
    "kernel_tuner",
    "discover_tuners",
    "retune_all",
    "tune_spec",
    "get_registry",
]

# Global registry: kernel_name -> TunerSpec (kernel names are globally unique)
_REGISTRY: Dict[Any, Any] = {}


@dataclass
class TunerSpec:
    """Specification for one kernel variant, its tuning, and dispatch decision."""

    kernel_name: str
    """Globally-unique kernel name (e.g. 'dtw_dispatch', 'batch_pair_mi') -- the
    registry key and the kernel_tuning_cache key."""

    variant_fns: tuple
    """The reference (and any always-defined) kernel implementations, hashed by
    compute_code_version() so a kernel edit re-tunes. GPU variants that are only
    conditionally defined are covered by ``salt`` instead."""

    tuner: Callable[[], list]
    """Zero-arg callable returning a region list (the project's benchmark sweep).
    Called by get_or_tune() on a cache miss."""

    axes: dict[str, list[Any]]
    """Categorical/range axes for the region matcher. Keys map to axes in the
    cache regions (e.g. {'ndim_eq': [2, 3], 'n_max': [100, 1000, 10000]})."""

    fallback: Any
    """Fallback decision if tuning fails or is skipped (e.g. the numpy variant,
    or a constant threshold)."""

    extra_fns: tuple = ()
    """Env-toggle kernels, shared helpers, or module constants that affect
    the variant but have no Python source (e.g. a function that switches kernel
    at runtime based on an env var). Passed to compute_code_version() alongside
    variant_fns."""

    salt: int = 0
    """Integer salt for semantic dependencies the source can't see (module
    constants, env toggles, refactored-but-equivalent logic). Bumped by the
    developer when the fallback behavior changes in a way that invalidates old
    tunings."""

    env_key: Optional[str] = None
    """Environment variable key for a one-shot override (e.g. 'MLFRAME_FE_BACKEND').
    The value selects the variant/decision directly, bypassing the cache."""

    equiv_tol: Optional[dict[str, float]] = None
    """Tolerance for numerical equivalence when comparing variants: ``{"max_abs_diff": x}``, the one metric
    that is checked. If set, conflicting regions are rejected + warned, never silently substituted."""

    gpu_capable: bool = False
    """Whether this kernel has GPU variants and residency matters. If True,
    the tuning sweep should discover and model H2D/D2H transfer costs via the
    residency scenarios declared in ``residencies`` (host/device in and out). CPU-only kernels leave this False."""

    cli_label: Optional[str] = None
    """Human-friendly name for the CLI (defaults to kernel_name). Used in
    ``mlframe-tune-kernels show <label>`` commands."""

    residencies: tuple = (DEFAULT_SCENARIO,)
    """The data placements this entry's callers can have, as ``(data_in_residency,
    data_out_residency)`` pairs over ``("host", "device")``. The sweep runs once per declared
    pair (each pair is its own cache entry, ``<kernel_name>__<in>_<out>``; host-in / host-out
    keeps the plain ``kernel_name``), and ``choose`` picks the entry from the
    ``data_in_residency`` / ``data_out_residency`` keys (or from ``operands=``). A tuner
    declared with more than one pair is called as ``tuner(data_in_residency=..., data_out_residency=...)``
    and must time the backends with the data placed that way; a single-pair tuner stays zero-arg."""

    sweep_at_fit: bool = True
    """Whether ``choose`` may start the background sweep on a cache miss. ``False`` makes ``choose`` a pure read of the stored tuning (the fallback answers on a miss): the entry is measured only
    by the offline sweep (``retune_all``, the ``mlframe-tune-kernels`` CLI). For host-versus-host routes, whose crossover is the thing measured, a sweep running beside the caller's own
    threads would bias it."""

    _choice_cache: "OrderedDict[tuple, str]" = field(default_factory=OrderedDict, init=False, repr=False, compare=False)
    # Unsettled answers (no tuned regions yet, or a read-only miss), each with the monotonic time it was resolved: reused for ``_PENDING_TTL_S`` so a kernel called once per column
    # does not go back to the cache on every call (1000 calls of an untuned kernel were 9.4 thread-seconds of lock waits in one fit), and re-resolved after it so a landed sweep is seen.
    _pending_cache: "Dict[tuple, tuple]" = field(default_factory=dict, init=False, repr=False, compare=False)
    """Per-spec memo of choose() results, keyed by sorted dims (the dispatch is hot). Bounded LRU
    (see ``_CHOICE_CACHE_MAX_SIZE``) -- regression fix (2026-07-21 audit round 2, LOW): this used
    to be a plain unbounded dict, so a long-running service seeing a continuous stream of
    distinct (n_samples, n_features, ...) dims combinations grew one permanent entry per
    combination for the life of the process."""

    _memo_epoch: list = field(default_factory=list, init=False, repr=False, compare=False)
    """The cache's write count at which ``_choice_cache`` was filled."""

    _CHOICE_CACHE_MAX_SIZE = 1024
    """Class-level cap for ``_choice_cache`` (not a dataclass field: no per-instance override
    needed). Its only purpose is to skip the ``get_or_tune`` region-match lookup on the hot
    path, not to remember every distinct input forever."""

    def code_version(self) -> Optional[str]:
        """code_version over variant_fns + extra_fns + salt (memoized in
        compute_code_version). None if code-versioning is unavailable."""
        from .code_versioning import compute_code_version

        try:
            return compute_code_version(*self.variant_fns, extra_fns=self.extra_fns, salt=self.salt)
        except Exception as e:
            logger.warning("%s code_version() unavailable: %s", self.kernel_name, e)
            return None

    def _fallback_choice(self, dims: dict) -> str:
        """Resolve the fallback to a backend_choice string. ``fallback`` may be a
        callable (dims -> str/dict, the dynamic heuristic), a {'backend_choice': X}
        dict, or a bare string."""
        fb = self.fallback(**dims) if callable(self.fallback) else self.fallback
        if isinstance(fb, dict):
            return str(fb.get("backend_choice", ""))
        return str(fb)

    def scenario_for(self, residency_in: str = "host", residency_out: str = "host") -> tuple:
        """The declared scenario that serves a caller in ``(residency_in, residency_out)``: that pair when declared, else the first declared one (an entry that declares only
        device-in / device-out serves every caller with its resident verdict; one that declares only the default serves every caller with the host-in / host-out verdict)."""
        declared = normalize_scenarios(self.residencies)
        want = (str(residency_in), str(residency_out))
        return want if want in declared else declared[0]

    def scenario_specs(self) -> list:
        """One spec per declared scenario, each with its own cache name (``kernel_name`` plus the scenario suffix) and a tuner bound to the scenario; the spec itself when only
        the default scenario is declared. Memoized: ``choose``'s per-spec decision memo lives on these objects."""
        declared = normalize_scenarios(self.residencies)
        if declared == (DEFAULT_SCENARIO,):
            return [self]
        memo = self.__dict__.get("_scenario_specs")
        if memo is None:
            # built whole, then published by one setdefault: filling a shared dict in place let another thread see it non-empty and read a scenario not yet inserted (KeyError ('device',
            # 'host') from a dispatcher called from a thread pool). Two threads that both build keep the first published dict, so the decision memos stay on one set of objects.
            built = {}
            for sc in declared:
                suffix = scenario_suffix(sc)
                built[sc] = replace(
                    self,
                    kernel_name=self.kernel_name + suffix,
                    tuner=_bind_scenario(self.tuner, sc),
                    cli_label=(self.cli_label or self.kernel_name) + suffix,
                    residencies=(sc,),
                )
            memo = self.__dict__.setdefault("_scenario_specs", built)
        return [memo[sc] for sc in declared]

    def choose(self, **dims) -> str:
        """Backend decision for these dims in the caller's data placement.

        The placement is read from the dims: ``data_in_residency`` / ``data_out_residency`` (``"host"`` or ``"device"``; the output side defaults to host), or ``operands=(...)``
        from which the input side is detected (``operands_residency``). The keys are consumed here: the fallback and the cache see the remaining dims only. A caller that says
        nothing is host-in / host-out. The scenario entry that serves the placement answers (see :meth:`scenario_for`); a spec with one declared scenario ignores the keys."""
        res_in = dims.pop(IN_KEY, None)
        res_out = dims.pop(OUT_KEY, None)
        operands = dims.pop(OPERANDS_KEY, None)
        if res_in is None and operands is not None:
            res_in = operands_residency(operands)
        scenario = self.scenario_for(res_in or "host", res_out or "host")
        specs = self.scenario_specs()
        target = specs[0] if len(specs) == 1 else next(s for s in specs if tuple(s.residencies[0]) == scenario)
        choice: str = target._choose_plain(dims)
        return choice

    def _choose_plain(self, dims: dict) -> str:
        """Per-host backend decision for these dims -- the one-call dispatch that
        replaces a consumer's hand-written _backend_choice + _code_version. Routes
        env -> code-version-checked cache -> on-miss (locked, once-per-process)
        sweep -> fallback via get_or_tune, returns the backend_choice string,
        memoized per dims. The caller MUST still gate a GPU choice on live CUDA +
        per-op compatibility before routing to device."""
        forced = os.environ.get(self.env_key or "", "").strip()  # ahead of the memo, and for a read-only entry too
        if forced:
            return forced
        dims = dict(dims)
        key = tuple(sorted(dims.items()))
        settled = self._recall(key)
        if settled is not None:
            return settled
        pending = self._pending_cache.get(key)
        if pending is not None and pending[2] == _write_epoch() and time.monotonic() - pending[1] < _PENDING_TTL_S:
            return str(pending[0])
        fb = self._fallback_choice(dims)
        bc = fb
        tuned = False
        try:
            from .cache import KernelTuningCache

            cache = KernelTuningCache.load_or_create()
            if not self.sweep_at_fit:
                return self._read_only_choice(cache, dims, key, fb)
            result = cache.get_or_tune(
                self.kernel_name, dims=dims, tuner=self.tuner, axes=list(self.axes.keys()),
                fallback={"backend_choice": fb}, code_version=self.code_version(),
                env_key=self.env_key,
                equiv_tol=(self.equiv_tol or {}).get("max_abs_diff") if self.equiv_tol else None,
                async_sweep=True,  # FIT-TIME dispatch: never block the fit on the sweep; measure in the background
            )
            cand = result if isinstance(result, str) else str((result or {}).get("backend_choice", ""))
            if cand:
                bc = cand
            # The kernel is "tuned" once regions exist (the background sweep wrote them). Until then get_or_tune
            # returns the fallback; we must NOT memoize that, or every fit in this process would be pinned to the
            # fallback even after the async sweep lands.
            tuned = cache.has(self.kernel_name) and not cache.code_version_stale(self.kernel_name, self.code_version())
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            logger.debug("%s choose() failed: %s", self.kernel_name, e)
        except Exception as e:
            logger.warning("%s choose() failed with unexpected %s: %s", self.kernel_name, type(e).__name__, e)
        # Memoize only a settled (tuned) decision. While the async sweep is pending, re-resolve each call (a cheap
        # in-memory lookup) so the measured backend is picked up the moment the background sweep finishes.
        if tuned:
            self._settle(key, bc)
            self._pending_cache.pop(key, None)
        else:
            self._remember_pending(key, bc)
        return bc

    def _remember_pending(self, key: tuple, choice: str) -> None:
        """Keep an unsettled answer for ``_PENDING_TTL_S`` (bounded like the settled memo)."""
        if len(self._pending_cache) >= self._CHOICE_CACHE_MAX_SIZE:
            self._pending_cache.clear()
        self._pending_cache[key] = (choice, time.monotonic(), _write_epoch())

    def _read_only_choice(self, cache: Any, dims: dict, key: tuple, fallback: str) -> str:
        """The decision of an entry with ``sweep_at_fit=False``: the stored region that matches ``dims`` when the stored tuning is current, else ``fallback``. Starts no sweep.

        A settled answer is memoized like ``choose`` does; a miss is not, so the measurement written later by the offline sweep is picked up by the next call."""
        if cache.code_version_stale(self.kernel_name, self.code_version()):
            self._remember_pending(key, fallback)
            return fallback
        hit = cache.lookup(self.kernel_name, **dims)
        cand = hit if isinstance(hit, str) else str((hit or {}).get("backend_choice", ""))
        if not cand:
            self._remember_pending(key, fallback)
            return fallback
        self._settle(key, cand)
        return cand

    def _recall(self, key: tuple) -> Optional[str]:
        """The settled decision for ``key``, or None. A retune or an eviction in this process drops them all: they may be old."""
        epoch = _write_epoch()
        if self._memo_epoch != [epoch]:
            self._choice_cache.clear()
            self._memo_epoch[:] = [epoch]
        settled = self._choice_cache.get(key)
        if settled is not None:
            with contextlib.suppress(KeyError):  # another thread may evict it meanwhile
                self._choice_cache.move_to_end(key)
        return settled

    def _settle(self, key: tuple, choice: str) -> None:
        """Memoize a settled decision, evicting the least recently used one when the memo is full."""
        if len(self._choice_cache) >= self._CHOICE_CACHE_MAX_SIZE:
            with contextlib.suppress(KeyError):  # emptied by another thread
                self._choice_cache.popitem(last=False)
        self._choice_cache[key] = choice


#: Seconds an unsettled backend answer is reused before the cache is asked again (sooner when a tuning is written or evicted in this process).
_PENDING_TTL_S = 1.0


def _write_epoch() -> int:
    """The cache's count of tuning writes and evictions in this process."""
    from .cache.cache_class import WRITE_EPOCH

    return WRITE_EPOCH[0]


def _bind_scenario(tuner: Callable[..., list], scenario: tuple) -> Callable[[], list]:
    """A zero-arg tuner that runs ``tuner`` for one residency scenario: the sweep callable receives ``data_in_residency`` / ``data_out_residency`` and times the backends with the
    data placed that way."""

    def _tune_scenario() -> list:
        """Run the entry's sweep for this scenario's data placement."""
        return tuner(**{IN_KEY: scenario[0], OUT_KEY: scenario[1]})

    return _tune_scenario


#: the placements a grid sweep without placements of its own is timed in: host arrays, and device-resident arrays read back on the host.
_GRID_PLACEMENTS = (("host", "host"), ("device", "host"))


def _placed_grid_tuner(tuner: Callable[[], list]) -> Callable[..., list]:
    """``tuner`` (a zero-arg ``sweep_backend_grid`` runner) as a tuner of data placements: ``pyutilz.dev.benchmarking.GRID_PLACEMENT`` tells the grid sweep inside it where to put the inputs."""

    def _placed(data_in_residency: str = "host", **_output_side: str) -> list:
        """Run the sweep for the input placement (the output side of a placed grid sweep is the host, so the ``data_out_residency`` the scenario passes is not read)."""
        from pyutilz.dev.benchmarking import GRID_PLACEMENT

        state = {"in": str(data_in_residency), "used": False}
        token = GRID_PLACEMENT.set(state)
        try:
            return tuner()
        finally:
            GRID_PLACEMENT.reset(token)
            if not state["used"]:
                logger.debug("kernel_tuner: the tuner %r ran no sweep_backend_grid, so its %s-input scenario is its host sweep", getattr(tuner, "__name__", tuner), data_in_residency)

    _placed.residencies = _GRID_PLACEMENTS  # type: ignore[attr-defined]
    _placed.__name__ = getattr(tuner, "__name__", "placed_tuner")
    return _placed


def _wants_grid_placements(kwargs: dict) -> bool:
    """Whether a GPU-capable entry with a zero-argument tuner and no placements declared gets the host / device-in scenarios for its grid sweep."""
    import importlib.util

    tuner = kwargs.get("tuner")
    if not (kwargs.get("gpu_capable") and callable(tuner)) or getattr(tuner, "residencies", None):
        return False
    try:
        if inspect.signature(tuner).parameters:
            return False
    except (TypeError, ValueError) as exc:
        logger.warning("kernel_tuner: the signature of the tuner %r cannot be inspected (%s: %s), so no host / device-in placements are declared for it", getattr(tuner, "__name__", tuner), type(exc).__name__, exc)
        return False
    return importlib.util.find_spec("cupy") is not None


def _defining_module(spec: "TunerSpec") -> str:
    """The module of the first variant of ``spec`` (of its tuner when it lists none)."""
    functions = tuple(spec.variant_fns) if spec.variant_fns else (spec.tuner,)
    return str(getattr(functions[0], "__module__", None))


def kernel_tuner(**kwargs) -> "TunerSpec":
    """Build + register a TunerSpec. Call it directly at a consumer module's
    top level (pyutilz is a hard dependency, so no defensive try/except is
    needed)::

        from pyutilz.performance.kernel_tuning.registry import kernel_tuner

        kernel_tuner(
            kernel_name="dtw_dispatch",
            variant_fns=(dtw_cpu,),          # reference body for code_version
            tuner=_run_dtw_sweep,
            axes={"n_cells": [10_000, 160_000, 2_560_000]},
            fallback={"backend_choice": "cpu"},
            gpu_capable=True,
            salt=1,
        )

    Registered under its (globally-unique) ``kernel_name``. Idempotent on
    re-registration. Returns the spec (handy for tests / introspection)."""
    if "residencies" not in kwargs:
        # a tuner that sweeps several data placements says which (``tuner.residencies``), so the entry is declared for them without every call site repeating it
        placements = getattr(kwargs.get("tuner"), "residencies", None)
        if placements:
            kwargs["residencies"] = placements
    if "residencies" not in kwargs and _wants_grid_placements(kwargs):
        kwargs["tuner"] = _placed_grid_tuner(kwargs["tuner"])
        kwargs["residencies"] = _GRID_PLACEMENTS
    unknown = sorted(set(kwargs.get("equiv_tol") or ()) - {"max_abs_diff"})
    if unknown:
        raise ValueError(f"kernel_tuner: equiv_tol checks max_abs_diff only, not {', '.join(unknown)}")
    spec = TunerSpec(**kwargs)
    spec.residencies = normalize_scenarios(spec.residencies)
    if len(spec.residencies) > 1 and callable(spec.tuner):
        params = inspect.signature(spec.tuner).parameters
        if not (IN_KEY in params and OUT_KEY in params) and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            raise TypeError(f"kernel_tuner({spec.kernel_name!r}): an entry that declares several residency scenarios needs a tuner that accepts {IN_KEY} and {OUT_KEY}")
    if spec.kernel_name in _REGISTRY:
        # Re-registration is legitimate: a module re-import (importlib.reload, a test that drops + re-imports the
        # consumer subgraph, or two import paths reaching the same module) re-runs the decorator with an equivalent
        # spec. Overwrite -- it is the same kernel. Raising here would break every consumer imported after the
        # re-registration (e.g. the whole MRMR/RFECV path once the feature_selection.filters subgraph is re-imported).
        before, now = _defining_module(_REGISTRY[spec.kernel_name]), _defining_module(spec)
        if before != now:  # two kernels under one name share one cache entry, and each tunes over the other's
            logger.warning("kernel_tuner: %s is registered by %s and by %s; the later one replaces the earlier", spec.kernel_name, before, now)
        else:
            logger.debug("kernel_tuner: re-registering %s (module re-import); overwriting prior spec", spec.kernel_name)
    _REGISTRY[spec.kernel_name] = spec
    return spec


def get_registry() -> dict:
    """Return the global tuner registry: {kernel_name: TunerSpec}."""
    return dict(_REGISTRY)


#: Subpackages the discovery leaves alone: benchmark scripts run their work when imported (they are started as files), and none of them registers a tuner of the library.
_NOT_DISCOVERED = frozenset({"_benchmarks", "benchmarks"})


def _library_modules(path: Any, prefix: str) -> Iterator[str]:
    """Dotted names of the modules under ``path``, packages before their contents, without the subpackages ``_NOT_DISCOVERED`` (``pkgutil.walk_packages`` cannot skip a subtree: it imports
    every package it meets and descends into it)."""
    for info in pkgutil.iter_modules(path, prefix):
        if info.name.rpartition(".")[2] in _NOT_DISCOVERED:
            continue
        yield info.name
        if info.ispkg:
            module = sys.modules.get(info.name)  # imported by the caller as it took the name; absent when that import failed
            if module is not None and hasattr(module, "__path__"):
                yield from _library_modules(module.__path__, f"{info.name}.")


def discover_tuners(package: str, warn_on_import_fail: bool = True) -> dict:
    """Import every module under ``package`` so each module-level
    ``kernel_tuner(...)`` call fires, then return the accumulated registry.

    Registration happens at module import. We do NOT clear the registry first:
    Python caches imported modules, so re-importing an already-imported module
    does NOT re-run its top-level ``kernel_tuner(...)`` -- clearing would
    therefore wipe specs we can never re-register in the same process, leaving
    ``retune_all`` with an empty/partial registry. Accumulation is safe: each
    module registers exactly once per process (import cache), and the
    duplicate-name guard in ``kernel_tuner`` surfaces genuine collisions.

    Import failures are logged at WARNING (not swallowed) and skipped so one
    broken module never stops the walk. Subpackages named ``_benchmarks`` or
    ``benchmarks`` are not imported: their scripts run at import. Returns
    ``{kernel_name: TunerSpec}``.
    """
    # Resolve the package module. On failure the existing registry still stands
    # (we never cleared it), so return that rather than a misleading empty dict.
    try:
        pkg = importlib.import_module(package)
    except ImportError as e:
        logger.error("Failed to import package %r: %s", package, e)
        return dict(_REGISTRY)

    pkg_path = pkg.__path__ if hasattr(pkg, "__path__") else []
    collected = 0

    for modname in _library_modules(pkg_path, f"{package}."):
        try:
            importlib.import_module(modname)
            collected += 1
        except Exception as e:  # noqa: PERF203 -- per-iteration fault isolation is intentional (one broken module shouldn't stop the walk)
            if warn_on_import_fail:
                logger.warning("Failed to import %r: %s", modname, e)  # audit-exempt: unthrottled_hot_loop_log -- one warning per broken tuner module, bounded by the module count
            # Continue; don't let one broken module stop the walk.

    logger.debug("Discovered %s tuner specs from %s modules", len(_REGISTRY), collected)
    return dict(_REGISTRY)


def retune_all(
    package: str,
    force: bool = False,
    idle_wait_tries: int = 5,
    idle_wait_sec: float = 0.5,
    hooks: Optional[Any] = None,
    skip_existing: bool = True,
) -> dict:
    """Orchestrate tuning of all discovered specs: multi-GPU grouping, retry.

    Algorithm:
    1. discover_tuners() to populate the registry.
    2. Group GPU devices by unique model (name + compute capability).
       Identical GPUs on the same machine share one fingerprint file.
    3. For each (TunerSpec, GPU-model group):
       - Find the least-loaded device in that group (via GPUtil.load).
       - Idle-wait: sleep(idle_wait_sec) × idle_wait_tries if GPU busy.
       - Call get_or_tune(..., once_per_process=False, force=force, hooks=hooks)
         with the device selected, and compute_code_version() from the spec's
         variant_fns + extra_fns + salt.
       - Persist under that model's hw_fingerprint.
    4. CPU-only specs (gpu_capable=False) run once (no multi-GPU grouping).

    Args:
        package: Top-level package to discover specs from, e.g. the caller's own
            project name. Required -- no default, see the module docstring.
        force: If True, re-tune even if cache hits. If False, respect cache.
        idle_wait_tries: Retry count if GPU load > 80%.
        idle_wait_sec: Sleep duration (seconds) between retries.
        hooks: Optional TuningHooks for progress/events.
        skip_existing: If True (default), SKIP sweeping any (kernel, hardware)
            whose CURRENT code_version already has a cached tuning -- re-running
            the benchmark does not redo finished work. False forces a full
            re-sweep of every spec (combine with ``force`` to also discard the
            existing tuning before measuring).

    Returns:
        {(gpu_model, kernel_name): n_regions_tuned, ...}, where ``gpu_model`` is "cpu" for a kernel without GPU variants.

    Side effects:
        - Calls discover_tuners (repopulates registry WITHOUT clearing it first --
          see discover_tuners's own docstring for why).
        - Updates cache files under the host's hw_fingerprint.
    """
    from tqdm import tqdm

    specs = discover_tuners(package=package)

    if not specs:
        logger.info("No tuner specs discovered in %r", package)
        return {}

    # Group GPU devices by unique model (name + compute capability).
    # _group_gpus_by_model imports GPUtil; if unavailable, it raises ImportError
    # which we catch here to skip GPU specs (CPU specs still run).
    try:
        gpu_groups = _group_gpus_by_model()
    except ImportError as exc:
        logger.warning('GPUtil not available (%s); skipping multi-GPU grouping. Install with: pip install "pyutilz[system]"', exc)
        gpu_groups = {}

    results = {}  # {(model, kernel_name): n_regions} -- keyed per (model, kernel), NOT clobbered

    # CPU-only specs: run once.
    cpu_specs = [(sc.kernel_name, sc) for s in specs.values() if not s.gpu_capable for sc in s.scenario_specs()]
    for kernel_name, spec in tqdm(cpu_specs, desc="Tuning CPU specs", leave=False):
        code_version = compute_code_version(*spec.variant_fns, extra_fns=spec.extra_fns, salt=spec.salt)
        results[("cpu", kernel_name)] = _run_spec_tuning(
            KernelTuningCache(), spec, code_version, device_id=None, force=force, hooks=hooks,
            skip_existing=skip_existing,
        )

    # GPU-capable specs: tune once per unique GPU model, on its least-loaded device.
    # NOTE (known limitation): the cache persists under cache_path()'s hw_fingerprint,
    # which is computed for the LIVE default device. On a host with DIFFERENT GPU
    # models this writes every model's tuning under device-0's fingerprint -- correct
    # for single-GPU and identical-multi-GPU hosts (one fingerprint), but a
    # device-aware hw_fingerprint() is needed for mixed-model hosts (untestable here).
    gpu_specs = [(sc.kernel_name, sc) for s in specs.values() if s.gpu_capable for sc in s.scenario_specs()]
    for kernel_name, spec in tqdm(gpu_specs, desc="Tuning GPU specs", leave=False):
        for model_name, device_ids in gpu_groups.items():
            device_id = _pick_least_loaded_device(device_ids, idle_wait_tries, idle_wait_sec)
            if device_id is None:
                logger.warning("No available device for %s; skipping %s", model_name, kernel_name)  # audit-exempt: unthrottled_hot_loop_log -- one warning per kernel on device exhaustion, bounded by the kernel count
                continue
            code_version = compute_code_version(*spec.variant_fns, extra_fns=spec.extra_fns, salt=spec.salt)
            results[(model_name, kernel_name)] = _run_spec_tuning(
                KernelTuningCache(), spec, code_version, device_id=device_id, force=force, hooks=hooks,
                skip_existing=skip_existing,
            )

    return results


def _gpu_compute_capability(device_id: int) -> tuple[int, int]:
    """``(major, minor)`` CUDA compute capability of ``device_id``, or ``(0, 0)`` when it cannot be determined.

    ``GPUtil.GPU`` has no compute-capability attribute (it only reports name, load, memory and driver), so the capability comes from CUDA itself: cupy first (an
    attribute query that does not change the current device), then numba through :func:`pyutilz.system.system.get_gpu_cuda_capabilities`.
    """
    try:
        import cupy as cp

        digits = str(cp.cuda.Device(int(device_id)).compute_capability)  # "61" for 6.1, "100" for 10.0: the minor version is always the last digit
        return int(digits[:-1] or 0), int(digits[-1])
    except Exception as exc:  # cupy absent or the device query failed: try the numba route
        logger.debug("cupy compute-capability query for device %s failed (%s: %s); trying numba", device_id, type(exc).__name__, exc)
    try:
        from pyutilz.system.system import get_gpu_cuda_capabilities

        caps = get_gpu_cuda_capabilities(device_id=int(device_id)) or {}
        return int(caps.get("COMPUTE_CAPABILITY_MAJOR", 0)), int(caps.get("COMPUTE_CAPABILITY_MINOR", 0))
    except Exception as exc:
        logger.debug("numba compute-capability query for device %s failed (%s: %s)", device_id, type(exc).__name__, exc)
        return 0, 0


def _cuda_gpus() -> list:
    """``(CUDA ordinal, GPUtil entry)`` of every visible GPU: GPUtil numbers them as nvidia-smi does, which ``CUDA_VISIBLE_DEVICES`` does not change."""
    import GPUtil  # optional dep -> lazy

    from pyutilz.system.gpu_dispatch import _gputil_to_cuda_ids

    numbered = _gputil_to_cuda_ids([{"id": g.id, "uuid": getattr(g, "uuid", None), "gpu": g} for g in GPUtil.getGPUs()])
    return [(entry["id"], entry["gpu"]) for entry in numbered]


def _known_load(load: float) -> float:
    """``load``, or 0 for a card that does not report it (NaN)."""
    if not math.isnan(load):
        return load
    if log_throttle("kernel_tuning:unknown_load", ONCE):
        logger.warning("a GPU does not report its utilization; it is taken as free")
    return 0.0


def _group_gpus_by_model() -> dict[str, list[int]]:
    """Group GPUs by unique model (name + compute capability).

    Returns: {model_name: [device_ids], ...}
    """
    groups: Dict[Any, Any] = {}
    for device_id, gpu in _cuda_gpus():
        major, minor = _gpu_compute_capability(device_id)
        name = "_".join((gpu.name or "").split()) or "unknown"  # GPUtil gives some cards no name
        groups.setdefault(f"{name}_{major}{minor}", []).append(device_id)
    return groups


def _pick_least_loaded_device(device_ids: list[int], idle_wait_tries: int, idle_wait_sec: float) -> Optional[int]:
    """Pick the least-loaded GPU from a list, with idle-wait retry.

    If all devices are busy (load > 80%) after idle_wait_tries, return None.
    """
    for attempt in range(idle_wait_tries):
        gpus = {device_id: _known_load(g.load) for device_id, g in _cuda_gpus() if device_id in device_ids}
        available = [d for d, load in gpus.items() if load <= 0.8]
        if available:
            return min(available, key=lambda d: gpus[d])  # type: ignore[no-any-return]  # Least loaded; untyped upstream source, return value verified correct at runtime
        if attempt < idle_wait_tries - 1:
            time.sleep(idle_wait_sec)
    return None


def tune_spec(spec: TunerSpec, *, force: bool = True, device_id: Optional[int] = None, hooks: Optional[Any] = None, skip_existing: bool = True) -> int:
    """Tune a single registered spec (compute its code_version, run the sweep,
    persist) and return the number of regions now cached. The public single-spec
    entry point -- e.g. ``mlframe-tune-kernels refresh <kernel>``; ``retune_all``
    batches this across every spec + GPU model.

    ``skip_existing`` (default True): if the kernel's CURRENT code_version is
    already cached, skip the sweep and return the existing region count -- so a
    re-run of an offline benchmark doesn't redo finished work. ``force=True``
    overrides skip_existing (it evicts then re-sweeps unconditionally)."""
    code_version = compute_code_version(*spec.variant_fns, extra_fns=spec.extra_fns, salt=spec.salt)
    return sum(
        _run_spec_tuning(KernelTuningCache(), sc, code_version, device_id=device_id, force=force, hooks=hooks, skip_existing=skip_existing) for sc in spec.scenario_specs()
    )


def _run_spec_tuning(cache, spec: TunerSpec, code_version: str, device_id: Optional[int], force: bool, hooks: Optional[Any], skip_existing: bool = True) -> int:
    """Tune one spec via get_or_tune; return the number of regions now cached.

    ``force`` re-runs the sweep on a cache hit; the stored tuning stays until the new one replaces it. A GPU spec
    runs inside ``cp.cuda.Device(device_id)`` so the sweep measures on the chosen
    device; if cupy is unavailable the spec is SKIPPED (running a GPU sweep on the
    default/CPU path would measure garbage -- B10), not silently mis-measured.
    CPU specs (device_id None) run as-is. Idle-wait is handled upstream by
    ``_pick_least_loaded_device`` -- not a concern here.

    ``skip_existing`` (default True): if the kernel's CURRENT code_version is
    already tuned, skip the (expensive) sweep entirely and just return the
    cached region count. ``force`` takes precedence (always re-sweeps)."""
    # equiv_tol on the spec is a {metric: tol} dict; the cache gate takes the
    # max-abs-diff float (surfaces + rejects divergent regions, never masks).
    tol = spec.equiv_tol.get("max_abs_diff") if spec.equiv_tol else None

    if skip_existing and not force:
        # Already tuned at the live code_version on this hardware -> nothing to do.
        if cache.has(spec.kernel_name) and not cache.code_version_stale(spec.kernel_name, code_version):
            logger.debug("skip_existing: %s already tuned at code_version %s; skipping sweep", spec.kernel_name, code_version)
            return len(cache.get_regions(spec.kernel_name) or [])

    def _tune():
        """Run the (synchronous, persisting) tuning sweep. A stored tuning is replaced only when the sweep has measured something."""
        # dims={} just drives the tuner + persist; the return is ignored (we
        # count persisted regions). equiv_tol is threaded so a divergent region
        # is rejected at update even on this forced sweep. fallback=None: the
        # spec's own fallback is a callable OF the dims (n_samples, ...), which this
        # dims-less offline call cannot supply - and nothing here uses its value -
        # so an empty sweep must return, not raise TypeError from fallback().
        cache.get_or_tune(
            spec.kernel_name, dims={}, tuner=spec.tuner, axes=list(spec.axes.keys()),
            fallback=None, env_key=None, code_version=code_version,  # a debugging override must not stop an offline measurement
            force_sweep=force or not skip_existing,
            salt=spec.salt, equiv_tol=tol, hooks=hooks, once_per_process=False,
            async_sweep=False,  # offline tuning must run the sweep SYNCHRONOUSLY and wait for/persist the result
        )

    if device_id is not None:
        try:
            import cupy as cp
        except ImportError:
            logger.warning("cupy unavailable -> skipping GPU spec %s (won't mis-measure on CPU)", spec.kernel_name)
            return 0
        with cp.cuda.Device(device_id):
            _tune()
    else:
        _tune()

    return len(cache.get_regions(spec.kernel_name) or [])
