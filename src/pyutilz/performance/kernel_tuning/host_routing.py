"""Measured choice between host implementations of one operation (a parallel njit pass versus a BLAS / numpy form, a serial versus a parallel kernel).

A module constant that says "above this size use the other form" was measured on one machine. The crossover depends on the core count, the SMT layout (``prange`` runs one thread per logical CPU, BLAS
libraries often one per physical core), the BLAS build and the cache sizes, and both forms return the same values, so a wrong route on another machine costs time and signals nothing.
:func:`host_route` registers the two (or more) host forms with the kernel-tuning cache, sweeps them per size cell on the machine, and answers :meth:`HostRoute.choose` from the measurement; until the
measurement exists, or when it fails, the caller's ``fallback`` (the old constant rule) decides.

The sweep is the grid sweep of :func:`pyutilz.dev.benchmarking.sweep_backend_grid` with host-only variants, so every form is timed on the same inputs and a form whose output differs from the
reference's beyond the tolerances is dropped from the cell. The measurement is made by the offline sweep only (``retune_all``, the tuning CLI): ``choose`` never starts a sweep beside the caller's own threads, which would bias the crossover being measured. The cache entry is keyed by the machine fingerprint and by the code of the forms; this module adds the logical and physical CPU counts and
the configured thread limits (numba, ``OMP_NUM_THREADS`` and the like) to the salt, so a change of those or of the SMT setting re-tunes. The libraries that happen to be loaded are no part of it: they
depend on what was imported first, and the tuning CLI and the application would get different keys. The salt is computed once, when the route is registered.
"""

from __future__ import annotations

import logging
import os
import threading
import zlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from .registry import TunerSpec, kernel_tuner

logger = logging.getLogger(__name__)

__all__ = ["HostRoute", "host_route", "host_signature", "signature_salt"]


_CONTROLLER_LOCK = threading.Lock()
_CONTROLLER: "list[Any]" = [None, -1]  # the threadpoolctl controller, and the count of loaded extension modules it was built at


def _extension_module_count() -> int:
    """The number of imported extension modules (a ``.pyd`` / ``.so`` file): a BLAS or OpenMP library is loaded with one, so a new library comes with a new count."""
    import sys

    return sum(1 for m in list(sys.modules.values()) if str(getattr(m, "__file__", None) or "").endswith((".pyd", ".so")))


def _threadpool_controller() -> Any:
    """A ``threadpoolctl.ThreadpoolController`` of the libraries loaded now. Building one enumerates every loaded library (50 to 110 ms on Windows, once per routed module import before), so it is
    kept and rebuilt only when an extension module was imported since; its ``info()`` reads the live thread counts (20 us), so a changed pool size is still seen."""
    from threadpoolctl import ThreadpoolController

    count = _extension_module_count()
    with _CONTROLLER_LOCK:
        if _CONTROLLER[0] is None or _CONTROLLER[1] != count:
            _CONTROLLER[0], _CONTROLLER[1] = ThreadpoolController(), count
        return _CONTROLLER[0]


def host_signature() -> "dict[str, Any]":
    """The facts of this machine the crossover of two host forms depends on: logical and physical CPU counts, and the thread count of every BLAS / OpenMP library loaded.

    A fact that cannot be read is ``None`` (or an empty list), never an error: the signature only feeds the salt of the cache entry."""
    logical = os.cpu_count()
    physical: "Optional[int]" = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except Exception as exc:  # psutil missing or failing: the logical count alone keys the entry
        logger.debug("host_signature: physical core count unavailable (%s: %s)", type(exc).__name__, exc)
    libraries: "list[tuple[str, str, int]]" = []
    try:
        libraries = sorted((str(i.get("user_api")), str(i.get("internal_api")), int(i.get("num_threads", 0))) for i in _threadpool_controller().info())
    except Exception as exc:  # threadpoolctl missing or failing: the BLAS pool is then not in the key
        logger.debug("host_signature: BLAS thread pools unavailable (%s: %s)", type(exc).__name__, exc)
    return {"logical": logical, "physical": physical, "libraries": libraries}


#: The variables by which the thread pools are sized before they start.
_THREAD_LIMIT_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def _thread_limits() -> "list[str]":
    """The configured thread limits, which do not depend on what has been imported."""
    return [f"{name}={os.environ.get(name, '').strip()}" for name in _THREAD_LIMIT_VARIABLES]


def signature_salt(salt: int = 0) -> int:
    """``salt`` combined with the host signature into one non-negative integer below ``2**31``: a different SMT layout or thread limit gives a different salt, so the stored choice is stale."""
    sig = host_signature()
    return zlib.crc32(repr((int(salt), sig["logical"], sig["physical"], _thread_limits())).encode("utf-8")) & 0x7FFFFFFF


_SEEN_MAX = 1024


class HostRoute:
    """The measured route of one operation: :meth:`choose` returns the name of the form to run for the size dims given.

    ``spec`` is the registered :class:`TunerSpec`. The route taken for a size is logged at debug level the first time it is seen (and again when it changes), so a slow form on another machine is
    visible in a profile run with logging."""

    def __init__(self, name: str, spec: TunerSpec, fallback: Callable[..., str], names: "Sequence[str]") -> None:
        self.name = name
        self.spec = spec
        self._fallback = fallback
        self._names = tuple(names)
        self._seen: "dict[tuple, str]" = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> "dict[str, Any]":
        """Everything but the lock and the log memo (a live lock cannot be pickled; the memo only throttles log lines)."""
        return {k: v for k, v in self.__dict__.items() if k not in ("_lock", "_seen")}

    def __setstate__(self, state: "dict[str, Any]") -> None:
        """Restore the saved fields with a fresh lock and an empty memo."""
        self.__dict__.update(state)
        self._seen = {}
        self._lock = threading.Lock()

    def _remember(self, key: tuple, value: str) -> bool:
        """Store ``value`` under ``key`` in the log memo; True when it differs from what was stored (the test and the write under one lock)."""
        with self._lock:
            if len(self._seen) >= _SEEN_MAX and key not in self._seen:
                self._seen.clear()  # a long-running service sees ever new sizes; the memo only throttles log lines
            changed = self._seen.get(key) != value
            self._seen[key] = value
        return changed

    def choose(self, **dims: Any) -> str:
        """The form to run for ``dims``: the measured one, else the fallback's. A failing lookup is logged (throttled to the first failure per size) and the fallback decides.

        An answer that names no registered form (a stale or foreign cache entry) is replaced by the fallback's."""
        key = tuple(sorted(dims.items()))
        try:
            answer = str(self.spec.choose(**dims))
            source = "measured"
        except Exception as exc:
            answer = ""
            source = "fallback"
            if self._remember(("failed", *key), "x"):
                logger.warning("host_route %s: the tuning lookup failed (%s: %s); the fallback decides", self.name, type(exc).__name__, exc)
        if answer not in self._names:
            answer = str(self._fallback(**dims))
            source = "fallback"
        if self._remember(key, answer):
            logger.debug("host_route %s: %s -> %s (%s)", self.name, dict(dims), answer, source)
        return answer


def host_route(
    name: str,
    variants: "Mapping[str, Callable[..., Any]]",
    axes: "Mapping[str, Sequence[Any]]",
    make_inputs: "Callable[[dict], tuple]",
    fallback: "Callable[..., str]",
    *,
    reference: "Optional[str]" = None,
    salt: int = 0,
    equiv_rtol: float = 1e-9,
    equiv_atol: "Optional[float]" = None,
    repeats: int = 5,
    prune_dominated: bool = True,
    extra_fns: "tuple[Callable[..., Any], ...]" = (),
) -> HostRoute:
    """Register the host forms ``variants`` (``{name: fn}``, each called as ``fn(*make_inputs(dims))``) under the cache name ``host_route_<name>`` and return their :class:`HostRoute`.

    Args:
        name: the operation's name; the kernel-tuning entry is ``host_route_<name>`` (unique across the process).
        variants: the forms to time, by name. Their source is hashed into the cache entry's code version, so an edit of a form re-tunes.
        axes: ``{dim: [values]}``, the size grid the sweep measures; ``choose`` is called with the same dim names.
        make_inputs: ``dims -> args`` that builds the host inputs of one grid cell.
        fallback: ``fallback(**dims) -> name``, the old threshold rule; read at call time, so a test or an operator changing a module constant takes effect.
        reference: the form that defines correctness (default: the first of ``variants``); a form that differs from it beyond ``equiv_rtol`` / ``equiv_atol`` is dropped from the cell.
        salt: bumped by hand for a change the sources do not show; combined here with the CPU layout and the BLAS thread pools (:func:`signature_salt`).
        equiv_rtol: relative tolerance of the agreement check.
        equiv_atol: absolute tolerance of the agreement check (default: ``equiv_rtol``).
        repeats: timed repetitions per form and cell.
        prune_dominated: skip the cells a form wins by a wide margin on the way up the grid (see ``sweep_backend_grid``).
        extra_fns: helpers the forms call, hashed with them into the code version.

    Returns:
        the :class:`HostRoute` bound to ``host_route_<name>``.
    """
    from pyutilz.dev.benchmarking import sweep_backend_grid

    forms = dict(variants)
    if len(forms) < 2:
        raise ValueError(f"host_route {name!r}: at least two forms are needed to choose between")
    ref = reference if reference is not None else next(iter(forms))
    if ref not in forms:
        raise ValueError(f"host_route {name!r}: the reference {ref!r} is not one of {sorted(forms)}")
    grid = {d: list(v) for d, v in axes.items()}
    atol = float(equiv_rtol if equiv_atol is None else equiv_atol)

    def _sweep() -> list:
        """Time the forms over the grid on this machine."""
        logger.info("host_route %s: sweeping %s over %s (%s)", name, sorted(forms), grid, host_signature())
        return list(
            sweep_backend_grid(
                forms,
                grid,
                make_inputs,
                reference=ref,
                residencies=("host",),
                repeats=int(repeats),
                equiv_atol=atol,
                equiv_rtol=float(equiv_rtol),
                prune_dominated=prune_dominated,
            )
        )

    spec = kernel_tuner(
        kernel_name=f"host_route_{name}",
        variant_fns=tuple(forms.values()),
        extra_fns=tuple(extra_fns),
        tuner=_sweep,
        axes=grid,
        fallback=fallback,
        gpu_capable=False,
        sweep_at_fit=False,
        salt=signature_salt(salt),
        cli_label=f"host_route_{name}",
    )
    return HostRoute(name, spec, fallback, tuple(forms))
