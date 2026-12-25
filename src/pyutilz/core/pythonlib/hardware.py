"""Runtime environment probing: Jupyter detection, CUDA availability, CPU instruction-set flags.

Split out of the historical flat ``pyutilz.core.pythonlib`` module; re-exported from the
package ``__init__`` to preserve the public import surface.
"""

import contextlib
import importlib
from typing import Optional

import os
from functools import lru_cache
from ._common import logger


def is_jupyter_notebook() -> bool:
    """Detects whether the code is currently running inside a Jupyter notebook/JupyterLab kernel."""
    try:
        from IPython import get_ipython

        ipython = get_ipython()
        if ipython is None:
            return False
        if "IPKernelApp" in ipython.config:  # Jupyter notebook or JupyterLab
            return True
        return False
    except (ImportError, NameError) as exc:
        logger.debug("is_jupyter_notebook: IPython probe unavailable, not a notebook: %s: %s", type(exc).__name__, exc)
        return False


def _ensure_cuda_home_from_pip() -> None:
    """Point CUDA_HOME/CUDA_PATH at the pip ``nvidia-cuda-nvcc`` package when they are unset.

    pip-installed ``cupy-cuda12x`` + ``nvidia-cuda-nvcc-cu12`` ship nvvm/ptxas/libdevice/headers under
    ``site-packages/nvidia/cuda_nvcc/`` but set NO env var. cupy locates them via cuda-pathfinder, but numba.cuda
    relies on CUDA_HOME/CUDA_PATH -- so without a system CUDA toolkit AND without these vars, ``numba.cuda.is_available()``
    silently returns False and every GPU/kernel-tuning path is disabled. Set the vars from the pip package so numba
    finds the same CUDA cupy already uses. Must run before the first ``cuda.is_available()`` probe (numba caches it).

    Deliberately NOT ``lru_cache``d, even though it is idempotent: its only production caller is
    ``is_cuda_available``, which IS cached, so memoizing here buys nothing measurable (the 6-7us of
    the early-return path is paid once per process) while it WOULD freeze the env-var read, which is
    exactly what its tests vary."""
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    try:
        import nvidia
        import pathlib as _pathlib

        for folder in nvidia.__path__:  # several wheels share the folder, which then is a namespace package without a __file__
            cand = _pathlib.Path(folder) / "cuda_nvcc"
            if (cand / "nvvm").exists():
                os.environ["CUDA_HOME"] = str(cand)
                os.environ["CUDA_PATH"] = str(cand)
                return
    except Exception as e:  # nosec B110 - best-effort optional CUDA env-var setup; failing here (e.g. nvidia package absent) just leaves CUDA_HOME unset, which is the pre-existing safe default
        logger.debug("Failed to set CUDA_HOME/CUDA_PATH from pip nvidia package: %s", e)


_probe_warning_shown = False  # a broken probe runs on every dispatch decision, so only its first failure is a warning


@lru_cache(maxsize=1)
def _probe_cuda() -> bool:
    """One CUDA probe. Only "numba is not there" is a lasting "no": any other exception passes through, and lru_cache keeps no exceptions."""
    try:
        _ensure_cuda_home_from_pip()
        from numba import cuda
        return bool(cuda.is_available())  # bool(): numba ships no stubs, so cuda.is_available() is Any
    except ImportError as e:
        # numba (or its cuda submodule) simply not installed -- an expected, uninteresting outcome.
        logger.debug("CUDA probe: numba not importable: %s", e)
        return False


def is_cuda_available() -> bool:
    """Check if CUDA is available via numba.

    The answer is memoized for the process lifetime, because this is called PER DISPATCH DECISION by
    ``gpu_dispatch.dispatch_cpu_vs_gpu``, where the uncached probe measured 16.5-31.5 us against
    0.105 us cached. A probe that raises (driver hiccup, broken toolkit) reports False for that call and is
    tried again on the next one, so one transient failure does not switch
    every CUDA fast path off for the run. Tests that mock the probe must call
    ``is_cuda_available.cache_clear()`` (``gpu_dispatch.reset_cache()`` does it for them).

    Returns:
        bool: True if CUDA is available, False otherwise
    """
    global _probe_warning_shown
    try:
        return _probe_cuda()
    except Exception as e:  # nosec B110 - best-effort optional CUDA probe; a failed probe reports no CUDA support
        log = logger.debug if _probe_warning_shown else logger.warning
        _probe_warning_shown = True  # audit-exempt: non_neutral_except_fallback -- only picks the level of the log line below
        log("Failed to probe CUDA availability (%s); reporting CUDA as unavailable for this call.", e)
        return False


def _reset_cuda_probe() -> None:
    """Forget the cached CUDA answer and that a failed probe was reported."""
    global _probe_warning_shown
    _probe_warning_shown = False
    _probe_cuda.cache_clear()


is_cuda_available.cache_clear = _reset_cuda_probe  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def _cpu_flags() -> Optional[frozenset]:
    """Instruction-set flags of this CPU, or None when py-cpuinfo ran but reported none.

    Kept for the life of the process: the flags cannot change, and one py-cpuinfo call starts other processes and takes about
    2 s on Windows. An exception is not kept, so a probe that failed once is tried again. Tests that mock ``cpuinfo`` must
    call ``_cpu_flags.cache_clear()``.
    """
    import cpuinfo

    info = cpuinfo.get_cpu_info()
    flags = info.get("flags") if isinstance(info, dict) else None
    if flags is None:
        # py-cpuinfo returns {} on several platforms and under some virtualization, and its schema
        # has changed across releases. That is NOT the same as "the CPU lacks this flag", and
        # silently reporting it as such disables every SIMD fast path on a capable machine.
        keys = sorted(info) if isinstance(info, dict) else type(info).__name__
        logger.warning("py-cpuinfo reported no 'flags' key (info keys: %s); every CPU flag is taken as unsupported in this process", keys)
        return None
    return frozenset(flags)


# The flags behind each level of the x86-64 architecture, by which newer numpy releases name what they have found.
_X86_LEVELS = {
    "X86V2": {"SSE3", "SSSE3", "SSE41", "SSE42", "POPCNT"},
    "X86V3": {"AVX", "AVX2", "BMI1", "BMI2", "F16C", "FMA", "MOVBE"},
    "X86V4": {"AVX512F", "AVX512BW", "AVX512CD", "AVX512DQ", "AVX512VL"},
}


@lru_cache(maxsize=1)
def _numpy_cpu_flags() -> frozenset:
    """The flags that numpy has found, in capitals and without underscores. It asks the processor itself, within this process."""
    for name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):  # the second one is for numpy before 1.26
        with contextlib.suppress(ImportError, AttributeError):
            found = {feature.upper().replace("_", "") for feature, present in importlib.import_module(name).__cpu_features__.items() if present}
            return frozenset(found.union(*(_X86_LEVELS[level] for level in found & _X86_LEVELS.keys())))
    return frozenset()


def check_cpu_flag(flag: str = "avx2") -> bool:
    """Check if CPU supports a specific instruction set flag. The CPU is probed once per process.

    numpy is asked first. py-cpuinfo collects its answer from other processes, and when one of them fails the rest looks like that of an older CPU.

    Args:
        flag: CPU flag to check (e.g., "avx2", "sse4_2", "avx512f")

    Returns:
        bool: True if flag is supported, False otherwise
    """
    if flag.upper().replace("_", "") in _numpy_cpu_flags():
        return True
    try:
        flags = _cpu_flags()
    except ImportError as e:
        logger.debug("CPU flag probe: py-cpuinfo not importable, flag %r reported unsupported: %s", flag, e)
        return False
    except Exception as e:  # nosec B110 - best-effort optional CPU-flag probe; a raising probe just reports flag unsupported
        # The caller silently takes the non-SIMD path on False, so a real probe failure is a WARNING, as in is_cuda_available.
        logger.warning("Failed to probe CPU flag %r (%s: %s); reporting it as unsupported.", flag, type(e).__name__, e)
        return False
    if flags is None:
        logger.debug("CPU flag probe: no flags are known, %r reported unsupported", flag)
        return False
    return flag in flags
