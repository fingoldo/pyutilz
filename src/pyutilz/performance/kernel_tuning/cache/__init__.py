"""Persistent per-host kernel-tuning cache for GPU/CPU dispatchers.

When a project ships multiple implementations of a hot numerical kernel
(global-atomic vs shared-mem CUDA RawKernels, numba.cuda vs cupy, plain
numpy vs njit-prange), the "best" choice depends on the live hardware.
Hardcoded thresholds in source code stop being correct as soon as the
package runs on a different GPU or CPU.

This module gives projects a persistent, per-host JSON cache of the
empirically-measured best ``(kernel_variant, block_size)`` (or any other
discrete decision) per ``(input_size_axis_1, input_size_axis_2, ...)``.

Generic API
-----------

* :func:`hw_fingerprint` -- per-host key (CPU model, physical / logical cores, rated max clock; GPU name / cc / device / CUDA cores / VRAM / rated max clock / driver, library versions, numba threads).
  :func:`legacy_hw_fingerprint` is the key before the CPU and GPU identity grew (2026-11-25); its entries are imported under the current key once.
* :class:`KernelTuningCache` -- read / write / lookup; multiple kernels per
  host file, schema-versioned JSON.
* :func:`cache_path` / :func:`cache_dir` -- file-system layout.

Project-specific pieces (auto-tune sweep, kernel registration) stay in
the project. This module provides only the storage + lookup primitives.

Concrete consumer: ``mlframe.feature_selection._benchmarks.kernel_tuning_cache``
houses the sweep for ``joint_hist_batched`` (CUDA RawKernels in
``mlframe.feature_selection.filters.gpu``).

Schema-v1 JSON layout (one file per ``hw_fingerprint``)::

    {
      "schema_version": 1,
      "hw_fingerprint": "cpu_<...>_gpu_<...>_cc<M.m>",
      "timestamp_utc": "2026-05-19T18:14:00Z",
      "kernels": {
        "<kernel_name>": {
          "axes": ["axis_1_name", "axis_2_name", ...],
          "regions": [
            {"axis_1_max": 200000, "axis_2_max": 25,
             "variant": "shared", "block_size": 256, "wall_ms": 0.21},
            ...,
            {"axis_1_max": null, "axis_2_max": null,
             "variant": "shared", "block_size": 512}   # catch-all
          ]
        }
      }
    }

The fields inside each region are free-form (the cache stores whatever
dict the project's tuner emits) -- only ``axis_N_max`` keys are
interpreted by the lookup. Catch-all = all ``..._max`` keys absent or
None.

Honours ``$PYUTILZ_KERNEL_CACHE_DIR`` (env override) > default
``~/.pyutilz/kernel_tuning/``. Atomic writes; corrupt / version-
mismatched files trigger a re-tune (safe degradation).

Storage model (one journal per host)
------------------------------------

All tunings of a host are lines of one file::

    <cache_dir>/h-<digest of hw_fingerprint>/tunings.jsonl

v1/v2 kept them in one JSON document that every writer read, changed and wrote back, which lost updates and wedged on stale lock files. v3 wrote a new file
for every tuning, below a directory for every kernel: safe, but thousands of files whose paths outgrew the 260 characters of Windows. The journal keeps what v3
was made for, without the files.

* **WRITE** -- one line is appended under an operating-system lock, which the system releases when its owner dies. Nobody rewrites what another one wrote.
* **READ** -- the whole file once per process, without a lock; the newest tuning (``tuned_utc``, then position) of a kernel counts. A damaged line is skipped.
* **EVICT** -- appends a line that voids the earlier ones of the kernel.
* **COMPACT** -- a file that has doubled is rewritten with the newest four tunings of each kernel *in each software environment*, so that two Python versions on
  one host do not push out each other's records.
* **SINGLETON-WITHOUT-BLOCKING** -- to start a sweep, a process creates ``<digest of kernel and code version>.INPROGRESS`` beside the journal. ``EEXIST`` =
  someone else is sweeping -> give up immediately. The marker embeds ``pid``, ``pid_scope`` (the machine and container in which that pid means something) and
  ``start_ts``; a stale marker (an owner dead in the same scope, OR older than the max-sweep budget) is stolen, so a crashed sweeper never wedges anyone.
* **OLDER LAYOUTS** -- a host's records of v3 and of the monolithic file are imported at its first load. :func:`convert_old_layout` does that for every host
  directory at once and can remove what it has carried over.
"""

from __future__ import annotations

from pyutilz.core.pythonlib import is_cuda_available

from .cache_base import (
    SCHEMA_VERSION,
    _INVALIDATION_LOGGED_THIS_PROCESS,
    _NO_CODE_VERSION,
    _TUNED_THIS_PROCESS,
    _async_sweep_idle_max_wait,
    _async_sweep_start_delay,
    _build_provenance,
    _cpu_identity_suffix,
    _cpu_model_slug,
    _current_device_id,
    _gpu_slug_and_cc,
    _gpu_summary_cached,
    _pid_alive,
    _read_hw_fingerprint_from_disk,
    _safe_version,
    _slug,
    _sweep_budget_seconds,
    _write_hw_fingerprint_to_disk,
    cache_dir,
    cache_path,
    gpu_capability_summary,
    host_cache_dir,
    hw_fingerprint,
    legacy_hw_fingerprint,
    provenance_changed,
    register_gpu_opt_out,
)
import threading  # re-exported: a test references ``cache.threading.Event()``

from .cache_class import KernelTuningCache, register_default_cache
from .old_layout import convert_old_layout
from .cache_hooks import LoggerHooks, TuningHooks, _DEFAULT_HOOKS
from .region_matching import _AXIS_SUFFIXES, _region_match_reason, _region_matches

# Process-wide singletons owned by THIS facade module (not the ``cache_class``
# submodule): ``KernelTuningCache.load_or_create`` / ``register_default_cache`` /
# ``get_or_tune`` route through ``sys.modules[<facade>]`` to read/write them, so a
# test that rebinds ``cache._DEFAULT_INSTANCE = None`` or calls
# ``register_default_cache`` is observed everywhere -- exactly as when the whole
# module was monolithic.
_DEFAULT_INSTANCE = None
_DEFAULT_INSTANCE_LOCK = threading.Lock()
_DEFAULT_CACHE = None


__all__ = [
    "SCHEMA_VERSION",
    "KernelTuningCache",
    "TuningHooks",
    "LoggerHooks",
    "cache_dir",
    "cache_path",
    "convert_old_layout",
    "host_cache_dir",
    "register_default_cache",
    "hw_fingerprint",
    "legacy_hw_fingerprint",
    "register_gpu_opt_out",
]


# ---------------------------------------------------------------------------
# Note for downstream callers
# ---------------------------------------------------------------------------

# Why ``is_cuda_available`` is imported but unused here: keeps the symbol
# in scope for ``__init__`` re-exports that downstream packages may
# expect; remove if the import-time cost becomes a concern.
_ = is_cuda_available  # silence "unused import"
