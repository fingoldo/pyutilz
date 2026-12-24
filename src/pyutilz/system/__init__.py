"""PyUtilz system subpackage."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cli_logging import setup_cli_logging
    from .distributed import register_scraper
    from .incremental_backup import archived_entries, copy_to_folder, daily_task_command, find_changes, require_env, restore_from_folder, set_aside_one_file_objects, snapshot_tree, task_script, upload_to_s3, utc_day
    from .gpu_dispatch import cuda_memory_guard, dispatch_cpu_vs_gpu, get_shared_mem_budget_per_block, occupancy_aware_block_size, optimal_threads_per_block, reset_cache, select_best_gpu
    from .monitoring import log_duration, monitored, timeout_wrapper
    from .parallel import applyfunc_parallel, distribute_work, mem_map_array, parallel_run, set_tf_gpu, split_array, split_list_into_chunks, split_list_into_nchunks_indices
    from .resilience import retry_with_backoff

# Resolved on first attribute access by __getattr__ (lazy: the defining modules may need optional extras).
_REEXPORTS = {
    "setup_cli_logging": "cli_logging",
    "register_scraper": "distributed",
    "archived_entries": "incremental_backup",
    "copy_to_folder": "incremental_backup",
    "daily_task_command": "incremental_backup",
    "find_changes": "incremental_backup",
    "require_env": "incremental_backup",
    "restore_from_folder": "incremental_backup",
    "set_aside_one_file_objects": "incremental_backup",
    "snapshot_tree": "incremental_backup",
    "task_script": "incremental_backup",
    "upload_to_s3": "incremental_backup",
    "utc_day": "incremental_backup",
    "cuda_memory_guard": "gpu_dispatch",
    "dispatch_cpu_vs_gpu": "gpu_dispatch",
    "get_shared_mem_budget_per_block": "gpu_dispatch",
    "occupancy_aware_block_size": "gpu_dispatch",
    "optimal_threads_per_block": "gpu_dispatch",
    "reset_cache": "gpu_dispatch",
    "select_best_gpu": "gpu_dispatch",
    "log_duration": "monitoring",
    "monitored": "monitoring",
    "timeout_wrapper": "monitoring",
    "applyfunc_parallel": "parallel",
    "distribute_work": "parallel",
    "mem_map_array": "parallel",
    "parallel_run": "parallel",
    "set_tf_gpu": "parallel",
    "split_array": "parallel",
    "split_list_into_chunks": "parallel",
    "split_list_into_nchunks_indices": "parallel",
    "retry_with_backoff": "resilience",
}


# Re-export all from system.system for backward compatibility. system.system is comparatively
# lightweight (psutil/platform/os-level helpers) so it stays eager -- it's what
# core.serialization's `pyutilz.system.system.ensure_dir_exists()` and data.polarslib's
# `pyutilz.system.system.clean_ram()` actually need, and eagerly importing IT does not force
# any of the heavier submodules below to load.
from . import system
from .system import *

# parallel/monitoring/hardware_monitor/distributed are all lazy (PEP 562 __getattr__ below) --
# NOT eagerly imported here. `distributed` was the original fix for this bug class (found
# 2026-07-09: it transitively imports pyutilz.web -- requests, selenium, etc, all under the
# optional [web] extra -- purely for one get_external_ip() call; importing it eagerly forced
# every caller of an unrelated pyutilz.system submodule to have [web] installed too, breaking
# mlframe's CI at collection time on ModuleNotFoundError: selenium). parallel/monitoring/
# hardware_monitor had the identical bug for psutil/pandas/tqdm (all under [system]) -- found
# 2026-07-21 audit: `pyutilz.system.system.ensure_dir_exists`/`clean_ram` callers (core.serialization,
# data.polarslib) were forced to have the WHOLE [system] extras stack installed just to import
# THIS package's __init__.py, even though neither of them touches parallel/monitoring/hardware_monitor.
__all__ = ["system", "parallel", "monitoring", "distributed", "hardware_monitor", "UtilizationMonitor", "resilience", "single_flight_cache", "cli_logging", "CircuitOpenError", "setup_cli_logging", "register_scraper", "cuda_memory_guard", "dispatch_cpu_vs_gpu", "get_shared_mem_budget_per_block", "occupancy_aware_block_size", "optimal_threads_per_block", "reset_cache", "select_best_gpu", "log_duration", "monitored", "timeout_wrapper", "applyfunc_parallel", "distribute_work", "mem_map_array", "parallel_run", "set_tf_gpu", "split_array", "split_list_into_chunks", "split_list_into_nchunks_indices", "retry_with_backoff", "incremental_backup", "archived_entries", "copy_to_folder", "daily_task_command", "find_changes", "require_env", "restore_from_folder", "set_aside_one_file_objects", "snapshot_tree", "task_script", "upload_to_s3", "utc_day"]

_LAZY_SUBMODULES = frozenset({"parallel", "monitoring", "hardware_monitor", "distributed", "resilience", "single_flight_cache", "cli_logging", "incremental_backup", "config", "gpu_dispatch", "psutil_compat", "scheduling", "system"})


def __getattr__(name):
    if name in _REEXPORTS:
        import importlib

        value = getattr(importlib.import_module(f".{_REEXPORTS[name]}", __name__), name)
        globals()[name] = value
        return value

    # importlib.import_module (not `from . import parallel`): the latter resolves via
    # getattr(this_module, "parallel"), which re-enters THIS __getattr__ and recurses
    # infinitely since "parallel" is never a plain module attribute until cached below.
    # import_module goes straight through sys.modules by fully-qualified name, side-stepping
    # that. Caching the result on the module dict (not just returning it) means __getattr__
    # only fires once per name.
    if name in _LAZY_SUBMODULES:
        import importlib
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name == "CircuitOpenError":
        from .resilience import CircuitOpenError as _CircuitOpenError

        globals()["CircuitOpenError"] = _CircuitOpenError
        return _CircuitOpenError
    if name == "UtilizationMonitor":
        from .hardware_monitor import UtilizationMonitor as _UtilizationMonitor
        globals()["UtilizationMonitor"] = _UtilizationMonitor
        return _UtilizationMonitor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
