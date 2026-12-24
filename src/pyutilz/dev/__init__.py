"""PyUtilz dev subpackage."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attempt_archive import archive_provider, fetch_missing_generation_stats
    from .benchmarking import benchmark_algos_by_runtime, sweep_backend_crossover, sweep_backend_grid
    from .blast_radius import assert_only_target_changed, records_snapshot, sql_snapshot
    from .block_extract import apply_extraction, plan_extraction, rename_in_function
    from .dashlib import create_tabs
    from .logginglib import debugged, init_logging, initialize_function_log, log_activity, log_loaded_rows, log_result, log_results, log_throttle_count, log_throttled, logged, reset_log_throttles
    from .persistence_sweep import field_sentinels, file_sentinel_locations, jsonl_records, records_holding, rows_holding, sentinel_locations, text_columns, unaccounted_fields, written_files
    from .signature_models import model_from_signature, signature_drift

# Resolved on first attribute access by __getattr__ (lazy: the defining modules may need optional extras).
_REEXPORTS = {
    "archive_provider": "attempt_archive",
    "fetch_missing_generation_stats": "attempt_archive",
    "benchmark_algos_by_runtime": "benchmarking",
    "sweep_backend_crossover": "benchmarking",
    "sweep_backend_grid": "benchmarking",
    "assert_only_target_changed": "blast_radius",
    "records_snapshot": "blast_radius",
    "sql_snapshot": "blast_radius",
    "apply_extraction": "block_extract",
    "plan_extraction": "block_extract",
    "rename_in_function": "block_extract",
    "create_tabs": "dashlib",
    "debugged": "logginglib",
    "init_logging": "logginglib",
    "initialize_function_log": "logginglib",
    "log_activity": "logginglib",
    "log_loaded_rows": "logginglib",
    "log_result": "logginglib",
    "log_results": "logginglib",
    "log_throttle_count": "logginglib",
    "log_throttled": "logginglib",
    "logged": "logginglib",
    "reset_log_throttles": "logginglib",
    "field_sentinels": "persistence_sweep",
    "file_sentinel_locations": "persistence_sweep",
    "jsonl_records": "persistence_sweep",
    "records_holding": "persistence_sweep",
    "rows_holding": "persistence_sweep",
    "sentinel_locations": "persistence_sweep",
    "text_columns": "persistence_sweep",
    "unaccounted_fields": "persistence_sweep",
    "written_files": "persistence_sweep",
    "model_from_signature": "signature_models",
    "signature_drift": "signature_models",
}


__all__ = ["logginglib", "benchmarking", "dashlib", "notebook_init", "freevar_analysis", "block_extract", "signature_models", "persistence_sweep", "archive_provider", "fetch_missing_generation_stats", "benchmark_algos_by_runtime", "sweep_backend_crossover", "sweep_backend_grid", "assert_only_target_changed", "records_snapshot", "sql_snapshot", "apply_extraction", "plan_extraction", "rename_in_function", "create_tabs", "debugged", "init_logging", "initialize_function_log", "log_activity", "log_loaded_rows", "log_result", "log_results", "log_throttle_count", "log_throttled", "logged", "reset_log_throttles", "field_sentinels", "file_sentinel_locations", "jsonl_records", "records_holding", "rows_holding", "sentinel_locations", "text_columns", "unaccounted_fields", "written_files", "model_from_signature", "signature_drift"]


# Submodules that a star import leaves alone and that attribute access still reaches.
_OTHER_SUBMODULES = frozenset({"attempt_archive", "blast_radius", "carve_by_name", "ci_log_analyzer", "reflow_prose"})

def __getattr__(name):
    """Bind this package's submodules on attribute access (PEP 562), matching `pyutilz.performance`.

    Without it the three spellings of the same import disagree: `from pyutilz.dev import logginglib` and
    `from pyutilz.dev import *` both work, while `import pyutilz.dev as p; p.logginglib` raises AttributeError -- so a
    downstream module that only ever does the third fails at runtime with no import-time warning.
    Lazy rather than an eager `from . import ...` so importing the package costs nothing until a
    submodule is actually touched (several pull optional third-party dependencies).
    """
    if name in _REEXPORTS:
        import importlib

        value = getattr(importlib.import_module(f".{_REEXPORTS[name]}", __name__), name)
        globals()[name] = value
        return value

    if name in __all__ or name in _OTHER_SUBMODULES:
        import importlib

        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
