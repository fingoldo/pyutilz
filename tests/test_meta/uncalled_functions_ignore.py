"""Classified exceptions for the py-ci-shared ``uncalled_functions`` gate.

Each entry is a bare function name the gate must not count, with the one-line reason it is allowed to stay
without a production call site. Categories: deprecated aliases kept for backward compatibility, PEP 562 module
``__dir__`` hooks invoked by ``dir()``, helpers superseded by a live function that does the same work, and
``atexit`` handlers registered by decorator. Plain public utility API re-exported from a package facade is exempted by the gate itself
(``public_api_from_exports``), so it is not listed here (owner decision 2026-10-14).
"""

from typing import Dict

UNCALLED_FUNCTIONS_IGNORE: Dict[str, str] = {
    "__dir__": "PEP 562 module hook invoked by dir(), not by a call site in the code.",
    "EnsurePgTableExists": "Deprecated wrapper in database/db/legacy.py that warns and forwards to ensure_pg_table_exists in database/db/schema.py.",
    "GetIdByKeyFieldAndInsertIfNeeded": "Deprecated alias superseded by get_id_by_key_field_and_insert_if_needed.",
    "ReadTableIntoDic": "Deprecated alias superseded by read_table_into_dict.",
    "ReadTableIntoDicReversed": "Deprecated alias superseded by read_table_into_dict_reversed.",
    "MakeSetExcludedClause": "Deprecated alias superseded by make_set_excluded_clause in database/db/sql_helpers.py.",
    "remove_stale_columns": "Deprecated alias superseded by get_non_stale_columns in data/pandaslib/frames.py.",
    "_cleanup_temp_dirs": "atexit handler registered by the @atexit.register decorator; the uncalled finder does not see decorators.",
    "array_location": "Public residency check returning device or host, defined in performance.kernel_tuning; no in-repo caller; kernel-tuning hook.",
    "decode_cpu_upgrade_method": "Public WMI decoder mapping a CPU upgrade-method code to a socket type in system.system._common; exposed by the star import of system.system, which the facade scan does not read; no in-repo caller.",
    "decode_memory_type": "Public WMI decoder mapping a memory-type code to a readable name in system.system._common; exposed by the star import of system.system; no in-repo caller.",
    "show_biggest_session_objects": "Public diagnostic that logs own process RAM and the largest session objects in system.system.memory; exposed by the star import of system.system; no in-repo caller.",
    "show_tracemalloc_snapshot": "Public diagnostic that takes a tracemalloc snapshot and prints its top lines in system.system.memory; exposed by the star import of system.system; no in-repo caller.",
    "audio_part": "Public constructor of llm.openrouter_decisions, listed in its __all__: the caller makes an audio item of a request with it.",
    "file_part": "Public constructor of llm.openrouter_decisions, listed in its __all__: the caller makes a document of a request with it.",
    "image_part": "Public constructor of llm.openrouter_decisions, listed in its __all__: the caller makes a picture of a request with it.",
    "video_part": "Public constructor of llm.openrouter_decisions, listed in its __all__: the caller makes a video of a request with it.",
    "beep": "Public Windows audible-beep helper via winsound in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "count_app_instances": "Public counter of running processes matching a name or command-line substring in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "ensure_idle_devices": "Public pre-benchmark gate waiting until CPU and GPU devices are idle in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "get_libs_versions": "Public mapping of module names to their __version__ strings in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "get_locale_settings": "Public dict of locale parameters in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "get_max_affordable_workers_count": "Public count of physical CPU cores free for parallel workers in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "get_python_info": "Public Python implementation and version details in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "get_script_file": "Public base-filename helper defaulting to the calling module in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "get_utc_unix_timestamp": "Public current UTC Unix timestamp in whole seconds in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "report_large_objects": "Public logger of module-level globals above a deep-size threshold in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "tqdmu_lazy_start": "Public tqdm drop-in that starts its elapsed clock lazily in system.system.misc; exposed by the star import of system.system; no in-repo caller.",
    "fetch_credits": "Public OpenRouter balance read in llm.openrouter_speech; glossum calls it for the balance check and spend guard.",
    "fetch_generation_provider": "Public GET /generation lookup in llm.openrouter_speech returning the serving provider; glossum calls it for the manifest.",
    "reset_speech_catalogue_cache": "Public cache reset for the speech catalogue in llm.openrouter_speech, for tests and long-lived callers.",
    "verify_sidecar": "Public sha256 sidecar check in core.safe_pickle, listed in __all__ and documented in the module docstring as the entry point for consumers; safe_load runs the same check through _verify_sidecar.",
    "compute_total_gpus_ram": "Public aggregate GPU RAM statistics over a list of GPU info dicts in system.system.probing; exposed by the star import of system.system; no in-repo caller.",
    "import_lines": "Public helper of dev.block_extract, listed in its __all__: the import lines that moved code needs.",
    "is_reasoning_model": "Public check in llm._openai_models, re-exported by llm.openai_provider; callers choose request parameters by it.",
    "longest_prefix_lookup": "Public model-table lookup in llm.base; the pricing lookup beside it is tested to agree with it.",
    "speech_catalogue": "Public listing of speech models in llm.openrouter_speech, in a copy that the caller may change; the module reads the cached one.",
}
