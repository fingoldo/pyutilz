# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Behaviour change

- `system.incremental_backup.find_changes` returns `Changes`, a list that names in `.unreadable` every file and folder that is there but cannot be read, and logs each as an error; it logged one warning with three names, so a run without a store looked complete. A CLI should end with a failure code when `.unreadable` is not empty.
- The `text.similarity` numba kernels release the interpreter lock (`nogil=True`); the `parallel=True` calls take a module lock, because numba's `workqueue` threading layer aborts the process when two threads enter it.
- `basic_db_execute`: `max_retries` defaults to None (5 attempts; reconnecting is not counted against them).
- `fix_broken_sentences`: `token` defaults to None, which repairs every kind of whitespace break.
- `compute_entropy_stats` with order 0 returns the entropy of the characters as the raw value (it was always 0.0).
- `tokenize_to_words` keeps the letters of every alphabet; Russian words were dropped and accented ones split.
- `create_tabs` of `dev.dashlib` draws no tab that is hidden from the user's role; the first tab was drawn for everybody.
- `CircuitBreaker` and `ensure_idle_devices` measure their waits with the monotonic clock; a step of the wall clock ended or prolonged them.
- `ensure_idle_devices(max_wait_seconds=0)` looks at the devices once; it always answered False.
- `ensure_idle_devices` returns False for a GPU in `gpu_ids` that does not exist; it answered True without looking at any.
- `gpu_ids` of `ensure_idle_devices` and `UtilizationMonitor` are CUDA's numbers; they were those of nvidia-smi or positions on a board.
- `UtilizationMonitor` reports None for what a GPU does not measure; it averaged in a 0.
- `get_max_singledisk_free_space_gb` returns the share of the drive in use, 0 to 100; it was the free share, 0 to 1. A drive mounted at several places counts once.
- `get_nvidia_smi_info` keeps versions and serial numbers as texts, and `include_stats=False` leaves out every value that changes by itself.
- `get_power_plan` returns a dict on Linux too, `{"governors": [...]}`; it returned a list.
- `check_large_pages_support` returns None on macOS, where nothing tells; it returned True on every Mac.
- Each flag of `get_system_info` works alone: `return_network_info` had no effect without `return_os_info`, and `return_sensitive_info` alone switched everything on.
- `get_system_info` names frequencies `..._mhz` in place of `..._hz`; the values were in MHz all along.
- `get_system_info` raises `subprocess.TimeoutExpired` when the machine does not tell its id within a minute; it could wait for ever.
- `dev.freevar_analysis.split_out_module` raises `FileExistsError` for a target that exists; it replaced the file. State behind `global` moves as a whole or is refused.
- Snapshots of `dev.blast_radius` raise `ValueError` when the key does not tell two rows apart; what happened to the first one was lost, and the check passed.
- `dev.blast_radius.diff_snapshots` takes `True` and `1` for different values and a stored NaN for unchanged.
- `dev.block_extract.plan_extraction` refuses more blocks: every one that would not mean the same in a helper, such as a closure over a name that is bound again.
- `OpenRouterBatchClient.wait` ends at once when no later poll can help, such as with a wrong key, an unknown batch or an empty account; it polled for 26 hours.
- `BatchResult.ok` of `OpenRouterBatchClient` is False for a blank answer and for one that broke off or was filtered; both counted as complete.
- `OpenRouterBatchClient.run` looks for the batch of an interrupted submit for up to 15 minutes before it submits again.
- `OpenRouterDecisionsClient` asks `/api/v1/decisions`, the documented address, in place of `/api/alpha/decisions`.
- `OpenRouterDecisionsClient` reports an answer that does not fit its question, such as an unknown label, as missing; it returned it.
- `OpenRouterDecisionsClient` waits at most two minutes for a `Retry-After`; it slept as long as the server said.
- `list_openrouter_models` and `is_model_healthy` read every uptime as a percentage; 0.8 meant 80 % when no other uptime of the model exceeded 1.
- `list_openrouter_models(return_only_healthy=True)` judges a model without an uptime for the last 30 minutes by that of the last day or 5 minutes; it was left out.
- `list_openrouter_models`: a model without a known price, such as `openrouter/auto`, passes no price limit and comes last by price; it counted as the cheapest.
- `list_openrouter_models` raises `ValueError` for an unknown `sort_by` or `group_sort_by`; it sorted by name.
- The first call to a Claude model that the table of prices lacks reads its limits and prices from OpenRouter's public list.
- Default models: `gemini-3.5-flash-lite` for `GeminiProvider`, `gpt-6-luna` for `OpenAIProvider` and `OpenRouterProvider`; the vendors switched the earlier ones off or will do so in January 2027.
- `XAIProvider.max_output_tokens` is None, because xAI sets no such limit; it said 30,000.
- `AnthropicProvider` turns thinking off for `thinking=False`, its default, and for an unknown word, also on Sonnet 5, Sonnet 5.5, Opus 5 and Haiku 5.5, which thought nevertheless; `None` leaves the choice to the model.
- `AnthropicProvider` sends a `temperature` only to models that take one, up to Claude 4.6, and not while they think.
- `AnthropicProvider` and `GeminiProvider` do not follow a redirect any more, because the API key went along to the other address.
- `AnthropicProvider` and `GeminiProvider` repeat the HTTP errors that the other LLM providers repeat: 402 for five minutes, 408, 409, 425, 429 and 5xx but 501 and 505.
- LLM providers do not send a request again when the server forbids it with `x-should-retry: false`.
- An answer of `AnthropicProvider` without any text raises `LLMProviderError`; it came back as an empty text.
- Without `max_tokens`, `AnthropicProvider` lets an answer be as long as the model can make it; it allowed 21,000 tokens.
- A Claude model that no list has counts as one of the newest, with a window of 1,000,000 tokens and without a `temperature`; its window was 200,000.
- `AnthropicProvider.generate_message_batch` gives each `id` back as it was passed; it turned numbers into texts.
- `AnthropicProvider.generate_message_batch` reports a request without a `prompt`, or one that cannot be sent, in its `error` and sends the others; it raised and sent none.
- `AnthropicProvider.generate_message_batch` waits for 26 hours at most, and `timeout` covers the whole call; only the pauses between its questions counted.
- `anthropic_thinking_field` and `anthropic_thinking_request` return the field that turns thinking off for a model that thinks by itself; they returned nothing.
- LLM providers take `thinking=<int>` as a number of tokens, or as the nearest level where the API has only levels; most ignored the number.
- `count_tokens` of `AnthropicProvider` and `GeminiProvider` raises when the API refuses for good, for example a wrong key; it returned an estimate.
- `route_fingerprint()` of `XAIProvider` with live search and of `GeminiProvider` with cached content or several candidates changes; it equalled that of the plain provider.
- `OpenRouterProvider.last_call_summary()` read outside the task that awaited the call returns None values and warns; it returned zeros, as if the call were free.
- An LLM call that fails for good raises an `LLMProviderError` that is also the `httpx` or SDK error, so `except` for either class catches it.
- OpenAI-compatible LLM providers raise for an answer that broke off, was filtered or refused, instead of returning the fragment or an empty text.
- OpenAI-compatible LLM providers repeat only HTTP 402, 408, 409, 425, 429 and 5xx; a 413, a redirect and the like now fail at once.
- `generate_stream` raises `LLMProviderError` for a stream without any text or tool call; it ended as an empty answer.
- `generate_stream` gives up by the same deadline, timeout and billing limits as `generate`.
- LLM calls fail at once when the `Retry-After` of the server reaches beyond `PYUTILZ_LLM_MAX_CALL_SECONDS`; they used to wait for it.
- `json_schema` on a model that cannot enforce one asks for plain JSON, as documented; it asked for no format at all.
- `XAIProvider(live_search=True).generate_stream` searches and yields the answer in one piece; it used to ignore the option.
- `XAIProvider` fails at once when the team has no credit left; it repeated the request for two hours.
- `pyutilz.dev.code_audit` with its CLI and `pyutilz.dev.field_text_agreement` are gone; both live in py-ci-shared, as `py_ci_shared.code_audit` and `py_ci_shared.code_audit.field_text_agreement`.
- `unserialize` and `load_file` refuse a pickle without a matching `.sha256` file beside it; `verify_sidecar=False` or `allow_unverified=True` reads it anyway.
- `filemaker.init` refuses an `http://` address unless `allow_insecure_http=True`.
- `read_config_file` and `write_config_file` call their encoding `base64`; the old name `xor` still works and logs a warning.
- `XAIProvider` uses `grok-4.3` by default instead of `grok-4-1-fast-reasoning`, which xAI has retired.
- `db.build_upsert_query` and `get_id_by_key_field_and_insert_if_needed` refuse raw SQL fragments among their arguments unless `raw_sql=True`.
- `pandaslib.ensure_dataframe_float32_convertability` turns PyArrow-backed numbers into NumPy `float32` columns, which LightGBM accepts; it left them as `float32[pyarrow]`.
- `pandaslib` functions that look for constant columns find none in a frame with fewer than two rows.
- `pandaslib.showcase_df_columns` calls a constant column uninformative, and no longer a column whose values are all rare.
- `pandaslib.share_dataframe` really shares the memory of every column and takes dates; text, categories and nullable types raise `TypeError`.
- `create_ts_features_polars` warns when the processor lacks AVX2 for the polars-ds features and raises when fields are named for them; ARM builds them now.
- `polarslib.drop_constant_columns` keeps a column with one number among nulls, and every column of a frame with fewer than two rows.
- `read_config_file` returns None with a warning when the file or the section does not exist; it returned True.
- `write_config_file` and `read_config_file` keep the case of names; both find a name in any case, but reading without `variables` returns names as written.
- `cloud.connect_to_s3` returns None with a warning when the settings file lacks a credential; it used to connect with whatever AWS account the machine offers.
- `web.browser.init` raises `TypeError` for a name that is not a setting; it used to accept it without effect.
- `web.browser.LoginAndGetCookies` returns True only with every cookie of `required_cookies`; it repeats the login while one is missing and then raises.
- `web.browser.ensure_session_is_valid` logs in again on the next call when the login failed.
- `web.proxy.verify_proxy_ip` raises `ProxyCheckError` for a proxy that does not work instead of ending the program; `exit_on_fail=True` still ends it.
- `DecodoProvider.proxy_url` percent-encodes the user name and the password itself; give them to `ProxyConfig` unencoded.
- `DecodoSubscription` holds None for a quota or usage the API does not state; it was 0.0, which read as used up.
- `DecodoProvider.get_traffic(days=N)` covers N times 24 hours; only with `group_by="day"` does it start at midnight.
- `web.download_in_parallel` works with threads; it no longer replaces the sockets, `time.sleep` and `subprocess` of the whole process by those of gevent.
- `pip install pyutilz[web]` no longer brings `grequests` and `fake-useragent`, which the package does not use.
- `web.get_url(b_use_proxy=False)` no longer goes through the proxy that `set_proxy` has configured.
- `web.get_url` returns the first 2xx answer (201, 202, 204) instead of sending the request again, unless the status is in one of its lists.
- `web.set_proxy` and `make_proxies_dict` percent-encode the user name and the password themselves; pass them unencoded.
- `web.download_to_file` leaves an older file in place when the download fails.
- `web` downloads send nothing to an http address after https, and no credential headers to another host.
- `pyutilz.web.timeout`, `proxies`, `was_blocked` and the like now show the present state, and setting them takes effect.
- `web.get_external_ip` returns nothing but an IP address; a page that a provider sends instead is skipped.
- `CachedHttpClient` no longer stores an outage, a 429 or 5xx, a 401 or 403 or an oversized body as "no result"; delete such old entries.
- `url_guard.urlopen_checked`: credentials no longer follow a redirect from https to http, nor `X-Api-Key` and similar headers one to another host or port.
- `redislib.rexecute` no longer repeats `incr`, `rpush`, `lpop`, `eval` and the like when only the answer was lost; `replay=True` allows it.
- `redislib.rconnect` creates a client that does not repeat commands by itself, as redis-py 6 does by default.
- `psycopg2_pool` keeps up to `pool_max` idle connections open instead of one.
- `db.db_command` raises for a field that `source` does not have instead of writing NULL; pass None for a NULL.
- `db.build_upsert_query` raises `ValueError` for arguments it used to ignore: history options without `history_table_name`, conflict updates without `conflict_fields`.
- `db.safe_execute` raises `DuplicateTable` inside a transaction, which that error has already ended.
- `db.create_enum_from_table` raises for a missing label and for two labels that differ only in case.
- `db.get_id_by_key_field_and_insert_if_needed` returns None for a None key and adds no row named "None".
- `db.safe_execute` and `safe_execute_values` no longer repeat a write whose answer was lost with the connection; `replay=True` allows it, `replay=False` forbids repeating a read.
- `db`: an explicit `max_retries` also bounds the attempts to reconnect; without one, reconnecting keeps the limit given to `connect_to_db`.
- `db.execute_alchemy` repeats only a failed connection or a statement the server rolled back; any other error is raised at once.
- SQLAlchemy inserts outside the engine of `db.connect_to_db` no longer get `ON CONFLICT DO NOTHING`.
- `import pyutilz.database.db` without sqlalchemy or psycopg2 raises an `ImportError` that names the `database` extra.
- `hash_object` raises `TypeError` for what has no content to hash (a function, a lock, an open file, a polars `LazyFrame`) instead of hashing its `repr`.
- `pyutilz.dev.meta_test_utils` is gone and so are its 13 lazy re-exports on `pyutilz.dev` (`assert_fields_roundtrip`, `capture_module_surface`, `clear_repo_scan_caches`, `consumer_corpus`, `count_user_deferred_entries`, `enumerate_test_files`, `findings_ratchet`, `optional_scalar_fields`, `public_top_level_symbols`, `safe_import`, `snake_case_variants_of`, `strip_lineno`, `unbacked_audit_dispositions`). The module moved to `py_ci_shared.meta_test_utils` (py-ci-shared owns the gates and meta-test tooling); import it from there. No shim is left. py-ci-shared stays a development-time dependency found through `PY_CI_SHARED_DIR`, not a declared one. `dev._pruned_walk` stays because `persistence_sweep` needs a pruned walk at import time without py-ci-shared.
- `kernel_tuning`: a host keeps its tunings in one file, `h-<digest>/tunings.jsonl`, in place of a folder per kernel with paths of over 300 characters. Older records are imported at the first load; the old folders stay until `convert_old_layout(remove=True)`. Files that other programs keep in `host_cache_dir()` are copied to the new folder and are not deleted.

### Added

- `OpenRouterDecisionsClient`: pictures, documents, audio and video in the state (`image_part`, `file_part`, `audio_part`, `video_part`) and `assets`, with the documented limits checked before a call; `BoxQuestion`, `MultiChoiceQuestion`, `ExtractQuestion`, `EstimateQuestion` and `ForecastQuestion` with typed answers; `DecisionResult.refused`; `OpenRouterDecisionsError.accepted_question_types`; `list_models` with inputs and prices. A `NoulQuestion` needs no criteria, and an option of a `ChoiceQuestion` no description.
- `pyutilz.text.inflection`: puts one noun in the place of another in the same case and number, with the adjective in front and the preposition that decides between two cases (`NounReplacer`); strips endings (`strip_ending`, `stem_words`); picks the form that goes with a number (`agree`, `plural_category`). The rules of a language are data of the caller.
- `ClaudeCodeProvider(on_rate_limit="raise")` raises `ClaudeCodeRateLimitError` (with `reset_in_seconds`) at the subscription's usage limit instead of sleeping until the reset, so a caller with many calls to make can stop; `"wait"` stays the default. `backend="cli"` / `"sdk"` picks the transport (default: the SDK when a supported version is installed).
- `ClaudeCodeProvider.last_call_summary()`: the fields of `OpenRouterProvider.last_call_summary()` for a Claude Code call, with the model that answered, the whole prompt in tokens and its cached parts, how the answer ended, and the metered cost split by model. A failed call keeps the cost the CLI reported for it, and an unreported figure is None (`attempt_archive` filed it as a cost of 0).

- `pyutilz.dev.carve_by_name`: moves the functions whose names fit a pattern, with everything they need, into a new module beside the old one.
- `OpenRouterDecisionsClient.possibly_billed_attempts` counts the attempts whose answer was lost, which may be on the bill.
- `OpenAIProvider`, `GeminiProvider` and `XAIProvider` warn once when the vendor has announced that it switches the model off.
- `AnthropicProvider.collect_message_batch` gets the answers of a message batch by its id, which is in the log and in every error.
- Prices and limits of Claude Fable 5.2, Mythos 5.2, Mythos Preview, Opus 5.6, Sonnet 3, 3.5, 5.5 and 5.6, and Haiku 5.5, whose long prompts cost five times as much.
- `get_session_cost()["interrupted_calls"]` of `AnthropicProvider`: answers that broke off. Anthropic bills them, so the cost holds an estimate of each.
- `pyutilz.llm.__all__` lists the speech client and `fetch_generation_metadata`, so `from pyutilz.llm import *` binds them.
- Errors and retry warnings of OpenAI-compatible LLM providers name the reason that the server gave, with secrets masked.
- `get_session_cost()["calls_without_usage"]` of OpenAI-compatible LLM providers: answers without token counts, which the totals do not include.
- `core.env_number` with `env_number`, `env_int` and `finite_float`: numbers from text, with a warning and a default for anything else.
- `system.get_max_affordable_workers_count(ram_per_worker_gb=...)` also limits the number of workers to what the free memory can hold.
- Extra `polars-ds` for the Lempel-Ziv, correlation, regression and similar features of `polarslib`; it is not part of `all`, because some platforms have no wheel.
- `core.atomic_write.replace_content` replaces the content of a file in one step and leaves its permissions as they are.
- `web.proxy.ProxyRelay` opens a port on this machine in front of a proxy that wants a user name and a password.
- `web.get_url(idempotent=False)` sends a request again only while it has not reached the server; when its answer is lost, `web.exceptions.OutcomeUnknownError` is raised.
- `web.set_params(m_max_proxy_wait_seconds=...)` limits the wait for a free proxy; then `web.exceptions.NoFreeProxyError` is raised.
- `text.secrets_scrub.log_excerpt` masks secrets in a text and cuts it for a log line.
- `core.retry_after.retry_after_seconds`; `web.url_guard.is_credential_header`, `keeps_credentials` and `urlopen_checked(secret_headers=...)`.
- `db.regjobs_progress` and `regjobs_finalize` accept `taken_by`: a node that has lost its claim changes nothing and gets an empty result.
- `polarslib.cast_f64_to_f32(exclude=...)` leaves columns as they are; `build_aggregate_features_polars(fragile_features=[])` fills the list with the names of features that can be undefined.
- `pyutilz.performance.gpu_hw_launch` reads the launch limits of the current card instead of assuming 48 KB and a 2048-thread SM: `shared_bytes_per_block(static)` (the opt-in shared-memory limit less a kernel's static part, 0 without a device), `opt_in_dynamic_shared(kernel, bytes)` (raises a cupy kernel's dynamic shared-memory cap, only upward, or says the device cannot give it), `numba_opt_in_dynamic_shared` and `numba_launchable_with_shared(dispatcher, args, bytes)` (the same for numba kernels, compiling the specialization first when the request is past the default), `device_resident_threads()` (SM count x threads an SM holds, the capacity a grid-stride grid is sized against) and `device_fill_blocks(kernel, block)` (blocks the kernel keeps resident on the whole device). A probe that read no device no longer blanks the cached limits for the rest of the process.

- `pyutilz.dev.reflow_prose` (`python -m pyutilz.dev.reflow_prose [--check] [--width N] [--measure line|text] PATH...`): rejoins prose comments and docstrings hard-wrapped short to the project width.

- `pyutilz.performance.kernel_tuning.host_route(name, variants, axes, make_inputs, fallback, reference=None, salt=0, equiv_rtol=1e-9)` registers several host implementations of one operation (a parallel njit pass versus a BLAS form, a serial versus a parallel kernel) as the kernel-tuning entry `host_route_<name>`, sweeps them per size cell with `sweep_backend_grid` (host-only, every form checked against the reference) and returns a `HostRoute` whose `choose(**dims)` answers from the measurement and falls back to the caller's rule when the entry is missing, the lookup fails or the answer names no registered form. The salt carries the logical and physical CPU counts and the thread counts of the BLAS libraries (`host_signature`, `signature_salt`), so a change of SMT layout or BLAS pool re-tunes. A module constant tuned on one PC no longer decides the route on another. `TunerSpec.sweep_at_fit=False` (set by `host_route`) makes `choose` a pure read of the stored tuning: no background sweep starts on a miss (the fallback answers), so the crossover is measured only by the offline sweep (`retune_all`, the tuning CLI), never beside the caller's own threads.

- `pyutilz.data.pandaslib.without_constant_columns(df, verbose=False, prewarm_size=10_000)` returns `df` without its constant columns, dropped in one call; `remove_constant_columns` (in place, unchanged behaviour) pays per deleted column, about 7 s of CPU for 1000 columns against 0.05-0.14 s here.

- `pyutilz.system.incremental_backup`: append-only backup of directories that must never be lost, moved here from autopsia's backup scripts. `find_changes` hashes every file of each `BackupTarget` (SQLite through the online backup API) against a manifest; `copy_to_folder` packs the changes into tar.gz archives of up to 256 MB raw and copies each to `<dest>/archives/` in one write (a network share costs ~0.5 s per file operation: one object per file took a day for 57k small files, archives 17 minutes), saving the manifest after each; `restore_from_folder` reads every archive once front to back and refuses a file whose bytes differ from the manifest; `upload_to_s3` writes new Deep Archive keys carrying date and hash; `snapshot_tree` makes a timestamped copy; `replace_with_retry` survives a share's brief lock on a just-written file; `task_script` / `daily_task_command` register a daily Windows task through a batch file, since `schtasks /TR` takes at most 261 characters. No function deletes or overwrites a stored object.

- `kernel_tuning` residency scenarios. `kernel_tuner(..., residencies=[(in, out), ...])` declares the data placements a kernel's callers can have, each pair over `("host", "device")` (`data_in_residency`, `data_out_residency`); the default is host-in / host-out and keeps the plain cache name. A declared pair is its own cache entry (`<kernel_name>__<in>_<out>`), swept by `tune_spec` / `retune_all` with the tuner called as `tuner(data_in_residency=..., data_out_residency=...)` (a tuner that cannot take them is refused at registration). `TunerSpec.choose` recognises the keys itself: pass `data_in_residency=` / `data_out_residency=`, or `operands=(...)` and the input side is read from them (`operands_residency`, via `__cuda_array_interface__`); a caller that says nothing is host-in / host-out, an undeclared placement is served by the first declared scenario (`scenario_for`). `array_location` moved to `kernel_tuning.residency` (still exported from the package).

- `pyutilz.llm` Claude Code provider: the model's reasoning is now readable. The CLI path asks for `--thinking-display summarized` (CLI 2.1.296; the flag is hidden from `--help`), so the thinking blocks of its stream carry a SUMMARY of the reasoning instead of an empty string, and it is served as `last_reasoning_text` like every other provider's. This is the summary the CLI hands over, not the raw reasoning tokens. `ClaudeCodeProvider(thinking_display=...)` takes `summarized` (default), `omitted`, `highlights` or `None` (no flag, the old empty blocks); a CLI that rejects the flag is detected once per process and the call is repeated without it. The argv and the system-prompt temp file moved to `claude_code_cli.cli_argv` and `write_system_prompt_file` (the provider module was at its 1000-line budget); a failed prompt-file write now removes the file itself.
- `pyutilz.llm` Claude Code provider, SDK backend: the reasoning summary is now readable there too. `_generate_sdk` passes `--thinking-display` (the same `thinking_display` knob, `None` = old behaviour, an older CLI that rejects the flag is remembered once per process and the call repeated without it) and serves the SDK `ThinkingBlock` text (its field is `thinking`, which the generic `.text` branch never read) as `last_reasoning_text`, blocks of several turns joined by a blank line. Measured live through the SDK backend: Sonnet 5.5 low 333 characters, medium 414, Haiku 5.5 low 427. The Track B sweep reaches the provider through this backend, and its attempt archive had stored `reasoning_text_absent` for calls billed 495 to 1157 reasoning tokens.

- `dev.persistence_sweep.written_files` and `dev.reflow_prose` do not look into `.claude`, which holds copies of the repository.
- `pyutilz.llm`: the OpenRouter speech client (`OpenRouterSpeech`, `SpeechRequest`, `SpeechResult`, `SpeechAccounting`, `SpeechError`, `SpeechInputError`) is re-exported lazily from the package; the module `pyutilz.llm.openrouter_speech` is unchanged.

- CI badges and the `badges` branch are documented in [docs/guides/ci_badges.md](docs/guides/ci_badges.md): the pandas and polars
  matrix badges read their shields.io JSON from the orphan `badges` branch, which keeps bot commits out of `master`'s history
  and out of its CI trigger. The README now shows both badges.

- `dev.benchmarking.sweep_backend_grid`: `prune_dominated` (default on), `prune_ratio` (3.0) and `prune_min_ms` (1000). A cell is no longer
  timed when, on every axis, the same variant already beat every rival by `prune_ratio` or more in the two previous steps with the
  slowest rival costing at least `prune_min_ms` and its lead not shrinking; the cell takes that variant as its decision and no variant is run
  there. A rival that is flat or catching up (the approach to a crossover) is never skipped past. This keeps sweeps over kernels whose CPU
  reference takes minutes per call at the largest sizes affordable. `prune_dominated=False` measures every cell.
  Inside a measured cell the same `prune_ratio`/`prune_min_ms` also stop re-timing a candidate that was that much slower than the best on its
  first timed call (`_rank_candidates(drop_ratio=, drop_min_ms=)`).
- `llm`: one shared pricing mechanism for cache writes and long-context tiers (`llm._pricing`: `LongContextTier`, an
  optional `Pricing.long_context`, `price_call()`), replacing the separate xAI and Gemini tier code and Anthropic's
  inline write multipliers. New: the OpenAI >272K tier on gpt-6-astra, gpt-6.1-sol, gpt-6-sol, gpt-6-luna,
  gpt-5.6-sol/terra/luna, gpt-5.5 and gpt-5.4, and OpenAI cache writes at 1.25x input on GPT-5.6 and later (they were
  billed at the plain input rate, or not split out at all). The tier is charged per call, `get_session_cost()` gains
  `long_context_surcharge_usd` and `long_context_calls` on every OpenAI-compatible provider, and `estimate_cost()`
  applies the tier. xAI and Gemini Pro figures are unchanged; Gemini 2.5 Flash / Flash-Lite calls above 200K no longer
  receive the Pro surcharge, which a prefix match had given them.

- `dev.signature_models`: `model_from_signature` builds a frozen `extra="forbid"` pydantic model with one field per parameter of a class or function (names, annotations and defaults from the signature, `overrides` for `Literal`/`Field` constraints, `exclude` for parameters the caller must not set), so a config that used to forward a `dict` of keyword arguments rejects a typo, a wrong type or an out-of-range value when it is created. `render_model_source` writes the same model as a module for committing (it does not import the target), `signature_drift` lists every way a model no longer matches the live signature for a meta-test, and `python -m pyutilz.dev.signature_models pkg.mod:Class -o file.py [--check]` regenerates or verifies it.

- `system.monitoring.job_completed(..., retry=True)`: a heartbeat that fails transiently (network error, timeout, 408/425/429,
  5xx) is redelivered from a background daemon thread with exponential backoff (5 s doubling to 5 min, +-20% jitter) for as long
  as the process lives, instead of being logged once and forgotten. A long-lived scraper whose final ping hit
  `Failed to resolve 'cronitor.link'` raised a "Missed Event" for a healthy job. One pending heartbeat per (endpoint, state): a
  newer failure replaces the older one and any successful send cancels it, so the queue is bounded by the number of monitors;
  a refusal a retry cannot change (403, 404, ...) is not retried; a heartbeat still undelivered after `RETRY_MAX_AGE_SEC` (6 h)
  is dropped with a warning; an `atexit` pass makes one last attempt within `EXIT_FLUSH_BUDGET_SEC`. The call still returns
  after the first attempt and logs exactly what it did before; `retry=False` restores the single shot.

### Fixed

- Claude Code, SDK backend: after an answer that ended early the next call of the same task was cancelled; the message stream is now closed by the task that opened it
- `ClaudeCodeProvider`: an answer that hits the output ceiling raises `LLMTruncationError` with everything written so far in `partial_text`, on both backends. The CLI went on by itself, sometimes after replacing the prompt with a summary of it, and only the text of the last turn came back as the whole answer.
- `secrets_scrub.DSN_PASSWORD_RE` and the throttle state in `dev.logginglib` are importable again; their removal broke consumers at import.
- `json_pg_dumps`: text outside Latin-1 is quoted without a connection too; it raised, or lost letters.
- `stats.normality`: the statistics are exact for values far from zero with a small spread.
- `compute_code_version` counts the arguments of `njit` on Python 3.8 too.
- `kernel_tuning`: tunings of one Python or numpy environment no longer push out those of another on the same machine.
- `kernel_tuning`: twin machines or containers with a shared cache folder no longer steal each other's running sweep.
- `kernel_tuning`: a forked child no longer hangs on a lock that a thread of the parent held.
- Removed the unused llm._messages.images_on_disk; pip installs time out after an hour; a failed taskkill and unreadable stale prompt files are logged.
- Claude Code: rate-limit reset times in any zone and just passed, no pause after the last attempt, correct cache-miss count, private prompt folder, taskkill by full path
- Claude Code: images are refused instead of answered unseen; a call is bounded by timeout on both backends, including a child that never reads its prompt
- `ClaudeCodeProvider`: every prompt reached the model with a line holding `-` in front of it, because the CLI takes that argument as text and not as "read stdin". When stdin arrived empty, the model answered the dash; now the CLI refuses such a call.
- `ClaudeCodeProvider` (SDK path): the CLI sent every prompt a second time, to Haiku, to write a title for a session that is not kept, and that call was billed with the answer. It is switched off.
- `ClaudeCodeProvider`: a failed call raises `ClaudeCodeCallError`, which `except LLMProviderError` catches. It was a bare `RuntimeError`, or a bare `Exception` from the SDK (it is still a `RuntimeError`).
- `ClaudeCodeProvider` (SDK path) is confined as the CLI path is: it runs in an empty temporary directory, so the `CLAUDE.md` files of the caller's repository no longer go into every prompt; permissions are refused instead of bypassed; no session is stored; and an error or a cancel ends the CLI's whole process tree instead of leaving it running on Windows.
- `ClaudeCodeProvider`: with an installed claude-code-sdk version it has no patches for, the CLI backend is used. The unpatched SDK was used before, which puts both prompts in the command line.
- `ClaudeCodeProvider` no longer starts a `claude.cmd` lying in the current directory, where Windows looks first, and finds a native install under `~/.local/bin` that PATH does not name.
- `ClaudeCodeProvider`: a line of the CLI's output that is valid JSON but no event ended a paid call with an `AttributeError`; it is skipped.
- `kernel_tuning` cache: a host without cupy (or without an optional distribution) is no longer logged as a warning; it is a debug record.
- Modules import stdlib and third-party libraries directly, so security gates see their calls; a failed CUDA probe is retried instead of being cached for the process
- `jsonlib.dumps` writes integers beyond 64 bits instead of raising with orjson.
- polars `drop_constant_columns` also drops a column of nulls that has no type.
- The id cache of `get_id_by_key_field_and_insert_if_needed` is read once, so another thread emptying it cannot raise.
- CPU probe and cupy version read are cached; the repeated-probe check now fails on new findings.
- nan and inf in settings and provider answers are refused; several failures that were silent are now logged; llm token and price caches no longer overwrite a newer answer.
- `debugged` refuses coroutine and generator functions, whose errors it never saw.
- The host route key no longer depends on which BLAS libraries were imported first.
- Large JSON integers stay exact with orjson, and only jit decorator arguments change a kernel's code version.
- Submodules imported through a legacy alias are the real modules, and text helpers no longer load joblib or portalocker.
- Job and layout names are URL-encoded, and every submodule of core, dev and system is reachable as an attribute.
- A backup run skips files that vanish after the scan; database and Redis connections notice a silently dropped tunnel.
- numba_launchable_with_shared counts the static shared memory of compiled kernels.
- The tuner registry refuses tolerance keys it does not check and warns about two kernels under one name; max_dims, which nothing read, is gone.
- Kernel tunings are keyed by the current GPU, a partly failed GPU probe is no longer kept on disk, and a normal first start logs no warnings.
- A failed read of the shared kernel cache no longer overwrites other machines' tunings, and a slow store no longer blocks kernel lookups.
- A plain string in browser.init() or as an index query is no longer taken letter by letter.
- Small audit fixes: JSONL with Unicode separators, pre-1970 timestamps, `ensure_installed` name mapping, a single string where a list is expected, partial benchmark failures.
- GPU launch helpers retry a failed property read and respect `max_width`; a stale sweep marker has one new owner.
- Kernel tuning cache: a remote eviction sticks, bracketed paths and damaged files work, reset() rereads disk, and lookups hand out copies.
- `get_url` keeps API keys from other hosts on a redirect and names a missing package; Prefect waiting no longer passes on a failed query; sweeps handle complex and namedtuple outputs.
- Attempt archives number concurrent calls correctly and survive surrogates and early stops; sparse builders take a shape; a read error no longer drops a cached pickle.
- A failed GPU probe is repeated, `occupancy_aware_block_size` uses the current device and respects its limits, and attribute queries keep the selected device.
- Forced retunes keep the old tuning until a new one is measured; a kernel's environment override and in-process evictions take effect; GPU grouping uses CUDA ordinals and full names.
- `unserialize` raises on truncated or damaged data; `str_to_class` calls a class without arguments; `applyfunc_parallel` takes `n_jobs` of 0 or -1; `mem_map_array` removes its files at exit.
- Heartbeats: a failed job reaches Cronitor as `state=fail`, a success drops an older pending ping, a forked child sends its own; `log_duration` masks secrets and logs a slow call that raised.
- Overlapping `suppress_stdout_stderr` blocks restore the real streams; `ObjectsDumper` saves arrays and writes a checksum that the loaders check; file names are cut by bytes.
- `retry_with_backoff`, `CircuitBreaker.protect`, `timeout_wrapper` and `log_duration` work with coroutine functions and refuse generator functions.
- `SingleFlightCache` gives every waiting caller the fetched value and works with a second event loop; `TomlLiveConfig` reads "false", nan, scalar sections and a byte order mark as meant.
- `normalize_sentence` removes abbreviations written with dots, hyphens or lower case, and every copy of one.
- `sentences_similarity` works without `jellyfish`, scores Thai, Indic and emoji text like the numba path, and finds decomposed stop words.
- `strip_doubled_characters` no longer hangs on an empty entry; `shorten_path` replaces the prefix only where the path begins with it.
- `strip_ai_patterns` no longer removes words that belong to a sentence ("No problem was found") and keeps verb forms ("utilizes" gives "uses").
- `strip_ai_patterns` and `fix_dashes` leave code, links, file names, indentation and columns as they are.
- `humanize` protects the copy of a repeated text that the passed span points at, not the first one.
- `introduce_typos` makes the number of typos asked for whenever the text has a place for them; `strip_emojis` removes flag tag characters.
- Hardware probes and `dev.ci_log_analyzer` start no program from the current directory; on Windows a planted `nvidia-smi.exe` or `gh.exe` was run.
- `register_scraper` can be called again after a failed insert; the node stayed without its hardware record and first heartbeat.
- The first CPU sample of `UtilizationMonitor` and `get_system_info` is a measurement; it was always 0.0.
- `UtilizationMonitor.start()` after `stop(timeout=...)` goes on sampling; the monitor ended without a word.
- `dev.ci_log_analyzer` finds failed tests whose id contains a space and lines in colour; it dropped them.
- `get_system_info` loses only the part whose probe fails; every later part was missing as well.
- `trim_windows_process_memory(pid)` trims the process with that id; it took the id for a handle and failed.
- `get_own_memory_usage` follows a drop below 0.1 GB from the second reading on; it went on returning the old value.
- `show_tracemalloc_snapshot` leaves a trace of the caller running; it stopped it.
- The names of Windows power plans are read in the language of the system, and so are answers of `lscpu` and `dmidecode`.
- `parse_dmidecode_info` keeps part numbers as texts and every list of a section, and returns None when `sudo` refuses.
- `dev.block_extract` hands back every value that later code reads: also from a `match` pattern, from a walrus in a comprehension and for the next pass of a loop.
- `dev.block_extract` keeps texts over several lines as they are, reads `__init__.py` and other encodings right, and leaves both files alone when a move fails.
- `dev.freevar_analysis.split_out_module` gives back every name that the moved code binds and leaves imports in place; tuple assignments, import guards and late imports broke the module.
- `OpenRouterBatchClient.run` finds the batch of an interrupted submit again; OpenRouter lists it under another model name, so the requests were paid for twice.
- `OpenRouterBatchClient`: one unreadable entry no longer hides all other results of a batch, and a page of HTML no longer ends the wait.
- Cost estimates of `OpenRouterProvider` contain the higher prices for long prompts and for certain hours; `get_session_cost()` names that part `long_context_surcharge_usd`.
- While OpenRouter's list of models cannot be read, the last one stays in use and calls do not wait ten seconds each; prices and limits were lost.
- `list_openrouter_models` returns rows of the caller's own; a change to one changed the prices of every `OpenRouterProvider`.
- `OpenRouterProvider(provider_only="Anthropic")` and every other option with names take one plain text as one name; its letters were sent.
- `OpenRouterProvider` asks for an endpoint that can reason also when `exclude` keeps the reasoning out of the answer.
- Ctrl+C ends `list_openrouter_models(return_only_healthy=True)` after the requests under way; it waited for all of them.
- Prices and limits of the OpenAI, Gemini and xAI models are those of December 2026; many were outdated or missing. Google's announced prices of 2027 apply from their day on.
- OpenAI, Gemini and xAI models that the price tables lack cost as much as the nearest listed one; they were priced as a cheap model that is gone.
- LLM requests that let the model think wait at least 20 minutes, on xAI an hour; they were cut after four minutes, repeated and billed again.
- `thinking=False` asks GPT-6.2 and 6.3 for the lowest effort they take; the API refused `none`, and the model thought at its default effort.
- `OpenAIProvider` sends the `temperature` together with `thinking=False` where the model takes both; it left the temperature out.
- `tools=` works with `gpt-6-sol` and `gpt-6-luna`, which take tools only without thinking; the API refused each such request.
- Gemma 4 in `GeminiProvider`: a thinking level instead of a budget, no price, and a window of 262,144 tokens.
- OpenAI-compatible LLM providers give up connecting after 10 seconds; the long limit for the answer applied to the connection as well.
- `GeminiProvider` always asks version `v1beta` of the API: with `google-genai` 3 cached contents and models such as `gemini-flash-latest` were refused.
- `AnthropicProvider` works with `anthropic` 1.x and 2.x, where almost every call failed; the `llm` extra needs at least 0.41.
- `GeminiProvider` uses `httpx` even where `aiohttp` is installed: before `aiohttp` 3.10 every API error came out as an `AttributeError` and was not repeated.
- `AnthropicProvider` streams every answer; one that took longer than two minutes was cut off, repeated and billed again.
- `AnthropicProvider` asks again when a stream breaks off or reports an error; it failed or returned the fragment as the answer.
- `AnthropicProvider.generate_message_batch` survives a failed poll, sends refused requests again and reports an answer without text as an error.
- `AnthropicProvider` raises `JSONParsingError` when the answer does not follow the schema; it returned the text.
- `AnthropicProvider` fails at once when the monthly spend limit is reached; it repeated the request for up to two hours.
- Claude names with `[1m]`, `global.`, `us-gov.`, a dot (`claude-sonnet-4.6`) or the version first get their own price and limits, not those of an unknown model.
- Claude names of a regional endpoint, such as `us.anthropic.claude-sonnet-4-6`, cost 10 % more from the 4.5 models on, and 20 % more in AWS GovCloud, as the clouds charge.
- `AnthropicProvider` goes on trying when connecting takes too long; after three times it gave up, as if the model were silent.
- `GeminiProvider` waits as long as Google asks for in the body of a 429 (`retryDelay`); it asked again after five seconds.
- `GeminiProvider` asks again when an empty reply or a web page comes in place of the answer; it raised a safety block or `JSONDecodeError`.
- `max_concurrent` above 100 has an effect in `GeminiProvider` and the OpenAI-compatible LLM providers; they opened no more than 100 connections.
- `thinking=` values that a Gemini model does not take (`max` on 2.5 Flash, `medium` on 3 Pro) become the nearest one it takes; the API refused them.
- LLM token counts take `<|endoftext|>` and other special tokens in a text as plain text; the call failed with `ValueError`.
- Counting the tokens of 100,000 equal characters no longer blocks an LLM call for seconds, nor does a million crash it.
- `count_tokens` tries again to load an encoding after five minutes; one failed download left the whole process with estimates.
- `repetition_loop` finds loops of newlines, of spaces and of padded table rows.
- Images of type `image/jpg` and data URIs with parameters or percent encoding reach Anthropic and Gemini; unsupported types are left out with a warning.
- OpenRouter lookups of credits, speech prices and generation data return None with unusable proxy or certificate settings, as documented; they raised.
- `OpenRouterProvider` copies the lists and dicts it is given, so changing them later affects neither its requests nor its `route_fingerprint()`.
- `OpenAIProvider` prices `gpt-4o-2024-05-13` at its own 5 and 15 dollars per million tokens; it used the lower rates of `gpt-4o`.
- LLM requests after the first `asyncio.run` go through the proxy from `HTTP_PROXY`/`HTTPS_PROXY`; they went out directly.
- `GeminiProvider`, `AnthropicProvider` and `OpenRouterDecisionsClient` work in every further `asyncio.run`; requests failed with "Event loop is closed".
- LLM providers close their connections when an event loop ends; every `asyncio.run` used to leave one open until the program ended.
- `generate_stream` no longer loses the text of a chunk that contains U+2028, U+2029 or U+0085.
- A stream chunk that cannot be read ends `generate_stream` with an error; its text was missing from the answer without a word.
- A reply cut at `max_tokens` inside a tool call raises `LLMTruncationError`; it returned an empty text and the broken call.
- `generate_stream` with `n` above 1 yields the first answer only; it mixed the pieces of all answers.
- `DeepSeekProvider(wait_on_insufficient_balance=True)` waits until the account is topped up; it gave up after five minutes.
- `XAIProvider.generate` takes `tools`, `tool_choice` and `extra_body` like the other providers.
- `last_json_schema_applied` is False after an answer that came without the schema because the request had to be repeated.
- Session costs include the tokens of a stream that failed.
- An LLM key with a line break at its end works, and one with a line break inside is refused at once; their requests failed and were repeated for hours.
- The file named by `PYUTILZ_LLM_ENV_FILE` may begin with a byte order mark; the key in its first line was not found.
- A misspelled or `nan` number in a `PYUTILZ_` variable gives a warning and the default; it broke an import or switched a limit off.
- `core.image.get_image_properties` leaves the info of an opened image alone, and always puts Pillow's switch for truncated images back.
- `core.image.get_image_properties` names the extra to install when Pillow is missing.
- `db.safe_execute` recognises a lost connection that an old libpq reports as an ordinary error, and opens a new one.
- The extras `web` and `system` bring `setuptools` on Python 3.12 and later, where `undetected-chromedriver` and `GPUtil` could not be imported without `distutils`.
- `polarslib`: the peak features of Decimal columns count no extra peaks in the streaming engine of polars, the default one of version 2.
- `pandaslib.remove_constant_columns` and its siblings no longer take a varying column for a constant one of the same name.
- `numpylib.smart_ratios` no longer wraps around for unsigned or narrow integers, and `div0` divides pandas Series.
- `numpylib.get_topk_indices` ranks a real infinity above NaN.
- `write_bytes_checkpoint` saves every committed row of an open SQLite database; a restored database no longer gets rows from the log of the lost one.
- `benchmark_dataframe_compression`: a missing package or a failing codec no longer drops the engines and codecs after it.
- `pyutilz.data.pandaslib` can be imported without polars.
- `create_ts_features_polars`: sums, products, correlations and polars-ds statistics of narrow integer columns no longer overflow, those of Decimal columns are no longer rounded.
- `create_ts_features_polars`: time differences shorter than a second are no longer counted as zero.
- `create_ts_features_polars`: the `xi` correlation and the order of equally large entities are the same in every call; `Enum` columns count as categorical.
- `check_cpu_flag` no longer reports a flag as missing when one of the probes of py-cpuinfo has failed.
- Importing `pyutilz.data.polarslib` keeps the allocator settings that the user has in `_RJEM_MALLOC_CONF`.
- `write_config_file`, `serialize` and `save_tokens_to_file` leave the older file as it was when the write fails.
- `read_config_file` accepts a space after the comma in `variables`, and a file with a byte order mark.
- Writing a file that another program has open for a moment on Windows waits instead of failing.
- `cloud.get_from_s3_or_cache`: a damaged zip no longer leaves a broken object that passes for the real one, and is not downloaded for ever.
- `cloud.mailru`: names with a space, `#`, `?` or a letter outside ASCII lead to the right file.
- `cloud.mailru.open_public_file` raises `IncompleteRead` when the connection breaks, instead of ending as if the file were complete.
- `web.browser`: a proxy with a password works in current Chrome; its extension was no longer loaded, and Chrome connected without the proxy.
- `web.browser`: `logout_signs` given as a text, as by default, is one sign; each of its letters counted before.
- `web.browser` gives up when the browser dies 20 times in a row instead of starting it for ever.
- `web.browser` refuses a proxy without a host, port or user name instead of using the text "None".
- `web.proxy.requests_session` uses the proxy of the provider even when `HTTPS_PROXY` is set.
- `web.proxy` with `port_range=0` connects to the base port instead of the port after it.
- `graphql.beautify_gql_query` no longer cuts a query at a `#` inside a string, and keeps block strings as they are.
- `web.proxy.parse_ip_response` returns only IP addresses; an error code such as `503` in the body is no longer taken for one.
- `filemaker.post_filemaker_record` no longer creates a record several times when an answer is lost; it raises and says that the record may exist.
- `filemaker.init` leaves the earlier settings in force when it fails.
- `web.get_url` and the downloads no longer accept a body cut short when urllib3 1.26 is installed.
- `web.get_url` no longer writes passwords and keys of the parameters and the body to the log.
- `web.get_url` goes on through another port after a timeout, and `proxy_max_port` is drawn as well.
- `web.get_ipinfo(use_urllib=True)` returns None for an answer that is not JSON instead of raising.
- `CachedHttpClient`: a body cut short is asked for again instead of being cached as the whole document or ending the batch.
- `CachedHttpClient` reads a page in the encoding that the server or the page names, and JSON that starts with a byte order mark.
- `CachedHttpClient`: a damaged cache entry, an address that cannot be sent and a redirect to another scheme no longer raise.
- `CachedHttpClient`: `retries=0` sends one request, `get_text(cache_failures=True)` uses the stored answer, the offline variable accepts `on`.
- `psycopg2_pool`: a borrowed connection has no open transaction, so `autocommit = True` is accepted; the modes a borrower sets end when it is released.
- `psycopg2_pool` works with a database that lacks the `vector` extension when pgvector is installed.
- `psycopg2_pool` and `db`: a forked child process opens connections of its own instead of sharing the sockets of its parent.
- `psycopg2_pool.managed_connection` logs a warning when the block caught a database error, since PostgreSQL then saves nothing of the block.
- `safe_delta_write` takes one lock per table, whether it is given as a path, a `file://` URI or a link.
- `safe_delta_write` no longer reports a `Timeout` raised by the operation itself as a skipped write.
- `db.regjobs_poll` gave a running singleton job to a second node until the first one had sent a heartbeat.
- `db.build_upsert_query` without a history table built a statement that PostgreSQL refuses, and ignored `returning_fields`.
- `db.build_upsert_query` ignored `on_conflict_update_values` for fields that `on_conflict_update_fields` did not name.
- `db.build_upsert_query` set the update time to NULL when the history table had no copy of the check time.
- Two upserts with `timestamp_update_fields` in one transaction lost all rows of that transaction.
- `db.create_postgres_range_partitions` created only one partition for table names over 46 characters; such names are refused now.
- `db.insert_sqllite_data` rolled back uncommitted rows of the caller after a failed batch.
- `db.update_if_now` took names such as `knowledge_at` for `now()`.
- `db.safe_execute_values` returned only the rows of the last page, and a retry sent the earlier pages again.
- `db.safe_execute(cursor_name=...)` returned no rows, and the next statement overwrote a cursor returned with `return_cursor=True`.
- `db.connect_to_db` broke passwords with `@` or `%`, and threads that lost the connection together closed the new connections of each other.
- `db.read_db_settings` left a second namespace empty; `fetch_into` failed for a dict, and `log_to_db` for an exception or a dict.
- `db.get_table_fields(excluding=...)` did not exclude names written after a blank.
- `redact_secrets` left passphrases, private and access keys, cookies, values with escaped quotes, many API tokens and cut-off private keys readable.
- `redact_secrets` masked ordinary words and numbers, such as `author: ...`, `Basic usage` and `max_tokens=4096`.
- `logged` and `initialize_function_log` stored passwords in clear text when they were passed as positional arguments or read from the frame.
- `logged` on an `async def` function recorded a zero duration and no error.
- `RedisHandler` raised into the calling code when the arguments of a record did not fit its message.
- `log_activity` timed only the first run of a repeated activity; `duration` is now the total of all runs.
- `hash_object`, `hash_array_summary` and `compose_key` read all of a table and of nested, masked and structured arrays; `DiskCache` could return a result computed for other data.
- `DiskCache` no longer evicts or clears files it did not write; keys that differ only in case no longer share a file on Windows.
- `DiskCache.get` returns a miss, not an exception, for an entry whose class can no longer be imported.
- `read_stats_from_multiple_files(delete_after=True)` no longer deletes its own joint file when that lies in the source folder; repeated calls accumulate.
- `read_stats_from_multiple_files` reads files in name order, reads none for `max_files=0`, and ignores the folder's own name when matching `exclude`.
- `load_df` and `read_stats_from_multiple_files` refuse a pickle that does not match the `.sha256` file beside it.
- `polarslib.build_aggregate_features_polars`: weighted means leave out the weight of a missing value and no longer overflow on small integers.
- `polarslib.create_ts_features_polars(dtype=Float32)` keeps group keys, the time index and window boundaries as they are; large ids used to be merged.
- `nans_filler` reaches every time-window feature that can be undefined; most used to get 0.0.
- Time-weighted EWM features work together with `subgroups`, and the order of features no longer differs between runs.
- `bin_numerical_columns` no longer puts large integers into the first bin, keeps Boolean, text and constant targets, and clips outliers despite many NaN.
- `dagostino_k2` no longer reports p = 1 for samples with very light tails, and constant samples are recognised whatever their value.
- `optimize_dtypes` no longer changes values: ids and dates beside a missing value, eight-digit decimals, texts such as versions, integer columns that share a name.
- `ClaudeCodeProvider` (SDK path) on Windows with an npm-installed CLI: cmd.exe cut the command at the first newline of the system prompt, so the model, the disabled tools and the MCP restriction were lost, the user's default model answered, and text after an `&` could run as a command. The system prompt now always goes through a file, on every platform, and a `claude.cmd` command with a shell-significant argument is refused.
- `ClaudeCodeProvider` raises `ClaudeCodeModelMismatchError` when the answer was written by another model than the requested one (also after the CLI's own fallback on a refusal); before, that text was returned as the requested model's answer.
- `ClaudeCodeProvider` (SDK path) on Windows: a system prompt that pushed the `claude` command line past the 32,767-character CreateProcess limit failed with `WinError 206`; above 24,000 characters the prompt now goes through a content-addressed `--system-prompt-file` (`claude_code_cli.system_prompt_argv_to_file`, `cached_system_prompt_file`).
- `KernelTuningCache`: when a tuning file cannot be written (the rename fails three times), the warning now names the path and the `OSError`. Before, this was logged at debug level, so an offline `ensure` run reported a sweep that "persisted 0 regions" with no cause shown.
- `kernel_tuning`: offline tuning (`tune_spec` / `retune_all` / the `refresh` CLIs) no longer dies with `TypeError: fallback() missing ... 'n_samples'` when a sweep persists nothing. `_run_spec_tuning` handed the spec's fallback - a callable OF the dims - to `get_or_tune` with `dims={}` and ignored its value, so any empty sweep called it bare. It now passes no fallback. And a sweep that RAISES is reported at WARNING (`the sweep for <kernel> raised <Type>: <msg>`): it was swallowed at DEBUG, which made it indistinguishable from a sweep that found nothing - both persisted zero regions with no explanation. The old tests used a dict fallback and so never exercised the callable one.
- `kernel_tuning.registry._group_gpus_by_model` (and so `retune_all` / `mlframe-tune-kernels refresh-all`) read `GPUtil.GPU.compute_capability`, an attribute GPUtil never had, so the call raised `AttributeError` on any real host; the old test hid it by giving its fake GPU objects that attribute. The capability now comes from CUDA (`_gpu_compute_capability`: cupy, then numba), and the tests use fakes with only the attributes `GPUtil.GPU` really has.
- `[llm]` requires `google-genai>=1.52` (Python 3.10+): the Gemini provider sends `ThinkingConfig.thinking_level`, which
  older versions reject as an extra input, so the declared `>=1.0` floor installed a version that failed every Gemini 3 request.

## [1.1.0] - 2026-09-26

Milestone: the LLM layer after the 2026-09-26 audit wave (OpenRouter, providers, shared core, CI, general). Every
finding and its disposition is under `audits/implemented/2026-09-26/`.

### Added

- `LLMProvider.route_fingerprint()`: SHA-256 of the sorted-JSON route payload, stable across equal configurations (a
  tuple and a list of the same items digest the same). `OpenRouterProvider` digests the model plus every routing and
  request-shaping constructor kwarg (`_ROUTE_FINGERPRINT_ATTRS`); credentials, concurrency, attribution headers and the
  client-side 404 retry policy are excluded by name, and a meta test fails on any unclassified new kwarg. Response
  caches and benchmark ledgers key on it.
- `LLMStreamInterruptedError` is exported from `pyutilz.llm` and `pyutilz.llm.exceptions` (still importable from
  `openai_compat`). `pyutilz.dev.attempt_archive` records it as the new `"interrupted"` outcome instead of `"truncated"`.
- `Pricing.cache_write`; OpenAI-compatible `get_session_cost` prices tracked cache writes at that rate.
- `LLMProvider.generate_json(json_schema=...)`, forwarded to `generate` when given.
- A total per-call retry deadline, `PYUTILZ_LLM_MAX_CALL_SECONDS` (default 7200, 0 = none; checked only between attempts,
  so a long stream is never cut), and `PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS` (default 3, 0 = none).
- `generate_batch` forwards `images`, `thinking`, `json_mode` and `json_schema` from each request and warns about unknown keys.

- `ClaudeCodeProvider.generate` and `GeminiProvider.generate` take `thinking=` like every other provider. Claude Code sends the effort budget as MAX_THINKING_TOKENS in the CLI environment (0 for off); Gemini sends `thinking_config.thinking_budget` (a Pro model, which cannot stop thinking, is sent nothing for off). Both `generate_json` methods forward it instead of logging that it is ignored. The budgets (`THINKING_BUDGETS`) moved to `pyutilz.llm._thinking`, still importable from `anthropic_provider`.

- `pyutilz.llm.degeneracy.repetition_loop(text)`: the unit a decoder is repeating back to back at the end of the text (a "Hmm. Hmm. Hmm." collapse), or None. `StreamProgress` now also keeps `reasoning_tail` / `answer_tail` (last `TAIL_CHARS` = 4096 characters) so a watchdog task can detect a loop while the call is still streaming.
- `pyutilz.dev.attempt_archive`: keep every paid LLM attempt, with its raw text stored before anything
  parses it. `AttemptRecord` holds raw or partial text, outcome, tokens, reasoning tokens, cost (`None`
  when the provider reports none, never 0.0), generation id, upstream provider, finish reasons, duration
  and error. The content-addressed store takes a pluggable backend -- `DirectoryContentStore` writes
  `<sha256>.txt` atomically, `CallableContentStore` adapts a caller's writer such as a SQL insert -- and
  every backend returns `None`, never the digest, when the write failed. `archive_provider()` wraps a
  provider's `generate` (and `generate_stream`) on the instance, so `generate_json` and `generate_batch`
  go through it too; failed and cut-off attempts are recorded with their partial text. Metadata comes from
  `last_call_summary()` where the provider has one, else the individual `last_*` attributes. Written for
  glossum and autopsia, which both lost paid answers to retry loops, truncation and rollbacks.
- `pyutilz.dev.blast_radius`: assert that one write changes exactly the rows and columns it declares.
  Snapshot a SQL store (`sql_snapshot`) or keyed records (`records_snapshot`) before and after, then
  `assert_only_target_changed` fails for a changed row outside the targets, a column outside the declared
  set, a value that became NULL, an undeclared insert or delete, or a write that changed nothing. Every
  one of glossum's 2026-09-10 verdict data defects -- a verdict reaching sibling rows through an
  unbracketed OR, an UPDATE not scoped to its synset, a stored False reset to NULL, a fix writing over the
  producer's columns -- passed every persistence gate, because none compared what ELSE changed.
- `pyutilz.dev.persistence_sweep`, file-backed half: `written_files`, `file_sentinel_locations` (searches
  JSONL/JSON text in raw and decoded form, so escaped non-ASCII is found), `jsonl_records` and
  `records_holding` (typed values only on the records about one key; `True` never matches `1`, floats
  within a tolerance) -- the same sweep for a store made of files rather than a database.
- Vision support on EVERY provider, not only the OpenAI-compatible ones. `images=` already reached
  `LLMProvider.generate_json`, and `base.generate_json` forwards it to `generate` -- so on Anthropic
  it raised `TypeError: generate() got an unexpected keyword argument 'images'`, taking the whole
  call down rather than only the picture, and Gemini and Claude Code raised `NotImplementedError` by
  design. Each API wants a different envelope for the same two pieces, which is why forwarding the
  OpenAI shape could never have worked: Anthropic takes
  `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}`, google-genai
  takes `types.Part.from_bytes(...)`, and the Claude Code CLI takes no image argument at all -- but
  the agent behind it can open files, so each picture is written to a temporary file whose path the
  prompt names, and the files are removed when the call returns. `_messages.build_anthropic_content`,
  `_messages.build_gemini_parts` and `_messages.images_on_disk` hold the three shapes;
  `_messages.split_data_uri` is shared, so "malformed" means one thing rather than three. With no
  images every one of them returns the plain string it always did, so a text-only request body is
  byte-identical. A malformed or un-inlinable entry is DROPPED with a warning rather than sent: one
  bad attachment must not fail an evaluation that is still worth completing without that picture.
  Found by a live integration test in a downstream project, not by a unit test -- the mocks were
  modelled on the same absent parameter.
- `code_audit` scanner `override_signature_drift` - a CONCRETE base method that lacks a parameter two or more of its own overrides declare. Distilled from the September 2026 incident that took CI red on 22 legs: `thinking` was added to `generate_json` on the claude-code, gemini and openai-compat providers and not to `LLMProvider`, so every provider inheriting the base implementation - Anthropic among them - raised `TypeError` on a call the public API advertised. Nothing caught it: the pre-commit hook runs only `tests/test_meta/`, and the signature snapshot in `test_api_stability` records CHANGE rather than COMPATIBILITY, so refreshing it after the edit made it silent. Agreement among siblings is the signal, and three weaker rules were measured over `src/pyutilz`, `py-ci-shared/src` and `mlframe/src` and REJECTED rather than shipped: "an override accepts a parameter its base does not" keeps 6 hits of which the one not already covered by the sibling form is ordinary specialisation (`OpenAICompatibleProvider.generate_json` alone supports `json_schema`); "an override drops a parameter its base declares" fired once across all three trees, on a base hook's `_unused`-style parameter rename, i.e. zero real; and "the same parameter typed differently in base and override" fired nowhere. Exempt: `@abstractmethod` and stub-bodied bases (nothing inherits that signature at run time), a base with `**kwargs`, `@overload` stubs, dunders, ambiguous class names, and a base parameter differing from the override's only by a leading underscore. Verified against the pre-fix tree reconstructed from `e5efc40^`, where it reports the real defect and nothing else; it is silent on today's pyutilz and on `py-ci-shared`, and reports two instances in mlframe (`ModelPipelineStrategy.get_classif_objective_kwargs` missing `multilabel_config`, `prepare_polars_dataframe` missing `category_map`).
- Three `code_audit` scanners for tests whose PASS/FAIL depends on the MACHINE rather than on the code's behaviour, distilled from four separate rounds of CI-only failures that were green on the dev box. `wall_clock_assertion` flags an `assert` on an elapsed duration, inline or through the usual `elapsed = perf_counter() - start`: an upper bound fails where the runner is slower than the author's box, a lower bound fails where the clock is coarser than the interval (Windows' `time.time()` ticks at ~15.6ms), and there is no spelling of "took under N seconds" that is a statement about the code. `sleep_then_assert` flags a test that sleeps at least 0.1s in its OWN body (not in a nested workload stub, which is an input rather than a wait) and then asserts on what a background worker managed meanwhile -- the monitor test that motivated it asserted 1 sampling error and saw 32, 41 and 54 on three legs, because the count was the elapsed time in disguise. `deleted_attribute_read_unconditionally` flags an attribute read unguarded and then deleted to exercise its absence (`unparse = ast.unparse; del ast.unparse`), which errors on the one interpreter whose fallback the test exists for; `monkeypatch.delattr(..., raising=False)` states the precondition and is not flagged. All three are wired into the `tests/`-facing meta-test. Two neighbouring shapes were measured over the ~4900-test suite and REJECTED rather than shipped: an oversized generated input whose expected outcome is failure fired twice and both were caps the test itself configured, not an interpreter limit; and an expected value derived from `sys.version_info`/`platform`/`__version__` fired zero times.
- Six machine-dependent tests fixed by the above. Three monitor tests slept a fixed 0.5-2s and then asserted on what a sampling thread had done, and now poll for the sample itself; the suite's tightest timing bound (a 2.0s absolute cap on regex backtracking) is now a ratio against a baseline measured on the same box; and every `elapsed` in the timing tests is taken with `perf_counter` instead of the non-monotonic, coarse-ticking `time.time()`.
- Ten further `code_audit` scanners, shipped in five batches: `column_no_write_path` (a table column that is read but never written by any code path); `patch_target_is_a_reexport` (a `mock.patch` aimed at a re-exported name, which leaves the real definition unpatched); `test_asserts_against_production_constant` and `source_text_assertion` (test-quality defects -- an assertion that restates the production constant it should pin, and an assertion made against source TEXT rather than behaviour); `sentinel_cached_as_answer` and `shielded_resource_release_race` (state that outlives the failure that made it); `count_then_fetch_same_table`, `sql_selects_unread_column` and `sql_aggregate_before_cast` (work the database does twice or not at all); and `docstring_numbers_moved_to_config` (a docstring still naming a number whose home is now a config value).
- `pyutilz[speedups]` (orjson), included in `[all]` and installed by CI. Nothing imports orjson unconditionally - every use site falls back to the stdlib encoder - so the group only ever makes an existing path faster, and it was previously undeclared, meaning the measured 25-32x `json_pg_dumps` win reached only the environments that happened to have it.
- CI now runs on Windows and macOS, not just Linux: `ci.yml`'s test matrix is ubuntu-latest x windows-latest x macos-latest across all seven supported Python versions (3.8 and 3.9 on macos-15-intel, since setup-python publishes no arm64 build for them). The library has real platform-specific code - wmi/pywin32 probes, a cp1251 console path, POSIX permission bits, portalocker file locking - and a Linux-only matrix could never exercise the other two thirds of those branches. Every `run:` block in that job is pinned to bash so the Windows leg parses them the same way. `py-ci-shared`'s own self-ci.yml got the same three-OS matrix.
- Three `code_audit` scanners distilled from the 2026-09-01 wide mlframe audit, where 229 findings turned out not to be 229 independent defects: three shapes accounted for a third of them, each invisible at its own call site. `scan_additive_epsilon_denominator` flags `x / (d + 1e-12)`, which reads as a division guard and is not one -- the pad is harmless only while the denominator's natural scale stays far above it, an assumption about the DATA, and it does not guard the division but REPLACES the answer with a plausible finite value for every input; measured consequences in that audit were a slope reported as exactly 0.0 against a true 1.0, a spectral ratio wrong by 237x purely from rescaling the same signal, and a skew of 2.0 read as 0.25, which flips a basis-routing branch. `scan_non_neutral_except_fallback` flags an `except` handler that returns or assigns a non-neutral literal without logging above debug level: the substituted value is indistinguishable downstream from a real result, and is routinely non-neutral in the direction that DISABLES the check it feeds -- `0.0` for a max error is the BEST possible max error, `return True` from a VRAM probe is the value that ALLOWS the upload, `-inf` GUARANTEES rejection -- so a safety mechanism switches itself off in exactly the conditions that trip it; `None` and `ImportError`-only handlers are exempt, and it keys on the substituted VALUE rather than on breadth of catch (`broad_except_swallow`) or escalation (`log_only_except`). `scan_nondiscriminating_test_functions` flags a `test_*` function that cannot fail for the reason it names -- no assertion at all, every assertion behind an `if`, `except AssertionError: pass`, an `if` body of `pass`, or an imperative `pytest.xfail(...)` discarding the measurement just taken; where `vacuous_assertion` judges the assertion EXPRESSION, this one judges structure, so the two do not overlap. Each is verified against an injected violation of every shape it claims to catch and against healthy code it must not flag -- a checker for tests that cannot fail would otherwise be an instance of the very defect it exists to find.
- Four preventive meta-tests, each closing a defect class that recurred in every audit wave rather than a single finding. `tests/test_meta/test_shared_checks_wired.py` consumes the seven `py_ci_shared` checks this repo had never wired up (module-LOC budget, per-job CI `timeout-minutes`, reviewed `continue-on-error`, entry-point resolvability, markdown-link targets, git-dependency pinning, CI reachability of every `tests/` subdir) — `ci.yml`'s `ci-required` job gained the `timeout-minutes` it was missing as a result. `tests/test_meta/test_gate_integrity.py` requires every scope narrowing on a blocking gate (`--ignore C901`, a `files=` regex, a `[tool.ruff] exclude`) to carry a written reason in an in-repo declaration map, keyed by tool and flag rather than by line, and fails on a stale declaration as well as an undeclared narrowing; it also asserts the CI coverage floor equals `[tool.coverage.report] fail_under`. `tests/test_meta/test_prose_numeric_claims.py` and `tests/test_meta/test_docs_inventory_parity.py` replace hand-typed counts and inventories in the prose files with computed parity assertions.
- The whole-project mypy hook now runs through `py_ci_shared.mypy_gate` instead of `python -m mypy`. mypy exits non-zero on an internal crash, but a crash can also truncate a run that would otherwise pass, so an exit code alone cannot distinguish "checked 216 files, found nothing" from "aborted inside a third-party stub after 40". The wrapper requires mypy's own `Success: no issues found in N source files` line, and `--min-files 200` additionally fails a run whose scope has silently narrowed.
- `scripts/prove_meta_checks.py` — builds a defective copy of the repo's config/prose surface under a temp dir, one mutation per historical finding, and asserts each new check fires on it. Run it after touching any of the four meta-tests above; a check that cannot be shown to catch the thing it exists for is decoration.
- `pyutilz.web.proxy.decodo.ALLOWED_LOCATIONS` — the account's full residential exit inventory (164 `gate.decodo.com` endpoints across 78 countries, as returned by Decodo's locations API), each entry carrying its `country-xx-city-yyy` username segment plus the random port (new IP per request) and the sticky port range (one IP for the life of a session). The exit is selected by rewriting the proxy USERNAME rather than by a separate setting, so a caller rotating exits has nowhere else to look the segment up at runtime. Deliberately the COMPLETE inventory; which subset a given job may use is the job's policy, not this module's.
- `pyutilz.web.proxy.decodo.ALLOWED_COUNTRIES` — the 143 exit countries available on the DATACENTER endpoint (`dc.decodo.com`). Not derivable from `ALLOWED_LOCATIONS`: city-level targeting is a residential-gateway feature, and appending a city segment to a datacenter username raises `ProxyError` (verified against a live account), while every `ALLOWED_LOCATIONS` entry names a city. The leading unpinned entry is a real option — omitting the country segment gives an unpinned exit — not a placeholder.
- `pyutilz.data.git_checkpoint_cache` — a git-tracked gzip backup for a machine-local cache, with auto-restore when the local copy is missing or empty. Extracted from a downstream project's LLM-cache durability fix, where the identical pattern (refresh a checkpoint on every write, auto-restore from it when `~/.cache` is wiped/moved) had been copy-pasted four separate times across that codebase's various LLM-backed caches before being pulled out here. Two shapes: `write_json_checkpoint`/`read_json_with_checkpoint_fallback` for an in-memory JSON-serializable object rewritten wholesale each write (the common `{id: verdict}`-style cache), and `write_bytes_checkpoint`/`read_bytes_with_checkpoint_fallback` for a cache that is itself a flat file on disk (a JSONL ledger, a SQLite dump) — checkpointed as a byte-for-byte gzip copy, no re-serialization. Both write paths use the same atomic-rename discipline as the rest of this package. Not a substitute for a real backup strategy on irreplaceable data — scoped to a locally-regenerated cache (an LLM call result, a scraped API response) whose loss costs re-computation time/money but not correctness.
- `pyutilz.dev.code_audit.scan_domain_vocabulary_leak` — a ratchet on the cost of a refactor you have deliberately NOT done yet. A codebase grows one product, a second product is meant to reuse its machinery, and the reusable half gets named ("the provenance envelope", "the corroboration rule") long before it is extracted — correctly, because a speculative refactor with no second consumer rots. What is not safe to postpone is knowing whether the split is still cheap: entanglement arrives one identifier at a time, in code nobody thought they were making domain-specific. The caller declares a `BoundarySymbol` list (symbols claimed domain-neutral) plus a vocabulary of domain terms, and any term inside a boundary symbol's source span — identifier, string, docstring or comment — is a finding. Symbol granularity, not module: before the split the neutral concept and the domain concept live in the same file by definition, so a module-level rule reports every such file and says nothing. Prose is scanned because a docstring is where a reader's model of "what this code is about" is formed. A companion `boundary_symbol_missing` (P1) fires when a declared symbol no longer exists, so a rename cannot silently empty the boundary and leave the check passing by vacuity; finding details lead with symbol and term and put the occurrence count after the ` -- ` separator, so a ratchet keyed on the truncated head tells two leaks in one symbol apart without failing the build when a count merely goes DOWN. `OPT_IN_ONLY`: silent until configured, since a boundary is a claim only the project can make.
- `pyutilz.dev.code_audit.field_text_agreement` — a deterministic cross-check for a defect shape the AST scanners cannot see: **a structured field that duplicates information also present in free text, where the two are never compared.** Each half validates alone (the enum against its member list, the prose against the source it was copied from) so the pair can disagree indefinitely; found in a forensic knowledge base where `temporal_class = "postmortem"` sat beside an endpoint named "vital hanging". A field/text pair is a `FieldTextRule` table entry — cue phrases per field VALUE, positional `anti_cues` for homographs ("vital hanging" vs "injury to vital organs"), `partitions` for values that can co-hold, or a `resolver` when a caller's dependency parse must decide whether a cue GOVERNS the claim rather than merely appearing near it. Three outcomes, not two: `AGREE`, `CONTRADICT` and `UNCHECKABLE`, with `FieldTextReport.coverage` published beside the counts, because a checker that silently passes every row it could not read reads as a clean bill of health it has not earned; a neutral field (`na`, `unstated`) beside a real cue is a CONTRADICT of kind `unfilled_but_cued`, not agreement. Deliberately NOT registered in `SCANNERS`: every scanner honours `(root: Path, exclude_dirs) -> list[Finding]` and a record-level checker cannot, so registering it would break `run_all` rather than extend it — being unregistered it also cannot alter any project's committed baseline on upgrade, which is what `OPT_IN_ONLY` exists for. Hits render as `Finding` objects. Cue vocabularies are domain knowledge and stay with the caller.
- **Strict JSON-schema output** across the OpenAI-compatible providers: `generate()`, `generate_stream()` and `generate_json()` accept `json_schema=` and send `response_format={"type": "json_schema", ...}`, which CONSTRAINS generation instead of merely asking for valid JSON — a closed enum (fixed vocabulary, fixed severity levels) becomes impossible to violate rather than discouraged by the prompt. Capability is advertised by the new `LLMProvider.supports_json_schema()` (False by default, True for OpenAI-compatible endpoints, per-model catalogue check on OpenRouter requiring `structured_outputs`). A model without support degrades to plain JSON mode with a warning so mixed-model sweeps stay runnable, and `last_json_schema_applied` tells the caller whether the guarantee actually held — claiming an unverifiable guarantee would stop callers validating the enum they believe was enforced.
- `[dataframes]` extras group (`pandas` + `polars` combined); `[all,dev]` is now the recommended one-line install.
- `pyutilz.dev.code_audit` — AST-based scanner + CLI for four recurring bug classes (mutable defaults, late-binding closures, `x or DEFAULT` footguns, silent broad-except swallows). `python -m pyutilz.dev.code_audit <root>`.
- Kernel-tuning cache rewritten as immutable per-`(host, kernel, code_version)` files — no `filelock`, no lost updates under concurrent writers; legacy monolithic caches migrate automatically.
- `pyutilz.dev.benchmarking` sweeps gained `ranking="robust"` (default): interleaved min-over-reps ranking that stays correct on a contended GPU, where the old mean-based ranking could pick the wrong "fastest" config.
- Unified `get_account_credits()` / `check_account_limits()` across every LLM provider: `get_account_credits()` is native for OpenRouter/DeepSeek only; `check_account_limits()` is native for OpenRouter, header-fallback for Anthropic/DeepSeek, and an informative `NotImplementedError` for OpenAI/xAI/Gemini/Claude Code.
- OpenRouter provider: model catalogue browsing, live health pre-flight (`check_model_health`, `is_model_healthy`), full usage/cost capture (`fetch_generation_stats`, `last_call_summary`), authoritative per-request billed cost.
- `thinking=` on `generate()`/`generate_stream()` now accepts `"low"/"medium"/"high"/"minimal"` effort strings (previously bool-only), normalized per-provider.
- `tqdmu_lazy_start()` — starts the elapsed-time bar on first iteration, not construction.

### Changed
- py-ci-shared is pinned to one commit (6a8e382, v1.17.0) everywhere it is referenced, and CI installs it from `requirements-dev.txt` (it floated on master there while CI installed v1.16.1). On Python 3.9+ a missing gate package fails the meta tests instead of dropping them. Seven more gates run, zero-tolerance, and audit rounds are checked by `audit_round_format`.
- `code_audit`'s catalogue and attribute surface are now DERIVED from the scanner registry instead of hand-maintained beside it. `describe_scanners()` / `render_check_catalogue()` assemble every registered check's one-line summary from the scanner's own docstring and mark `OPT_IN_ONLY` membership automatically, printed by the new `python -m pyutilz.dev.code_audit --list-checks`; the package docstring, which had fallen thirty checks behind and marked one opt-in check out of sixteen, now points at that instead of claiming to be the catalogue of record. The submodule-cleanup block that kept the facade's `dir()` flat is likewise computed rather than a hand-listed tuple, which had gone fifteen submodules stale.
- One `is_test_file()` in the scanner package's shared `_base` module replaces thirteen private "is this a test file" predicates that answered the question six mutually incompatible ways. A project whose tests live in a `tests/` directory but do not carry the `test_` prefix used to be scanned by five of the test-focused checks and skipped silently by six others, with no error either way, so partial coverage and a clean result looked identical. The shared definition is the widest of the six (either pytest naming convention, or a `tests`/`test` path component) and takes an optional glob for a custom layout. Six further duplicated private helpers (`is_cached`, `is_locals_or_globals_call`, `module_level_names`, `dotted_name` and friends) moved to `_base.py` for the same reason - the decorator set that counts as "cached" was two different sets in two scanners - and the four pairs that only shared a NAME were renamed apart.
- `field_text_agreement` moved out of `pyutilz.dev.code_audit` to `pyutilz.dev.field_text_agreement`. It checks in-memory records, not source trees, so its presence inside a package whose every other module is a `scan_*(root, exclude_dirs) -> list[Finding]` made that contract false and left the API undiscoverable to anyone driving the package through `get_scanners()`. `pyutilz.dev.code_audit.field_text_agreement` remains as a re-export shim and the facade still re-exports every public name, so no import path changed.
- Every LLM provider's `_resolve_pricing` now returns one `Pricing(input, output, cache_hit)` record (`llm/openai_compat.py`). The same private method name previously carried a 2-tuple in xAI and a 3-tuple in DeepSeek, so the accessors indexed `[1]` and `[2]` for the same quantity; a sixth provider copying one file's tuple shape and its neighbour's accessors would have reported the cache-hit rate as the output rate, with nothing raising and only a silently wrong USD figure to show for it. The cache-hit fallback is implemented once on the base class, and `cache_hit=None` distinguishes "this provider publishes no cached-input rate" from a rate of zero.
- `thinking=False` on the LLM providers now asks for no reasoning at all, rather than for a minimal reasoning budget: the old mapping still billed 13-348 reasoning tokens per call where the caller had explicitly asked for none. Separately, a length-capped completion that came back empty is now reported as a truncation (`LLMTruncationError`) instead of raising the generic empty-completion error, so a caller retrying with a larger cap can tell the two apart. Distinct from the `thinking=` effort-string change logged below.
- README's `[web]`, `[nlp]` and `[dev]` extras descriptions now list every member of their group (previously omitting `grequests`, `fake-useragent`, `inflect`, `emoji-data-python` and the six pytest plugins), CONTRIBUTING's coverage-omit list names the scheduling package by its full path from the source root, which now resolves, and the memory-reduction figure in README carries the date it was measured. All four were found by the new checks, not by reading.
- `pyutilz.dev.dashlib.create_tabs` now wraps the tab-content area in a `dcc.Loading` overlay (new `show_loading` argument, default `True`). A dbc tab HEADER switches the instant it is clicked — that is client-side state — while the body waits on the Dash callback, which can be seconds when a tab queries a large database. The user is left looking at the new tab's header above the PREVIOUS tab's content, which reads as "this tab is done and looks like the last one" rather than "still loading". The overlay must wrap the div whose children the callback replaces, not the returned content: by the time that content exists, the wait is already over. `delay_show=250` suppresses the spinner for callbacks that finish quickly, so tabs that were already fast do not gain a distracting flash. Pass `show_loading=False` to opt out.
- **Packaging metadata overhaul** (2026-09-02 packaging + dependencies audit). No API change, but several install commands and assumptions move:
  - `py-ci-shared` is no longer in the `[dev]` extra. A PEP 440 direct reference (`name @ git+https://...`) anywhere in project metadata makes every PyPI upload fail with `400 ... Can't have direct dependency`, and `twine check` passes it silently. It now lives in the new **`requirements-dev.txt`**; contributor tooling installs with `pip install -e ".[dev]" -r requirements-dev.txt`. `publish.yml` gained a gate that unzips the built wheel and fails the release if a direct reference ever reappears in `Requires-Dist`.
  - Core `[project.dependencies]` is now nine packages — `numba`, `numpy`, `joblib`, `portalocker`, `psutil`, `pandas`, `tqdm`, `pympler`, plus `tomli` below Python 3.11 — each with its rationale recorded inline in `pyproject.toml`. Documentation that still described `pip install pyutilz` as "no hard deps" / "numba, joblib, portalocker" has been corrected.
  - Every redeclaration of a core dependency was removed from the extras groups (pandas from `pandas`/`polars`/`database`/`nlp`/`system`, tqdm+pympler from `pandas`/`polars`/`system`, numpy from `dev`), so a version floor is stated exactly once. **`[stats]` is now an empty documented alias** (`stats = []`) — its only member, numpy, is core — and keeps working purely for discoverability.
  - `[all]` = `pandas,polars,database,web,cloud,nlp,llm,system,stats,speedups`, and `pyproject.toml`'s `all` comment is now the single source of truth for the four deliberate exclusions: `gpu` (PyPI's cupy is sdist-only, so the extra triggers a full local NVCC build), `dash`, `prefect` and `tensorflow`. Consequence: `pip install pyutilz[all]` canNOT import `pyutilz.dev.dashlib` or `pyutilz.system.scheduling.prefect`.
  - Python-version constraints moved out of CI shell into metadata: `spacy>=3.0 ; python_version >= '3.10'` (`nlp`) and `google-genai>=1.0 ; python_version >= '3.9'` (`llm`), joining the existing `black`/3.10 marker in `[dev]`.
  - `pypiwin32` dropped from `[system]` (it was listed in the 1.0.0 release notes and is no longer declared anywhere).
  - PEP 639 licensing (`license = "MIT"` + `license-files`, the `License :: OSI Approved` classifier dropped, `build-system.requires` raised to `setuptools>=77.0`, `wheel` dropped since `setuptools.build_meta` declares it itself), a new `MANIFEST.in` so the sdist ships tests + CHANGELOG, `strict: true` in `mkdocs.yml`, and `timeout-minutes` on the publish workflow's jobs.
  - Note for contributors: `pre-commit` and `vulture` are still declared in no extras group and no requirements file — install them explicitly (`pip install pre-commit vulture`) or `pre-commit install` and the blocking `vulture-blocking` hook fail on first use.
- **CI/tooling overhaul**: pre-commit's blocking Ruff gate now matches CI exactly (`--select F,E9`, no ignore list) — previously a looser local ignore let unused-import/star-import/empty-fstring/unused-var debt land on `master` that CI would have caught. Black is applied repo-wide via `py_ci_shared.black_filtered_apply` (shared with mlframe; installed from `requirements-dev.txt`), which excludes two Black behaviors project convention keeps by hand (arg/collection-list explosion, blank-line insertion); a dedicated `Black (filtered)` CI workflow + badge tracks it.
- New `codecov-full` coverage flag and badge: `numba-coverage-nightly` is now chained after a green main CI run instead of being schedule-only, and its numba-disabled coverage is merged with ci.yml's into a combined `combined`-flag report — `@njit`-compiled code is invisible to coverage, so neither run alone reflects the real number. README/docs now render three codecov badges (plain, `numba-disabled`, `combined`).
- `py.typed` marker added — pyutilz imports now type-check for real in downstream consumers (mypy previously treated every import as `Any` across the package boundary with no marker present).
- `pyutilz.dev.code_audit` gained a redundant-test-fit-call scanner (5th check): flags an identical call to an underscore-prefixed local helper made from 2+ different `test_*` functions in the same file, since the call is deterministic and every occurrence after the first recomputes the same result.
- DeepSeek/xAI pricing and model registries refreshed (April 2026); DeepSeek default model switched to `deepseek-v4-flash`.
- `pyutilz.system`'s `parallel`/`monitoring`/`hardware_monitor`/`UtilizationMonitor` submodules are now resolved lazily (PEP 562 `__getattr__`) instead of eagerly imported, so `import pyutilz.system` no longer forces `[system]`'s pandas/psutil/tqdm stack onto callers who only need `pyutilz.system.system`. User-visible effects: a missing `[system]` dependency now raises at first attribute access (`pyutilz.system.parallel.<anything>`) rather than at `import pyutilz.system` time, and these names are absent from `dir(pyutilz.system)` / the module `__dict__` until first accessed.
- `pyutilz.dev.meta_test_utils.capture_signature()` now also captures each parameter's default *value* (for bool/int/float/str/None/tuple-of-those; other types collapse to a stable placeholder) — previously only `has_default` was recorded, so a silent default-value flip (e.g. `verbose: bool = False` → `True`) produced a byte-identical signature and was invisible to `test_api_stability.py`'s drift detector.

### Fixed
- `max_tokens=0` (the model's-real-ceiling sentinel) no longer collapses a request's timeout to the model-name default: `_timeout_for` read it with `or` and treated 0 as no budget. Code-audit scanners that could not read a file skipped it silently; they now log one warning naming every such file. The parse, source-line and comment caches take a lock.
- Five CI legs red for four unrelated reasons, all four invisible on a 3.11 dev box. (1) Every `default_via_or` exemption that decides whether two operands are the SAME expression went through `ast.unparse`, stdlib only from 3.9, and answered "not exempt" where it was absent -- so four shapes the rule was measured to be wrong about (same key on two receivers, a getter's own default repeated as the `or` fallback, a getattr alias fallback) were reported as findings on the 3.8 leg and nowhere else. One `_expr_repr` helper now renders through `ast.unparse` where it exists and `ast.dump` otherwise, so the verdict is the same on every supported version.
- (2) `bin_numerical_columns` raised `InvalidOperationError: floor can only be used on numeric types` on a Decimal column with the polars installable on the 3.8 floor -- the same incompatibility the `n_unique` cast already worked around, one operation over. The binning input (and its min/max bounds) are cast to Float64 where the column is Decimal, which is value-preserving for these widths and leaves the bin assignment identical.
- (3) Two Gemini tests drove the real `generate` body, which builds a `types.GenerateContentConfig`; google-genai is marker-gated to python_version >= '3.9', so the module-level handle is None on 3.8 and the call was an AttributeError. Both now state the precondition with `pytest.importorskip("google.genai")`, the way the rest of the suite does -- the wrapper module itself imports either way, so importorskip on it could never have covered this.
- (4) `test_llm_retry.py`'s env-var tests used `importlib.reload` on the SHARED `pyutilz.llm._retry`. `PYUTILZ_LLM_MAX_RETRIES` does not only set `MAX_RETRY_ATTEMPTS`: `_STOP_ATTEMPTS`/`_STOP` are derived from it at import time, so a reload under `=7` left the whole session's stop policy giving up at attempt 7 after monkeypatch had restored the environment, and `test_other_retryable_statuses_keep_the_full_schedule` (attempt 20, expecting False) failed whenever pytest-randomly ordered it later -- one leg, one run. The tests now read the constants off an unregistered module copy, and the reload whitelist entry is gone.
- Third consecutive CI round red for one reason: audit-wave tests that passed on the dev box only because an optional extra happened to be installed there. Fixed at the root, per test - the `__all__`-reachability probe treats a missing THIRD-PARTY dep as reachable (the PEP 562 hook did bind the name; only an unimportable `pyutilz.*` submodule is the defect it pins), `AdvancedTokenizer`'s test states `importorskip("spacy")` alongside nltk, and the three `requests`-dependent web/proxy test files state that dependency instead of relying on it arriving transitively. `get_locale_settings`'s doctest queried `en_US.utf8`, a locale the Linux runners do not generate, and now queries `C`, the one name the C library must always provide. The Claude Code CLI tripwire test built an `asyncio.Semaphore` in a sync test body, defeating the `LazySemaphore` descriptor that exists precisely so 3.8/3.9's eager `get_event_loop()` bind never runs outside a loop; it now sets `_max_concurrent` and lets the descriptor build it inside the loop. `UtilizationMonitor`'s failing-sample test delegated to the real sampler after the injected failure, so on a GPU-less runner it counted however many intervals elapsed (32, 41, 54 across legs) instead of the one injected error - the stub is now self-contained and the test waits on an `Event` rather than a wall-clock sleep. The API-stability snapshot flipped `nlp` from `value` to a spaCy `Language` callable on whichever leg both installs spaCy and sentencizes first; modules now declare `__lazy_globals__` and `capture_module_surface` pins those names, extending to callables the narrowing that already covered plain lazy singletons.
- `codespell`'s ignore list is now only in `pyproject.toml`. The pre-commit hook passed its own, longer `--ignore-words-list` while CI runs `codespell --toml pyproject.toml`, so four words ("re-declared", "ser", "utilizaton", "statics") passed locally and failed CI; the hook now passes `--toml pyproject.toml` too and the two cannot drift again.
- Precision repair of the three noisiest `code_audit` scanners, driven by `audits/implemented/2026-09-03/11-downstream-scan.md`, which measured per-check false-positive rates on two fresh repos. `getattr_unknown_attribute` now requires a receiver the scanned tree DEFINES (`self` in an in-tree class, a name annotated with one, a variable assigned from one, or a self-referencing module) and skips classes whose fields are injected by a bulk `setattr(self, k, v)` loop: its premise, "that name is an attribute of no class in this tree", is decisive only about an object the tree owns, and 13 of 13 sampled findings downstream read an `ast` node, a pandas dtype or a foreign model object instead - no true positive was observed in either repo. `default_via_or` now requires the right operand to look like a DEFAULT rather than a read of another source (a lowercase name, attribute or subscript is "try this other place", which retires the universal `alias.asname or alias.name` idiom), and additionally skips regex capture-group alternation, the same key read off a second mapping, `Path.exists`/`is_dir`/`str.isdigit`-family boolean methods, and bare names provably boolean (a parameter declared `bool`, or a local whose every assignment is boolean-valued); `x or DEFAULT_TIMEOUT` stays flagged, since the constant-naming convention is evidence of a real default. `parameter_aliasing_mutation`, the suite's only P0 and 11 of 11 false downstream, no longer reports a scalar loop counter (`i += 1` with a numeric literal and index/loop-bound use, which a numpy array cannot have), an alias and a mutation in mutually exclusive `if`/`try` arms, or a parameter NAMED as a caller-owned output buffer (`out`, `*_shared`, `*_buffer`), where writing through to the caller is the contract. Each narrowing carries the measured false-positive shape as a negative unit test, and the pre-narrowing behaviour of the getattr rule stays reachable as `require_known_receiver=False`. pyutilz's own self-scan baseline fell from 229 findings to 164 with no severity demoted and no real finding hidden.
- Security wave (2026-09-03 audit `audits/implemented/2026-09-03/02-security.md`, 12 findings fixed, 1 rejected). `start_selenium()` no longer passes Chrome `--no-sandbox` unconditionally: it is passed only for a uid-0 process, where Chrome refuses to start otherwise, and forced either way via the new module-level `no_sandbox` (`init(no_sandbox=True)`) - a library whose purpose is visiting untrusted sites had the renderer sandbox off for every caller on every platform. The proxy-auth extension's host/port/user/password are escaped with `json.dumps()` (and `int()` for the port) instead of being interpolated raw into the JS of an extension holding `webRequest`+`webRequestBlocking` over `<all_urls>` - a password containing a `"` silently disabled proxy auth, and a hostile one executed arbitrary JS in that context. `urlopen_checked` now drops `Authorization`/`Proxy-Authorization`/`Cookie` on a redirect that crosses to a different host (same-host hops keep them), so a caller's API token is no longer re-sent to whatever host a `302` names. `logged()` routes both its persisted sinks - the `parameters` dict and the raw exception text - through `pyutilz.text.secrets_scrub.redact_secrets` plus a name-based credential filter, instead of protecting three hardcoded names. `redact_secrets` itself now catches quoted/JSON keys (`{"api_key": "sk-..."}` previously passed through completely unredacted). `CachedHttpClient` gained `max_bytes` (64 MiB default) and `unserialize()` gained `max_output_bytes` (4 GiB default, incremental decompression), so neither an endless response body nor a zlib bomb can allocate without limit. LLM API keys are no longer read from whatever `.env` sits in the process's current directory - pass `get_llm_settings(env_file=...)` or set `PYUTILZ_LLM_ENV_FILE`, and the file actually read is logged. Every OS-probe binary in `pyutilz.system.system` is resolved through `shutil.which` to an absolute path (Windows' `CreateProcess` searches the current directory before `PATH`). `code_audit`'s `_safe_parse` catches `RecursionError`/`MemoryError`, so one deeply-nested generated file skips instead of killing a whole scan, and the Claude Code CLI backend carries the same tool-use tripwire as the SDK backend. A weekly `pip-audit` workflow restores the dependency-advisory signal that Dependabot's disabled `pip` ecosystem stopped providing.
- `ClaudeCodeToolUseError` was the one LLM exception defined outside `llm/exceptions.py` and the only one not rooted at `LLMProviderError`, so the domain's documented catch-all did not catch it - and its own docstring calls it "a security event to surface to the caller", making it the error the design most wants surfaced and the one that escaped the handler callers are told to write. It now lives in `llm/exceptions.py` as `(LLMProviderError, RuntimeError)`, keeping the "not an OSError, so the retry arm cannot swallow it" property, and is exported from `pyutilz.llm`. The guard test that missed it walked one module's `vars()`; it now walks every module in the llm, database and web domains.
- `OpenRouterProvider` billed every cache-hit token at the full input rate: it tracks `last_cache_hit_tokens` more carefully than any sibling but had no `_cache_hit_cost_per_1m` override, so a long-context conversation with a high cache-hit ratio reported a `cost_usd` several times the true charge. It now reads OpenRouter's own `pricing.input_cache_read` from the model catalogue; a model whose entry omits the field keeps the documented input-rate fallback rather than a fabricated zero.
- `import pyutilz.data as d; d.pandaslib` raised `AttributeError` while `from pyutilz.data import pandaslib` and `from pyutilz.data import *` both worked - three spellings of one import, two of which resolved, so a downstream module using only the attribute form failed at runtime with no import-time warning. `data`, `dev`, `text`, `database` and `core` now carry the same lazy PEP 562 `__getattr__` `performance` and `system` already had, and a meta-test asserts every `__all__` entry of every subpackage is attribute-reachable.
- `pip install` was broken on Python 3.8 and 3.9, both of which this package declares support for. The PEP 639 licence migration landed earlier in the same wave requires setuptools>=77, and the newest setuptools published for 3.8 is 75.3.4, so the source build could not even start; separately the exact `mypy==2.3.1` pin in `[dev]` has no 3.8/3.9 release. The licence metadata is back on the deprecated table form until 3.8 support is dropped or setuptools 2027-Feb-18 removal nears, and the mypy pin is marker-gated to 3.10+, where the gate actually runs.
- Hardware monitoring collected nothing at all on macOS, and `get_system_info` silently dropped its CPU/RAM statistics there. psutil defines `cpu_freq` conditionally - it is absent from the module on backends that do not implement it, macOS among them - so calling it raised `AttributeError` on every sample; the swallow-and-continue handler dutifully logged and moved on, and `stop()` still returned as if all was well. Platform-gated psutil functions are now feature-detected once in a new `system/psutil_compat.py`, an unmeasurable clock records nothing rather than a fabricated 0.0 MHz that would average in as a real reading, and `get_average_utilization()` reports which metrics the platform cannot provide.
- `datetime.utcnow()` replaced everywhere: deprecated from Python 3.12. Every site kept its naive-UTC value, because each subtracts against a caller-supplied or `strptime`-derived naive datetime and an aware one would raise instead.
- Facade packages no longer `del` their submodule bindings. The deletion made `dir()` and every dotted access depend on import ORDER: any later `import <pkg>.<submodule>` or `mock.patch` target re-set the attribute as a side effect, while code running before that saw an `AttributeError`. A `__dir__` hook reports the same curated surface without removing the real attribute - the idiom `pyutilz.system.system` already used.
- Two polars calls and one BeautifulSoup call were on deprecation paths that only warn against newer versions than the dev box had, so the new warnings-as-errors policy failed CI and passed locally: `explode()` now states `empty_as_null=True` and horizontal `concat` uses `horizontal_extend`, both behind version probes since the declared floor is polars>=0.19, and `findAll` becomes `find_all`.
- `pyutilz.text.humanizer.humanize()` no longer corrupts the SECOND occurrence of a repeated protected span. Protected spans were remapped onto the cleaned text with an unanchored `text.find(snippet)`, which returns the first occurrence every time — so a term the writer used twice ("PostgreSQL" in two sentences) had occurrence one protected twice and occurrence two not at all, leaving it exposed to typo injection. Spans are now sorted and re-located with a forward-only cursor so each occurrence is claimed at most once, with a global-search fallback so one span deleted by an earlier cleaning stage cannot cost every span after it. Surfaced as a ~10% flaky test in a caller generating client-facing text, which would otherwise have shipped a mangled technical term at random with nothing in the output or logs to indicate it.
- LLM context reserve widened from 15% to 30% of the estimated input. `count_tokens` estimates the input while the upstream counts it for real, and the two disagree by a fraction that grows with the prompt: a measured 20.9% undercount on gpt-oss-120b (19,920 estimated vs 24,077 real) pushed granted budget + real input to 132,241 against a 131,072 window, and the provider rejected the whole call with HTTP 400 before generating a token. This changes the effective output budget of every call that hits the clamp — the reserve only binds on a large input, and the surviving budget stays far above what these callers request, while being a few hundred tokens short costs the entire call. The regression test now carries both measured incidents as a table rather than only the first.
- `polars_df_info` no longer reports a `RangeIndex` line. The summary was copied verbatim from pandas' `.info()` output ("RangeIndex: N entries, 0 to N-1"), but a polars DataFrame has no index at all, so the line described a structure that does not exist and invited readers to reason about index-alignment/reindexing semantics that cannot apply. Replaced with a plain "Rows: N" — a user-visible output-shape change for anyone parsing that text.
- LLM providers now clamp the output budget to what the context window actually allows (`LLMProvider.fit_max_tokens_to_context`, applied in the OpenAI-compatible `generate`/`generate_stream` plus Gemini and Anthropic). A model's advertised output cap can EXCEED `context_window - input` — llama-3.3-70b offers a 128k output cap inside a 131k window — so `max_tokens=0` ("use provider max") previously built an impossible request that the upstream rejected outright with `HTTP 400: maximum context length is 131072 tokens, however you requested about 133164`, before generating a single token. An explicitly-passed oversized budget is clamped the same way. Related: the OpenAI-compat path now awaits `_async_prepare()` unconditionally, since the context clamp reads `context_window` (a sync property that may fetch the model catalogue) on every call, not only when the budget is auto-selected.
- **BREAKING**: 14 accidentally-public leaked-import symbols removed from `pyutilz.image` / `logginglib` / `numpylib` / `parallel` (never intended API; real homes documented in each symbol's replacement). This removes importable names that worked in 1.0.0 — pin/upgrade accordingly.
- `pyutilz/web/browser.py` importing a nonexistent `pyutilz.web.pythonlib` (correct home: `pyutilz.core.pythonlib`).
- `pyutilz.core.pythonlib.get_parent_func_args`: perf fix for frame-locals access on the caller's-stack read path.
- `pandaslib.frames.remove_stale_columns` (deprecated alias for `get_non_stale_columns`) now actually raises `DeprecationWarning` on call — the docstring said "Deprecated" but nothing ever warned at runtime.
- **Third full-repo audit wave** (2026-09-02): 223 findings raised across ten directions — architecture, security, packaging, test-suite quality, documentation, typing/lint hygiene, the three domain sweeps (core/dev/system, data/stats, database/web/cloud/llm/text) and performance — recorded finding-by-finding with its disposition under `audits/implemented/2026-09-02/`. The domain and packaging directions landed first, 133 findings down to every Low, each fix carrying a behavioural regression test verified to fail against the pre-fix source (300+ new tests); the architecture, security, typing, test-quality, documentation and performance directions land alongside them in the same wave. Behavioural highlights, all user-visible: `upsert` no longer emits a WHERE-less UPDATE; the disk cache stopped evicting its most-recently-used entry and no longer leaks temp payloads on a failed write; polars constancy checks use exact comparison instead of a 1e-5 tolerance, so near-constant float columns are no longer silently dropped; the psycopg2 connection pool honours the requested DSN instead of the first one it ever saw; OpenRouter/OpenAI per-call metadata (`last_call_summary` and friends) is no longer shared across concurrent calls; streaming usage is recorded once per response rather than per chunk; sliding-window similarity covers the final window instead of truncating it.
- Second full-repo audit pass (58 findings across concurrency/async safety, resource lifecycle, caching, numerical correctness, config/cross-platform, logging, algorithmic complexity, and backward-compat risk — see `audits/2026-07-21_audit-round2/`) implemented in full: LLM-provider per-call state race (contextvars-backed `PerCallAttr`), unbounded provider/settings/catalogue caches now TTL/LRU-bounded, kernel-tuning cache-version/GC/remote-failure-logging fixes, `share_dataframe` int64 precision loss, several silent-fallback and lock-discipline bugs across `web`/`database`/`system`, and an unbounded-cubic-time morpheme tokenizer given a length cap. Every fix ships with a regression test; performance fixes ship a benchmark under `_benchmarks/`.

### Meta-test infrastructure
Dozens of tests across `tests/test_meta/` guard package-level invariants that runtime tests don't reach: provider registry/alias integrity, public-API snapshot drift, docstring/annotation coverage, import cycles, encoding safety, resource-handle leaks (`with`-block enforcement), lazy-format logging, dead-helper detection, static-analysis self-scan (`pyutilz.dev.code_audit` against its own repo), and more. Each has a line-pinned baseline + `--refresh-*-baseline` flag for intentional changes. Wired into `.pre-commit-config.yaml`. (Exact test/file counts are intentionally not pinned here — they drift with every meta-test addition; run `pytest tests/test_meta --collect-only -q` for the current count.)

## [1.0.0] - 2026-02-18

### Added
- ~30 hardware-detection functions migrated from `ml_perf_test` into `system.system`: CPU/GPU/board/BIOS detection (py-cpuinfo, WMI, lscpu, dmidecode, nvidia-smi, CUDA capabilities), power plan + battery + large-pages detection, `UtilizationMonitor` background thread.
- New `[system]` extras: `py-cpuinfo`, `GPUtil`, `xmltodict`, `pypiwin32` (Windows).

### Changed
- `get_system_info()` gained platform-specific fields (WMI/lscpu/dmidecode/nvidia-smi) while preserving existing fields for backward compatibility.

### Removed
- Superseded GPU functions (`compute_total_gpus_ram`, `get_gpuinfo_gpu_info`, `get_gpuutil_gpu_info`, `get_pycuda_gpu_info`) — use `get_nvidia_smi_info()` / `get_gpu_cuda_capabilities()`.

### Testing
20 new hardware-detection tests, 95% passing on Windows (1 Linux-only skip).

## [0.90] - 2026-02-18

First public GitHub release: packaging (`pyproject.toml`), CI/CD, badges, 142-test suite, `black`/`ruff`/`bandit` tooling.

### Fixed
- SQL-injection vulnerabilities in `db.py` (6 locations) and command-injection risk in `system.py`.
- Broken imports in `cloud.py` / `distributed.py` / `matrix.py`.
- Resource leaks (`tracemalloc` snapshots, temp directories) and bare `except` clauses.

### Performance
`pandaslib`: `optimize_dtypes` 2x, `nullify_standard_values` 200x, `get_df_memory_consumption` 15x, `ensure_float32` 5x faster (measured).

## [0.1–0.89] - 2024–2026

Internal development versions: core functionality across 31 modules, initial test suite, ongoing performance work.

---

## Module Categories

Removed 2026-09-02: this section was a hand-maintained categorised list of module names that had
drifted to roughly the v1.0.0 tree, missing ~19 modules (the whole `stats` and `performance`
subpackages among them) and inviting readers to conclude a module does not exist because it is not
listed. [`docs/modules.md`](docs/modules.md) is the maintained equivalent — one paragraph per
sub-package, kept current — and README.md's Modules table is the one-line version.
