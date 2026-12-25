# Test-suite quality audit (TEST) - pyutilz @ 10d19e9

## Summary

Scope: tests/ (462 files including subdirectories, about 268 top-level test modules plus test_meta/) and the `[tool.pytest.ini_options]` and `[tool.coverage.*]` blocks of pyproject.toml. Read-only pass; nothing under src/ or tests/ was edited.

What was read in full:
- tests/conftest.py (404 lines, all fixtures and hooks, sections on the thinc seed shim, provider-key skip, autouse state resets).
- tests/test_meta/test_code_audit_tests_baseline.py (gate and review-note docstring), tests/test_meta/test_no_value_bearing_asserts.py, tests/test_meta/test_gpu_timing_synchronize.py, tests/test_meta/test_no_import_time_env_mutation.py (gate bodies).
- pyproject.toml pytest and coverage blocks (lines 440-490).

What was read by excerpt (sampled):
- tests/test_logginglib.py (60-95), tests/test_numpylib.py (160-260), tests/test_llm_openrouter_part2.py (175-200), tests/test_claude_code_model_served.py (1-45), tests/test_gemini_provider.py (590-625), tests/test_dev_fixes_regression.py (150-185), tests/test_architecture_audit_20260903.py (55-76, 183-200), tests/test_data_stats_audit_20260903.py (198-212), tests/stats/test_normality.py (30-85), tests/code_audit/test_registry_and_cli.py (45-60), tests/test_system_audit_fixes.py (315-330), tests/test_pandaslib_extra.py (78-84), tests/test_logginglib.py (224-240).

What was checked by script (every test module, not sampled):
- AST scan of all test functions outside test_meta/ for any assert, pytest.raises/warns, assert-prefixed or fail call, or Expr-compare. Hits were reviewed by hand; every real candidate turned out to call a helper that asserts, so no assertion-free test was confirmed.
- Scan of all tests for writes to sys.modules: 3 sites (test_dev_fixes_regression.py:160, test_gemini_provider.py:598, test_gemini_provider_survivors.py:442). All restore state in finally or run in a subprocess.
- MD5 duplicate scan over all test_*.py files: no exact duplicates.
- Scan of every public (non-underscore) top-level function in src/pyutilz for a word-level mention anywhere under tests/: 41 names with zero mentions (src/pyutilz/web/browser.py and the other coverage-omitted modules included in the count; they are listed in the finding).
- Stale-path check of the JSON allowlists in tests/test_meta: mutation_survivors.json has 332 entries, every src path exists, every reason is at least 25 characters. _vacuous_loop_baseline.json and _code_audit_tests_baseline.json are empty; _value_bearing_asserts_baseline.json has an empty entries map.
- Ran the twelve test-quality scanners wired into tests/test_meta/test_code_audit_tests_baseline.py (`_TEST_QUALITY_CHECKS`) once over tests/ through py_ci_shared.code_audit registry: all twelve return 0 findings.
- grep checks for timing asserts, home-directory access, unseeded random, xfail/skip reasons, time.sleep, and swallowed excepts. Skip and xfail reasons were all specific (platform, optional package, missing key). No xfail markers exist.

Checked and found clean (no finding):
- Skip reasons: every skipif reason names a concrete condition; no unconditional skip; no xfail.
- Live-provider tests: gated by the `live` marker and the run-live option in conftest.py; the skip counter in conftest is wired.
- Autouse conftest fixtures reset module-level registries and restore monkeypatched monitoring state; no masking found in them.
- Earlier 2026-09-02 and 2026-09-03 test-quality findings that were marked COMPLETED were re-checked in code: prefect sys.modules stub now a fixture (tests/test_system_audit_fixes.py:366-394); test_pandaslib_extra.py:81 now reads capsys; test_logginglib.py:228 pins the FileHandler; getsource-based 0o600 checks in test_security_audit_20260902.py are gone (grep finds no getsource or 0o600 there).
- Wall-clock assertion at tests/performance/kernel_tuning/test_cache_concurrency.py:278 carries an explicit audit-exempt marker with a stated reason; not raised.
- Coverage omit list (cloud, scheduling, browser, dashlib, notebook_init, tokenizers) is documented in CONTRIBUTING and in the 2026-09-02 audit; not raised.

Verifier additions (HEAD 4259e90): all five findings confirmed, none refuted; TEST-6 to TEST-13 added. Two statements in this summary are too strong. The review found no assertion-free test, but it missed the assertions that cannot fail (TEST-6, TEST-7). Skip reasons are specific, but some skips hide a broken import or a permanently absent package (TEST-8, TEST-13).

Counts by severity: P0 0, P1 0, P2 4, P3 9.

## Findings

### TEST-1 (P3) Tautological tail in a finalize_function_log assertion, so the test checks only isinstance - tests/test_logginglib.py:74
- **Disposition**: RESOLVED - The test pins the identity of the returned log and the exact timing keys.
- **Verification**: CONFIRMED - by reading: finalize_function_log returns the same dict it was given and puts `duration` under `result["results"]["timing"]`, so neither key is ever at the top level and only the `is not None` operand holds. The failure scenario is overstated: tests/test_logginglib_extra.py:128 and tests/test_logginglib_survivors.py:413 pin the timing value, so dropping it would fail those. The same defect exists in many other tests, see TEST-6.
- **Problem**: `assert "elapsed_time" in result or "duration" in result or result is not None` (line 74). Once `result` is a dict (line 73), `result is not None` is always True, so the whole disjunction can never fail. The test name `test_finalize_function_log` promises a check of the finalize output, but the only real content is the dict type check. The 2026-09-02 audit (F19) removed the same kind of `or` tail from a sibling test and pinned the exact key set; this instance was not caught.
- **Failure scenario**: finalize_function_log (src/pyutilz/dev/logginglib.py:255) stops recording timing (the timing block in its result is dropped or renamed) and returns `{}`. The assertion still passes, so the regression ships green.
- **Suggested fix**: replace line 74 with a pin on the actual keys that finalize returns for the given input (read the function once and assert the exact key set or the timing values, as tests/test_logginglib.py:44 does for initialize_function_log). Regression test: the same test itself, run against a finalize that returns `{}`, must fail.

### TEST-2 (P3) Stale review-note docstring describes baseline entries that no longer exist - tests/test_meta/test_code_audit_tests_baseline.py:26
- **Disposition**: RESOLVED - fixed in e947096: the per-check list and counts are gone; every baseline entry keeps its reason in the JSON
- **Verification**: CONFIRMED - the baseline file is `[]` while the docstring (lines 26-79) lists reviewed accepted entries. Heading line corrected from 24-34 to 26. The 2026-09-03 audit (04-test-suite-quality.md F10) already corrected this docstring once, so a count written in prose goes stale again.
- **Problem**: The docstring says "Wiring them drained 60 real defects (assertions added) and left 6 reviewed false positives" (lines 26-27) and that "every finding currently in _code_audit_tests_baseline.json was read and judged a false positive" (around lines 33-34), with per-check notes such as `nondiscriminating_test` x6 (line 57). The file tests/test_meta/_code_audit_tests_baseline.json holds `[]` (4 bytes), and running the wired scanners over tests/ now returns 0 findings for all twelve checks. The notes therefore document an allowlist that is empty, so a future reader cannot tell whether the six false positives were resolved by an edit or silently dropped.
- **Failure scenario**: a reviewer trusts the note that six nondiscriminating_test sites are accepted by design, then reads the empty baseline and concludes the gate is unbacked; or a new false positive is added to the baseline by name because the note suggests the pattern is already accepted.
- **Suggested fix**: rewrite lines 22-79 to state the current count (zero findings on the date measured) and drop the per-check accepted-entry list, or restore the six accepted entries to the baseline file if they are still wanted. Regression test: the existing gate test_no_new_test_quality_findings_in_the_test_suite already fails on drift in either direction, so the fix is documentation only.
- **Corrected fix (verifier)**: delete the per-check list and the counts, and keep only the rule that every baseline entry needs a reason stored next to it in the JSON. No number in prose means nothing to go stale.

### TEST-3 (P3) tautological_is_not_none_only_test scanner does not flag the `or result is not None` tail in TEST-1 - tests/test_meta/test_code_audit_tests_baseline.py:125
- **Disposition**: RESOLVED - py-ci-shared vacuous_assertions flags or True, len(x)>=0 and not-None tails (7 hits on the pre-fix tests, 0 now); 8 other findings of the same test-quality gate on the branch are fixed
- **Verification**: CONFIRMED - the wired checks report 0 findings over tests/ while the disjunction tails listed in TEST-1 and TEST-6 are present, including two literal `or True`. The scanner itself lives in py-ci-shared.
- **Problem**: The check is listed in `_TEST_QUALITY_CHECKS` (line 125) and runs green over tests/, yet tests/test_logginglib.py:74 is a tautology of the same shape (an `or` whose last operand is `x is not None` after a type check). The checker matches only tests whose entire assertion is an is-not-None test, so the disjunction form passes through. This is why the gate reports zero findings while TEST-1 exists. Reproduced: ran the scanner once over tests/ through py_ci_shared, result 0 findings, with the line-74 assertion present.
- **Failure scenario**: any future `assert a or b or x is not None` tail in a test passes the wired gate, even when the earlier operands are not established.
- **Suggested fix**: extend the check (in py_ci_shared, or add a local meta test under tests/test_meta/) to flag a boolean `or` whose operand set includes an operand that is a pure `is not None` test on a name already asserted non-None or with a truthy type check. Regression test: a fixture file containing the line-74 shape must be flagged; the current file must then be fixed per TEST-1 before the gate is green again.
- **Corrected fix (verifier)**: the scanner change belongs in py-ci-shared, and it should cover all always-true operands seen here: `or True`, `or x is not None`, `or len(x) >= 0`, and a bare `len(x) >= 0`. Fix TEST-1 and TEST-6 first, otherwise the gate turns red on arrival.

### TEST-4 (P3) Structural source assertion instead of behaviour in basic_db_execute raise check - tests/database/db/test_typing_lint_hygiene_audit_20260903_execution.py:14
- **Disposition**: RESOLVED - f67f7f4: the check of the source text is replaced by two behaviour tests: test_the_last_attempt_raises_the_error and test_a_cursor_name_that_stays_taken_raises.
- **Verification**: CONFIRMED - by reading: line 14 checks only the AST shape. The failure scenario is overstated: test_f08_basic_db_execute_returns_an_empty_list_for_a_no_result_statement in the same file calls the function, so an early unconditional raise would fail there. The terminal `raise RuntimeError` that the test pins is in fact unreachable: both retry branches re-raise the driver error on the last attempt (execution.py:237-239 and :152-154), and max_retries below 1 is rejected up front. The test therefore pins the shape of dead defensive code, and no behavioural test can tell whether that last line is present.
- **Problem**: The test parses `inspect.getsource(execution)` and asserts `isinstance(func.body[-1], ast.Raise)` (line 14) for `basic_db_execute` (src/pyutilz/database/db/execution.py). It passes for any function whose final statement is a raise, including one that raises unconditionally before doing any work, and it says nothing about the error the caller sees. This is the source-text-assertion class the 2026-09-02 and 2026-09-03 audits eliminated, and the AST variant escapes the source_text_assertion scanner.
- **Failure scenario**: basic_db_execute is changed to end with `raise NotImplementedError` after a successful execute path; the AST test passes and the function no longer executes SQL it claims to execute. (Not reproduced; by reading.)
- **Suggested fix**: replace with a behavioural test that calls basic_db_execute with a fake connection/cursor and asserts the exception type and message on the documented error path. Regression test: the new behavioural test must fail if the raise is moved to the end of the function.
- **Corrected fix (verifier)**: the auditor's regression criterion ("must fail if the raise is moved to the end") is wrong, because the raise is already last. Test the reachable contract: with `max_retries=2`, the sleep and the reconnect stubbed, and a fake cursor whose execute always raises OperationalError, the call must raise that error after two attempts; do the same for a named-cursor "already exists" error. Both must fail if the re-raise in the retry branch is removed, because the call then ends in the generic RuntimeError. Then delete the AST test.

### TEST-5 (P2) Public src functions with no test anywhere under tests/, including destructive and write paths - src/pyutilz/database/db/schema.py:359
- **Disposition**: RESOLVED - the database functions and mogrify, prefix_inserts, showcase_table have behaviour tests; the LLM helpers are reached through their callers (branch coverage of the llm modules measured at 96.6%); ea47a71 adds direct tests for the remaining unnamed helpers
- **Verification**: CONFIRMED - repeated by grep: all 41 names have no mention in tests/. "No test fails" is overstated for the internal LLM helpers, which run through tested callers: build_chat_messages through the OpenAI-compatible body builder, split_data_uri through the message builders, raise_for_error_in_body through the response parser. Indirect coverage was not measured per name. The genuine gaps, where no tested caller was found, are the public database functions: delete_postgres_range_partitions, read_unique_table_field, create_enum_from_table, enable_tables_sizes_approximation, mogrify, prefix_inserts and showcase_table. P2 is kept because of the destructive `drop table`. Heading location corrected to that function.
- **Problem**: A word-level scan of every public top-level function in src/pyutilz for its name under tests/ (run once, 2026-12-22) finds 41 names with zero mentions. Highest-risk first:
  1. src/pyutilz/database/db/schema.py:359 `delete_postgres_range_partitions` - destructive DDL; no test names it.
  2. src/pyutilz/database/db/schema.py:169 `read_unique_table_field`, :393 `create_enum_from_table` - schema-changing helper.
  3. src/pyutilz/database/db/connection.py:275 `mogrify` and :35 `prefix_inserts` - SQL-string construction.
  4. src/pyutilz/database/db/execution.py:686 `showcase_table`.
  5. src/pyutilz/llm/_messages.py:41 `build_chat_messages`, :73 `build_anthropic_content`, :112 `split_data_uri`, :128 `build_gemini_parts` - request-body construction for every provider.
  6. src/pyutilz/llm/_openai_compat_http.py:91 `raise_for_error_in_body` and :140 `http_retry_policy` - error classification and retry policy.
  7. src/pyutilz/llm/_retry.py:201 `infinite_retry_kwargs`.
  8. src/pyutilz/llm/claude_code_cli.py:430 `cli_argv`, :518 `write_system_prompt_file`, :142 `thinking_text_of`, :151 `thinking_delta_of`, :175 `call_with_thinking_display`.
  9. src/pyutilz/llm/openrouter_provider/_request.py:45 `build_provider_field`, :132 `build_plugins`, :194 `with_require_parameters`, :199 `system_with_cache_control`, :213 `url_citations`, :36 `as_plain`; _endpoint_prices.py:99 `endpoint_price`, :107 `endpoints_for_provider`.
  10. src/pyutilz/llm/_thinking.py:53 `claude_effort`, :67 `claude_code_effort`; _reasoning.py:111 `estimate_tokens`; anthropic_provider.py:67 `uses_adaptive_thinking`; _retry.py.
  11. src/pyutilz/system/incremental_backup.py:92 `target_files`, :105 `snapshot_sqlite`.
  12. src/pyutilz/performance/gpu_hw_launch.py:65 `launch_device_id`; system/gpu_dispatch.py:104 `cuda_runtime_api`.
  13. src/pyutilz/data/polarslib/_common.py:64 `explode_keeping_empty_as_null`, :75 `concat_horizontal_ragged`; data/pandaslib/_common.py:75 `latex`.
  14. src/pyutilz/dev/block_extract.py:600 `import_lines`; dev/notebook_init.py:71 `setup_jupyter_display`; database/db/schema.py:370 `enable_tables_sizes_approximation`.
  15. src/pyutilz/web/browser.py:182 `find_chrome_executable` (coverage-omitted module, listed for completeness).
- **Failure scenario**: a change to `build_chat_messages` or `split_data_uri` alters the request body sent to a provider (wrong role, dropped image, data-URI split on the wrong colon) and no test fails. For `delete_postgres_range_partitions`, a bound or range-comparison slip deletes the wrong partitions with no test to catch it. (Not reproduced; by name-absence scan.)
- **Suggested fix**: add behavioural tests for the top items first, starting with `delete_postgres_range_partitions` (fake cursor, assert the DROP statements for exactly the partitions in range), `build_chat_messages` / `split_data_uri` (table-driven inputs including a data URI with a colon in the payload), and `raise_for_error_in_body`. Name-mention is a weaker signal than behaviour coverage: a name in a test can still be untested, so the list is a lower bound on the gap, and it overlaps the 26-name list recorded in audits/implemented/2026-09-02/04-test-suite-quality.md (F-entry at line 169), several of which remain untested. Regression test: each new test must fail when the function body is replaced by `return None`.
- **Corrected fix (verifier)**: start with the database functions named in the verification line. For the LLM helpers, measure coverage first and add a direct test only where a branch is not reached.

### TEST-6 (P2) Sixteen more assertions can never fail, or accept the wrong result they are named for - tests/test_llm_base.py:15
- **Disposition**: RESOLVED - fixed in b126b99: exact results are pinned, the two empty tests are deleted
- **Verification**: CONFIRMED - AST scan plus reading each line; the actual results of optimize_dtypes, underscorize_variable, fix_spaces and flatten_keys_to_dict were printed (added by the verifier)
- **Problem**: TEST-1 is one of a family. Always true: tests/test_llm_base.py:15 and :18 (`fget.__doc__ or True`), tests/test_pandaslib_extra.py:391 (`result is not df or True`), tests/test_strings.py:326 and :408 (`or result is not None`), tests/test_pythonlib.py:474 (`or len(result) >= 0`), tests/test_system.py:359 (`len(result) >= 0`), tests/test_parallel.py:34 (`len(_TEMP_DIRS) >= initial_count` on a list that only grows), tests/test_matrix.py:301 (`memory >= 0`), tests/test_pythonlib_extra2.py:503 (`result is False or isinstance(result, bool)` in a test of a nonexistent flag). Accept the failure they are named for: tests/test_pandaslib_extra.py:396 (`"uint" not in name or is_integer_dtype`, true for uint8), tests/test_strings.py:211 (`or result.islower()`), :259 (`or result == text`), :515 (`or result == text`), tests/test_pythonlib.py:157 (`or result == []`, the default instead of the custom default), tests/test_pandaslib_extra2.py:198 (`"source1" in columns or "source" in columns`, where "source" is the input column).
- **Failure scenario**: `optimize_dtypes(use_uint=False)` starts returning uint8, or the sentinel-column collision rename is dropped: tests/test_pandaslib_extra.py:396 and tests/test_pandaslib_extra2.py:198 stay green. Two tests also have a false premise that the tail hides: `fix_spaces("hello    world")` returns the text unchanged, and flatten_keys_to_dict returns `{}` for the object in tests/test_pythonlib.py:474.
- **Suggested fix**: pin the exact result in each: `int8` for use_uint=False, `camel_case_var`, `["custom"]`, `source1`, and so on. Delete a test whose stronger sibling already pins the value. The regression guard is the scanner extension in TEST-3.

### TEST-7 (P2) Option tests of the polars feature builder pass when the option is ignored - tests/test_polarslib_extra2.py:207
- **Disposition**: RESOLVED - fixed in d58eb89: each option test compares the features with and without the option (tests/test_polarslib_extra2.py)
- **Verification**: CONFIRMED - with no option at all build_aggregate_features_polars already returned 133 expressions, so `len(exprs) > 0` holds whatever the option does; with subgroups it returned 262, with weighting 134, with an exclusion 131 (added by the verifier)
- **Problem**: ten tests of build_aggregate_features_polars assert only `len(exprs) > 0`: test_filter_field_with_values, test_filter_field_none_key, test_weighting_fields, three test_othersvals tests, test_boolean_fields, test_ts_diff_fields_excluded, test_categorical_fields_excluded and test_gpu_engine_fallback. test_boolean_fields says "flag should be excluded" in a comment and never checks it. Most create_ts_features_polars tests (lines 380-478) check only `isinstance(result, pl.DataFrame)`, and several bin_numerical_columns tests (lines 519-612) check only the return types.
- **Failure scenario**: `exclude_fields`, `weighting_fields` or `subgroups` stops having any effect. Every listed test still passes and callers get a different feature set with no error.
- **Suggested fix**: assert on the effect: no expression output name starts with the excluded field, a weighted-mean column for `w` exists, the filtered aggregates carry the subgroup value. For the frame-returning functions, assert row count, column names and one computed value. Each test must fail when its option is removed from the call.

### TEST-8 (P2) polars_ds is installed by no extra and no CI job, so every polars feature-builder test is skipped in CI - tests/test_polarslib_extra2.py:191
- **Disposition**: RESOLVED - fixed in 4e4264d: extra polars-ds, installed and checked by the test job (tests/test_ci_workflows.py::TestTheJobsThatRunTheWholeSuite::test_the_extras_that_are_installed_are_the_extras_that_are_checked, tests/test_ci_check_extras.py)
- **Verification**: CONFIRMED - grep of pyproject.toml, requirements files and .github finds polars_ds only in the deptry ignore lists (pyproject.toml:675 and :696); with the import blocked on an AVX2 CPU, build_aggregate_features_polars raised `ModuleNotFoundError: No module named 'polars_ds'` (added by the verifier)
- **Problem**: the classes at tests/test_polarslib_extra.py:484, tests/test_polarslib_extra2.py:191 and :367, and the tests at tests/test_data_stats_audit_20260903.py:53 and :84, are guarded by `skipif(not _has_polars_ds)`. CI installs `[pandas,polars,database,system,llm,nlp,cloud,speedups,dev]` (.github/workflows/ci.yml:135), which does not bring polars_ds. build_aggregate_features_polars and create_ts_features_polars therefore run only on a machine where someone installed it by hand. The same gap reaches users: `_import_polars_ds_for_avx2` (src/pyutilz/data/polarslib/aggregations.py:182) imports it unconditionally on AVX2 CPUs, and no pyutilz extra provides it.
- **Failure scenario**: a change breaks the feature builder. CI is green because the tests are skipped. A user with `pip install pyutilz[polars]` on an AVX2 CPU gets ModuleNotFoundError on the first call.
- **Suggested fix**: add `polars-ds` to the `polars` extra (with a marker where no wheel exists) or to a separate extra that CI installs, and raise an ImportError that names the extra. Add a CI check that these classes are not skipped on at least one leg.

### TEST-9 (P3) numba seed tests draw from numpy, which the function under test does not seed - tests/test_numbalib.py:49
- **Disposition**: RESOLVED - fixed in a65a653: the seed tests draw inside a compiled function and compare two runs (tests/test_numbalib.py::test_random_seed_parametrized, ::test_same_seed_reproduces_same_draws).
- **Verification**: CONFIRMED - by reading: set_numba_random_seed seeds numba's own generator, and both tests draw with `np.random.rand` from ordinary Python (added by the verifier)
- **Problem**: test_sets_random_state_without_error (line 49) and the five cases of test_random_seed_parametrized (line 281) call set_numba_random_seed and then check the length and range of `np.random.rand(...)`, commented "verify RNG works". Those draws do not depend on the function.
- **Failure scenario**: set_numba_random_seed becomes a no-op. These six cases still pass; only the sibling test_same_seed_reproduces_same_draws catches it.
- **Suggested fix**: draw inside an njit function and compare two runs with the same seed, or delete the two tests in favour of the sibling and keep only a no-exception check.

### TEST-10 (P3) The check that every test file has a target module accepts almost any name, and its allowlist has stale entries - tests/test_meta/test_test_source_parity.py:307
- **Disposition**: RESOLVED - 9e0c1d4: a part of four letters or more must equal a word of a module name; stale allowlist entries fail; 35 cross-cutting files are listed; invented names are reported
- **Verification**: CONFIRMED - the matching rule was run on invented names: test_no_such_thing, test_old_thing, test_is_gone and test_a_module_deleted_last_year are all accepted; 107 real test files pass only through this last fallback (added by the verifier)
- **Problem**: the fallback at line 307 accepts a test file when any underscore-separated part of its name is a substring of any module name. Short words such as `no`, `is` or `a` match something every time (`no` is in `notebook_init`). `_TEST_FILES_WITHOUT_SOURCE` also still lists test_llm_openai_compat (line 106) and test_complexity_ratchet (line 123), which do not exist, and the comment at line 60 names a removed meta-test file.
- **Failure scenario**: a module is deleted and its test file stays behind, testing nothing relevant. The gate named for exactly that case passes.
- **Suggested fix**: require a part of at least four characters that equals an underscore-separated part of a module name, then list the remaining cross-cutting files explicitly. Fail on allowlist entries whose file is missing. Regression test: the four invented names above must be reported.

### TEST-11 (P3) Four uncalled-function exemptions name functions that no longer exist in src - tests/test_meta/uncalled_functions_ignore.py:20
- **Disposition**: RESOLVED - fixed in e947096: the four entries are deleted (the check for stale names belongs to the meta-test stage, not run locally)
- **Verification**: CONFIRMED - grep of src/pyutilz finds none of the four names (added by the verifier)
- **Problem**: lines 20-23 exempt `_attribute_names_in_corpus`, `_from_import_names_by_file`, `_dataclass_fields` and `_root_of`. They belonged to the scanner package that moved to py-ci-shared. Nothing reports a stale entry.
- **Failure scenario**: a new helper in src named `_dataclass_fields` or `_root_of` that nobody calls is exempted by the old entry and the gate stays silent.
- **Suggested fix**: delete the four entries and add an assertion that every exempted name is defined somewhere in src/pyutilz.

### TEST-12 (P3) The live-test summary blames an outage or a missing key when the tests were simply not requested - tests/conftest.py:391
- **Disposition**: RESOLVED - fixed in e947096: the line is printed only with --run-live
- **Verification**: CONFIRMED - by reading: the hook counts every skipped report of test_llm_live, and its own comment at line 385 says that includes "skipped in setup (no --run-live)" (added by the verifier)
- **Problem**: the terminal summary prints `live provider tests skipped (outage or missing key): N`. On a default run the reason is the absent `--run-live` option.
- **Failure scenario**: the line appears in yellow on every ordinary run, so a real outage under `--run-live` looks the same as normal output and is ignored. That defeats the purpose stated in the comment above it.
- **Suggested fix**: print the line only when `--run-live` was passed, or count the two reasons separately from the skip message. Regression test: a pytester run without the option must not print "outage".

### TEST-13 (P3) Tests skip when a pyutilz name they test cannot be imported, so a rename or a broken import is green - tests/test_parallel.py:19
- **Disposition**: RESOLVED - fixed in e947096: pyutilz names are imported without a skip guard; the gpt-5-pro skips were already gone
- **Verification**: CONFIRMED - AST scan found 11 `try: from pyutilz... except ImportError: pytest.skip` sites in 5 files; not run against a renamed function (added by the verifier)
- **Problem**: seven sites are in tests/test_parallel.py (for example `mem_map_array or _TEMP_DIRS not available`), the others are tests/test_strings.py:120, tests/test_distributed.py:223, tests/test_llm_provider_extras.py:267 and tests/test_meta/test_facade_and_exception_root_integrity.py:176. Two of them are tests named "module imports successfully", which skip when the import fails. A related case: tests/test_domain_db_web_cloud_llm_text_audit_20260903_llm.py:618 and :630 skip when the pricing table has no gpt-5-pro row, although the row exists today and its removal is what the test should notice.
- **Failure scenario**: `mem_map_array` is renamed or its module fails to import after a refactor. ImportError is raised, the tests skip, and the run is green.
- **Suggested fix**: import the pyutilz names at module level. Use `pytest.importorskip` only for the third-party package that may be absent. Replace the gpt-5-pro skips with an assertion.

## Found while the findings were being fixed

### TEST-14 (P2) One test leaves a resend thread alive that answers for later tests - tests/test_monitoring_survivors_b.py:218

- **Disposition**: RESOLVED - fixed in 4e4264d: a fixture stops every retrier that a test has made and fails the test when one of the threads is still alive (tests/heartbeat_thread_support.py, tests/test_monitoring_retry.py::TestNoThreadOutlivesItsTest::test_a_retrier_with_work_left_is_stopped)
- **Verification**: CONFIRMED - the weekly run of 2026-12-20 (50606872784) failed for it on Python 3.12 on all three systems. (added by the main session while fixing)
- **Problem**: The test leaves a pending heartbeat in a retrier of its own. Its daemon thread goes on and calls the _attempt that a later test has patched in; the suite-wide fixture empties the retrier of the module only.
- **Failure scenario**: test_the_delivered_log_reports_the_attempt_number and test_each_failed_redelivery_raises_the_count_by_one lose an outcome to the foreign thread and fail, depending on the random order.
- **Fix**: The fixture stops every retrier that a test has made and waits for its thread.

### TEST-16 (P2) The shared check for outdated price tables was written for this repository and is wired nowhere - tests/test_meta/test_shared_gates_adopted_more.py:1

- **Disposition**: RESOLVED - fixed in 757a72c: six tables are declared with a limit of 45 days (tests/test_meta/test_shared_gates_adopted_more.py::test_the_prices_of_the_vendors_were_checked_lately)
- **Verification**: CONFIRMED - py_ci_shared.external_fact_tables names the price tables of pyutilz in its description and is part of the pinned release; no test calls it. (added by the main session while fixing)
- **Problem**: The check wants a source and a date beside each table of outside facts and fails when the date is too old. Without a call nobody is reminded.
- **Failure scenario**: Within a quarter two default models were gone and the prices of three vendors outdated, with every test green.
- **Fix**: Six tables are declared with a limit of 45 days.

### TEST-17 (P2) On Python 3.8 eleven new tests fail when they are the first in the process to open a connection - tests/llm_server_support.py:327

- **Disposition**: RESOLVED - fixed in f74def9: tests/anthropic_server_support.py loads the half of anyio that the SDK needs while no loop runs; the files run alone on Python 3.8 with the lowest versions
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Simulated "first in the process" for each test in the 3.8 environment with my own runner, not pytest. 10 of the 75 tests in test_anthropic_batches.py fail (lines 218 four times, 225, 252, 286 three times, 316) and one in test_anthropic_answer.py (189), e.g. `assert clock.pauses == [5.0, 5.0]` with zeros in between. Checked separately that neither conftest nor the pytest plugins of the 3.8 environment load the backend. anyio 4.12.1 and 4.16.0 load it in their pytest plugin (read in the source), so newer Pythons are not affected. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: Python 3.8, anyio 4.5.2 (the last release for 3.8). One of these tests is run alone, or is the first of an xdist worker to use anyio. The CI's 3.8 leg runs on every push with xdist and pytest-randomly. By my estimate, not a measurement, it meets this in a few percent of the runs. anyio's asyncio backend is loaded at the first connection and does `from asyncio import sleep`; inside a VirtualTime test it binds the replaced function. Its checkpoints sleep(0) then land in clock.pauses and the comparison of the pauses fails. For the rest of the process anyio.sleep(0.5) takes 0.000 s.
- **Fix**: Import anyio._backends._asyncio before VirtualTime replaces asyncio.sleep, in __init__ or at the top of the module, and tolerate a missing anyio. With that change all 121 tests of the two files pass in the same simulation.

### TEST-18 (P3) Two tests do not notice when the long timeout is missing from the request, which is what they are written for - tests/llm/test_anthropic_batches.py:329

- **Disposition**: RESOLVED - fixed in f74def9: both tests look at the timeout of the request (tests/llm/test_anthropic_answer.py::TestAnAnswer::test_it_may_take_longer_than_a_request_for_a_count, tests/llm/test_anthropic_batches.py::TestMakingABatch::test_it_may_take_its_time); each fails when it is taken out of the code
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Changed the source at import and ran the tests. Without the argument in batches.create all 75 tests of the file pass, and nothing else notices. Without it in messages.create only test_silence_ends_it_after_ten_minutes fails (45 passed, 1 failed). When the attribute is patched before the provider is made, both tests fail as they should (t1_timeouts.py). (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: Somebody removes `timeout=self._long_timeout` from batches.create or messages.create, so that a big batch or a long silence is cut off after 120 s and may be paid for twice. test_it_may_take_its_time (test_anthropic_batches.py:325) and test_it_may_take_longer_than_a_request_for_a_count (test_anthropic_answer.py:89) stay green. Both set _request_timeout_seconds = 0.3 after server.provider(...) has already built the SDK client with 120 s, so the short timeout never applies.
- **Fix**: Patch AnthropicProvider._request_timeout_seconds before calling server.provider(monkeypatch), in both tests.

### TEST-19 (P3) test_gemini_connection.py goes through the proxy of the machine - tests/llm_server_support.py:307

- **Disposition**: RESOLVED - fixed in f74def9: the servers of the tests switch the proxies of the environment off (tests/llm_server_support.py::without_proxies)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran the file with HTTP_PROXY=HTTPS_PROXY=http://127.0.0.1:9 and NO_PROXY unset: test_the_call_is_repeated[closes] failed after 66.9 s and [breaks off] after 63.3 s, both with ConnectError. The Anthropic files pass in the same environment. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A developer or runner has HTTP_PROXY/HTTPS_PROXY set and no NO_PROXY for 127.0.0.1. gemini_provider() does not delete these variables, unlike MessagesServer.provider and test_per_loop_client.py, so the requests for the loopback server go to the proxy and the tests fail after a minute each.
- **Fix**: Delete HTTP_PROXY, HTTPS_PROXY and ALL_PROXY (both spellings) in gemini_provider, but leave the proxy test of test_per_loop_client.py able to set its own: it sets HTTP_PROXY before it calls the helper.

### TEST-20 (P3) test_and_as_long_as_the_prompt_leaves_room_for passes without the behaviour it describes - tests/llm/test_anthropic_request.py:191

- **Disposition**: RESOLVED - fixed in f74def9: the test wants the exact number that is left (tests/llm/test_anthropic_request.py::TestTheRestOfTheRequest::test_and_as_long_as_the_prompt_leaves_room_for), and fails when the code asks for more
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. t19_room.py: with the fitting 44,000 is sent, without it 64,000. With `fitted = wanted` in src/pyutilz/llm/anthropic_provider.py:277 this test passes, and so do all of the roughly 960 related tests that I ran. So no test covers that this provider fits max_tokens to the window. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: AnthropicProvider stops fitting max_tokens to the context window, so a long prompt is refused by the API. The test asserts 20_000 < max_tokens < 80_000, and the model's own maximum of 64,000 lies in that range.
- **Fix**: Assert the value itself (== 44_000), or at least < 64_000.

### TEST-21 (P3) Behaviour of the new code that no test covers - src/pyutilz/llm/anthropic_provider.py:257

- **Disposition**: RESOLVED - fixed in f74def9: each of the twelve places has a test, and each test was seen to fail when its place was broken in a copy (tests/llm/test_anthropic_answer.py::TestAnAnswer::test_no_more_calls_are_on_their_way_than_allowed, tests/llm/test_anthropic_provider.py::test_every_client_shares_the_certificates_that_are_read_once, tests/llm/test_anthropic_answer.py::TestAnAnswer::test_the_last_event_does_not_wipe_out_what_the_first_one_counted, tests/llm/test_anthropic_answer.py::test_a_failure_that_does_not_pass_is_an_error_of_the_provider, tests/llm/test_anthropic_batches.py::TestMakingABatch::test_what_became_of_the_connection_decides, tests/llm/test_anthropic_batches.py::TestAFailureOnTheWay::test_every_run_of_failures_has_its_warning, tests/llm/test_anthropic_batches.py::TestTheAnswers::test_the_usage_is_that_of_the_api, tests/llm/test_anthropic_batches.py::TestWhatTheModelRefuses::test_an_outage_that_names_the_temperature_is_no_refusal)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Removed or changed these places, grouped by module, and ran the related tests on the newest SDK: 573 passed, 0 failed in 18 files for every group. All 12 changes together against 18 more files gave no new failure (157 and 234 passed, the same 15 failures of my runner with and without the changes). Repeated today with the same result. With the lowest SDK three tests notice when transport errors are no longer retried. As far as tests.diff shows, the removed tests did not cover these places either. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: Each of these can break without a red test. anthropic_provider.py: the semaphore behind max_concurrent (257) and verify=tls_context() (146). _anthropic_answer.py: null counts in the last stream event, which would overwrite the prompt's counts (60); contract_spend_limit_reached (21); rate_limit_error and timeout_error in the middle of a stream (19); a bad address ending the call at once (154). _anthropic_batches.py: ConnectTimeout, PoolTimeout and ProxyError as "never sent" (30); timeout= spanning both batches (130); the warning for a second run of failed polls (229); reasoning_estimated left out of the usage (268); the check of the error type in _to_be_sent_again.
- **Fix**: Add tests, first for max_concurrent, the null counts (wrong cost), contract_spend_limit_reached (hours of retries) and ConnectTimeout/PoolTimeout/ProxyError when a batch is made.

### TEST-22 (P3) The rewritten client error test no longer checks that the body of Google's reply stays in details - tests/llm/test_client_errors.py:74

- **Disposition**: RESOLVED - fixed in f74def9: the comparison of the details is exact again (tests/llm/test_client_errors.py::test_a_client_error_is_both)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Dropped the merge of the original's details in src/pyutilz/llm/_client_errors.py:41: all 35 tests of the file pass. In the wider run one test fails, test_the_time_of_the_caller_is_kept_to in test_anthropic_batches.py. It is about the batch ids of a TimeoutError, not about Google, and is skipped without the anthropic package. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: as_provider_error loses the `details` that the Google SDK puts on its errors. The old test compared every attribute of the original, details included. The new one leaves `details` out of the comparison and asserts set(error.details) <= {"status_code", "error"}, which also holds when the body is gone, although its message says "Google has the body of the reply there".
- **Fix**: For "google status" assert error.details["error"] == original.details["error"].

### TEST-23 (P3) A new test downloads the tiktoken encoding from an outside host - tests/llm/test_anthropic_provider.py:101

- **Disposition**: RESOLVED - fixed in f74def9: the test brings an encoding of its own (tests/llm/test_anthropic_provider.py::TestTokenCounts::test_a_refusal_is_raised_and_an_outage_is_bridged)
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. One run with an empty TIKTOKEN_CACHE_DIR took 39.9 s and left the file cl100k_base (1,681,126 bytes) in my folder. With the network blocked inside the process the test passes with the rough estimate. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A machine with an empty tiktoken cache, such as a fresh CI runner. test_a_refusal_is_raised_and_an_outage_is_bridged falls back to the real tiktoken count, which fetches 1.7 MB from openaipublic.blob.core.windows.net. It also bypasses a configured proxy, because MessagesServer.provider deletes the proxy variables. On a slow line this comes close to the test limit of 120 s.
- **Fix**: Call count_bytes(monkeypatch) from tests/token_encoding_support.py in this test. Older tests reach outside hosts too: five ask openrouter.ai (test_a_future_model_is_not_priced_from_a_legacy_prefix in test_providers_coverage_20260926_claude_models.py, tests/test_llm_provider_audit_fixes.py:138, 145 and 476, tests/test_llm_providers.py:332), and tests/test_llm_base.py:131 fails without network and cache.

### TEST-24 (P3) On Python 3.8 and 3.9 no token count of any vendor is tested - tests/llm/test_token_counts_of_vendors.py:54

- **Disposition**: RESOLVED - fixed in f74def9: only the helper that makes the Gemini provider asks for that package (tests/llm/test_token_counts_of_vendors.py)
- **Verification**: CONFIRMED - run on Python 3.8: all 31 tests are skipped, 15 of them for Anthropic. (from the review of commit b7c3563, the rewritten Claude provider)
- **Problem**: A fixture for every test asks for google.genai, which those versions cannot install.
- **Failure scenario**: The Anthropic half breaks on Python 3.8 and every leg stays green.
- **Fix**: Only the helper that makes the Gemini provider asks for that package.

### TEST-25 (P2) A dozen tests ask servers in the internet - tests/test_llm_no_artificial_output_cap.py:64

- **Disposition**: RESOLVED - fixed in d4062f1: the guard of GAP-60 covers every test, and all of them that asked other machines have what they need
- **Verification**: CONFIRMED - run with the network blocked in the process: also tests/test_llm_provider_audit_fixes.py:138, :145 and :476, tests/test_llm_providers.py:332, tests/test_llm_base.py:131. (from the review of commit b7c3563, the rewritten Claude provider)
- **Problem**: They look up a model that a table lacks, or load an encoding, and nothing keeps a test from the network.
- **Failure scenario**: openrouter.ai is slow or gone: the tests wait or fail for a reason that has nothing to do with the change under test.
- **Fix**: A guard in conftest.py fails every test that talks to another machine, and the tests get what they need from a server of their own.

### TEST-15 (P3) The test for PYUTILZ_OR_CATALOGUE_TTL_SECONDS puts a folder that does not exist on the path and so checks the installed package - tests/llm/test_openrouter_provider.py:338

- **Disposition**: RESOLVED - fixed in d4062f1: the number of parents is right, and the test fails when the folder does not have the package
- **Verification**: CONFIRMED - by reading: parent.parent of a file in tests/llm is tests, so PYTHONPATH gets tests/src. (added by the main session while fixing)
- **Problem**: The file was moved one folder down, and the number of parents stayed.
- **Failure scenario**: In a worktree, or beside a regular installation of the package, the subprocess imports another copy of the code, and a defect in the one under test is not seen.
- **Fix**: The number of parents is right, and the test makes sure that the folder has the package.

### TEST-26 (P3) Tests reach outside hosts on a machine without a cache: the encodings of tiktoken, and an address service - tests/llm/test_token_counter.py:1

- **Disposition**: RESOLVED - fixed in d4062f1: the tests use an encoding of their own (tests/token_encoding_support.py) and the fixture known_address; tests/network_guard_support.py fails a test that looks up or connects to another machine
- **Verification**: CONFIRMED - by a run with an empty cache folder for tiktoken: 26 tests failed at the guard against the network. Six tests of @logged() could ask icanhazip.com. (added by the main session while fixing)
- **Problem**: tiktoken.get_encoding fetches a file of the vendor when its cache folder has none, and @logged() looks up the external address once per process.
- **Failure scenario**: On a fresh CI machine without a network, or behind a firewall, tests fail that have nothing to do with it; with one, every run asks these servers.
- **Fix**: An encoding that is made in the test, and a fixture for the address. Regression test: the guard against the network, and a run with an empty cache folder.
