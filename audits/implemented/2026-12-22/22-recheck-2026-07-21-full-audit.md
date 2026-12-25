# Re-check of the 2026-07-21 full audit (report OLDA)

## Summary

Scope: the never-closed round `audits/2026-07-21_full-audit` (13 reports plus INDEX), re-checked against git master. The code was read at 4259e90 (10d19e9 plus a055202 and 4259e90); 1226 commits have landed since 2026-07-21. Every old finding has one row in the status table below; the table holds 206 rows.

Count note: the round's INDEX.md states 204 findings. Counting the `###` headers of the 13 reports gives 206. The difference is two count errors in the INDEX: report 03 has four Medium headers (the INDEX says three), and report 11 has one "Low-Medium" header (`count_app_instances`) that the INDEX does not count. This report uses the header count (206).

Verification pass: a second reader read all 13 old reports in full and opened the current code behind every row of the table. 34 statuses were wrong and are corrected (21 STILL LIVE -> FIXED, 5 SETTLED -> FIXED, 3 OBSOLETE -> FIXED, 2 STILL LIVE -> OBSOLETE, 2 FIXED -> SETTLED, 1 STILL LIVE -> SETTLED); in 66 more rows only the evidence was corrected or completed. Many of the wrong STILL LIVE rows had not been re-read in the first pass. Two old fixes were partly undone on 2026-10-12 by commits that were described as pure function splits (058c9f4 and da1c0ef); these are OLDA-13 and OLDA-20.

Status rule: FIXED means that the fix the old finding suggested, or one of the options it offered (documentation included), is in the code. SETTLED means that the behaviour is unchanged and a recorded decision covers it. OBSOLETE means that the code is gone. STILL LIVE means none of these.

Counts by status over the 206 old findings: FIXED 181, STILL LIVE 4, OBSOLETE 14, SETTLED 7. The first pass had 154, 28, 15 and 9.

STILL LIVE rows: 03-11 (see OLDA-11), 06-12 (OLDA-9), 10-12 (OLDA-2), and 04-15, which is test style without a failure and was not filed.

Findings: 65, of which 54 were added by the verifier (from OLDA-12 on). Verdicts: 54 CONFIRMED, 5 PLAUSIBLE, 6 REFUTED (OLDA-1, OLDA-3, OLDA-5, OLDA-7, OLDA-8, OLDA-10). Counts by severity after verification, without the refuted ones: P0 0, P1 8, P2 24, P3 27. The first pass reported P1 1, P2 4, P3 6. Refuted findings keep their heading and their first severity.

Fix once: OLDA-4 is the same defect as API-5 and API-6, and OLDA-11 is the same as PKG-2. OLDA-39 and OLDA-42 share one cause: a column is addressed by its label although labels may repeat.

Read in full by the verifier: CLAUDE.md, the 13 old reports, and these parts of src/pyutilz: web/web (all modules), web/browser.py, web/cached_client.py, web/url_guard.py and graphql.py, web/proxy/base.py, ip_check.py, session.py and decodo.py, cloud/cloud.py and mailru.py, core/array_summary.py, disk_cache.py, env_flag.py, filemaker.py, image.py, jsonlib.py, matrix.py, openai.py, safe_pickle.py and serialization.py, core/pythonlib/_common.py, numerics.py, objects.py, datetimes.py, stackutils.py, filesystem.py, packages.py and hardware.py, database/db/connection.py, execution.py, legacy.py, regjobs.py, schema.py, sql_helpers.py, sqlite.py and upsert.py, database/psycopg2_pool.py, redislib.py and deltalakes.py, llm/_claude_code_guards.py, _claude_models.py, _descriptors.py, _messages.py, _openai_compat_body.py, _openai_compat_http.py, _pricing.py, _progress.py, _reasoning.py, _retry.py, _stream_attempts.py, _thinking.py, _timeouts.py, anthropic_provider.py, base.py, claude_code_cli.py, claude_code_provider.py, config.py, deepseek_provider.py, degeneracy.py, exceptions.py, factory.py, gemini_provider.py, generation_metadata.py, openai_compat.py, openai_provider.py, openai_tokens.py, openrouter_batch.py, openrouter_decisions.py, openrouter_speech.py, token_counter.py and xai_provider.py, llm/openrouter_provider/_accounting.py, _catalogue.py, _endpoint_prices.py, _endpoints.py, _health.py, _provider.py, _request.py and _route.py, system/cli_logging.py, config.py, distributed.py, gpu_dispatch.py, hardware_monitor.py, incremental_backup.py, monitoring.py, parallel.py, psutil_compat.py, resilience.py, single_flight_cache.py, scheduling/prefect.py and system/_common.py, fsutils.py, memory.py, misc.py, probing.py and sysinfo.py, stats/normality.py, text/humanizer.py, secrets_scrub.py and tokenizers.py, text/similarity (sentences.py, _numba_api.py and _numba_kernels.py), text/strings (four modules), data/pandaslib/benchmarks.py, dtypes.py, frames.py and io_ops.py, data/polarslib/aggregations.py, binning.py, columns.py and frames.py, data/git_checkpoint_cache.py, numpylib.py and numbalib.py, performance/gpu_hw_launch.py, and the base, persistence, class, sweeping, tuning, region-matching, hook, residency, code-versioning, remote, benchmark, registry and host-routing modules of performance/kernel_tuning, and dev/_pruned_walk.py and persistence_sweep.py. In a few of them the import header was skipped. The other files named in the table were read at the cited places only.

Checked and clean in the current code (examples): the proxy-credential logging and the plaintext proxy file (02-1, 02-2); the unserialize fail-open (02-4); the SQL identifier and timestamp injection (02-3, 02-5); the pickle sidecar compare (02-11); the endless redis retry on wrong credentials (09-3); the optional-dependency breaks of the old report, resolved by declaring pandas, numpy, joblib, numba, portalocker and tomli (what is left is OLDA-18); the code_audit scanners, removed from this repository by commit 07a52c0 (11 rows of report 07, plus 01-8 and 05-3; the first pass said 15 rows).

Settled decisions used: CLAUDE.md for SECURITY.md, CODE_OF_CONDUCT.md, the issue and PR templates and CITATION.cff (rows 06-4, 06-6, 06-7, 06-8); decisions recorded in the code or the test guide for 04-11, 04-14 and 10-15.

Checks run: small scripts with stub sessions, stub drivers, simulated clocks and servers on the loopback address. No request left the machine: no network, no browser, no real database, no LLM call, no benchmark and no pytest run. Not checked: the present state of PyPI (OLDA-19).

## Status of every old finding

Statuses: FIXED (the current code no longer has the defect), STILL LIVE (the defect remains), OBSOLETE (the code the finding described is gone), SETTLED (a later disposition or a CLAUDE.md decision holds). The old report column names the file under `audits/2026-07-21_full-audit/`. The title column is the old id and a shortened title.

| Old report | Old id and title | Status | Evidence |
|---|---|---|---|
| 01-architecture-design.md | 01-1: Critical pythonlib numba/joblib/portalocker unconditional | FIXED | pyproject.toml:70, 78, 79 promoted to core deps |
| 01-architecture-design.md | 01-2: text.strings pandas+numpy unconditional | FIXED | numpy is a core dependency (pyproject.toml:77, used at text/strings/textentropy.py:14); pandas is imported inside functions only (text/strings/basics.py:180, webtext.py:97) |
| 01-architecture-design.md | 01-3: system/__init__ eager import | FIXED | system/__init__.py lazy __getattr__ _REEXPORTS |
| 01-architecture-design.md | 01-4: text.tokenizers imports database.db | FIXED | text/tokenizers.py:276-285 deferred |
| 01-architecture-design.md | 01-5: dev.logginglib requires database | FIXED | dev/logginglib.py:266-267 deferred |
| 01-architecture-design.md | 01-6: pythonlib alias imports | FIXED | a grep over src finds no import through a _MODULE_ALIASES name; data/pandaslib/_common.py:46 and data/polarslib/_common.py import pyutilz.core.pythonlib |
| 01-architecture-design.md | 01-7: pandaslib/polarslib contract drift | FIXED | data/polarslib/frames.py:19-28 and :76 (shared name plus a note on the difference), data/pandaslib/frames.py:655-663 (in-place contract documented) |
| 01-architecture-design.md | 01-8: three registry/plugin patterns | OBSOLETE | its failure scenario was the raw SCANNERS dict of dev/code_audit, removed in 07a52c0; the other two registries are a design note without a failure |
| 01-architecture-design.md | 01-9: typed exceptions outside llm | FIXED | the old fix asked for typed exceptions in database and web only; database/exceptions.py and web/exceptions.py exist and are raised (database/redislib.py:104, database/db/sql_helpers.py:47, web/proxy/decodo.py:286, web/url_guard.py:42); see OLDA-10, refuted |
| 01-architecture-design.md | 01-10: pyproject stale comment path | FIXED | pyproject.toml:174 cites database/db/__init__.py |
| 01-architecture-design.md | 01-11: TESTING.md 24 aliases | FIXED | TESTING.md:50 says 27-entry; the alias map holds 27 names (counted at run time) |
| 02-security.md | 02-1: web.py logs proxy creds | FIXED | web/web/_common.py:65-80 redaction |
| 02-security.md | 02-2: browser.py plaintext creds file | FIXED | browser.py:336-352 mkstemp 0600 plus removal |
| 02-security.md | 02-3: bAddUpdatedAtTimestamp unvalidated | FIXED | sql_helpers.py:157 validate_sql_identifier |
| 02-security.md | 02-4: unserialize fail-open | FIXED | core/serialization.py:205 verify_sidecar defaults to True, :243-247 re-raises PickleVerificationError; its docstring is stale, see OLDA-22 |
| 02-security.md | 02-5: identifier regex trailing newline | FIXED | sql_helpers.py:37 uses \Z |
| 02-security.md | 02-6: u()/nu() backslash | FIXED | database/db/sql_helpers.py:102-108 states the dialect assumption, the first option of the old suggestion |
| 02-security.md | 02-7: deltalakes predictable lock | FIXED | deltalakes.py:35-46 per-user dir |
| 02-security.md | 02-8: rexecute reflection gateway | FIXED | database/redislib.py:97-101 warns that the command name is not filtered, the documentation option of the old suggestion |
| 02-security.md | 02-9: Chrome debug port | FIXED | browser.py:434 no remote-debugging-port |
| 02-security.md | 02-10: logged() special_vars redaction | FIXED | dev/logginglib.py:437 and :442-455 redact special_vars; neighbours DEV-27, DEV-28 |
| 02-security.md | 02-11: verify_sidecar == compare | FIXED | safe_pickle.py:249 hmac.compare_digest |
| 02-security.md | 02-12: ensure_installed bare pip | FIXED | core/pythonlib/packages.py:37 sys.executable -m pip |
| 03-packaging-dependencies.md | 03-1: core/pythonlib unconditional numba/joblib/portalocker | FIXED | same as 01-1 (pyproject.toml:70, 78, 79) |
| 03-packaging-dependencies.md | 03-2: optional-deps meta-test blind spot | FIXED | tests/test_meta/test_optional_deps_isolation.py:63-70 system/gpu groups plus leaf map |
| 03-packaging-dependencies.md | 03-3: tomllib unconditional | FIXED | pyproject.toml tomli for <3.11; system/config.py |
| 03-packaging-dependencies.md | 03-4: system/parallel pandas | FIXED | pandas now core dependency pyproject.toml:100 |
| 03-packaging-dependencies.md | 03-5: system/system/memory pandas | FIXED | pandas core dependency pyproject.toml:100 |
| 03-packaging-dependencies.md | 03-6: database/db pandas | FIXED | pandas core dependency pyproject.toml:100 |
| 03-packaging-dependencies.md | 03-7: pandaslib requires polars | FIXED | the [pandas] extra declares polars (pyproject.toml:126); a core-only install still cannot import pandaslib, see OLDA-18 |
| 03-packaging-dependencies.md | 03-8: polarslib numpy | FIXED | numpy core dependency pyproject.toml:77 |
| 03-packaging-dependencies.md | 03-9: text.strings pandas+numpy no extra | FIXED | same as 01-2: numpy is core, pandas is imported inside functions only |
| 03-packaging-dependencies.md | 03-10: web.py joblib | FIXED | joblib core dependency pyproject.toml:78 |
| 03-packaging-dependencies.md | 03-11: CI never installs [web] and other extras | STILL LIVE | .github/workflows/ci.yml:135 and three more workflows leave web out; same defect as PKG-2, see OLDA-11 |
| 03-packaging-dependencies.md | 03-12: numpy no extras group | FIXED | numpy core dependency pyproject.toml:77 |
| 03-packaging-dependencies.md | 03-13: version meta-test parser fragile | FIXED | tests/test_meta/test_version_consistency.py:30-51 accepts both quote styles and asserts not None |
| 03-packaging-dependencies.md | 03-14: polars floor 0.18 stale | FIXED | pyproject.toml:126,144 polars>=1.0 |
| 03-packaging-dependencies.md | 03-15: __init__.py.old committed | FIXED | file absent from git ls-files |
| 04-test-suite-quality.md | 04-1: tautological serialization assert | FIXED | tests/test_serialization.py asserts result == data |
| 04-test-suite-quality.md | 04-2: test_distributed skipped forever | FIXED | tests/test_distributed.py:12-20 rewritten against real API |
| 04-test-suite-quality.md | 04-3: benchmark_pandaslib.py never run | FIXED | moved to _benchmarks/bench_pandaslib.py, as the old finding suggested |
| 04-test-suite-quality.md | 04-4: test_web.py vacuous or-assert | FIXED | tests/test_web.py:27-43 and :45-60 now assert the exact values; the loose line 25 is a different test, see OLDA-6 |
| 04-test-suite-quality.md | 04-5: test_web.py except Exception pass | FIXED | no except in tests/test_web.py |
| 04-test-suite-quality.md | 04-6: inspect.getsource regression guards | FIXED | every file the old finding named now has behavioural tests (test_distributed, test_system, test_monitoring, test_parallel); one newer source-text assertion is TEST-4 |
| 04-test-suite-quality.md | 04-7: set-seed tested only for no-crash | FIXED | tests/test_numbalib.py:55 test_same_seed_reproduces_same_draws |
| 04-test-suite-quality.md | 04-8: swallow-exception siblings | FIXED | tests/test_llm_providers.py:78-84 comment; no except in test_llm_factory.py |
| 04-test-suite-quality.md | 04-9: gpu/slow/integration markers unenforced | FIXED | the integration marker is gone, CI deselects gpu (ci.yml:170), slow is documented (TESTING.md:34-38); neighbour DOC-11 |
| 04-test-suite-quality.md | 04-10: tests subfolder placement undocumented | FIXED | TESTING.md:101 documents placement rule |
| 04-test-suite-quality.md | 04-11: _extra test file fragmentation | SETTLED | the files were not merged; the naming rule is documented at TESTING.md:132-135 (a083702) |
| 04-test-suite-quality.md | 04-12: test_audit_providers misnamed | FIXED | renamed to tests/test_llm_provider_audit_fixes.py, as suggested |
| 04-test-suite-quality.md | 04-13: sqlite helpers zero coverage | FIXED | tests/test_sqlite.py, tests/test_sqlite_survivors.py and tests/test_database_extra2.py:182-221 call insert_sqllite_data |
| 04-test-suite-quality.md | 04-14: hardware test freezes typo | SETTLED | the misspelled key cpu_utilizaton_percent still ships (system/hardware_monitor.py:285, 295, 304, 312) and is still asserted (tests/system/test_hardware_detection.py:476); pyproject.toml:725 records it as a long-standing public attribute name |
| 04-test-suite-quality.md | 04-15: parametrization opportunities | STILL LIVE | style only, no failure: tests/test_llm_providers.py:310-334; not filed as a finding |
| 04-test-suite-quality.md | 04-16: _provider_cache not cleared | FIXED | tests/test_llm_providers.py:55-63 clears the cache in setup and teardown |
| 04-test-suite-quality.md | 04-17: four benchmark surfaces | FIXED | renamed to tests/test_kernel_tuning_benchmark.py and tests/test_dev_benchmarking.py; the surfaces are explained at TESTING.md:137-145 |
| 05-documentation.md | 05-1: README flagship SQL example not runnable | FIXED | README.md:342-345 and docs/modules.md:15 validate the table name and bind only the value |
| 05-documentation.md | 05-2: stats missing from module docs | FIXED | docs/modules.md:43-45 is the pyutilz.stats section, added by a083702; see OLDA-7, refuted |
| 05-documentation.md | 05-3: code_audit documented in pyutilz.dev | OBSOLETE | the package that the old finding wanted documented was removed in 07a52c0; the opposite defect, docs that still describe it, is OLDA-4 and API-5 |
| 05-documentation.md | 05-4: CHANGELOG Unreleased stale | FIXED | CHANGELOG.md:188 (py.typed) and :218 (get_parent_func_args) now list the missing entries |
| 05-documentation.md | 05-5: check_account_limits overstated | FIXED | docs/guides/llm_providers.md:27-29 names fallbacks and NotImplementedError; it has since become wrong the other way round, see API-12 |
| 05-documentation.md | 05-6: get_sparse_memory_usage CSC claim | FIXED | core/matrix.py:112,122 handles csc_matrix |
| 05-documentation.md | 05-7: CONTRIBUTING repo-wide black and ruff fix | FIXED | CONTRIBUTING.md:134,137 scoped ruff and project-wide rule |
| 05-documentation.md | 05-8: CONTRIBUTING 80% bar unenforceable | FIXED | CONTRIBUTING.md:212-215 defers to fail_under ratchet in ci.yml and pyproject.toml |
| 05-documentation.md | 05-9: CHANGELOG Module Categories stale | FIXED | CHANGELOG.md:259 keeps the heading, but it holds only a removal note that points to docs/modules.md; the stale list is gone |
| 05-documentation.md | 05-10: CHANGELOG meta-test count stale | FIXED | CHANGELOG.md:224 says dozens of tests, so there is no count to go stale |
| 05-documentation.md | 05-11: base.py check_account_limits docstring stale | FIXED | llm/base.py:386-391 rewritten; it has since become wrong the other way round, see API-12 |
| 05-documentation.md | 05-12: matrix.py duplicate module docstring | FIXED | core/matrix.py:1 single docstring |
| 05-documentation.md | 05-13: sweep_backend_crossover Args incomplete | FIXED | dev/benchmarking.py:225, all 13 parameters are in Args (checked by script) |
| 05-documentation.md | 05-14: sweep_backend_grid Args incomplete | FIXED | dev/benchmarking.py:766, all 16 parameters are in Args (checked by script) |
| 05-documentation.md | 05-15: CONTRIBUTING py3.8 prerequisite hides skip | FIXED | CONTRIBUTING.md:46-54 documents skipped tools |
| 05-documentation.md | 05-16: CONTRIBUTING omits pre-commit install | FIXED | CONTRIBUTING.md:71-77 |
| 05-documentation.md | 05-17: CONTRIBUTING example test missing | FIXED | CONTRIBUTING.md:197 names test_optimize_dtypes_does_not_truncate_fractional_object_column, which exists at tests/test_dtypes_regression.py:15 |
| 05-documentation.md | 05-18: safe_pickle.md understates temp naming | FIXED | docs/guides/safe_pickle.md:14 has the wording the old finding asked for, and it matches core/safe_pickle.py:322; see OLDA-8, refuted |
| 06-oss-github-practices.md | 06-1: publish.yml no master gate | FIXED | .github/workflows/publish.yml:35-41 ancestor check; :47 version check |
| 06-oss-github-practices.md | 06-2: shared workflow pinned to 3 versions | FIXED | all uses pinned to 9c77ed4 v1.23.27 |
| 06-oss-github-practices.md | 06-3: Changelog URL branch name | FIXED | pyproject.toml:429 blob/master |
| 06-oss-github-practices.md | 06-4: no SECURITY.md | SETTLED | CLAUDE.md community-health decision |
| 06-oss-github-practices.md | 06-5: public-API removal filed as Fixed | FIXED | CHANGELOG.md:216 marks the 14 removed symbols as BREAKING |
| 06-oss-github-practices.md | 06-6: no CODE_OF_CONDUCT.md | SETTLED | CLAUDE.md community-health decision |
| 06-oss-github-practices.md | 06-7: no issue/PR templates | SETTLED | CLAUDE.md community-health decision |
| 06-oss-github-practices.md | 06-8: no CITATION.cff | SETTLED | CLAUDE.md community-health decision |
| 06-oss-github-practices.md | 06-9: no CODEOWNERS | FIXED | .github/CODEOWNERS present |
| 06-oss-github-practices.md | 06-10: CHANGELOG duplicate historical fix | FIXED | the line about a historical 0.90 fix is gone from CHANGELOG.md |
| 06-oss-github-practices.md | 06-11: static docs badge | FIXED | README.md:12 dynamic workflow badge |
| 06-oss-github-practices.md | 06-12: docs/index.md badge subset | STILL LIVE | docs/index.md:9-10 keeps the PyPI badges that CI-14 removed from the README, and :7-8 two badges the README dropped; see OLDA-9 |
| 07-domain-core-dev.md | 07-1: open_safe_shelve never closes db | FIXED | core/pythonlib/filesystem.py:304-315 db.close in finally |
| 07-domain-core-dev.md | 07-2: keys_changed_enough TypeError on default | FIXED | core/pythonlib/objects.py:182-205 key_contains None handled |
| 07-domain-core-dev.md | 07-3: create_tabs NameError on user | FIXED | dev/dashlib.py:294 user=None before try |
| 07-domain-core-dev.md | 07-4: code_audit CLI min-severity exit code | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-5: scan_mutable_defaults scope-blind | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-6: scan_late_binding comprehension | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-7: scan_missed_await shadowing | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-8: scan_dead_cli_flags getattr | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-9: scan_sql_migration dollar tags | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-10: Finding.as_md_row escape | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-11: float_distinct_digits negatives | FIXED | core/pythonlib/numerics.py:91-107 abs(float(number)) |
| 07-domain-core-dev.md | 07-12: weekofmonth off-by-one | FIXED | core/pythonlib/datetimes.py:131-133 (day-1)//7+1 |
| 07-domain-core-dev.md | 07-13: HashableDict mixed-type keys | FIXED | core/pythonlib/filesystem.py:285-289 sort by type name and str |
| 07-domain-core-dev.md | 07-14: create_tabs tabTooltip discarded | FIXED | dev/dashlib.py:360-361 tooltips appended |
| 07-domain-core-dev.md | 07-15: ensure_installed bare pip | FIXED | core/pythonlib/packages.py:37 |
| 07-domain-core-dev.md | 07-16: log_loaded_rows lang from own globals | FIXED | dev/logginglib.py:330-336 stack walk |
| 07-domain-core-dev.md | 07-17: lookup_in_stack slow | FIXED | core/pythonlib/stackutils.py:41-50 and filesystem.py:180 walk f_back |
| 07-domain-core-dev.md | 07-18: matrix.py duplicate docstring | FIXED | core/matrix.py:1 |
| 07-domain-core-dev.md | 07-19: __init__.py.old stray | FIXED | file absent |
| 07-domain-core-dev.md | 07-20: code_audit registry no collision guard | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-21: get_attr default None coerced | FIXED | core/pythonlib/objects.py:145-157 _unset sentinel |
| 07-domain-core-dev.md | 07-22: scan_duplicate_conditions | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-23: scan_nan_equality base object | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 07-domain-core-dev.md | 07-24: scan_mutation_during_iteration text | OBSOLETE | dev/code_audit removed; commit 07a52c0 |
| 08-domain-data.md | 08-1: cast_f64_to_f32 int to Float32 vs docstring | FIXED | data/polarslib/columns.py:112-131 states the integer downcast and the precision loss; neighbours DATA-8, DATA-18 |
| 08-domain-data.md | 08-2: get_columns_of_type duplicate names | FIXED | data/pandaslib/dtypes.py:79-85 one append per column |
| 08-domain-data.md | 08-3: remove_stale_columns does not remove | FIXED | data/pandaslib/frames.py:586-600 deprecated alias with non-mutating docstring |
| 08-domain-data.md | 08-4: showcase_df_columns ignores dropna in gate | FIXED | data/pandaslib/frames.py:263 value_counts(dropna=dropna) |
| 08-domain-data.md | 08-5: find_nan_cols misses polars null | FIXED | data/polarslib/columns.py:49-57 checks is_null too |
| 08-domain-data.md | 08-6: smart_ratios docstring promises zero-avoidance | FIXED | data/numpylib.py:127-136 docstring states span_correction is caller supplied |
| 08-domain-data.md | 08-7: read_stats deep=False undercount | FIXED | data/pandaslib/io_ops.py:164-171 deep=True for resave decision |
| 08-domain-data.md | 08-8: generate_combinations negative r raw ValueError | FIXED | data/numbalib.py:108 r<0 check |
| 08-domain-data.md | 08-9: optimize_dtypes RuntimeWarning on 0.0 | FIXED | data/pandaslib/dtypes.py:243-249 warning handled |
| 08-domain-data.md | 08-10: normality_verdict constant sample consistent | FIXED | stats/normality.py:304-322 returns a degenerate verdict for zero variance; most constant samples still miss it, see DATA-29 |
| 09-domain-database.md | 09-1: db_command mode=update invalid SQL | FIXED | database/db/sql_helpers.py:87-93 update branch |
| 09-domain-database.md | 09-2: build_upsert history_fields aliasing | FIXED | database/db/upsert.py:33 list copy |
| 09-domain-database.md | 09-3: rexecute retries auth failures forever | FIXED | database/redislib.py:117-123 re-raises authentication errors and :137-139 gives up after max_retries; neighbour DBC-2 |
| 09-domain-database.md | 09-4: insert_sqllite_data leaves open transaction | FIXED | database/db/sqlite.py:102 conn.rollback; side effect on the caller's transaction, see OLDA-21 |
| 09-domain-database.md | 09-5: insert_sqllite_data returns None when verbose=0 | FIXED | database/db/sqlite.py:93 returns n outside the verbose branch |
| 09-domain-database.md | 09-6: connect_to_db mysql conn/cur unset | FIXED | database/db/connection.py:173-185 documents the partial MySQL support, the second option of the old suggestion |
| 09-domain-database.md | 09-7: build_upsert conflict_fields ignored | FIXED | database/db/upsert.py:166-175 targeted DO NOTHING branch; residual DBC-5 |
| 09-domain-database.md | 09-8: EnsurePgTableExists UUID default case | FIXED | database/db/schema.py:77-88 lower() compare |
| 09-domain-database.md | 09-9: db_command empty where_fields | FIXED | database/db/execution.py:374-380 |
| 09-domain-database.md | 09-10: basic_db_execute cursor collision recovery | FIXED | database/db/execution.py:263-275 recovers by name with retry_count |
| 09-domain-database.md | 09-11: execute_alchemy silent failure after retries | FIXED | database/db/execution.py:745-752 raises last_exc |
| 09-domain-database.md | 09-12: safe_delta_write lock keyed on basename | FIXED | database/deltalakes.py:124-125 sha256 of abspath |
| 09-domain-database.md | 09-13: safe_delta_write ambiguous None on timeout | FIXED | database/deltalakes.py:132-139 raises TimeoutError; neighbour DBC-33 |
| 09-domain-database.md | 09-14: insert_sqllite GROUP-only quoting | FIXED | database/db/sqlite.py:58-67 quotes all names |
| 09-domain-database.md | 09-15: zero-padding no-op partition naming | FIXED | database/db/schema.py:325 format specs valid |
| 09-domain-database.md | 09-16: connect_to_db retries transient and permanent alike | FIXED | max_retries added (database/db/connection.py:163, exit at :236-238) and retry-forever documented as the default (:167-171), the first option of the old suggestion; see OLDA-3, refuted |
| 09-domain-database.md | 09-17: u()/nu() no type check | FIXED | database/db/sql_helpers.py:110-112 TypeError on non-str |
| 09-domain-database.md | 09-18: dead rev_on_conflict_update_values | FIXED | absent from database/db/upsert.py |
| 09-domain-database.md | 09-19: check_if_pg_table_exists f-string literals | FIXED | database/db/schema.py:36-40 %s binding |
| 10-domain-web-cloud.md | 10-1: connect_to_s3 always None/None | FIXED | cloud/cloud.py:98-104 reads the credentials into a dict and builds the session from it; neighbour DBC-3 |
| 10-domain-web-cloud.md | 10-2: get_url retries any HTTP verb | FIXED | web/web/fetching.py:314-323 documents the resend and the idempotency key, the first option of the old suggestion; residuals OLDA-12 and WEB-28 |
| 10-domain-web-cloud.md | 10-3: download_in_parallel None deref | FIXED | web/web/downloads.py _handle_parallel_response None check first |
| 10-domain-web-cloud.md | 10-4: handle_blocking IndexError | FIXED | web/web/fetching.py:447 regression fix guard |
| 10-domain-web-cloud.md | 10-5: urlopen without timeout | FIXED | web/web/ipinfo.py:84,175 timeout passed |
| 10-domain-web-cloud.md | 10-6: grequests no timeout | FIXED | web/web/downloads.py:64 timeout=request_timeout |
| 10-domain-web-cloud.md | 10-7: close() not quit() | FIXED | web/browser.py:158 and :681 call quit |
| 10-domain-web-cloud.md | 10-8: LoginAndGetCookies spin forever | FIXED | web/browser.py:509-521 jittered backoff with a cap of 20; the sibling loop is WEB-12 |
| 10-domain-web-cloud.md | 10-9: text_to_graphql no-op | FIXED | web/graphql.py:142-149 regression fix |
| 10-domain-web-cloud.md | 10-10: get_ip exception tuple httpx | FIXED | web/proxy/ip_check.py:105-109 broadened handling |
| 10-domain-web-cloud.md | 10-11: find_element_by_xpath removed Selenium APIs | FIXED | web/browser.py:117-130 regression fix |
| 10-domain-web-cloud.md | 10-12: get_new_smartproxy hangs ~24h | STILL LIVE | partly fixed: max_wait_seconds exists (web/web/proxy_pool.py:52), but none of the three callers passes it; see OLDA-2 |
| 10-domain-web-cloud.md | 10-13: get_from_s3_or_cache spins on corrupt zip | FIXED | cloud/cloud.py:196-209 bounds the case of a corrupt local zip; residual DBC-31 |
| 10-domain-web-cloud.md | 10-14: get_url no inter-attempt delay | FIXED | web/web/fetching.py:161-162 and :220-221 sleep between attempts |
| 10-domain-web-cloud.md | 10-15: PortHealthTracker never bans small pool | SETTLED | absolute_ban_rate still defaults to 0.0, documented as deliberate at web/proxy/base.py:106-113; the old finding itself called it a deliberate default |
| 10-domain-web-cloud.md | 10-16: browser_get claims retry but does not | FIXED | web/browser.py:169-177 second get call |
| 10-domain-web-cloud.md | 10-17: ensure_session_is_valid(None) TypeError | FIXED | web/browser.py:464-469 handles None; residual WEB-11 |
| 10-domain-web-cloud.md | 10-18: s3_file_exists blanket except | FIXED | cloud/cloud.py:118-129 narrowed handling |
| 10-domain-web-cloud.md | 10-19: pick_port(port_range=0) ValueError | FIXED | web/proxy/base.py:256-257 no longer raises; for port_range=0 it returns the wrong offset, see OLDA-15 |
| 10-domain-web-cloud.md | 10-20: get_url reads proxy globals outside lock | FIXED | web/web/fetching.py:75-93 _take_snapshot copies the proxy globals under the lock |
| 10-domain-web-cloud.md | 10-21: LoginAndGetCookies recursive retry no depth limit | FIXED | the recursion is capped at 50 (web/browser.py:699) and keeps the caller's arguments; the default mode lost its retry in 058c9f4, see OLDA-13 |
| 10-domain-web-cloud.md | 10-22: start_selenium indexes proxy keys | FIXED | web/browser.py:366-367 for the unauthenticated proxy the old finding described; the same check for authenticated proxies was removed by da1c0ef, see OLDA-20 |
| 10-domain-web-cloud.md | 10-23: pick_port fallback not guaranteed unbanned | FIXED | web/proxy/base.py:250 documents the fallback and :269-284 logs it below 90 percent too |
| 10-domain-web-cloud.md | 10-24: download_to_file unreachable status check | FIXED | web/web/downloads.py:231-236 handles a fatal status and every other non-2xx status before anything is written |
| 10-domain-web-cloud.md | 10-25: Decodo get_subscriptions only HTTPError | FIXED | web/proxy/decodo.py:305 catches RequestException; neighbour WEB-24 |
| 11-domain-system-performance.md | 11-1: benchmark_backends no per-variant isolation | FIXED | performance/kernel_tuning/benchmark.py:229-242 and :253-272 isolate each variant; residual KTC-27 |
| 11-domain-system-performance.md | 11-2: S3 remote partial view lost updates | FIXED | performance/kernel_tuning/cache/cache_persistence.py:198-224 reads each kernel through and :313-342 merges before writing; residuals KTC-12, KTC-13, KTC-15 |
| 11-domain-system-performance.md | 11-3: legacy migration claim no crash recovery | FIXED | the claim carries pid and start time and can be taken over (performance/kernel_tuning/cache/cache_persistence.py:116-122, cache_sweeping.py:161-170); neighbour KTC-3 |
| 11-domain-system-performance.md | 11-4: platform.system Mac never matches | FIXED | system/system/sysinfo.py:295 compares Darwin |
| 11-domain-system-performance.md | 11-5: distributed node_id check-then-act race | FIXED | system/distributed.py:143-165 checks and sets node_id under the lock; neighbour CONC-7 |
| 11-domain-system-performance.md | 11-6: cpu_count None crashes | FIXED | system/parallel.py:165-166 and :244-246, system/system/misc.py:201-202 fall back when the count is None; neighbour SYS-20 |
| 11-domain-system-performance.md | 11-7: ensure_dir_exists TOCTOU | FIXED | system/system/fsutils.py:37-45 exist_ok=True |
| 11-domain-system-performance.md | 11-8: UtilizationMonitor None memory crash | FIXED | system/hardware_monitor.py:153-157 None handled |
| 11-domain-system-performance.md | 11-9: prefect settings.ini fallback no-op | FIXED | system/scheduling/prefect.py:28-43 real dict passed to read_config_file |
| 11-domain-system-performance.md | 11-10: wait_for_absense labels ignored | FIXED | system/scheduling/prefect.py:160-164 compares the labels; neighbour SYS-8 |
| 11-domain-system-performance.md | 11-11: nvcc subprocess broken off Windows | FIXED | system/system/sysinfo.py:113-125 _query_nvcc_version works on every platform |
| 11-domain-system-performance.md | 11-12: get_locale_settings unsynchronized | FIXED | system/system/misc.py:493 and :516-531 take the module lock |
| 11-domain-system-performance.md | 11-13: count_app_instances unguarded proc.name | FIXED | system/system/misc.py:223-225 try around proc.name() |
| 11-domain-system-performance.md | 11-14: check_large_pages return contract | FIXED | check_large_pages_support still exists (system/system/probing.py:469), returns Optional[bool] and documents None; neighbour SYS-11 |
| 11-domain-system-performance.md | 11-15: distributed module-level node_id dead | OBSOLETE | no module-level node_id is left in system/distributed.py:34-36 |
| 11-domain-system-performance.md | 11-16: show_biggest_session_objects None | FIXED | system/system/memory.py:225 returns an empty frame when there is nothing to show |
| 11-domain-system-performance.md | 11-17: TomlLiveConfig bool aliasing | FIXED | system/config.py:195-196 excludes bool from the int alias; neighbours SYS-1, SYS-2 |
| 11-domain-system-performance.md | 11-18: retune_all docstring contradiction | FIXED | performance/kernel_tuning/registry.py:484-486 now says that it repopulates without clearing first; neighbours KTC-18, KTC-19 |
| 11-domain-system-performance.md | 11-19: get_max_singledisk ZeroDivisionError | FIXED | system/system/fsutils.py:75 du.total guard; neighbours SYS-24, SYS-35 |
| 12-domain-text.md | 12-1: json_pg_dumps NaN depends on orjson | FIXED | all three backends write null for NaN and Inf (core/jsonlib.py:7-8, 48-56, 81; text/strings/jsonutils.py:351-378) |
| 12-domain-text.md | 12-2: tokenizers unconditional database import | FIXED | text/tokenizers.py:276-285 lazy import |
| 12-domain-text.md | 12-3: read_config_file section collisions | FIXED | text/strings/configfiles.py:47-52 keeps sections apart; neighbours TEXT-13, TEXT-36 |
| 12-domain-text.md | 12-4: sentences_similarity_numba lone surrogates | FIXED | text/similarity/_numba_kernels.py:387-408 encodes with surrogatepass; reproduced, similarity 1.0 for a lone surrogate |
| 12-domain-text.md | 12-5: _FacadeLoggerProxy repr/str | FIXED | text/strings/_logproxy.py:37-43 __repr__ and __str__ forwarded |
| 12-domain-text.md | 12-6: strings facade stale re-exports | FIXED | text/strings/__init__.py:120-171 reads the live value through a module __getattr__; reproduced |
| 12-domain-text.md | 12-7: humanize protected_spans accuracy | FIXED | text/humanizer.py:522-556; the old example stayed intact in 300 of 300 seeded runs; a different case remains, see OLDA-16 |
| 12-domain-text.md | 12-8: tqdm cumulative update | FIXED | text/tokenizers.py:316-319 comment and update(chunksize) |
| 12-domain-text.md | 12-9: codepoint packing 4-byte int | FIXED | text/similarity/_numba_kernels.py:394-408 decodes with the fixed-width <u4 dtype |
| 12-domain-text.md | 12-10: naive_entropy_rate("") returns -0.0 | FIXED | text/strings/textentropy.py:138-139; reproduced, returns 0.0 |
| 13-domain-llm.md | 13-1: Gemini retry predicate wrong hierarchy | FIXED | llm/gemini_provider.py:48-57 google.genai ServerError and ClientError |
| 13-domain-llm.md | 13-2: Anthropic retry misses 529/503/504 | FIXED | llm/anthropic_provider.py:177-189 status set includes 503 504 529 |
| 13-domain-llm.md | 13-3: blocking httpx.get in async OpenRouter path | FIXED | llm/openrouter_provider/_provider.py:335-342 runs the fetch in an executor and last_quantization reads the cache only; reproduced, the event loop kept running; see OLDA-5, refuted, and residual OLDA-17 |
| 13-domain-llm.md | 13-4: Anthropic cache double subtraction | FIXED | llm/anthropic_provider.py:728-731 adds the cache tiers and never subtracts them |
| 13-domain-llm.md | 13-5: OpenAI/xAI cache-hit tokens untracked | FIXED | llm/openai_compat.py:589-606, llm/xai_provider.py:351, llm/deepseek_provider.py:273-275 |
| 13-domain-llm.md | 13-6: ClaudeCode timeout never retried | FIXED | llm/claude_code_provider.py:434 catches TimeoutExpired and llm/claude_code_cli.py:97-116 treats it as transient |
| 13-domain-llm.md | 13-7: generate_batch orphaned tasks | FIXED | llm/base.py:799-807 cancels in-flight tasks in finally; neighbour LLMA-18 |
| 13-domain-llm.md | 13-8: token counting mislabelled accurate | FIXED | llm/token_counter.py:1-7 and :50-92; neighbours LLMB-9, LLMB-16 |
| 13-domain-llm.md | 13-9: LLMTruncationError never raised | FIXED | llm/openai_compat.py:537 and :870, xai_provider.py:378, anthropic_provider.py:585, gemini_provider.py:519 raise it; neighbour LLMB-3 |
| 13-domain-llm.md | 13-10: inconsistent missing-key messages | FIXED | llm/anthropic_provider.py:259, gemini_provider.py:187, deepseek_provider.py:117 same template |
| 13-domain-llm.md | 13-11: max_output_tokens substring match | FIXED | llm/anthropic_provider.py:315 returns the max_output of the model table in llm/_claude_models.py:59-88 |
| 13-domain-llm.md | 13-12: _retry.py documented backoff sequence | FIXED | llm/_retry.py:60-63 gives the real sequence; a second comment at :84-88 still gives the old one (comment only, not filed) |
| 13-domain-llm.md | 13-13: ClaudeCode own retry loop | FIXED | llm/claude_code_provider.py:416-421 reads PYUTILZ_LLM_MAX_RETRIES and :469 adds jitter; residual OLDA-14 |
| 13-domain-llm.md | 13-14: Gemini ThreadPoolExecutor offload | FIXED | llm/gemini_provider.py:475-478 native aio client |

## Findings

### OLDA-1 (P1) get_url() retries every HTTP verb, POST and PATCH included, with no idempotency guard - src/pyutilz/web/web/fetching.py:291

- **Disposition**: NOT A DEFECT - the docstring of get_url warns that a POST can be sent again after a lost answer. The two places where this did harm were WEB-28 (fixed in c5f4ad6) and OLDA-12.
- **Verification**: REFUTED as stated - the resend is documented behaviour. The docstring of get_url (fetching.py:314-323) warns that after any network exception, or any status in retry_statuses, it re-issues the exact same request for non-idempotent verbs too, and tells the caller to pass an idempotency-key header through inject_headers or custom_headers. That is the first option the old finding offered, so row 10-2 is FIXED. The statement above that a search of the module for idempot finds no guard is wrong: that docstring is the hit. Observed with a stub session and default arguments: a POST whose response is lost was sent 10 times and get_url returned None, as documented. What is left is filed elsewhere: 201, 202 and 204 are sent again although the server accepted the request (WEB-28), and a caller inside this package ignores the warning (OLDA-12).
- **Problem**: get_url() takes the verb as a plain argument, `verb: str = "get",` (fetching.py:291). The retry loop around the request does not look at the verb before it retries a connection error or a status in retry_statuses. Old finding 10-02 (HIGH) still matches the code: a search of the module for idempot or method finds no guard. Old report: `audits/2026-07-21_full-audit/10-domain-web-cloud.md`.
- **Failure scenario**: a caller runs get_url(url, verb="post", json=order). The server accepts the order, then the connection drops or the server answers 503. The loop sends the same POST again, so the order is created twice. Not reproduced, by reading.
- **Suggested fix**: retry only the idempotent verbs by default (get, head, options, put, delete), and retry a POST or PATCH only when the caller passes an explicit opt-in flag. Regression test to add: a verb="post" call whose first attempt raises a ConnectionError must reach the transport exactly once.
- **Corrected fix (verifier)**: fix OLDA-12 and WEB-28. Retrying only idempotent verbs by default would change the documented contract for every caller that retries a POST on purpose.

### OLDA-2 (P2) No public web function can bound the wait for a free proxy, so get_url with a fixed proxy port can block inside one call - src/pyutilz/web/web/fetching.py:123

- **Disposition**: RESOLVED - fixed in c5f4ad6: set_params(m_max_proxy_wait_seconds=...) limits every wait for a proxy, get_url counts it as a failed attempt, and the beginning of a wait is a warning (tests/web/test_fetching_session.py::TestWaitForAProxy, tests/web/test_proxy_pool.py::TestDraw).
- **Verification**: CONFIRMED with a restated defect - reproduced. get_new_smartproxy now has max_wait_seconds, logs while it waits and documents the unbounded default, so that default is no longer the problem. The live part is that none of its three callers passes the limit: _rotate_proxy (fetching.py:123), get_new_session (fetching.py:424) and set_proxy (config.py:128), and no public function exposes one. Observed with a simulated clock, a fixed port, `set_params(m_failed_dict={}, m_last_used_dict={})` and `get_url(blocking_statuses=(403,), max_retries=2)`: "still waiting after 3605 simulated seconds, 721 sleeps". Preconditions: failed_dict must be a dict (the default None records nothing), and the block must go through handle_blocking (see WEB-25). The wait is logged at INFO only. Row 10-12 stays STILL LIVE. Heading and line corrected.
- **Problem**: the default is `max_wait_seconds: Optional[float] = None,` (proxy_pool.py:52). The docstring says it "Blocks indefinitely if max_wait_seconds is None" (line 58). Periodic logging was added (line 65), so the wait is visible, but it is still unbounded. Old finding 10-12 (HIGH) still holds. Old report: `audits/2026-07-21_full-audit/10-domain-web-cloud.md`.
- **Failure scenario**: with a fixed sticky-session port that keeps failing, a caller who did not pass max_wait_seconds keeps its thread blocked for as long as the proxy stays unavailable (the old report estimated about 24 hours). Not reproduced, by reading.
- **Suggested fix**: give the default a finite bound and raise a TimeoutError that carries the last error. Regression test to add: a stub whose every call fails, with the wait patched to a small interval, must raise instead of returning to the loop forever.
- **Corrected fix (verifier)**: keep the limit with the other proxy settings (set_params) and pass it from all three callers. get_url must count the TimeoutError as a failed attempt: _rotate_proxy runs inside the except handler of the retry loop, so the error would escape from it. Regression test: with a stub clock, one fixed port and a limit of 10 seconds, get_url(max_retries=2) must return or raise within the limit.

### OLDA-3 (P2) connect_to_db() retries permanent errors such as bad credentials until it gives up, and by default it never gives up - src/pyutilz/database/db/connection.py:202

- **Disposition**: NOT A DEFECT - Refuted by the verifier: waiting for ever is the documented default of connect_to_db for services, and max_retries bounds it. Since f67f7f4 the bound also holds for later reconnects.
- **Verification**: REFUTED as stated - the behaviour is a documented choice. Old finding 09-16 suggested a max_attempts or max_wait parameter, or at least a classification of errors. The parameter exists (max_retries, connection.py:163, exit at :236-238), and the docstring (:167-171) names retry-forever as the deliberate default for long-running services and tells one-shot callers to pass an int so that wrong credentials fail fast. Row 09-16 is FIXED. What is left is a different place: the reconnect inside basic_db_execute (execution.py:125-137) passes no bound, so a caller cannot limit it there; that is DBC-22.
- **Problem**: the connect loop is `while True:` (connection.py:202). Every exception goes to `except Exception as e:` (line 225). The only exit is `if max_retries is not None and attempt >= max_retries:` (line 236). The default is `max_retries: Optional[int] = None` (line 163), and the docstring (line 167) says that default keeps the retry-forever behaviour on purpose. The open part is that no error is classified: an authentication failure is retried exactly like a network blip. Old finding 09-16 (LOW) describes this; old report `audits/2026-07-21_full-audit/09-domain-database.md`.
- **Failure scenario**: a service started with a wrong password calls connect_to_db() with the defaults. It logs one traceback every 5 seconds and never raises, so the process appears to hang at startup. Not reproduced, by reading.
- **Suggested fix**: re-raise immediately when the driver reports an authentication error (psycopg2 OperationalError with an auth SQLSTATE, pymysql OperationalError codes 1045 and 1698), keep retrying only for connection-level errors. Regression test to add: a connect stub raising an authentication error must be called once and must raise.
- **Corrected fix (verifier)**: fix DBC-22. Raising at once on an authentication error would be a new default and needs the owner's decision, because the present one is documented.

### OLDA-4 (P2) Documentation describes a pyutilz.dev.code_audit package and CLI that the repository no longer ships - README.md:81

- **Disposition**: RESOLVED - fixed in 43927f2: README, docs and CONTRIBUTING point to py_ci_shared.code_audit (tests/test_meta/test_docs_inventory_parity.py::test_the_modules_test_files_and_extras_in_the_texts_exist)
- **Verification**: CONFIRMED, duplicate - the same defect as API-5 (P2) and, for the meta-test utilities named in the same rows, API-6 (P3); fix them once. The CLI error quoted above was reproduced by the auditor and by the verifier of API-5. It is not old finding 05-3, which asked for the opposite (the docs did not mention code_audit); the package was removed later, in 07a52c0, so row 05-3 is OBSOLETE.
- **Problem**: README.md:81 lists "AST-based `code_audit` bug-class scanner + CLI (108 scanners ...)" under pyutilz.dev. docs/modules.md:35 describes "`code_audit` ... (+ CLI, `python -m pyutilz.dev.code_audit <root>`)", and docs/modules.md:37 says the registry "currently holds 108 scanners". The package was deleted in commit 07a52c0 ("Delete the pyutilz code_audit shims; consumers import py_ci_shared.code_audit"). Only a stale, untracked src/pyutilz/dev/code_audit/__pycache__ directory is left. Old finding 05-03 (MED) is still open.
- **Failure scenario**: observed output of `python -m pyutilz.dev.code_audit --help` with the anaconda interpreter: "No module named pyutilz.dev.code_audit.__main__; 'pyutilz.dev.code_audit' is a package and cannot be directly executed". A user following the docs gets this error. Reproduced.
- **Suggested fix**: remove the code_audit entries from README.md:81 and docs/modules.md:35-37 and point to py_ci_shared.code_audit instead; delete the stale __pycache__ directory. Regression test to add: a docs-consistency check that every `python -m pyutilz.<module>` command named in the docs imports.
- **Corrected fix (verifier)**: follow API-5. An import check of every documented `python -m pyutilz.<module>` command gives a false green on a developer machine, because the leftover src/pyutilz/dev/code_audit/__pycache__ directory makes the import succeed as a namespace package. The test must check that the module spec has a file origin. CHANGELOG.md:224 (Unreleased) also still names `pyutilz.dev.code_audit` as part of the current test infrastructure.

### OLDA-5 (P2) OpenRouter endpoint-price fetch makes a blocking httpx.get() call that the async path can reach - src/pyutilz/llm/openrouter_provider/_endpoint_prices.py:89

- **Disposition**: NOT A DEFECT - refuted by the verifier: the price fetch runs in an executor, and the asynchronous path only reads its cache
- **Verification**: REFUTED - the asynchronous path never runs this call on the event loop. _provider.py:335-342 runs warm_endpoint_cache through loop.run_in_executor, and claimed_quantization (_endpoint_prices.py:119-141) only reads the cache. The catalogue fetch refuses to block a running loop (_catalogue.py:66-83) and is warmed off the loop as well (:104-123). Reproduced with a stub listing that takes a moment to answer: "event loop kept running during the fetch, ticks: 10". Row 13-3 is FIXED. A side effect of that fix is OLDA-17.
- **Problem**: `resp = httpx.get(_ENDPOINTS_URL.format(model=model), timeout=timeout)` (_endpoint_prices.py:89) is a synchronous network call. The sibling catalogue fetch was moved off the event loop (_catalogue.py:72-106), but this one was not. The callers warm_endpoint_cache (_provider.py:337) and claimed_quantization (_provider.py:725) were not traced end to end, so the reachability from generate() and generate_stream() is plausible, not confirmed. Old finding 13-03 (HIGH); old report `audits/2026-07-21_full-audit/13-domain-llm.md`.
- **Failure scenario**: an asyncio caller awaits generate() while the endpoint fetch is in flight. The event loop thread is blocked for up to the timeout, and every other coroutine on that loop stalls. Not reproduced. Verdict PLAUSIBLE: the blocking call is confirmed, the async reachability is not.
- **Suggested fix**: use httpx.AsyncClient on the async path, or run the sync call through asyncio.to_thread. Regression test to add: with the endpoint fetch stubbed to sleep, a concurrent coroutine must keep running during an awaited generate().

### OLDA-6 (P3) test_web assertion accepts either proxy key, so it cannot fail on the wrong key - tests/test_web.py:25

- **Disposition**: RESOLVED - fixed in b126b99: the exact proxy dict is pinned
- **Verification**: CONFIRMED, P3, for this one line - checked with a mutant: the assertion also passes when make_proxies_dict returns `{"http": "http://wrong"}`. It is not old finding 04-4: the assertions that finding named are fixed (tests/test_web.py:27-43 and :45-60), so row 04-4 is FIXED. The suite would still catch the regression, because `test_with_auth` in tests/test_web_extra.py:289 pins the exact dict. The line belongs to the family of TEST-6, which does not list it.
- **Problem**: `assert "https" in result or "http" in result` (test_web.py:25) passes when either key is present. Old finding 04-04 (MED) still holds for this line. Old report `audits/2026-07-21_full-audit/04-test-suite-quality.md`.
- **Failure scenario**: make_proxies_dict() with proxy_type="https" that returns only the "http" key still passes the test. Not reproduced, by reading.
- **Suggested fix**: assert the exact key set and the URL value for proxy_type="https". Check it by a mutant that drops the https key; the mutant must fail the test.
- **Corrected fix (verifier)**: delete the line's test as redundant, or pin the exact dict as `test_with_auth` does; fix it together with TEST-6.

### OLDA-7 (P3) Module-orientation doc has no pyutilz.stats section, while the README lists the package - README.md:83

- **Disposition**: NOT A DEFECT - refuted by the verifier: docs/modules.md has the section since 2026-07-21
- **Verification**: REFUTED - docs/modules.md:43-45 is a section headed `pyutilz.stats` that describes the D'Agostino and Anderson-Darling tests and normality_verdict(). It was added by a083702 on 2026-07-21. The search that found no stats entry was wrong. Row 05-2 is FIXED.
- **Problem**: README.md:83 has a `pyutilz.stats` row, but docs/modules.md has no pyutilz.stats heading (a search of that file finds no "stats" entry). Old finding 05-02 (MED) is fixed in the README only. Old report `audits/2026-07-21_full-audit/05-documentation.md`.
- **Failure scenario**: a reader of the module guide cannot find the stats module. Documentation gap only, no runtime effect.
- **Suggested fix**: add a pyutilz.stats section to docs/modules.md in the same form as the other sections.

### OLDA-8 (P3) safe_pickle guide understates the temp-file name, which also carries a uuid4 suffix - docs/guides/safe_pickle.md:14

- **Disposition**: NOT A DEFECT - refuted by the verifier: the guide describes the temporary file of the payload, and that name has no uuid4 part
- **Verification**: REFUTED - the guide is right. The sentence describes the temp file of the payload, and safe_dump names it `f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"` (safe_pickle.py:322). The name quoted above, with the uuid4 part, is the temp file of the sidecar (line 269), a different file. Old finding 05-18 asked for exactly the wording "per-process-and-thread temp file", which the guide has had since a083702. Row 05-18 is FIXED.
- **Problem**: the guide says the write goes to a "per-process-and-thread temp file". The code builds `tmp = f"{sidecar}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}"` (src/pyutilz/core/safe_pickle.py:269). Old finding 05-18 (LOW) still open. Old report `audits/2026-07-21_full-audit/05-documentation.md`.
- **Failure scenario**: none at runtime. A reader who audits temp-file collisions relies on a wrong description.
- **Suggested fix**: name the uuid4 suffix in the sentence.

### OLDA-9 (P3) The docs homepage still shows the PyPI badges that CI-14 removed from the README as broken, and two badges the README dropped - docs/index.md:9

- **Disposition**: RESOLVED - fixed in 43927f2: the homepage has no badges of its own any more, and its introduction and installation come from README
- **Verification**: CONFIRMED with a restated defect - by reading. The rows are not a subset of each other: they differ in both directions, and the badges that old finding 06-12 missed (MyPy, codecov-numba, docs) are now there. The live defect is that docs/index.md:9-10 still has the two PyPI badges, linking to pypi.org/project/pyutilz, which CI-14 of 2026-09-26 (audits/implemented/2026-09-26/40_ci_and_badges.md:135-139) recorded as showing "package or version not found". CI-14 is marked RESOLVED, but its commit 60c59c3 removed them from README.md only. The same goes for CI-15 (the old `/workflows/CI/badge.svg` form without a branch filter, docs/index.md:3 and :5), and lines 7-8 keep the codecov-numba and codecov-full badges that 3c8b6fa removed from the README. The badges were not opened on the network. No test compares the two files. Row 06-12 stays STILL LIVE. Neighbour: DOC-9, the install block of the same file.
- **Problem**: docs/index.md:3 starts its badge row with the CI badge. README.md:3-12 carries more badges (types, License, docs, pandas) that docs/index.md does not have. Old finding 06-12 (LOW) still open. Old report `audits/2026-07-21_full-audit/06-oss-github-practices.md`.
- **Failure scenario**: cosmetic; the docs site shows fewer status badges than the README.
- **Suggested fix**: give docs/index.md the same badge row as the README.
- **Corrected fix (verifier)**: copy the badge block of README.md into docs/index.md, with an absolute link for the licence badge. Regression test: a check that the badge lines of the two files are equal, next to the one DOC-9 needs for the install block.

### OLDA-10 (P3) system and performance still raise bare ValueError where database, web and llm have typed exceptions - src/pyutilz/system/system/probing.py:861

- **Disposition**: NOT A DEFECT - refuted by the verifier: the cited raise is an argument check, for which ValueError is the right type
- **Verification**: REFUTED - old finding 01-9 asked for typed exceptions in the two or three busiest domains (database and web) and called a full hierarchy out of scope. database/exceptions.py and web/exceptions.py exist and are raised at redislib.py:104, sql_helpers.py:47, :49 and :60, execution.py:410, decodo.py:286 and :312 and url_guard.py:42 and :44. Two of the three raises the old finding named are typed now; the third (gpu_dispatch.py:507) is still a RuntimeError for a usage error. The line cited here is an argument check, for which ValueError is the right type, and so are nearly all of the 25 raises counted. No wrong result. Row 01-9 is FIXED.
- **Problem**: `raise ValueError(f'get_gpuutil_gpu_info: "id" must be among the requested attrs, got {attrs}')` (probing.py:861) is one of about 25 bare ValueError or RuntimeError raises under system/ and performance/. database/exceptions.py, web/exceptions.py and llm/exceptions.py exist; system/ has no exceptions module. Old finding 01-09 (MED) is partly fixed. Old report `audits/2026-07-21_full-audit/01-architecture-design.md`.
- **Failure scenario**: a caller cannot catch configuration errors from pyutilz.system separately from any other ValueError. No wrong result. Not reproduced; grep count only for the number of sites.
- **Suggested fix**: add a system exceptions module modelled on database/exceptions.py, and make the new classes subclass ValueError or RuntimeError so existing handlers keep working.

### OLDA-11 (P2) No CI workflow except the release job installs the web extra, so the web tests that need it are skipped - .github/workflows/ci.yml:135

- **Disposition**: RESOLVED - fixed in 4e4264d: see PKG-2: the web extra is installed by the test job, and a leg on which one of its packages cannot be imported fails (tests/test_ci_workflows.py::TestTheJobsThatRunTheWholeSuite::test_the_extras_that_are_installed_are_the_extras_that_are_checked)
- **Verification**: CONFIRMED, duplicate - the same defect and line as PKG-2, whose severity (P2) is taken over here; fix them once. Checked in every workflow: web is missing from ci.yml:135, mutation-teeth.yml:35, mypy-full.yml:73 and numba-coverage.yml:75; pandas-matrix.yml:83, polars-matrix.yml:83 and dep-floors.yml:90 install fewer extras still. The heading was wrong in one point: publish.yml:63 installs `[all,dev]` and runs the suite for a release tag. The second half of old finding 03-11 also holds: no workflow installs one extra alone, and the build job (ci.yml:305-308) imports only the top-level package from the core-only wheel. Row 03-11 stays STILL LIVE.
- **Problem**: ci.yml:135 reads `uv pip install -e ".[pandas,polars,database,system,llm,nlp,cloud,speedups,dev]" "${OVERRIDE[@]}"`. The web, dash, prefect and tensorflow extras are not in that union. The import-level failure that old finding 03-10 described is fixed, because joblib is now a core dependency, so the remaining risk is untested web code paths. Old finding 03-11 (MED) still open. Old report `audits/2026-07-21_full-audit/03-packaging-dependencies.md`.
- **Failure scenario**: a regression in the web package that needs selenium, requests or grequests is not exercised by any CI leg, because the web extra is never installed there. Not reproduced, by reading.
- **Suggested fix**: add a CI leg that installs the web extra and runs the web tests, or add web to the union.
- **Corrected fix (verifier)**: see PKG-2: the four workflows and `_CANONICAL_EXTRAS` in tests/test_meta/test_gate_integrity.py must change in one commit. In addition, import the leaf modules in the core-only environment of the build job and once per single extra; that would have caught OLDA-18.

### OLDA-12 (P1) post_filemaker_record can create duplicate records, because a lost response makes it send the same insert again - src/pyutilz/core/filemaker.py:138

- **Disposition**: RESOLVED - fixed in dbee83a: get_url(idempotent=False) sends an insert again only while no connection came about; a lost answer raises, and the message says that the record may have been created (tests/test_filemaker.py::TestInsertsOverTheNetwork, tests/web/test_fetching_idempotent.py).
- **Verification**: CONFIRMED - added by the verifier (residual of old 10-2); reproduced with stub sessions, no network. One lost response: "returned True records created = 2". Every response lost: "server-side inserts = 30", then "ValueError Filemaker insert failed after 3 attempts: web.get_url() returned no response". Not covered by CORE-10, CORE-15 or CORE-16.
- **Problem**: `res = web.get_url(filemaker_url + f"/layouts/{layout}/records/", verb="post", json=data)` runs inside `for _ in range(num_attempts):` (line 136, default 3). get_url itself sends the same request up to 10 times after a network exception, and its docstring (web/web/fetching.py:314-323) warns that this can duplicate side effects and asks the caller of a POST to pass an idempotency key. This caller passes none, leaves max_retries at 10, repeats the whole call up to 3 times, and its own docstring does not mention duplicates.
- **Failure scenario**: FileMaker stores the record and the connection drops before the response arrives. The next attempt stores it again: two records for one call that reports success. If the responses keep getting lost, 30 records are created and the caller is told that the insert failed.
- **Suggested fix**: pass `max_retries=1` and repeat the insert only after a 401 token refresh, or after an error that proves the request was not sent (connection refused, name not resolved). In every other case raise an error which says that the outcome is unknown. Regression test: a stub session that counts the request and then raises ConnectionError must see exactly one POST. Tests in tests/test_filemaker.py that pin today's behaviour and must change with it: `test_a_successful_post_goes_to_the_layout_records_endpoint_with_the_json_body` (exact keyword arguments), `test_the_default_is_three_attempts`, `test_an_exception_during_the_post_is_logged_with_the_error_and_the_payload` and `test_a_missing_response_is_logged_with_the_payload`.

### OLDA-13 (P1) LoginAndGetCookies returns True without a required cookie when it is called with its defaults - src/pyutilz/web/browser.py:627

- **Disposition**: RESOLVED - fixed in 1caf31f: a missing required cookie means that the login failed (tests/web/test_browser.py::TestRequiredCookies).
- **Verification**: CONFIRMED - added by the verifier (related to old 10-21); reproduced with a stub driver. This is a regression from commit 058c9f4 of 2026-10-12, which was described as a pure split. For a cookie that is missing on the first read and present on the second, the code before that commit "returned True, get_cookie calls 2, cookie header 'sid=V; '", and the current code "returned True, get_cookie calls 1, cookie header ''". No test covers it: tests/test_browser_extra.py:105-129 uses restart_on_no_cookie=True.
- **Problem**: `_collect_required_cookies` logs that the required cookie is missing, sleeps, and then only does `if restart_on_no_cookie: return c` (lines 627-628). With the default restart_on_no_cookie=False the missing name is not reported, so `missing` is None at line 723, `_publish_cookies` stores the incomplete header, and the function returns True. Before 058c9f4 the retry stood outside that `if`, so the default mode logged in again.
- **Failure scenario**: the site sets its session cookie a moment late, or the login did not really succeed. The caller gets True and an empty or partial cookie header, every later request is anonymous, and ensure_session_is_valid records the session as fresh (see WEB-11). The only signs are one ERROR line and a pause of 60 seconds.
- **Suggested fix**: report the missing name in both modes. In the default mode repeat the login without quitting the browser, bounded by _max_restart_attempts, and return False or raise once the bound is reached. The old default path had no bound: when the cookie never came it ended in RecursionError after 997 calls, so do not restore it as it was. `_restart_for_missing_cookie` always quits the browser and cannot be reused unchanged. Regression test: with restart_on_no_cookie left at its default, a driver that returns None once must end with the cookie in the header, and a driver that never returns the cookie must not end with True.

### OLDA-14 (P2) ClaudeCodeProvider sleeps a full backoff after its last allowed attempt, then raises without the original error, and ignores the documented call deadline - src/pyutilz/llm/claude_code_provider.py:425

- **Disposition**: RESOLVED - No pause after the last allowed attempt or past PYUTILZ_LLM_MAX_CALL_SECONDS; the error keeps its cause. A rate-limit wait is not bounded by the deadline: waiting is what on_rate_limit='wait' asks for. Tests: tests/llm/test_claude_code_audit_20261222.py.
- **Verification**: CONFIRMED - added by the verifier (residual of old 13-13); reproduced with a stub transport and a simulated clock. ConnectionError with 50 attempts: 50 sleeps, 13642 s in total against MAX_CALL_SECONDS of 7200, the last sleep 304 s, then RuntimeError with cause=None and context=None. One attempt: a sleep of 5 s, then RuntimeError. A rate limit with one attempt: a sleep of 369 s until the reset (3600 s when the reset time cannot be parsed), then RuntimeError without a second try.
- **Problem**: `_check_attempt_budget(attempt, max_attempts)` runs at the top of the next pass of the loop, after `_retry_after_transient_error` or `_pause_for_rate_limit` has already slept, and outside any except block. So `raise RuntimeError(f"ClaudeCodeProvider: exceeded {max_attempts} retry attempts")` (_claude_code_guards.py:11) says nothing about the real failure. README.md:204-210 and the docstring of llm/_retry.py promise, for every provider, the deadline PYUTILZ_LLM_MAX_CALL_SECONDS, the cap PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS, and errors that derive from LLMProviderError. This loop reads neither variable (`MAX_TIMEOUT_RETRIES = 3` is fixed at claude_code_cli.py:94) and raises a bare RuntimeError. "claude-code" is the default provider of get_llm_provider.
- **Failure scenario**: as observed above. A caller that limits the retries still waits for one more backoff, or for a whole rate-limit window, for nothing. The error does not name the cause, and a handler for LLMProviderError does not catch it.
- **Suggested fix**: check the attempt budget and the deadline before sleeping. When either is used up, raise a subclass of LLMProviderError chained from the last error. LLMB-6 is the same class for the OpenAI-compatible streams. tests/test_llm_claude_code_generate.py:78-80 pins the RuntimeError text, so it must change, or the new class must derive from RuntimeError as well. Regression test: one allowed attempt and a transport that raises ConnectionError must not sleep, and the raised error must have the ConnectionError as its __cause__.

### OLDA-15 (P2) PortHealthTracker.pick_port(0) returns offset 1, so a provider set to one fixed port connects to the port after it - src/pyutilz/web/proxy/base.py:257

- **Disposition**: RESOLVED - fixed in a35a0b1 (tests/test_proxy.py::TestPortHealthTracker::test_a_range_without_a_choice, TestDecodoProvider::test_without_a_range_the_base_port_itself_is_used).
- **Verification**: CONFIRMED - added by the verifier (incomplete fix of old 10-19); reproduced: base_port=10000 with port_range=0 gives `http://u:p@h:10001`. No test calls pick_port with 0 or 1. P2 because the wrong port is silent, although port_range=0 is rare.
- **Problem**: `if port_range <= 1: return 1` stands under a comment that calls port_range=0 a plausible way to say "single fixed proxy, no rotation range". The callers add the result to the base port: `{c.host}:{c.base_port + offset}` (decodo.py:279), and proxy/session.py:57 and :96 use the same pick. So the fixed port becomes base_port + 1. Offset 0 is supported by proxy_url (tests/test_proxy.py, `test_proxy_url_zero_offset`).
- **Failure scenario**: a Decodo configuration with base port 10000 (the rotating gateway) and port_range=0 sends all traffic through 10001, a sticky port, so the exit address stops rotating. With another vendor nothing may listen on that port, and every request fails with a connection error that names a port the user never configured.
- **Suggested fix**: return 0 for port_range <= 0 and 1 for port_range == 1. Regression test: pick_port(0) returns 0, and proxy_url() of a provider with port_range=0 contains the base port.

### OLDA-16 (P2) humanize protects the first copy of a protected text instead of the span the caller passed, so the real one can get a typo without a warning - src/pyutilz/text/humanizer.py:546

- **Disposition**: RESOLVED - fixed in d4062f1: the copy that was asked for is protected (tests/test_humanizer.py::TestTheProtectedCopyIsTheOneThatWasAskedFor)
- **Verification**: CONFIRMED - added by the verifier (residual of old 12-7); reproduced. The text holds the same word twice and the caller protects the second one: it was corrupted in 59 of 300 seeded runs, with 0 warnings. With both words protected: 0 of 300. The example of old finding 12-7: 0 of 300.
- **Problem**: `idx = text.find(snippet, cursor)` starts with cursor 0 and takes the first copy of the text, although the caller's offsets point at a later one. The docstring (lines 512-520) promises that "the typo engine protects the same actual characters" and that a span which cannot be protected is logged, because silent partial protection "would defeat the whole point of this parameter". The cursor only separates copies that are all protected. The fallback at line 551 searches from the start again and can move the cursor backwards.
- **Failure scenario**: a term appears first in ordinary prose and later inside a quotation or a legal phrase that the caller protects. The first copy is guarded, the quotation can be misspelled, and nothing is logged.
- **Suggested fix**: remember which copy each span is (the number of equal copies before it in the original text) and look for the same copy after cleaning; warn when the number of copies changed. Protecting every copy is the simpler alternative. This is not F27 of 2026-09-03 (spans shifted by earlier typos) and not the fix of 2026-08-26 (a term protected at every occurrence). Tests in tests/test_humanizer_survivors.py that pin the present mapping and may have to change: `test_the_first_occurrence_is_claimed_from_the_start_of_the_text`, test_a_repeated_snippet_claims_its_next_occurrence_after_the_first (as it was before the fix) and test_a_snippet_found_only_by_the_fallback_keeps_its_earlier_position (as it was before the fix). Regression test: protect only the second of two equal words and check over many seeds that it never changes.

### OLDA-17 (P3) A failed OpenRouter endpoint-price fetch is repeated, with a wait of up to 10 seconds, before every call - src/pyutilz/llm/openrouter_provider/_endpoint_prices.py:94

- **Disposition**: RESOLVED - fixed in d4062f1: a failed request is not repeated before its pause is over, and its log line has no traceback (tests/llm/test_openrouter_endpoint_price_cache.py::TestWhileNobodyAnswers::test_a_call_of_the_provider_does_not_wait_for_each_of_them, tests/llm/test_openrouter_endpoint_price_cache.py::TestWhileNobodyAnswers::test_one_request_is_made_per_pause)
- **Verification**: CONFIRMED - added by the verifier (side effect of the fix for old 13-3); reproduced with a stub httpx: 3 calls made 3 listing requests with timeout 10.0, and every failed request logged a WARNING with a traceback.
- **Problem**: `_async_prepare` awaits `_warm_endpoint_cache_async()` before every request (_provider.py:333). `endpoint_prices` stores only successes; on an exception it logs and does `return []` ("the failure is not cached"). So while the listing is down, or the model is missing from it, every call first waits for a new fetch.
- **Failure scenario**: the endpoint listing times out for an hour while completions work. Each completion takes up to 10 seconds longer and writes a traceback, only to fill last_quantization. ARCH-7 (no lock) and LLMC-25 (never cleared or bounded) concern the same cache but not this.
- **Suggested fix**: remember a failure for a short time, for example 60 seconds, or start the warm-up without awaiting it on the request path. Regression test: two calls in a row with a failing listing make one listing request.

### OLDA-18 (P2) On a core install pandaslib, polarslib and database.db fail to import with "'NoneType' object ..." instead of naming the missing package - src/pyutilz/data/pandaslib/_common.py:38

- **Disposition**: RESOLVED - fixed in a65a653 and 4c0e4ee: pandaslib works without polars, polarslib and database.db name the extra that is missing (tests/data/test_without_polars.py).
- **Verification**: CONFIRMED - added by the verifier (related to old 03-6, 03-7 and 03-8); reproduced in a subprocess with the package masked. pandaslib without polars: "AttributeError: 'NoneType' object has no attribute 'DataFrame'" at pandaslib/dtypes.py:592. polarslib without polars: the same error at polarslib/columns.py:31. database.db without sqlalchemy: "TypeError: 'NoneType' object is not callable" at database/db/connection.py:34. Imports that do work without their extra: pandaslib without pyarrow, redislib without redis, core.matrix without scipy, core.image without PIL, and stats.
- **Problem**: commit 4955109 replaced the plain imports by `try: import polars as pl` / `except ImportError:  # optional extra 'polars': absent in a core-only install` / `pl = None`. The modules still use the package while they are being imported: in annotations such as `df: Union[pd.DataFrame, pl.DataFrame]` (no file in pandaslib has `from __future__ import annotations`), and in the decorator `@compiles(Insert, "postgresql")`. data/polarslib/_common.py:27-32 and database/db/_common.py:46-55 have the same shape. The guard says that the package is optional, but the import needs it, and the clear ModuleNotFoundError is gone. Even with lazy annotations `isinstance(df, pl.DataFrame)` at pandaslib/dtypes.py:528 and :612 and frames.py:422 would fail on a pandas frame.
- **Failure scenario**: README.md:24 says that `pip install pyutilz` includes pandas. A user who then runs `from pyutilz.data.pandaslib import optimize_dtypes` gets an AttributeError that names neither polars nor the extra, and code that guards the import with `except ImportError` crashes. The optional-dependency meta-test cannot see this, because it imports each leaf module only with its own extra present (`_LEAF_MODULE_OWN_GROUP`).
- **Suggested fix**: in polarslib and database.db raise an ImportError that names the extra. In pandaslib make polars really optional: add `from __future__ import annotations` to dtypes.py and frames.py and test `pl is not None` before each isinstance. Update the comment at pyproject.toml:121-125, which still says that the hub imports polars unconditionally. Regression test: in a subprocess with polars masked, optimize_dtypes works on a pandas frame; with polars or sqlalchemy masked, polarslib and database.db raise ImportError and name the package. The build job (ci.yml:305-308) already has a core-only environment for the same imports.

### OLDA-19 (P2) README and docs give "pip install pyutilz" as the way to install, but the project's own checks found no such package on PyPI - README.md:22

- **Disposition**: RESOLVED - fixed in 43927f2: README and the site install from GitHub and say that there is no release on PyPI
- **Verification**: PLAUSIBLE - added by the verifier, by reading; the present state of PyPI was not checked, because no network access was allowed. Recorded evidence: the round-2 report of 2026-07-21 (audits/2026-07-21_audit-round2/09-backward-compat-versioning.md:92) checked with pip index that "the package has never been published". CI-14 of 2026-09-26 recorded a 404 from the PyPI JSON API, and its disposition says that the badges come back after the first release; README.md still has none. This clone has no v* tag, publish.yml runs only for v* tags, and PKG-14 and PKG-15 say that every release run fails.
- **Problem**: the first command under Installation is `pip install pyutilz[all,dev]          # full install (recommended ...)` (README.md:22, docs/index.md:21), followed by one such line per extra. No other install path is given.
- **Failure scenario**: a new user copies the command and pip reports that it finds no matching distribution. As long as the name is free, anybody can register it on PyPI, and the documented command would then install that code.
- **Suggested fix**: until the first release give the working command, `pip install "pyutilz[all] @ git+https://github.com/fingoldo/pyutilz"`, or say that the package is not on PyPI yet; and register the name. Check PyPI first: if the package has been published since, close this as not a defect.

### OLDA-20 (P2) start_selenium accepts an authenticated proxy without a user or host: None goes to Chrome as the text "None", and a missing key is a bare KeyError - src/pyutilz/web/browser.py:248

- **Disposition**: RESOLVED - fixed in 1caf31f: incomplete proxy settings raise and name what is missing (tests/web/test_browser.py::TestProxy::test_what_is_missing_is_named_without_the_password).
- **Verification**: CONFIRMED - added by the verifier (residual of old 10-22); reproduced with stub drivers, no browser. This is a regression from commit da1c0ef of 2026-10-12, which was described as a pure split. Before it, all three cases gave "ValueError: start_selenium: proxy_server is missing ['PROXY_USER']: ..." (or ['PROXY_HOST']). Current code: "PROXY_USER absent -> KeyError: 'PROXY_USER'", "PROXY_USER None -> browser started; host: "h" username: "None"", "PROXY_HOST None -> browser started; host: "None" username: "u"".
- **Problem**: a083702 had added a check of PROXY_HOST, PROXY_PORT and PROXY_USER, and da1c0ef dropped it. Only `_add_unauthenticated_proxy` still checks (lines 366-367). The authenticated path goes straight to `jsonlib.dumps(str(proxy_server["PROXY_USER"]))` (line 248; the host is the same at line 246), and str(None) is "None".
- **Failure scenario**: a proxy record from a database or a vendor API has a password and a null user name. The browser starts, and every request goes out with the user name "None": unexplained 407 answers, which the comment above these lines describes as a past problem. With a null host all traffic goes to a host called "None".
- **Suggested fix**: restore the check at the top of `_add_authenticated_proxy`, before the temp file is created, and name only the missing keys: the removed message printed the whole dict with the password. The message at line 367 prints the dict too, but only for a proxy without a password. Regression test: `_configure_proxy` with PROXY_USER absent or None, or with PROXY_HOST None, raises a ValueError that names the key and does not contain the password.

### OLDA-21 (P3) insert_sqllite_data rolls back the caller's own uncommitted statements when its batch fails, and only returns 0 - src/pyutilz/database/db/sqlite.py:102

- **Disposition**: RESOLVED - a failed batch is undone through a savepoint, so work the caller already did in the same transaction stays (2955d18)
- **Verification**: CONFIRMED - added by the verifier (side effect of the fix for old 09-4); reproduced with an in-memory database: a parent row inserted by the caller, then a failing child batch, then the caller's commit gave "returned 0 | parent rows after the caller's own commit: 0". DBC-12 is about the ambiguous 0 only. No caller inside src.
- **Problem**: the failure branch does `conn.rollback()` and `return 0`. That undoes every uncommitted statement on the connection, not only the batch. The docstring is one line about speed and says neither that the function commits on success nor that it rolls back on failure.
- **Failure scenario**: a loader inserts a parent row through the same connection and then calls this helper for the children. One bad child row deletes the parent as well. The caller sees 0, which also means an empty input, commits, and the parent is missing.
- **Suggested fix**: wrap the executemany in SAVEPOINT, and ROLLBACK TO it on failure. Checked with a copy of the function: "returned 0 | parent rows: 1 | child rows: 1", and a good batch still works. At the least document that the function owns the transaction. The return value 0 is pinned by `test_a_failing_batch_inserts_nothing_and_returns_zero` in tests/test_sqlite.py. Regression test: an earlier uncommitted row survives a failing batch.

### OLDA-22 (P3) The docstring of unserialize describes a path that returns None on errors, but that path now raises - src/pyutilz/core/serialization.py:217

- **Disposition**: RESOLVED - fixed in 6736371: the docstring describes the sidecar error correctly
- **Verification**: CONFIRMED - added by the verifier (residual of old 02-4), by reading. CORE-17 covers only the comment at line 202.
- **Problem**: lines 214-218 say that a sidecar failure "is NOT swallowed into the generic ``except Exception: logger.exception(...); return None`` path below". That branch now logs and does `raise` (lines 248-252), and lines 227-229 of the same docstring say that errors propagate. The class docstring at tests/test_serialization.py:232 also says that verify_sidecar "is opt-in (default False)", while the default is True.
- **Failure scenario**: a caller that trusts the first paragraph writes `if unserialize(path) is None:` for a missing file and gets a FileNotFoundError instead.
- **Suggested fix**: say "unlike the other errors, which are logged and re-raised as they are, a missing or wrong sidecar raises PickleVerificationError", and correct the test docstring; do both together with CORE-17. No regression test is needed.

### OLDA-23 (P1) DiskCache deletes files it did not write: put() evicts the oldest files of the folder whatever they are, and clear() removes every file in it - src/pyutilz/core/disk_cache.py:606

- **Disposition**: RESOLVED - fixed in e67cbd1: only files with the names of the cache that have a checksum of its own count as entries; eviction and clear leave all others (tests/core/test_disk_cache_files.py::TestFilesOfSomebodyElse).
- **Verification**: CONFIRMED - added by the verifier; reproduced in a temporary folder that already held dataset_2024.parquet, model.pkl and notes.txt, with a cap of 1 MB. One put of a small list gave "put stored : True | evictions counted: 1" and dataset_2024.parquet was gone; after clear() the folder was empty ("after clear: []"). A foreign checksum file goes even far under the cap: with the default 1 GB one small put removed release-1.2.tar.gz.sha256, because its archive was not in the folder. It is not CORE-3, CORE-19, CORE-21, CORE-22, CORE-23, CORE-32, CORE-36 or PERF-1. No caller inside src.
- **Problem**: `_scan_cache_entries` takes every regular file whose name does not start with tmp_ as a cache payload (line 320), and `_evict_if_needed` unlinks the oldest ones until the folder is under max_size_bytes (lines 597-614, default 1 GB), without a log line. A .sha256 file whose payload is not there is swept on every put (line 347). `clear` unlinks every file of the folder (lines 622-626). The class docstring says that the total directory size is capped and that "the oldest files (by mtime)" go, but also that the entries are files named <key>.pkl and that the constructor "Creates (or reuses)" a folder. It never says that files of others count as entries or that the folder must be dedicated. The comment at line 482 asks for a private folder for another reason (who may write a pickle).
- **Failure scenario**: a script passes its existing data or cache folder, which holds 5 GB. The first put deletes the oldest files there until 1 GB is left. A clear() that is meant to reset the cache empties the top level of the folder at any size. Nothing is logged, and the files cannot be restored.
- **Suggested fix**: count, evict and clear only the names that the cache itself writes: <key>.pkl, <key>.pkl.sha256 and tmp_<hex>.pkl. A foreign .pkl would still be taken, so also say in the docstring that the folder must be dedicated, or keep the entries in an own subfolder. The eviction tests in tests/test_disk_cache.py plant plain <name>.pkl files without a sidecar, so the filter must not require one. Regression test: a foreign file that is older than every entry survives a put over the cap and a clear().

### OLDA-24 (P2) SingleFlightCache returns the default although the fetch succeeded, when the store rejects the value or drops it before a waiter reads it - src/pyutilz/system/single_flight_cache.py:173

- **Disposition**: RESOLVED - fixed in 63cf0b8: the value reaches waiters through a future (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced with cachetools on Python 3.11. LRUCache(maxsize=1) with three callers for the keys a, a, b gave "['A', None, 'B']": the second caller of a got None. LRUCache(maxsize=3, getsizeof=len) with a value of 12 characters gave 'DEFAULT' to the caller that had fetched the value itself. TTLCache(ttl=0) was fine. It is not SYS-9, SYS-42, SYS-43 (the fetching caller is cancelled) or CONC-1.
- **Problem**: a waiter reads the store again after the fetch (lines 168-173), and a bounded store may have dropped the value by then. The write `cache[key] = value` (line 177) stands inside the try block whose `except Exception` returns the default (lines 179-183), so an error of the store is reported as "fetcher for %r raised", at DEBUG only. The module docstring (lines 3-6) recommends exactly these stores, TTLCache and LRUCache "for bounded/ expiring storage", and promises that "every other waiter gets the one fetch's result".
- **Failure scenario**: a service keeps profiles in an LRUCache limited by size. One profile is larger than the cache. Every request for it runs the query, gets the row, and returns the default: the user does not exist. With a small cache under load the same happens to random waiters.
- **Suggested fix**: hand the result to the waiters through a future instead of the store, and write the store in a separate step whose failure is logged and does not change the return value. Do it together with SYS-9, SYS-42 and SYS-43, which need the same change. Regression tests: the two cases above must return the fetched value.

### OLDA-25 (P2) A file that disappears between the scan and the archive step aborts the backup run, so nothing after it is backed up - src/pyutilz/system/incremental_backup.py:249

- **Disposition**: RESOLVED - fixed in a35e9f8: a file that cannot be opened after the scan is left out and named in one warning; test tests/test_audit_batch_paths.py
- **Verification**: CONFIRMED - added by the verifier; reproduced with four small files, one removed after find_changes. With one archive: "run 1: FileNotFoundError ... in manifest: []", and the same in run 2, where the file had come back and went away again. With small archives only a.txt was stored in both runs. A file that only became shorter is handled ("run 1: 4"). It is not SYS-6, SYS-7, SYS-25 to SYS-27, SYS-29, SYS-36 to SYS-38 or SEC-2.
- **Problem**: `with item.source.open("rb") as handle:` (line 249) has no error handling, and neither has `client.upload_file(...)` in upload_to_s3 (line 196, by reading). One missing or locked file ends the run, and the archive being built is thrown away with every file already packed into it. The docstring of find_changes (line 151) promises more than the scan can keep: "A file locked or removed mid-run is skipped, the next run picks it up".
- **Failure scenario**: a nightly backup of a folder with rotating logs or temporary files. One of them is deleted while the first archives are packed. The run stops, the files after it are not backed up that night, and they are missed again whenever the race repeats.
- **Suggested fix**: on OSError while opening the source leave the file out of the archive, count it, log it once with the others, go on, and do not record it in the manifest; the same in upload_to_s3 for a missing source, not for an S3 error. `test_manifest_keeps_every_archived_file_when_a_later_archive_fails` in tests/system/test_incremental_backup.py uses a missing file as its way to make an archive fail and expects FileNotFoundError, so it needs another trigger, for example a failing copy to the destination. Regression test: with one file removed after the scan the other three are archived, the manifest does not name the missing one, and the warning does.

### OLDA-26 (P2) An image of type image/jpg, image/bmp or image/svg+xml, or a data URI that is not base64, goes to Anthropic unchanged, so the whole call is refused - src/pyutilz/llm/_messages.py:103

- **Disposition**: RESOLVED - fixed in 913f2a2: one parser for all four ways to send an image reads data URIs as RFC 2397 has them, with parameters, percent encoding or base64 without padding; image/jpg becomes image/jpeg; a type that the API does not take and a malformed URI are left out with a warning (tests/llm/test_message_images.py::test_an_image_is_sent_right_or_left_out, 18 images times four senders)
- **Verification**: CONFIRMED - added by the verifier; the request bodies were reproduced offline: media_type "image/jpg" and "image/bmp" are kept, and "data:image/svg+xml,%3Csvg%20width='1'/%3E" becomes a block of type base64 with the text "%3Csvg%20width='1'/%3E" as its data. The same URI reaches Gemini, and the file for the Claude Code CLI, as 12 meaningless bytes without a warning. The refusal itself was not observed (no network); the installed SDK 0.84.0 allows only "image/jpeg", "image/png", "image/gif" and "image/webp" (anthropic/types/base64_image_source_param.py). The wave says only that these helpers have no tests (report 16).
- **Problem**: `split_data_uri` checks that the type starts with image/ and that there is a payload (lines 122-125). It does not look for ;base64 in the header, and it does not normalize the common misspelling image/jpg. The docstring of `build_anthropic_content` (lines 88-90) promises that a malformed entry is dropped with a warning "because one bad attachment must not 400 the whole evaluation". `images_on_disk` in the same module has a list of allowed types that contains image/jpg (lines 165-177), so the spelling is known to occur.
- **Failure scenario**: one attachment out of five was saved by a tool that writes image/jpg. The Anthropic request fails as a whole, although the four other pictures and the prompt were fine.
- **Suggested fix**: return None from `split_data_uri` when the header has no ;base64, and map image/jpg to image/jpeg there. In `build_anthropic_content` drop the types the API does not take, through the existing warning. Regression test: a table of URIs with the expected block or the expected drop for each of the three builders.

### OLDA-27 (P3) An integer thinking budget is silently replaced by the medium level on Gemini, Anthropic and Claude Code - src/pyutilz/llm/_thinking.py:165

- **Disposition**: RESOLVED - fixed in 913f2a2: a number of tokens is the budget where the API has one, moved into the range that the model takes; elsewhere the level with the nearest budget is sent, with one warning for each model (tests/llm/test_thinking_as_tokens.py::test_what_the_request_says, test_anthropic, test_claude_code_gets_both, test_gemini). Words lose the spaces around them. Found on the way and fixed: thinking="max" on Gemini 2.5 Flash and "medium" on Gemini 3 Pro were sent although these models refuse them, and models/gemini-2.5-pro was not known as a Pro model
- **Verification**: CONFIRMED - added by the verifier; reproduced offline for thinking=16000: gemini-2.5-flash gets a budget of 4096, gemini-3.5-flash the level "medium", Claude Code 4096, claude-haiku-4-5 "budget_tokens: 4096", claude-opus-4-6 the adaptive form without an effort. 1024 gives 4096 as well. No warning is logged, while the unknown word "huge" is warned about.
- **Problem**: `normalize_thinking` returns `(bool(thinking), None)` for an int (base.py:183), so the number is gone, and the callers read None as "on, default": `THINKING_BUDGETS.get("medium" if effort is None else effort)` (lines 94 and 165, and the same in anthropic_provider.py:107). The signatures accept an int, and on OpenRouter an int is a token budget (README.md:198). A related slip: the off words are stripped of spaces, the effort words are not, so " high" with a stray space is an unknown effort.
- **Failure scenario**: a caller moves from OpenRouter to the Anthropic provider and keeps thinking=16000. The model gets a quarter of the budget that was asked for, and nothing in the log says that the number was not used.
- **Suggested fix**: pass a positive int through as the budget where the upstream takes one (Gemini 2.5, the budget form of Anthropic, MAX_THINKING_TOKENS), with the documented minimum of 1024, and warn where it takes only a level. Strip the word in `normalize_thinking`. Regression test: a table of provider and int with the expected request field.

### OLDA-28 (P3) retry_with_backoff raises OverflowError instead of the caller's error after 1024 failed attempts - src/pyutilz/system/resilience.py:139

- **Disposition**: RESOLVED - fixed in 63cf0b8: the wait grows from the one before it (tests/test_decorators_function_kinds.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced with a stubbed sleep and max_retries=5000: "OverflowError (34, 'Result too large') | after 1024 sleeps, 17.0 h". The system report lists the backoff arithmetic as clean. It is not SYS-17, SYS-18, SYS-40 or FAIL-7.
- **Problem**: `backoff = min(initial_backoff * (backoff_multiplier**attempt), max_backoff)` computes the power before it is capped. 2.0**1024 does not fit into a float, and the exception leaves the wrapper from inside the except block, so it is the OverflowError that reaches the caller. By reading, `_stream_retry_backoff` in llm/openai_compat.py:415 has the same form, `2.0 * (2 ** (attempt - 1))`, and fails at attempt 1025, after more than three days of waiting, when the retries are unlimited (PYUTILZ_LLM_MAX_RETRIES=0).
- **Failure scenario**: a daemon wraps its poll in a high max_retries to ride out a long outage. After 17 hours it dies with "Result too large", and an `except ConnectionError` around the call does not catch it.
- **Suggested fix**: cap the exponent, or stop growing the value once it has reached max_backoff; the same in `_stream_retry_backoff`. Regression test: max_retries=5000 with a stubbed sleep raises the original error, and no wait is longer than max_backoff.

### OLDA-29 (P3) operands_residency counts a NumPy scalar as a host array, so an all-device call is looked up as host-in - src/pyutilz/performance/kernel_tuning/residency.py:46

- **Disposition**: RESOLVED - fixed in a35e9f8: NumPy scalars are ignored like other scalars; test tests/test_audit_batch_paths.py
- **Verification**: CONFIRMED - added by the verifier; reproduced with a stand-in for a device array next to one scalar: int, float, None and np.float64 give "device"; np.float32, np.int64 and np.bool_ give "host". No caller inside src passes operands= today; it is the documented way for the libraries that register tuners.
- **Problem**: the skip list is `isinstance(op, (str, bytes, int, float, bool))` (line 42). np.float64 is a float, but the other NumPy scalars are not, and they do have a `.shape`, so line 47 appends False. The docstring (line 39) says that "Operands that are not arrays (scalars, strings, None) are ignored", and `test_operands_residency_reads_cuda_array_interface_and_ignores_scalars` tries only 5 and None.
- **Failure scenario**: `spec.choose(n_samples=n, operands=(x_gpu, np.float32(alpha)))` with x_gpu on the device. The verdict of the host-in sweep answers, which includes an upload that will not happen, so the slower backend can be chosen. With a float64 or a Python float the answer is the right one.
- **Suggested fix**: skip `np.generic` as well, and decide what a zero-dimensional array means. Extend the existing test with one scalar of each kind.

### OLDA-30 (P3) The docstring of array_summary still recommends the summary hash that disk_cache gave up because it returned wrong results - src/pyutilz/core/array_summary.py:3

- **Disposition**: RESOLVED - fixed in a35e9f8: the module says that these reductions do not identify content and points to hash_array_summary
- **Verification**: CONFIRMED - added by the verifier, by reading. Nothing in src calls `column_sum_min_max` any more; it is only exported from pyutilz.core.
- **Problem**: the module says that its reductions are "used to build content hashes of large ndarrays" and describes the hash over "(shape, dtype, head/tail rows, per-column sum/min/max)" as the thing to do. disk_cache.py dropped that recipe with _HASH_VERSION 4 (lines 99-100 and 185-188), because it gave the same key to arrays that differ in the order of middle rows or anywhere in a column with a NaN, "so ``DiskCache`` returned results computed for different data".
- **Failure scenario**: a reader who needs a cache key for large arrays follows this public module and gets the collisions back.
- **Suggested fix**: describe the function as per-column reductions in one pass, say that they do not identify the content, and point to `hash_array_summary` for that. No regression test is needed.

### OLDA-31 (P2) CachedHttpClient with retries=0 sends no request, returns None and caches that None as a permanent answer - src/pyutilz/web/cached_client.py:183

- **Disposition**: RESOLVED - fixed in 44fc235: retries=0 or a negative number still makes one attempt (tests/test_cached_client_replies.py::TestAttempts::test_there_is_at_least_one).
- **Verification**: CONFIRMED - added by the verifier; reproduced against a server on the loopback address: "retries=0 -> None | requests: 0", and the next call with the default retries=3 gave "None | requests: 0", because the None of the first call was served from the cache. FAIL-1 is about caching an outage; here nothing was asked at all.
- **Problem**: `for attempt in range(retries):` counts attempts, so 0 means none and the method falls through to `return None` (line 218). `get_json` then stores the None, because cache_failures is True by default (lines 258-259). The parameter is called retries, and neither docstring says that it is the number of attempts.
- **Failure scenario**: a caller wants one quick try without a repeat and passes retries=0. Every URL reads as "no result", and it stays that way for later runs with normal settings until the cache folder is deleted.
- **Suggested fix**: make at least one attempt, `range(max(1, retries))`, or raise ValueError below 1, and say in both docstrings that the number counts attempts. Regression test: retries=0 sends one request and caches its answer.

### OLDA-32 (P2) A UTF-8 byte order mark makes TomlLiveConfig ignore the whole file; the same mark hides the key in a .env file and makes get_json cache a valid answer as "no result" - src/pyutilz/system/config.py:109

- **Disposition**: RESOLVED - fixed in 63cf0b8: the byte order mark is dropped in the TOML file and in a fetched document; the .env reader did so already (tests/test_system_single_flight_and_config.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced in the three places. The same TOML text: "no BOM -> pool 32 | host prod", "BOM -> pool 5 | host localhost" (the caller's defaults), with the log line "Config parse error (keeping previous values): Invalid statement (at line 1, column 1)". A .env file named by PYUTILZ_LLM_ENV_FILE: provider created without the mark, "API key not provided" with it. A JSON answer that starts with the mark: "None | again: None | requests: 1". SYS-1, SYS-2 and SYS-33 are other defects of the class.
- **Problem**: the bytes are decoded as plain UTF-8, which keeps the mark as a character: `tomllib.loads(raw.decode())` (config.py:109), `env_file_encoding="utf-8"` (llm/config.py:39) and `raw.decode("utf-8", errors="replace")` (web/cached_client.py:255). The TOML warning names neither the file nor the reason, and "keeping previous values" is wrong at the first load, when there are none.
- **Failure scenario**: an operator changes config.toml with Windows PowerShell 5.1, whose `-Encoding utf8` writes the mark. After the restart the service runs with the built-in defaults, here against another host, and the only trace is that one warning.
- **Suggested fix**: decode with "utf-8-sig" in the three places; it reads files without the mark in the same way. Put the path into the parse warning, and say at the first load that the defaults are used. Regression test: each of the three inputs with and without the mark gives the same result.

### OLDA-33 (P2) read_stats_from_multiple_files merges nothing, without a message, when the folder path contains the exclude text or a square bracket - src/pyutilz/data/pandaslib/io_ops.py:158

- **Disposition**: RESOLVED - fixed in b54a73e (the exclude text is compared with the file name, the folder is taken literally) and a65a653 (a merge that finds no file says how many were matched and left out; tests/data/pandaslib/test_io_ops_files.py::TestWhichFilesAreMerged).
- **Verification**: CONFIRMED - added by the verifier; reproduced with small pickle files. exclude="test" on a folder features gives train_0 and train_1; on a folder features_test with the same files it gives None. A folder "parts 2024" is merged; "parts [2024]" gives None. KTC-1 is the same bracket mistake in the kernel cache only. It is not DATA-6, DATA-11, DATA-16 or DATA-37.
- **Problem**: `if exclude in filename:` tests the full path that glob returned, while the docstring says "skipping any whose name contains ``exclude``". `glob.glob(join(folder, template))` (line 156) reads [ ] in the folder name as a pattern. In both cases the function returns None, which the docstring defines as "nothing was merged", and logs nothing.
- **Failure scenario**: a pipeline merges the parts of an experiment and leaves out the test parts. In the folder of the run "ab_test_3" everything is left out, the caller sees None and treats the run as empty.
- **Suggested fix**: compare with `os.path.basename(filename)`, escape the folder with `glob.escape`, and log a warning when no file was read, with the counts of matched and excluded files. The existing tests exclude by file name and stay valid. Regression test: the two folders above.

### OLDA-34 (P3) CachedHttpClient.get_text(cache_failures=True) stores the failure but never uses it, so every call asks the server again - src/pyutilz/web/cached_client.py:282

- **Disposition**: RESOLVED - fixed in 44fc235 together with FAIL-1 (tests/test_cached_client_replies.py::TestOutageIsNotAnAnswer).
- **Verification**: CONFIRMED - added by the verifier; reproduced against a server on the loopback address: three get_text calls for a 404 page with cache_failures=True made 3 requests and left the entry {"url": ..., "text": null}; three get_json calls made 1 request.
- **Problem**: a failure is written as "text": null (lines 291-292), and the read path accepts an entry only `if isinstance(body, str)` (line 282). The docstring promises the "same cache/throttle/offline/retry rules" as get_json.
- **Failure scenario**: a caller sets cache_failures=True because thousands of URLs are known to be gone. Every run asks for all of them again, each with the per-host throttle, and up to three attempts with backoff where the server answers 503.
- **Suggested fix**: return the stored None when the entry has a "text" key with null and the current call has cache_failures=True. Fix it together with FAIL-1, which wants short outages kept out of the cache. Regression test: two calls for a 404 make one request.

### OLDA-35 (P3) The missing-key errors of eight LLM classes tell the user to put the key into .env, which is not read - src/pyutilz/llm/deepseek_provider.py:117

- **Disposition**: RESOLVED - fixed in 5f682ce: one helper builds the text: pass api_key=, set the variable, or name a file in PYUTILZ_LLM_ENV_FILE, and what is wrong with the file that it names; require_env no longer speaks of .env (tests/test_llm_config.py::TestResolveApiKey::test_the_advice_of_the_error_works, tests/test_llm_config.py::TestResolveApiKey::test_the_error_says_what_is_wrong_with_the_file)
- **Verification**: CONFIRMED - added by the verifier; reproduced with a .env file in the working directory that held the key: "ValueError: DeepSeek API key not provided. Set DEEPSEEK_API_KEY in .env or pass api_key=". With PYUTILZ_LLM_ENV_FILE naming the same file the provider was created; with the variable naming a file that does not exist the message was the same, without a hint. API-11 covers the README and docs/index.md, not these messages.
- **Problem**: a .env file is read only when PYUTILZ_LLM_ENV_FILE or env_file= names it (llm/config.py:112-114). The old advice is still in anthropic_provider.py:259, deepseek_provider.py:117, gemini_provider.py:187, openai_provider.py:290, openrouter_batch.py:279, openrouter_decisions.py:375, openrouter_provider/_provider.py:198 and xai_provider.py:189. `require_env` in system/incremental_backup.py:80 says the same, and nothing in this package loads a .env file for it.
- **Failure scenario**: a new user follows the message, creates .env, and gets the same message again.
- **Suggested fix**: build the text in one helper: set the variable in the environment, or name a file in PYUTILZ_LLM_ENV_FILE, or pass api_key=; and when that variable names a file that does not exist, say so. Do it with API-11. tests/test_openai_provider.py:340 pins the exact old text. Regression test: the message names PYUTILZ_LLM_ENV_FILE.

### OLDA-36 (P3) The docstrings of code_versioning say that decorator edits never invalidate a tuning, but every argument of every decorator is part of the hash - src/pyutilz/performance/kernel_tuning/code_versioning.py:4

- **Disposition**: RESOLVED - fixed in 2e7e7b6: only jit decorator arguments are hashed and the docstrings say so; test tests/test_audit_batch_imports.py
- **Verification**: CONFIRMED - added by the verifier; reproduced on small modules: `@njit(parallel=True)` and `@njit(parallel=True, fastmath=True)` give different versions, and so do `@note(label='old text')` and `@note(label='new text')` for a decorator that has nothing to do with numba; `@note()` equals no decorator. DOC-8 is about the guide page. No test covers decorator arguments.
- **Problem**: the module docstring says that a tuning is invalidated "**only** when the function's logic changes", not on "comment / whitespace / docstring / decorator edits" (lines 3-5), and that a change of numba directives needs a manual salt because they are "stripped with the decorator" (lines 16-19); `_normalized_source` calls itself decorator-insensitive (line 83). `_decorator_call_args` (lines 66-79) adds the arguments of all decorators, and its own docstring explains only the numba case.
- **Failure scenario**: somebody edits a label argument of a registration or logging decorator on a kernel variant. Every stored tuning of that kernel is stale on every host, and the sweep runs again. Or somebody adds fastmath=True and bumps the salt as well, as the docstring asks.
- **Suggested fix**: correct the three docstrings, and fold in the arguments of jit decorators only (jit, njit, vectorize, guvectorize, cuda.jit); the versions of kernels that carry only those stay the same. Regression test: an argument of another decorator leaves the version alone, a jit argument changes it.

### OLDA-37 (P3) ensure_idle_devices answers True for a GPU id that does not exist, without looking at any GPU - src/pyutilz/system/system/misc.py:365

- **Disposition**: RESOLVED - fixed in d4062f1: False with a warning that names the missing ids (tests/system/test_misc_idle_devices.py::TestTheGpusByNumber::test_one_that_does_not_exist_is_never_idle)
- **Verification**: CONFIRMED - added by the verifier; reproduced with a stub in place of GPUtil that lists one GPU with id 0 and 99 percent load: "gpu_ids [0] -> False", "gpu_ids None -> False", "gpu_ids [7] -> True". It is not ARCH-6 (which numbering the ids follow), SYS-19 or SYS-44.
- **Problem**: both loops skip every GPU that is not in gpu_ids (lines 329 and 365). When none is left, `all_conditions_met` keeps its first value True, and the start-up check passes as well.
- **Failure scenario**: a benchmark is moved to a machine with one GPU less, or the id has a typo. The log says "Devices are idle and ready for benchmarking", and the measurement runs next to a busy job.
- **Suggested fix**: compare the requested ids with the listed ones before the wait starts, also when min_gpu_free_ram_gb is 0 (that path returns early at line 319), and raise a ValueError like `_validate_load_limits` or return False with a warning that names the missing ids. Regression test: the three calls above.

### OLDA-38 (P2) A failed job is reported to Cronitor as state=<number>, which is probably not a state it knows, so the monitor may not see a failure - src/pyutilz/system/monitoring.py:319

- **Disposition**: RESOLVED - fixed in f04f4d9: a failed run is reported to cronitor as state="fail" with its status code; test tests/test_system_monitoring_log_and_pings.py
- **Verification**: PLAUSIBLE - added by the verifier. The request is certain: `state = status` for every status but 0, and tests/test_monitoring_extra.py pins `params["state"] == 1`. What Cronitor does with it was not checked, because this audit makes no network calls and no Cronitor client is installed here; as far as I know its telemetry API takes the states run, complete, fail and ok, and the exit status in a separate status_code parameter. It is not SYS-13 or SYS-41.
- **Problem**: `_heartbeat_target` maps status 0 to "complete" and passes any other status on as it is (lines 316-319). For healthchecks.io the number is the documented form; for cronitor.io it looks like a leftover of that branch.
- **Failure scenario**: a job calls job_completed(status=1, provider="cronitor.io"). If the state is not recognised, the ping counts as nothing or as plain activity, and nobody is alerted.
- **Suggested fix**: check the current telemetry documentation; if it is as described, send state "fail" with status_code=<number>. `test_cronitor_nonzero_status` and `test_cronitor_reports_complete_at_status_zero_and_the_status_otherwise` pin the present value and change with it.

### OLDA-39 (P1) optimize_dtypes changes integers without a warning when two columns have the same name - src/pyutilz/data/pandaslib/dtypes.py:322

- **Disposition**: RESOLVED - the same defect as DATA-38, fixed in a5d7cda: columns are read and cast by position (tests/data/pandaslib/test_optimize_dtypes_keeps_values.py::TestRepeatedLabels).
- **Verification**: CONFIRMED - added by the verifier; reproduced with default arguments on `pd.concat([A, B], axis=1)` where both frames have a column qty. The rows [5, 500], [6, 600], [7, 700] came back as [5, 244], [6, 88], [7, 188]; with the larger column first, [500, 5], [600, 6], [700, 7] came back as [244, 5], [88, 6], [188, 7]. inplace=False gave the second result as well and was right for the first. With different names every value stays. No warning and no log line. Two float columns of one name raise "The truth value of a Series is ambiguous". It is not DATA-13, DATA-14, DATA-23 or DATA-31.
- **Problem**: the range is taken per column (one row of `min_max` each, line 357), but the cast goes by label: `df[col] = df[col].astype(new_dtypes[col])` converts every column of that name to the type that was chosen for one of them, and numpy wraps on such a cast. With inplace=False the last chosen type wins for all of them in `df.astype(new_dtypes)` (line 462).
- **Failure scenario**: a SQL join or pd.concat(axis=1) leaves two columns named qty or id. README.md:92-93 shows `df = optimize_dtypes(df)` as the way to shrink a frame. Every value of the wider column above 255 becomes another number, and nothing says so.
- **Suggested fix**: check `df.columns.is_unique` at the start and raise a ValueError that names the repeated labels, or work by position (`iloc`) when ranges are read and types are cast. Regression test: both frames above keep their values, or the call raises before it changes anything.

### OLDA-40 (P1) The time-difference features drop the fraction of a second, so events less than a second apart give 0 - src/pyutilz/data/polarslib/aggregations.py:393

- **Disposition**: RESOLVED - fixed in d58eb89: a step between timestamps keeps the fraction of a second (tests/data/polarslib/test_feature_values.py::TestFractionsOfASecond)
- **Verification**: CONFIRMED - added by the verifier; reproduced. create_ts_features_polars on 300 rows 400 ms apart gave 0.0 for ts_tsd_mean, ts_tsd_max and ts_tsd_quantile=0.5 in every window. The expressions alone: 900 ms apart gives 0.0 (true value 0.015 minutes); 1900 ms apart gives a mean of 0.016667 (true value 0.031667) and a sum of 0.816667 over 49 differences (true value 1.551667). DATA-21 concerns nans_filler in the same function. No test covers these features.
- **Problem**: `.diff().dt.total_seconds() / 60`: polars returns whole seconds, so each difference is cut before the division. The quantiles do the same (line 403), and line 495 cuts the elapsed time that is the x axis of the regression on a timestamp.
- **Failure scenario**: trade or log data with millisecond timestamps, and ts_diff_fields left at None, which selects every Datetime column. The time-difference columns are all 0, or too small by up to one second per event. A model gets a constant or biased feature and there is no message.
- **Suggested fix**: use `.dt.total_microseconds() / 60_000_000` for the differences and `.dt.total_microseconds() / 1_000_000` in the regression. Regression test: steps of 400 ms give a mean of 0.4 / 60 minutes.

### OLDA-41 (P1) redact_secrets leaves a whole private key in the text when the key block follows an unquoted label such as JWT_SECRET= - src/pyutilz/text/secrets_scrub.py:216

- **Disposition**: RESOLVED - The private key rule runs first. TestPrivateKeys::test_no_line_of_a_complete_block_stays.
- **Verification**: CONFIRMED - added by the verifier; reproduced with a placeholder body: `JWT_SECRET=` followed by a complete PEM block gives "JWT_SECRET=*** PRIVATE KEY-----", then the whole body and the footer. The same happens after "GITHUB_AUTH_KEY=" and after "token: ". The same block is redacted when it has no label, when the label has no keyword, inside quoted JSON, and in a YAML block. TEXT-6 is about a block without its footer; here the block is complete.
- **Problem**: the key=value rule runs before the PEM rule (lines 216-217). Its value pattern takes the first word of the block, the dashes with BEGIN, and what remains no longer has the header that the PEM rule looks for. A label that marks the value as a secret therefore makes the result worse.
- **Failure scenario**: an environment dump or an exception text with a multi-line `..._SECRET=` value is passed to redact_secrets and then written to a log or a database field, which is the purpose its docstring names. The private key is stored in the clear.
- **Suggested fix**: apply PEM_PRIVATE_KEY_RE before SECRET_KEY_VALUE_RE and correct the order in the docstring (lines 182-188). Tried on the two patterns: the result is then "JWT_SECRET=***". Do it together with TEXT-6. Regression test: the three labels above, asserting that no line of the body is left.

### OLDA-42 (P2) The constant-column helpers drop an informative column that has the same name as a constant one - src/pyutilz/data/pandaslib/frames.py:665

- **Disposition**: RESOLVED - fixed in a65a653: see API-9 (tests/data/pandaslib/test_frames_columns.py::TestRepeatedLabels).
- **Verification**: CONFIRMED - added by the verifier; reproduced on a frame with the columns id, flag (0, 0, 0), flag (0, 1, 0) and v. remove_constant_columns and without_constant_columns both leave only id and v. When both columns of one name are constant, remove_constant_columns removes them and then raises KeyError. get_non_stale_columns returns id, flag, flag, v, the stale column included, and `df[get_non_stale_columns(df)]`, the use its docstring gives, has four flag columns.
- **Problem**: the constant columns are found by position and then handled by label: `del df[var]` (line 665), `df.drop(columns=...)` (line 674) and `df.loc[:, labels]` (line 580) act on every column of that name.
- **Failure scenario**: features of two sources are joined side by side and both have a column flag. The constant one takes the informative one with it, and with verbose=False nothing is logged.
- **Suggested fix**: select with a boolean mask by position (`df.loc[:, mask]`), or refuse repeated labels with a clear error. Do it together with OLDA-39, which has the same cause. Regression test: the frame above keeps the informative column.

### OLDA-43 (P2) write_bytes_checkpoint saves an empty database when the SQLite file is open in WAL mode - src/pyutilz/data/git_checkpoint_cache.py:86

- **Disposition**: RESOLVED - fixed in a65a653: the checkpoint is taken through SQLite and has every committed row; a locked or damaged database leaves the old checkpoint alone (tests/test_git_checkpoint_cache.py::test_a_checkpoint_of_an_open_database_has_every_committed_row, ::test_a_locked_database_keeps_the_checkpoint_as_it_was, ::test_a_damaged_database_keeps_the_checkpoint_as_it_was).
- **Verification**: CONFIRMED - added by the verifier; reproduced: a WAL database with 100 committed rows and an open writer connection was checkpointed and restored. A second connection to the live file saw 100 rows; the restored file has 4096 bytes and gives "OperationalError: no such table: verdicts". In the default journal mode all 100 rows came back. DATA-34 is about a leftover temp file.
- **Problem**: the function copies the bytes of the main file only. In WAL mode committed rows stay in the -wal file next to it until a checkpoint runs. The docstrings name a SQLite database as a supported input (lines 80-83) and call the content "always current" for the sibling function.
- **Failure scenario**: a long job keeps the verdicts of paid LLM calls in a WAL database and calls write_bytes_checkpoint after each write, as advised. The local cache is wiped, the restore runs without an error, and the paid results are gone.
- **Suggested fix**: when the file starts with the SQLite header, take the snapshot with `sqlite3.Connection.backup` into a temp file and compress that; otherwise say in the docstring that the database has to be closed first. Regression test: the scenario above restores 100 rows.

### OLDA-44 (P3) A malformed timeout variable silently removes all timeouts of the remote kernel cache - src/pyutilz/performance/kernel_tuning/remote.py:74

- **Disposition**: RESOLVED - already fixed: both timeouts are read with env_number, which warns and keeps the default
- **Verification**: CONFIRMED - added by the verifier; reproduced with stand-ins for boto3 and botocore: with PYUTILZ_KERNEL_REMOTE_READ_TIMEOUT unset or 5 the client gets connect_timeout 3.0, read_timeout 5.0 and one attempt; with "5s" it is created without any config, and nothing is logged at any level.
- **Problem**: `float(read_raw)` is inside the try block whose handler is meant for a missing or unusual botocore Config (lines 65-77). A typo in the variable ends there too, and both timeouts and the retry limit are dropped together.
- **Failure scenario**: an operator sets the variable to 5s to make the cache more patient. The client falls back to the much longer defaults of botocore, and because the store is called while the cache lock is held (KTC-15), a slow network now blocks every kernel dispatch for that time.
- **Suggested fix**: parse the two variables before the try block, and on a bad value log a warning that names the variable and keep 3 and 5 seconds. Regression test: "5s" gives a client with the default limits and one warning.

### OLDA-45 (P3) numba_launchable_with_shared ignores the static shared memory of the kernel, so it can return a kernel that cannot be launched - src/pyutilz/performance/gpu_hw_launch.py:234

- **Disposition**: RESOLVED - fixed in e00cbac: the static shared memory of compiled overloads is counted and the docstring names the limit; tests tests/performance/test_gpu_hw_launch_numba_launchable.py
- **Verification**: PLAUSIBLE - added by the verifier. Observed with stand-ins (48 KB default limit, 99 KB opt-in limit, a kernel with 20000 static bytes, 40000 dynamic bytes requested): the function returned the dispatcher unchanged and the cap of the kernel stayed at 29152 bytes, while `numba_opt_in_dynamic_shared` on the same kernel raised it to 40000. That the driver refuses such a launch was not observed, because this audit uses no GPU; it follows from the rule that `opt_in_dynamic_shared` applies (line 157: dynamic plus static against the default limit).
- **Problem**: lines 234-235 compare only the dynamic bytes with the default limit and return early. The sibling for cupy kernels adds the static bytes. Nobody calls the function inside this package.
- **Failure scenario**: a numba kernel has a small static table and a dynamic histogram whose sum lies between the two limits. The caller asks this function, launches what it returns, and gets a CUDA error instead of a raised cap or None.
- **Suggested fix**: when the dispatcher already has compiled overloads, include their static bytes in the comparison, and otherwise say in the docstring that kernels with static shared memory must be specialized first. `test_within_the_default_limit_the_dispatcher_itself_launches` pins the early return for a kernel that is not compiled yet. Regression test: the stand-in kernel above gets its cap raised.

### OLDA-46 (P1) suppress_stdout_stderr still leaves sys.stdout closed after two overlapping blocks, although old finding F47 is marked fixed - src/pyutilz/core/pythonlib/filesystem.py:335

- **Disposition**: RESOLVED - fixed in 63cf0b8: one lock and a depth counter; the last block restores the streams (tests/test_dev_stream_silence.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced. Block A entered, block B entered, A left, B left: sys.stdout and sys.stderr are the closed devnull of A, and the next print raises "ValueError: I/O operation on closed file." Two threads whose blocks overlap give the same result. Strictly nested blocks restore the real stream.
- **Problem**: each block saves the stream it finds and puts it back only when its own devnull is still installed (lines 334-337). When A leaves first its check fails and it closes its devnull; B then restores what it had saved, which is A's closed file. This is the failure scenario of F47 in audits/implemented/2026-09-03/07-domain-core-dev-system.md (two overlapping threads), marked COMPLETED there; the lock and the note about non-reentrancy that F47 asked for do not exist. Its test, `test_f47_overlapping_suppression_blocks_do_not_close_stdout`, leaves the inner block first, the order that never failed.
- **Failure scenario**: mlframe wraps every CatBoost fit of a cross-validation fold in this helper (rfecv/_fit_fold.py:126 and :312) and can run the folds in joblib threads (_fit_outer_loop.py:424). Unless the blocks happen to end in strictly reverse order, every later print in the process raises.
- **Suggested fix**: one module-level lock with a depth counter and one shared devnull: the first block saves the real streams, the last one restores them (only if the shared devnull is still installed) and closes it. Tried in a scratch script: first-in-first-out order, nested order and 8 threads with 300 blocks each all end with the real stream. Regression test: enter A, enter B, leave A, leave B, then sys.stdout is the original object.

### OLDA-47 (P2) benchmark_dataframe_compression returns no parquet rows when fastparquet is missing or too old, and a missing codec drops every codec after it - src/pyutilz/data/pandaslib/benchmarks.py:128

- **Disposition**: RESOLVED - fixed in a65a653: the sweep goes on after a missing package or a failing codec and names it once (tests/data/pandaslib/test_benchmarks_failures.py).
- **Verification**: CONFIRMED - added by the verifier; reproduced with the timing function replaced by one real write of a 3-row frame. On this machine as it is (fastparquet 2023.10.1, pandas 3 asks for 2024.11.0) the result has 0 parquet rows although pyarrow works; the same with fastparquet absent. With zstandard absent, pickle and csv return 3 of 6 rows (zip, gzip, bz2), so xz and tar are lost too. The only sign is one ERROR log line per format.
- **Problem**: the per-level runs sit in a try block (lines 144-157) but the base run of each codec does not (lines 128-138), and `engines` starts with fastparquet, which pyproject.toml does not declare (it declares pyarrow, line 120). The first error leaves the function, the rows collected so far are lost, and the caller logs and goes on (lines 292-293). `_run_compression_sweep` (lines 180-193) has no isolation per codec either.
- **Failure scenario**: README.md:96-102 recommends the function to pick the best on-disk format, parquet named first. After installing the extras the ranking silently contains no parquet at all.
- **Suggested fix**: run the base config inside the same try as the levels, skip an engine that cannot be loaded with one warning that names it, and isolate each config in `_run_compression_sweep`. Regression test: the first engine raises ImportError, and the rows of pyarrow are still returned.

### OLDA-48 (P2) A request refused with HTTP 413 (too large) is repeated for hours - src/pyutilz/llm/_openai_compat_http.py:31

- **Disposition**: RESOLVED - fixed in 5f682ce: only 402, 408, 409, 425, 429 and 5xx without 501 and 505 are repeated (tests/llm/test_openai_compat_answers.py::test_only_a_passing_failure_is_sent_again, tests/llm/test_openai_compat_answers.py::test_a_redirect_is_named)
- **Verification**: CONFIRMED - added by the verifier; reproduced with a mock transport and a simulated clock on OpenAIProvider: a 413 on generate() caused 32 POSTs over 7488 s, on generate_stream() 50 POSTs over 12940 s, and both ended in a raw httpx.HTTPStatusError. Redirects are repeated the same way: 32 POSTs over 7487 s for a 302 on generate(), 50 over 12926 s for a 308 on generate_stream(). A 400 is refused after 1 POST.
- **Problem**: `_NON_RETRYABLE_STATUSES` lists 400, 401, 403, 404, 405, 410 and 422, and `_is_retryable_http_error` (lines 170-185) treats every other status as transient, although its docstring names only 402, 429, 5xx and transport errors. The speech client refuses 413 (openrouter_speech.py:98) and the Anthropic provider retries only a short list (anthropic_provider.py:189).
- **Failure scenario**: a prompt with several base64 images exceeds the request limit of the server or of a proxy in front of it. The same body is uploaded again and again, and the caller waits more than two hours for the error. (The missing deadline of the stream is LLMB-6.)
- **Suggested fix**: add 413 and every 3xx (with 414, 415, 431, 451 and 501), or turn the rule round and retry only 402, 408, 425, 429, 5xx except 501, and transport errors. Regression test: a 413 makes one POST and raises LLMProviderError.

### OLDA-49 (P3) get_own_memory_usage keeps reporting the old peak after a real drop below 0.1 GB - src/pyutilz/system/system/memory.py:103

- **Disposition**: RESOLVED - fixed in d4062f1: the second low reading is believed (tests/system/test_memory.py::TestASuddenDrop)
- **Verification**: CONFIRMED - added by the verifier; reproduced on the POSIX branch with a stub for psutil: readings of 2.0, 0.05, 0.05, 0.06 and 0.05 GB are returned as 2.0 five times.
- **Problem**: a reading below 0.1 GB after one above 1.0 GB is taken for a transient glitch. The function returns the previous value and does not remember the new one, so the next call compares with the old peak again and the state never ends.
- **Failure scenario**: a small worker loads 1.5 GB, frees it and idles at 60 MB. Every later report, and the average of UtilizationMonitor, still says 1.5 GB, with a warning on each call.
- **Suggested fix**: accept the low value when a second reading confirms it, and store it. Regression test: after two low readings the function returns the low value.

### OLDA-50 (P3) get_cpu_freq lets psutil's NotImplementedError through, and get_system_info then loses everything after the CPU reading - src/pyutilz/system/psutil_compat.py:93

- **Disposition**: RESOLVED - fixed in d4062f1: an unknown frequency like a missing function (tests/test_psutil_compat.py::test_get_cpu_freq_that_is_not_implemented_is_an_absence, tests/system/test_sysinfo.py::TestWhatAFailureCosts)
- **Verification**: CONFIRMED - added by the verifier; reproduced with a stub that raises as psutil's Linux backend does (psutil/_pslinux.py:783-784, "can't find current frequency file"): get_system_info returned only the OS fields; with cpu_freq returning None it also returned CPU load, RAM, Python version, CUDA and disk fields. No Linux host was available.
- **Problem**: the module promises None where the platform cannot give a frequency. psutil also signals that with an exception, when the cpufreq folder exists but holds no readable current frequency. The comment in sysinfo.py:103-107 describes the same loss for the missing attribute as fixed.
- **Failure scenario**: on such a Linux host get_system_info returns a nearly empty dict, and each UtilizationMonitor sample stops before RAM and GPU (hardware_monitor.py:148).
- **Suggested fix**: catch NotImplementedError only, log it once and return None. Other errors must still propagate (`test_get_cpu_freq_does_not_swallow_an_exception_from_psutil` pins OSError). Regression test: a stub that raises NotImplementedError gives None.

### OLDA-51 (P3) The pip CUDA lookup finds nothing when the nvidia package has no __init__.py - src/pyutilz/core/pythonlib/hardware.py:45

- **Disposition**: RESOLVED - fixed in a35e9f8: every entry of nvidia.__path__ is searched
- **Verification**: PLAUSIBLE - added by the verifier. With a fake site folder the lookup sets CUDA_HOME when nvidia/__init__.py exists; without it `nvidia.__file__` is None, Path() raises TypeError and CUDA_HOME stays unset, with a DEBUG line only. Whether the current nvidia wheels ship that file was not checked (not installed here, no network).
- **Problem**: the path is taken from `nvidia.__file__`, which a namespace package does not have. Several nvidia wheels share the folder, so a layout without __init__.py is possible; a comment in tests/core/pythonlib/test_cuda_home_autodetect_hardware.py names that case.
- **Failure scenario**: cupy works from pip packages, but numba.cuda reports no device and all GPU and kernel-tuning paths are off, which is what the function exists to prevent.
- **Suggested fix**: search every entry of `nvidia.__path__` for cuda_nvcc/nvvm, and log at WARNING when the package is present but the folder is not found. Regression test: a temporary nvidia folder without __init__.py on sys.path sets CUDA_HOME.

### OLDA-52 (P3) The _thinking_request_field docstring describes a request that is no longer sent when thinking is off - src/pyutilz/llm/openrouter_provider/_provider.py:483

- **Disposition**: RESOLVED - fixed in d4062f1: the docstring describes both forms
- **Verification**: CONFIRMED - added by the verifier; by reading. The mapping says False gives effort minimal with exclude true. The code returns {"reasoning": {"enabled": False}} (line 549) unless the model is known to require reasoning (line 547). Line 489 refers to "the enabled: False form above", which is not above.
- **Problem**: the first bullet of the mapping was not updated when the off switch changed; the measurements further down in the same docstring explain why it changed.
- **Failure scenario**: a reader who relies on the mapping expects a small reasoning budget and looks for `effort` in the request, or repairs a refusal for the wrong field.
- **Suggested fix**: describe both forms in the first bullet: enabled false by default, effort minimal with exclude true for models that require reasoning. A regression test is not needed for the text.

### OLDA-53 (P1) AnthropicProvider cuts every buffered request at 120 seconds, so a long answer fails three times and never arrives - src/pyutilz/llm/anthropic_provider.py:271

- **Disposition**: RESOLVED - fixed in b7c3563: every request is streamed. The time that a request may take has no limit any more, silence of ten minutes ends it (tests/llm/test_anthropic_answer.py::TestAnAnswer::test_it_may_take_longer_than_a_request_for_a_count, tests/llm/test_anthropic_answer.py::TestAnAnswer::test_silence_ends_it_after_ten_minutes)
- **Verification**: CONFIRMED - added by the verifier; reproduced with a mock transport and a simulated clock, max_tokens=16000 and 80 output tokens per second. An answer of 12000 tokens (150 s) gave 3 requests, each with a read timeout of 120.0, and then APITimeoutError; an answer of 8000 tokens (100 s) arrived. OpenAIProvider gave the same request 533 s and returned the answer. That the real API sends nothing before a buffered reply is complete was not observed (no network).
- **Problem**: the client is built with one fixed timeout (`_request_timeout_seconds = 120.0`, line 213), and only requests above 21000 tokens are streamed (lines 219 and 514). The SDK would allow 600 s for a buffered request, but it applies its own rule only when the client has the SDK default timeout (anthropic 0.84.0). The OpenAI-compatible side derives the timeout from max_tokens for this reason (_timeouts.py:59). The fixed value came with the fix of old finding F35 in audits/implemented/2026-09-02/09-domain-db-web-cloud-llm-text.md, which had asked for a timeout per model.
- **Failure scenario**: a caller passes max_tokens between about 6000 and 21000, for example with thinking on or a slow model. Each attempt is cut at 120 s while the model is still generating, may be billed, and after three timeouts in a row the call fails. At the library's own pessimistic speed of 30 tokens per second (_timeouts.py:41) this starts at 3600 tokens.
- **Suggested fix**: derive the timeout from max_tokens as `_timeout_for` does and pass it per request, or stream every request whose answer may need more than two minutes. Regression test: with a mock transport the request for max_tokens=16000 carries a read timeout above 500 s.

### OLDA-54 (P2) On Windows a CLI that exits before it reads the prompt is reported as "[Errno 22] Invalid argument", and the retry without --thinking-display never happens - src/pyutilz/llm/claude_code_cli.py:581

- **Disposition**: RESOLVED - EINVAL from a child that is gone is ignored like a broken pipe, so its stderr is reported. Tests: tests/llm/test_claude_code_audit_20261222.py.
- **Verification**: CONFIRMED - added by the verifier; reproduced on Windows with a small fake claude.cmd that rejects the flag as an old CLI does ("error: unknown option '--thinking-display'", exit code 1). Prompts of 4500, 6000 and 8000 characters failed 12 times of 12 with "OSError: [Errno 22] Invalid argument", and the flag was not remembered as unsupported; prompts of 1000, 4000, 9000 and more characters were answered by the second call without the flag.
- **Problem**: `_write_prompt` tolerates only BrokenPipeError. On Windows a write to a child that is gone can also fail with EINVAL; the standard library ignores both in `Popen._stdin_write` (bpo-19612). The error leaves `run_cli`, so the CLI's stderr is never read. `_generate_cli_once` recognises the rejected flag only in a RuntimeError (claude_code_provider.py:805), and EINVAL is in `_PERMANENT_ERRNOS` (claude_code_cli.py:85), so generate() gives up at once.
- **Failure scenario**: a Windows host with a CLI older than 2.1.296. Calls with a prompt of about 4 to 8 KB fail with "Invalid argument" while shorter and longer ones work. Any other early exit of the CLI (an unknown flag, no login) hides its reason the same way.
- **Suggested fix**: also ignore an OSError whose errno is EINVAL, around both the write and the close. Regression test: a fake process whose stdin raises OSError(EINVAL) on close leads to the RuntimeError with the CLI's stderr.

### OLDA-55 (P3) A usage-limit message that arrives just after its reset time makes Claude Code calls wait a day, or a year in the dated form - src/pyutilz/llm/claude_code_cli.py:727

- **Disposition**: RESOLVED - A reset passed less than an hour ago waits one minute; a date rolls to next year only when months back. Tests: tests/llm/test_claude_code_audit_20261222.py.
- **Verification**: CONFIRMED - added by the verifier; reproduced with messages built from the current time. A reset that passed less than a minute ago gives 86432 s (24.01 h), and in the form with a date 31536032 s (365 days); five minutes ago gives 86132 s and 31535732 s; a reset two minutes ahead gives 152 s. How often the CLI sends such a message was not observed.
- **Problem**: a reset time that is not in the future is moved to the next day (lines 726-727) or to the next year (lines 773-774), however recently it passed, and nothing caps the wait in `_pause_for_rate_limit` (claude_code_provider.py:497).
- **Failure scenario**: a call starts seconds before the limit resets and fails seconds after it, or the local clock runs ahead of the server. The provider sleeps until the same time tomorrow, or next year, although the limit is already lifted. The log line names the time without the date.
- **Suggested fix**: treat a reset that passed less than about an hour ago as already done (a wait of one minute), and roll a date to the next year only when it lies months back. test_a_reset_time_equal_to_now_counts_as_passed_and_waits_a_day (as it was before the fix) pins the present rule and must change. Regression test: "resets 10am" at 10:00:30 waits minutes, not a day.

### OLDA-56 (P2) GPUtil cannot be imported on Python 3.12 and later without setuptools, and the GPU checks then act as if there were no GPU - src/pyutilz/system/system/probing.py:866

- **Disposition**: RESOLVED - fixed in 4e4264d: the system extra brings setuptools from Python 3.12 on (tests/test_ci_workflows.py::TestTheExtras), and the GPU checks log a GPUtil that cannot be imported (tests/system/test_probing_without_gputil.py)
- **Verification**: CONFIRMED - added by the verifier; simulated on Python 3.11 by blocking distutils (no later interpreter here). `import GPUtil` raised "No module named 'distutils'"; `get_gpuutil_gpu_info()` returned [] with the warning "Can't import GPUtil."; `retune_all` returned {} for a GPU kernel with "GPUtil not available; ... Install with: pip install gputil", although GPUtil is installed.
- **Problem**: pyproject.toml:303 declares GPUtil>=1.4 for the system extra and lists Python 3.12 to 3.14 as supported. GPUtil 1.4.0 runs `from distutils import spawn` at import. distutils left the standard library in 3.12 and exists there only when setuptools is installed, which a new virtual environment does not have. The extra does not declare setuptools, and `except Exception` drops the reason.
- **Failure scenario**: Python 3.13, a new venv, pip install pyutilz[system], a working GPU. `select_best_gpu` returns None with a DEBUG line (gpu_dispatch.py:205-208), `hardware_busy` ignores the GPU load (benchmark.py:90-94), so a tuning sweep can run beside another GPU job, `ensure_idle_devices` skips the GPU conditions (misc.py:356-360), and no GPU kernel is tuned.
- **Suggested fix**: add setuptools for Python 3.12 and later to the system extra, or read the few fields from nvidia-smi directly as `get_nvidia_smi_info` does, and name the import error in the warnings. Regression test: with distutils blocked the GPU list still comes from nvidia-smi, or the warning names distutils.

### OLDA-57 (P3) list_openrouter_models drops a model whose uptime is reported as null, even with min_uptime=0, and logs nothing - src/pyutilz/llm/openrouter_provider/_health.py:396

- **Disposition**: RESOLVED - fixed in d4062f1: without an uptime for the last 30 minutes that of the last day counts, else that of the last 5 minutes; min_uptime=0 keeps a model without any, and one line at INFO says how many were left out (tests/llm/test_openrouter_model_list.py::TestTheUptime). Of 54 lists of endpoints that were read on 2026-12-23, 15 had no value for 30 minutes
- **Verification**: PLAUSIBLE - added by the verifier; reproduced with stubs: a model whose endpoint has uptime_last_30m null and uptime_last_1d 99.0 is missing from the result for min_uptime 0.95 and for 0.0, with no log line at DEBUG. That OpenRouter sends null for a model with little recent traffic was not checked (no network).
- **Problem**: `if uptime is None or uptime < min_uptime: continue` treats "not measured" as "unhealthy". The docstring says that rows below min_uptime are dropped, and the health filter is on by default.
- **Failure scenario**: a caller looks for the cheapest model with the default arguments. A healthy but rarely used model is missing, and nothing says that a row was removed for lack of data.
- **Suggested fix**: fall back to the 1-day and 5-minute values, keep the row when min_uptime is 0, and log once how many rows were dropped for missing data. Regression test: the stub above with min_uptime=0 keeps the model.

### OLDA-58 (P3) An unknown sort_by or group_sort_by name silently orders the OpenRouter models by id - src/pyutilz/llm/openrouter_provider/_health.py:449

- **Disposition**: RESOLVED - fixed in d4062f1: an unknown name raises ValueError before any request (tests/llm/test_openrouter_model_list.py::TestTheOrder::test_by_something_that_is_no_metric_is_refused_before_any_request)
- **Verification**: CONFIRMED - added by the verifier; reproduced with stubs: sort_by="input_price" gave z/cheap, m/quiet, a/dear; sort_by="price" and sort_by="input_cost" gave a/dear first, the most expensive one, without a warning.
- **Problem**: `values.get(field, str(r.get("id", "")))` falls back to the id for any name it does not know, for the final order and for the choice per provider (lines 463 and 478). The docstring lists the valid names and documents a fallback only for the health metrics (LLMC-9).
- **Failure scenario**: list_openrouter_models(sort_by="price")[0] is taken as the cheapest model and is simply the first one in the alphabet.
- **Suggested fix**: raise ValueError that names the valid fields. Regression test: sort_by="price" raises.

### OLDA-59 (P3) The tuner registry documents four things it does not do: max_dims, the equiv_tol keys, the collision guard and the return shape of retune_all - src/pyutilz/performance/kernel_tuning/registry.py:84

- **Disposition**: RESOLVED - fixed in e00cbac: max_dims removed, unknown equiv_tol keys raise, two modules under one name are warned about, retune_all documents its keys; test tests/test_kernel_registry_contract.py
- **Verification**: CONFIRMED - added by the verifier. Reproduced: with equiv_tol={"rel_error": 1e-6} a region with rel_error 5.0 was stored, while {"max_abs_diff": 1e-6} rejected the same region; two different kernels registered under one name left only the second one, with nothing logged at INFO or above. By reading: no code reads max_dims, and `retune_all` returns keys like ("cpu", name).
- **Problem**: (1) max_dims "Sweep stops if any axis exceeds its bound" (lines 84-87) has no reader. (2) equiv_tol names "max_abs_diff" and "rel_error" as keys (lines 89-92), but lines 227 and 627 read only max_abs_diff. (3) `discover_tuners` says the duplicate-name guard "surfaces genuine collisions" (line 414), but `kernel_tuner` overwrites with a DEBUG line (lines 372-378). (4) `retune_all` documents {kernel_name: n_regions_tuned} (line 482), the keys are (model, kernel_name) pairs (line 506).
- **Failure scenario**: a consumer sets max_dims to keep a sweep small and gets the full one; a consumer that guards with rel_error stores a variant that gives other results; two modules with the same kernel name share one cache entry, so each can see the other's code version and tune again (by reading). Nobody in this package or in mlframe sets the first two today.
- **Suggested fix**: remove max_dims or apply it, raise on an unknown equiv_tol key, warn when the second registration comes from another module, and correct the return description. Regression test: kernel_tuner with equiv_tol={"rel_error": 1e-6} raises or rejects the region.

### OLDA-60 (P2) Importing pyutilz.core.pythonlib replaces portalocker with a lazily loaded module: its exception classes can exist twice, and a first use from several threads fails - src/pyutilz/core/pythonlib/_common.py:77

- **Disposition**: RESOLVED - fixed in 2e7e7b6: the LazyLoader is gone, portalocker is bound on first attribute access; test tests/test_audit_batch_imports.py
- **Verification**: CONFIRMED - added by the verifier; reproduced on Python 3.11.5 with portalocker 2.8.2. After `import pyutilz.core.pythonlib`, `from portalocker.exceptions import LockException` gives another class than `portalocker.LockException`, and `except LockException` did not catch the error of a busy lock; without pyutilz it did. python -v shows portalocker.exceptions executed twice instead of once. Four threads that called `open_safe_shelve` at the same moment as its first use: three got "AttributeError: module 'portalocker' has no attribute 'Lock'". Other Python versions were not checked.
- **Problem**: `_lazy_import` puts a `LazyLoader` module into sys.modules under the name portalocker (lines 60-77, since 6014e8c). When a submodule is imported first, the package runs in the middle of that import and the submodule is executed a second time. The loader of this Python version also marks the module as loaded before its code has run, so another thread sees it half empty; the load is slow because portalocker imports redis. The mechanism is not needed: `open_safe_shelve` imports portalocker itself (filesystem.py:302).
- **Failure scenario**: a program imports pyutilz, or a package that uses it, and has `from portalocker.exceptions import LockException` in its own code: a lock held by another process now ends the program instead of being handled. A thread pool whose workers begin by opening a shelf loses its first tasks.
- **Suggested fix**: remove `_lazy_import` and bind portalocker on first attribute access in the two `__getattr__` functions, as is done for njit. Regression tests in a subprocess: after `import pyutilz.core.pythonlib` the two names are the same class, and four threads behind a barrier each open a shelf.

### OLDA-61 (P2) repetition_loop does not see a loop that is mostly whitespace, such as endless newlines - src/pyutilz/llm/degeneracy.py:121

- **Disposition**: RESOLVED - fixed in 913f2a2: the span is compared with the length of the raw text, and an end of nothing but white space is a loop (tests/test_llm_degeneracy.py::test_whitespace_belongs_to_the_loop, tests/test_llm_degeneracy.py::test_a_loop_has_to_cover_the_span)
- **Verification**: CONFIRMED - added by the verifier; reproduced: None for 5000 newlines, for 5000 spaces, for an indented JSON row repeated 300 times (7201 characters), for a padded table row repeated 200 times and for a short line with blank lines repeated 1000 times, also with min_span=300. The control, "Hmm. " repeated 1000 times, was found.
- **Problem**: the last 2 * min_span characters are cut first, then every run of whitespace becomes one space (line 121), and min_span is compared with the shortened text (line 123). When the shortening removes more than half of the characters, the loop can never reach min_span; pure whitespace is stripped to nothing. The docstring promises the unit a decoder is repeating at the end of the text. CORE-10 of 2026-09-26 (a stream that ends inside a unit) was another case.
- **Failure scenario**: a model that must answer in JSON falls into endless newlines or indentation. The watcher that _progress.py describes sees no loop, and the call is billed up to the output cap. The function has no caller here; llm/__init__.py says that a downstream project uses it.
- **Suggested fix**: report a tail whose last min_span characters are all whitespace as a loop of that character, and compare min_span with the length of the raw text that the repeated units cover. Regression test: the five inputs above are found, and the varied JSON of the existing test is not.

### OLDA-62 (P3) unserialize reports a damaged compressed payload as "not compressed" and fails with "invalid load key, 'x'" - src/pyutilz/core/serialization.py:200

- **Disposition**: RESOLVED - fixed in 6736371: a damaged payload raises zlib.error; the raw-pickle warning appears only when the bytes are a pickle; test tests/test_core_values_and_pickles.py
- **Verification**: CONFIRMED - added by the verifier; reproduced: one changed byte in the middle of the output of `serialize`, or in its last byte, gave the warning "Data seems to be not compressed; reading as raw pickle" and then "UnpicklingError: invalid load key, 'x'."
- **Problem**: every zlib.error is taken as a sign of raw pickle data (lines 197-201). zlib raises it for a damaged stream too; its real reason is then lost, and the compressed bytes go to pickle.
- **Failure scenario**: a value from a database or a message queue is damaged. The log says that it is not compressed, which points to the settings of the writer instead of the damage. For files the sidecar check comes first.
- **Suggested fix**: keep the fallback, but log the warning only after the raw bytes did unpickle, and raise the zlib error when they do not. The existing test for raw pickles keeps passing. Regression test: a payload with one changed byte raises zlib.error.

### OLDA-63 (P3) distribute_work overloads one worker when the sizes are a 32-bit integer array - src/pyutilz/system/parallel.py:177

- **Disposition**: RESOLVED - fixed in 6736371: sizes are added as plain numbers; test tests/test_system_parallel_maps.py
- **Verification**: CONFIRMED - added by the verifier; reproduced on Windows with numpy 1.26.4 and two workers, sizes 2.0, 1.2 and 1.0 billion and 200 times 10 million: `np.array(sizes)` (int32 there) gave totals of 2.0 and 4.2 billion with only numpy's "overflow encountered in scalar add"; the same sizes as a list or as int64 gave 3.1 and 3.1 billion.
- **Problem**: the running total keeps the numpy type of the items (`total + workload[i]`, line 177). Past 2147483647 it becomes negative, and that worker is then picked again and again as the least loaded.
- **Failure scenario**: file sizes in bytes from a numpy array on Windows, where numpy 1.x uses 32-bit integers by default. In the example the slowest worker gets 4.2 instead of 3.1 billion bytes.
- **Suggested fix**: turn the sizes into plain Python numbers first (`.item()` for numpy scalars). Regression test: an int32 array and a list with the same values give the same plan.

### OLDA-64 (P3) availability_dict names two Windows device states wrongly - src/pyutilz/system/system/_common.py:65

- **Disposition**: RESOLVED - fixed in d4062f1: the table has all 21 states under the names of the schema (tests/test_system_extra2.py)
- **Verification**: CONFIRMED - added by the verifier; compared with the value map of Win32_Processor.Availability in the WMI schema of this machine: 10 is Degraded and 11 is Not Installed. The table says 10 "Not Installed" and 11 "Off Line", which is 8 in the schema.
- **Problem**: the table is public through the star import of system.system, although no code in the package reads it. The codes 1, 2, 6 to 9, 12 and 18 to 21 are missing.
- **Failure scenario**: a caller that labels devices with this table shows a degraded device as not installed.
- **Suggested fix**: copy the 21 values of the schema, or remove the table. Regression test: 10 maps to Degraded and 11 to Not Installed.

### OLDA-65 (P3) process_objects("") handles no object, although an empty value is documented to mean all of them - src/pyutilz/core/pythonlib/filesystem.py:176

- **Disposition**: RESOLVED - fixed in 63cf0b8: empty names are dropped (tests/test_core_filesystem_objects.py)
- **Verification**: CONFIRMED - added by the verifier; reproduced with ObjectsDumper and a container of two objects: None and [] wrote both files, "" wrote none, returned 0 and logged "Skipped object .".
- **Problem**: the docstring says "If empty, all keys are processed", but a string is split first, and "".split(" ") is a list with one empty name, so the test for an empty value is never true. Two spaces between names give the same empty name and a misleading warning.
- **Failure scenario**: the list of names comes from a setting that is empty by default. Nothing is saved or loaded, and the only sign is a warning without a name.
- **Suggested fix**: drop empty names after the split, then apply the rule for an empty list. Regression test: "" and None give the same files, and "a  b" logs no warning.
