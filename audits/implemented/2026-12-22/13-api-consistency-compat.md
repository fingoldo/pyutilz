# API consistency and compatibility audit (report id API)

## Summary

- **Read in full**: `CLAUDE.md`; all `__init__.py` files under `src/pyutilz/` (root, core, data, database, dev, llm, performance, stats, system, text, web, cloud, plus the kernel_tuning packages); `src/pyutilz/core/pythonlib/filesystem.py` (load_file and its branches); `src/pyutilz/data/pandaslib/frames.py` (constant and stale column helpers, lines 558-674); `src/pyutilz/data/pandaslib/dtypes.py` (get_df_memory_consumption); `src/pyutilz/database/redislib.py` (rexecute); `src/pyutilz/system/system/misc.py` (tqdmu wrappers, get_max_affordable_workers_count); `src/pyutilz/system/system/fsutils.py` (get_max_singledisk_free_space_gb); `src/pyutilz/web/__init__.py`; `CHANGELOG.md` Unreleased section (lines 8-81); `docs/modules.md` pyutilz.dev section.
- **Skimmed**: the full signature list of `data/pandaslib` and `data/polarslib`; the `**kwargs` sinks across `src/pyutilz` (grep, then read the ones listed above); `git log` for deleted modules since tag-less history (no git tags exist in this repo, so the last release reference is the 1.1.0 section of CHANGELOG dated 2026-09-26).
- **Checked and found clean**:
  - Every name in every `__all__` of the packages I imported resolves, with one exception (API-4). The check ran in a fresh process per package with `PYUTILZ_KERNEL_CACHE_DIR` pointed at a scratch folder.
  - Every `_MODULE_ALIASES` target in `src/pyutilz/__init__.py` resolves to an existing module spec.
  - Python 3.8 floor: an AST scan of all 191 `.py` files under `src/pyutilz` found no runtime-evaluated PEP 604 or PEP 585 annotation in the 90 files without `from __future__ import annotations`, no `zip(strict=)`, no `str.removeprefix`/`removesuffix`, no `dataclass(slots=)`, no `match` statements, no `functools.cache`, no `Path.is_relative_to`, no `int.bit_count`, no `itertools.pairwise`, no `typing.Self`/`TypeAlias`/`ParamSpec`. The 3.9+ uses that exist (`asyncio.to_thread`, `ast.unparse`, `zoneinfo`, `tomllib`) are behind version guards or fallbacks, and the backports are declared in `pyproject.toml` (`tomli` at line 112, `backports.zoneinfo` at line 282).
  - Deprecated aliases: `pandaslib.remove_stale_columns` emits DeprecationWarning and delegates to `get_non_stale_columns` with the same result. `load_file` for unknown extensions raises ValueError (F26 disposition holds).
  - `get_df_memory_consumption(max_cols=...)` ignores its argument, but the docstring and an explicit `unused-ok` marker say so. Not a finding.
  - `web/web/config.py:46` `connect(**kwargs)` is a documented deliberate sink. Not a finding.
- **Counts by severity**: P0 0, P1 0, P2 9, P3 7 (auditor before verification: P1 2, P2 3, P3 1).

Verification pass: all 6 auditor findings were confirmed, none refuted; API-1 and API-2 were lowered to P2, and API-2, API-4 and API-5 carry a corrected fix. API-7 to API-16 were added by the verifier and follow the auditor's findings, not the severity order. Final counts: P0 0, P1 0, P2 9, P3 7. API-1, API-2 and API-3 duplicate DATA-30, DATA-28 and CORE-8. No Python 3.8 interpreter is installed here, so the 3.8 result rests on AST scans.

## Findings

### API-1 (P2) `get_non_stale_columns` crashes with TypeError when a stale column has a non-string label - src/pyutilz/data/pandaslib/frames.py:579
- **Disposition**: RESOLVED - fixed in a65a653: labels that are not text are accepted by every constant-column helper (tests/data/pandaslib/test_frames_columns.py::TestLabelsAndValuesOfAnyType::test_columns_with_numbers_for_names).
- **Verification**: CONFIRMED - observed `TypeError: sequence item 0: expected str instance, int found`. Same defect as DATA-30. Lowered from P1 to P2: the failure is loud and needs non-string labels.
- **Problem**: the warning builds its column list with `','.join(...)` over the labels of the stale columns. Column labels are not required to be strings (pandas allows integer, tuple and other hashable labels), so `str.join` raises as soon as one stale column is not a string. The surrounding code is fine for non-string labels (`df.loc[:, ...]` and `df.columns.tolist()` both work); only the log message breaks, and it runs before the return.
  Quoted: `logger.warning(f"Found {num_stale} stale columns: {','.join(stale_columns[stale_columns].index.values.tolist())}")`
- **Failure scenario**: reproduced. `d2 = pd.DataFrame({0: [1, 1, 1], 1: [1, 2, 3]}); get_non_stale_columns(d2)` gives `TypeError: sequence item 0: expected str instance, int found`. A frame built from a NumPy array or with integer feature ids crashes the screen instead of returning `[1]`. The same frame passed to `get_suspiciously_constant_columns` does not crash.
- **Suggested fix**: format the labels with `", ".join(str(c) for c in ...)`, or pass the list to the logger as a `%s` argument. Regression test: a frame with integer column labels where one column is constant, asserting the returned list is the non-constant labels and that no exception is raised.

### API-2 (P2) Constant-column removal on a zero-row frame deletes every column, while the sibling stale-column helper keeps them - src/pyutilz/data/pandaslib/frames.py:613 (also :636 and :674)
- **Disposition**: RESOLVED - fixed in a65a653: a frame of no rows keeps its columns in all helpers (tests/data/pandaslib/test_frames_columns.py::TestFewRows).
- **Verification**: CONFIRMED - observed `[]` from without_constant_columns against `['a', 'b']` from get_non_stale_columns on the zero-row frame; a one-row frame also loses every column. Same defect as DATA-28. Lowered from P1 to P2 as an edge-case input.
- **Problem**: `get_suspiciously_constant_columns` treats a column with at most one distinct value as constant. A zero-row column has zero distinct values, so every column of an empty frame is reported as constant. `remove_constant_columns` and `without_constant_columns` both go through this detector with no row-count guard. `get_non_stale_columns` in the same module special-cases `len(df) <= 1` (line 569) and returns all columns, and its docstring says so. The two siblings disagree on the same input.
  Quoted: `susp_columns: list = df.columns[df.nunique(dropna=False) <= 1].tolist()`
- **Failure scenario**: reproduced. With `df0 = pd.DataFrame({"a": pd.Series([], dtype=float), "b": pd.Series([], dtype=int)})`:
  - `get_suspiciously_constant_columns(df0)` returns `['a', 'b']`.
  - `without_constant_columns(df0).columns` returns `[]`.
  - `remove_constant_columns` on a one-column empty frame leaves `[]`.
  - `get_non_stale_columns(df0)` returns `['a', 'b']`.
  An ETL step that cleans an empty batch with `without_constant_columns` returns a frame with no columns, and the schema is lost silently. The stale-column helper keeps them.
- **Suggested fix**: give the constant detector the same guard as `get_non_stale_columns` (`if len(df) <= 1: return []`, since a frame with at most one row has no evidence of constancy only in the other direction, so align with the sibling's documented contract for 0 and 1 rows and keep the choice explicit in the docstring). Regression test: an empty frame with three columns passed through `without_constant_columns` must keep all three columns, and the same for `remove_constant_columns`.
- **Corrected fix (verifier)**: do not put the guard in get_suspiciously_constant_columns. _constant_columns_to_drop calls it on `df.head(prewarm_size)`, so a guard there would make prewarm_size=1 find no constant columns on a large frame. Put `if len(df) <= 1: return []` at the top of _constant_columns_to_drop, and decide separately whether the public detector should follow.

### API-3 (P2) `load_file` accepts `**kwargs` and silently drops them for .joblib, .pckl (unpickle_to_pd=True) and .bin files - src/pyutilz/core/pythonlib/filesystem.py:93 (returns at :111, :120, :131)
- **Disposition**: RESOLVED - already fixed: load_file passes the keywords to the reader and raises TypeError where the reader takes none
- **Verification**: CONFIRMED - load_file on a .joblib file accepted bogus_kwarg, mmap_mode and the typo unpicklee_to_pd and returned the object. Same defect as CORE-8.
- **Problem**: `kwargs` is forwarded only in the `.pckl` branch with `unpickle_to_pd=False` (`return safe_load(fpath, allow_unverified=allow_unverified, **kwargs)`, line 123). The `.joblib` branch (line 111, `joblib.load(io.BytesIO(...))`), the `.pckl` pandas branch (line 120, `pd.read_pickle(...)`) and the `.bin` branch (line 131, `clf.load_model(fpath)`) take the argument and never use it. The docstring does not say kwargs are ignored for these extensions.
- **Failure scenario**: reproduced. `load_file(p, allow_unverified=True, bogus_kwarg=123, mmap_mode="r")` on a `.joblib` file returns `{'a': 1}` with no error. A caller who passes `mmap_mode`, `compression`, `storage_options` or a typo such as `unpicklee_to_pd=False` gets the default behaviour without any signal. The same happens for a `.bin` file, where a `CatBoost` load option is silently discarded.
- **Suggested fix**: either forward kwargs to each loader that accepts them (`joblib.load(..., **kwargs)` is not possible on a BytesIO without changing the mmap behaviour, so reject instead) or raise TypeError for any kwargs on the branches that take none. Regression test: `load_file` on a joblib file with an unknown keyword must raise TypeError, and with no keywords must still load.

### API-4 (P2) `pyutilz.web.__all__` advertises `cached_client`, which the package never binds, so attribute access fails in a fresh process - src/pyutilz/web/__init__.py:30 (comment at :22-23)
- **Disposition**: RESOLVED - fixed in c5f4ad6: cached_client is imported when it is asked for, and 'web' is in the list of tests/test_architecture_audit_20260903.py (tests/web/test_web_package.py::test_the_cached_client_is_there_without_an_import_of_its_own).
- **Verification**: CONFIRMED - AttributeError in a fresh process. This is the open remainder of 2026-09-03 01/F04, whose disposition says the web part was deferred to another agent; it was never done, and tests/test_architecture_audit_20260903.py:19 leaves 'web' out of its package list, so the test is green. One statement is wrong: the star import always imports submodules named in `__all__`, it is not a matter of luck.
- **Problem**: `cached_client` is listed in `__all__` (line 30), but the module deliberately does not import it. The comment above `__all__` says "`from pyutilz.web import cached_client` still works via Python's normal submodule-import fallback ... nothing here ever raises for the name". The first half holds for the explicit from-import. The second half is wrong for attribute access: `import pyutilz.web as w; w.cached_client` raises AttributeError until something else has imported the submodule. `from pyutilz.web import *` happens to work here only because the star import imports submodules named in `__all__` in some cases; it is not guaranteed by the comment's reasoning.
- **Failure scenario**: reproduced in a fresh process. `import pyutilz.web as w; print(w.cached_client)` prints `AttributeError: module 'pyutilz.web' has no attribute 'cached_client'`. Code that introspects `__all__` and does `getattr(pyutilz.web, name)` for each entry (documentation generators, the package's own export checks, `dir`-based tooling) fails on the package as shipped.
- **Suggested fix**: either remove `cached_client` from `__all__` (the import still works as a submodule) or add it to a lazy `__getattr__` that imports `.cached_client` on demand, as `pyutilz.core` already does for its lazily exported names. Correct the comment either way. Regression test: for every name in `pyutilz.web.__all__`, `getattr(pyutilz.web, name)` must succeed in a fresh interpreter.
- **Corrected fix (verifier)**: add the lazy `__getattr__` and add 'web' to `_SUBPACKAGES` in tests/test_architecture_audit_20260903.py.

### API-5 (P2) Removal of the `pyutilz.dev.code_audit` package (commit 07a52c0, 104 files) has no CHANGELOG note, and docs still advertise its 108-scanner registry - CHANGELOG.md:74 and docs/modules.md:37
- **Disposition**: RESOLVED - fixed in 43927f2: CHANGELOG, Behaviour change: the package, its CLI and field_text_agreement with their new places; the texts that described them are gone
- **Verification**: CONFIRMED - no Unreleased entry mentions the removal, and CHANGELOG lines 74 and 79 plus README.md:81 and docs/modules.md:35-37 describe the package as present. `python -m pyutilz.dev.code_audit --help` fails. The same commit removed pyutilz.dev.field_text_agreement, also unmentioned.
- **Problem**: commit 07a52c0 (2026-10-22, after the 1.1.0 release dated 2026-09-26) deleted the whole `src/pyutilz/dev/code_audit/` package and its public names (`pyutilz.dev.code_audit.run_all`, `get_scanners`, the CLI `python -m pyutilz.dev.code_audit`), and the commit message says "the shims are deleted rather than kept for compatibility". The Unreleased "Behaviour change" section (CHANGELOG.md:12) records only the `meta_test_utils` removal. The Unreleased "Added" and fix bullets at CHANGELOG.md:74 and :79 still describe `code_audit.run_all` and `code_audit docstring_args` as live behaviour. `docs/modules.md:37` still says "The code_audit registry currently holds 108 scanners" and points to `get_scanners()` and `python -m pyutilz.dev.code_audit --help`, all of which no longer exist. `docs/modules.md:35` and the README `pyutilz.dev` row (README.md:81) still list code_audit as part of the package.
- **Failure scenario**: a downstream user who upgrades from 1.1.0 with `from pyutilz.dev.code_audit import run_all` gets ImportError, and nothing in the CHANGELOG tells them the package moved to py-ci-shared. The docs send them to a CLI that is gone. The Unreleased entries describe the removed package as current, so a reader cannot tell what still ships.
- **Suggested fix**: add a Behaviour change entry for the removal naming the replacement (`py_ci_shared.code_audit`), correct the Unreleased bullets that describe it as live, and update docs/modules.md and README.md to point at py-ci-shared. Regression test: a meta test that greps `docs/` and `README.md` for `pyutilz.dev.code_audit` and fails if the module path is not importable.
- **Corrected fix (verifier)**: an importability check gives a false green on a developer machine: a leftover src/pyutilz/dev/code_audit/__pycache__ directory makes `import pyutilz.dev.code_audit` succeed as a namespace package (observed here). Check that the module spec has a file origin.

### API-6 (P3) Docs still list "meta-test utilities" under `pyutilz.dev` after they moved to py-ci-shared - docs/modules.md:35 and README.md:81
- **Disposition**: RESOLVED - fixed in 43927f2: the meta-test utilities are no longer listed under pyutilz.dev (tests/test_meta/test_docs_inventory_parity.py::test_the_modules_test_files_and_extras_in_the_texts_exist)
- **Verification**: CONFIRMED - both phrases are present and the module is gone. Same edit as API-5.
- **Problem**: commit bd8c4ea deleted `pyutilz.dev.meta_test_utils` and its 13 lazy re-exports, and the CHANGELOG Behaviour change entry says so. The package overview in `docs/modules.md:35` ("meta-test utilities used by the project's own static test suite") and the README `pyutilz.dev` row (README.md:81) still advertise them as part of `pyutilz.dev`.
- **Failure scenario**: a reader who looks for `pyutilz.dev.assert_fields_roundtrip` or `pyutilz.dev.safe_import` from the docs gets AttributeError, with the docs saying the names exist.
- **Suggested fix**: replace the phrase in both files with a pointer to `py_ci_shared.meta_test_utils`. Regression test: the docs grep in the API-5 check covers this too.

### API-7 (P2) Breaking default changes since 1.1.0 are missing from the CHANGELOG - CHANGELOG.md:10
- **Disposition**: RESOLVED - fixed in 43927f2: CHANGELOG names the changed defaults since 1.1.0; they come from a comparison of the public API of 1.1.0 with the present one. A check for the next release is MT-58
- **Verification**: CONFIRMED - compared public signatures of commit 60c59c3 (1.1.0) with HEAD, then ran HEAD on files without a sidecar: unserialize(path) and load_file('m.joblib') both raised PickleVerificationError. grep of the Unreleased section for sidecar, unserialize, load_file, filemaker, grok and base64 returned 0 hits (added by the verifier)
- **Problem**: Not recorded under Unreleased: `unserialize(verify_sidecar=)` changed from False to True; load_file now requires a sidecar for .joblib and .pckl; filemaker.init refuses http URLs unless allow_insecure_http=True; the config file mode was renamed from 'xor' to 'base64' (the old name logs a warning); the XAIProvider default model changed from grok-4-1-fast-reasoning to grok-4.3. The 2026-10-15 audit records the first four as deliberate; only the release note is missing.
- **Failure scenario**: A user upgrading from 1.1.0 cannot read files that 1.1.0 wrote, and the CHANGELOG does not say why or name the opt-out.
- **Suggested fix**: Add these to 'Behaviour change', each with its opt-out. Regression test: extend the API snapshot test so that a changed default of a public parameter fails until the snapshot is refreshed.

### API-8 (P2) A star import from a legacy alias binds no names and raises nothing - src/pyutilz/__init__.py:62
- **Disposition**: RESOLVED - fixed in 2e7e7b6: the alias proxy answers __all__; test tests/test_audit_batch_imports.py
- **Verification**: CONFIRMED - `from pyutilz.strings import *` bound 0 names in a fresh process, `from pyutilz.text.strings import *` bound 66. importlib.util.find_spec('pyutilz.pandaslib') raised `ValueError: pyutilz.pandaslib.__spec__ is None` (added by the verifier)
- **Problem**: The proxy's `__getattr__` raises AttributeError for every dunder name, `__all__` included, so the star import falls back to the proxy's own empty namespace. The skip exists to stop IPython autoreload from triggering imports.
- **Failure scenario**: Old code with `from pyutilz.strings import *` imports without error and fails later with NameError. If the alias was already resolved elsewhere in the process, the same line works, so the result depends on import order.
- **Suggested fix**: Let `__all__` through the dunder filter and resolve the real module for it. Regression test: in a subprocess, star-import each alias and compare the names with the real module.

### API-9 (P2) The constant-column helpers drop a varying column, or crash, when column labels repeat - src/pyutilz/data/pandaslib/frames.py:660
- **Disposition**: RESOLVED - fixed in a65a653: columns are found and removed by position, so the varying one of two columns with one name stays (tests/data/pandaslib/test_frames_columns.py::TestRepeatedLabels).
- **Verification**: CONFIRMED - on columns a (constant), a (varying), b (varying), without_constant_columns kept only ['b']. With both 'a' columns constant, remove_constant_columns raised KeyError 'a'. With prewarm_size below the row count, without_constant_columns raised `ValueError: The truth value of a Series is ambiguous` (added by the verifier)
- **Problem**: Detection is per column but removal is by label: `df.drop(columns=[...])` and `del df[var]` remove every column with that label, and `df[col].nunique()` returns a Series for a repeated label. get_non_stale_columns has the opposite fault: it returned ['a', 'a', 'b'], so the stale column stayed.
- **Failure scenario**: After a join or a horizontal concat that repeats a label, a column with real data disappears without a warning.
- **Suggested fix**: Work with a positional boolean mask (`df.loc[:, mask]`) in without_constant_columns, and raise a clear ValueError for repeated labels in the functions that return or delete by label. Regression test: the three frames above.

### API-10 (P2) README and docs present get_max_affordable_workers_count as RAM-aware, but it only counts CPU cores - README.md:261
- **Disposition**: RESOLVED - fixed in 43927f2: get_max_affordable_workers_count(ram_per_worker_gb=...) also counts the free memory (tests/test_system_extra.py::test_the_free_memory_limits_the_number_of_workers, ::test_a_worker_needs_some_memory)
- **Verification**: CONFIRMED - by reading: the whole body of system/system/misc.py:197-205 is `psutil.cpu_count(logical=False) - reservedCores`, floored at 1; its own docstring says physical cores (added by the verifier)
- **Problem**: README.md:261-262 says it 'picks how many processes fit without OOM-ing the box' and docs/modules.md:27 calls the pair RAM-aware. applyfunc_parallel has no memory check either.
- **Failure scenario**: A user with 16 cores and 16 GB who follows the example with a function that needs 4 GB starts 15 processes and runs out of memory.
- **Suggested fix**: Correct the two texts, or add an optional `ram_per_worker_gb` argument that also bounds by available memory. Regression test for the second option: patch virtual_memory and assert the smaller bound wins.

### API-11 (P3) README and docs say API keys are read from .env, which no longer happens by default - README.md:355
- **Disposition**: RESOLVED - fixed in 43927f2: README and docs name PYUTILZ_LLM_ENV_FILE and say that a .env in the working directory is not read; the texts of the errors are OLDA-35
- **Verification**: CONFIRMED - by reading: llm/config.py:38 sets `env_file=None`, and get_llm_settings reads a .env only when env_file= or PYUTILZ_LLM_ENV_FILE names one (added by the verifier)
- **Problem**: README.md:355 and docs/index.md:122 say keys 'are read from `.env` via `pydantic-settings`'. The code stopped using the working directory's .env on purpose.
- **Failure scenario**: A new user puts the key into .env as documented and gets a missing-key error.
- **Suggested fix**: Document the process environment first, then PYUTILZ_LLM_ENV_FILE and env_file=. A test that sets a .env in the working directory and expects no key would pin the behaviour.

### API-12 (P3) Docs and the base docstring say check_account_limits always raises for OpenAI and xAI, but it returns the captured headers - src/pyutilz/llm/base.py:846
- **Disposition**: RESOLVED - fixed in 43927f2: docs and docstring say that OpenAI and xAI return the rate-limit headers of the last answer
- **Verification**: CONFIRMED - OpenAIProvider and XAIProvider resolve check_account_limits to OpenAICompatibleProvider; with a captured header it returned {'raw': {...}, 'remaining_requests': '9'} (added by the verifier)
- **Problem**: The always-raising OpenAI override was deleted in the 2026-09-26 round. README.md:133-137, docs/guides/llm_providers.md:28 and the base docstring still say OpenAI and xAI raise NotImplementedError 'regardless of any headers already captured'.
- **Failure scenario**: A reader who needs OpenAI rate limits is told the call cannot work and writes their own header capture.
- **Suggested fix**: Describe OpenAI and xAI like DeepSeek: NotImplementedError before the first call, the header snapshot after it. Only Gemini always raises.

### API-13 (P3) Seven names re-exported by pyutilz.llm are missing from its __all__ - src/pyutilz/llm/__init__.py:93
- **Disposition**: RESOLVED - fixed in 913f2a2: the seven names are listed (tests/test_llm_exports.py, for every subpackage that hands names on)
- **Verification**: CONFIRMED - set(_REEXPORTS) - set(__all__) gave OpenRouterSpeech, SpeechAccounting, SpeechError, SpeechInputError, SpeechRequest, SpeechResult and fetch_generation_metadata; the same difference is empty for system, dev, database, data and core (added by the verifier)
- **Problem**: The CHANGELOG announces the speech names as re-exported from the package, but `__all__` was not extended.
- **Failure scenario**: `from pyutilz.llm import *` does not bind them, and tools that read `__all__` do not list them. The explicit import works.
- **Suggested fix**: Add the seven names. Regression test: assert `set(_REEXPORTS) <= set(__all__)` for every subpackage that has both.

### API-14 (P3) Submodules named in the README are not reachable as attributes of system, core and dev - src/pyutilz/system/__init__.py:71
- **Disposition**: RESOLVED - fixed in a35e9f8: the public submodules of core, dev and system resolve as attributes; test tests/test_audit_batch_paths.py
- **Verification**: CONFIRMED - in a fresh process pyutilz.system.gpu_dispatch, .config and .scheduling, pyutilz.core.safe_pickle, .array_summary and .env_flag, and pyutilz.dev.attempt_archive, .blast_radius, .carve_by_name, .ci_log_analyzer and .reflow_prose all raised AttributeError (added by the verifier)
- **Problem**: The packages have a lazy hook so that `import pyutilz.X as p; p.sub` works, but the hook covers only the listed names. These submodules were not listed. 2026-09-03 01/F04 fixed this class for names in `__all__` only.
- **Failure scenario**: `pyutilz.system.gpu_dispatch` fails, but works once anything has touched `pyutilz.system.select_best_gpu`, so the outcome depends on earlier code.
- **Suggested fix**: Add the public submodules to the lazy lists. Regression test: every public submodule found by pkgutil.iter_modules is attribute-reachable or on an explicit exclusion list.

### API-15 (P3) README and docs omit threadpoolctl from the core dependencies - README.md:17
- **Disposition**: RESOLVED - fixed in 43927f2: the table of the core dependencies holds all of them (tests/test_meta/test_docs_inventory_parity.py::test_the_table_of_extras_names_the_core_and_the_python_versions)
- **Verification**: CONFIRMED - pyproject.toml declares threadpoolctl>=3.0 as a core dependency; grep for threadpoolctl in README.md and docs/*.md found nothing (added by the verifier)
- **Problem**: README.md:17 and docs/index.md:14 say the core installs nine hard dependencies and list them. threadpoolctl was added later. From Python 3.13 the JSON backend is msgspec, not the listed orjson.
- **Failure scenario**: Someone who vendors or whitelists the documented list misses a package. The same drift was fixed as A-02 on 2026-10-15 and came back.
- **Suggested fix**: Update both lists. Regression test: extend tests/test_meta/test_docs_inventory_parity.py, which checks extras groups only, to the core list.

### API-16 (P3) get_non_stale_columns fails on a column of unhashable values that its sibling skips - src/pyutilz/data/pandaslib/frames.py:575
- **Disposition**: RESOLVED - fixed in a65a653: a column whose values cannot be compared is kept and named in the log (tests/data/pandaslib/test_frames_columns.py::TestLabelsAndValuesOfAnyType::test_a_column_that_cannot_be_checked_is_kept_and_named).
- **Verification**: CONFIRMED - on a frame with a list-valued column, get_non_stale_columns raised `TypeError: unhashable type: 'list'`; get_suspiciously_constant_columns returned ['c'] and logged the skipped column (added by the verifier)
- **Problem**: get_suspiciously_constant_columns has a per-column fallback for unhashable values, get_non_stale_columns calls `df.nunique` with none.
- **Failure scenario**: A frame with one list or dict column cannot be screened, although the sibling handles it.
- **Suggested fix**: Share one per-column constancy helper between the two functions. Regression test: the frame above returns the list column and the varying columns.

## Notes on method

- Line numbers were re-opened after writing: frames.py:569, :579, :613, :636, :674; filesystem.py:111, :120, :123, :131; web/__init__.py:22-23 and :30; CHANGELOG.md:12, :74, :79; docs/modules.md:35, :37; README.md:81.
- Reproduction scripts live under the scratchpad folder for this run (not in the repo). Each run used one python process and small frames.
- Not covered in depth: the full `data/polarslib` signature set and the kernel_tuning public API beyond the export check.
