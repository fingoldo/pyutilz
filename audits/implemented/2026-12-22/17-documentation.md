# 17 Documentation audit (DOC)

## Summary

- Read in full: CLAUDE.md (conventions and settled decisions), CHANGELOG.md head (Unreleased and 1.1.0 sections), the README install section (lines 17-62), the README Python examples (all fenced python blocks), and the relevant signatures they cite.
- Read by sampling: pyproject.toml extras and core dependency block, src/pyutilz/llm/_retry.py (env-var docstring and parsing), src/pyutilz/performance/kernel_tuning/cache/cache_class.py (lookup contract), cache_base.py (hw_fingerprint docstring), web/proxy/base.py (PortHealthTracker signature), core/safe_pickle.py (safe_dump sidecar).
- Checked and found clean: every relative link in README.md, CHANGELOG.md, CONTRIBUTING.md, TESTING.md, CLAUDE.md and docs/ resolves to an existing file. Every extras name in the README install block exists in pyproject.toml (stats and speedups are declared, stats as an empty list). Version 1.1.0 in pyproject.toml matches the newest CHANGELOG section (2026-09-26). The 13 pyutilz.dev re-exports named in the Unreleased "Behaviour change" entry match the list in that entry, and src/pyutilz/dev/meta_test_utils.py is absent as the entry says. The LLM retry env vars documented in README.md:208-211 are read in src/pyutilz/llm/_retry.py (lines 26, 94, 135). The KERNEL_CACHE_DIR documentation matches cache_base.py:557. The safe_dump sidecar name (path + ".sha256") matches core/safe_pickle.py:212 and 267.
- Not done: a docstring-by-docstring Args/Returns/Raises comparison across all subpackages. Only the docstrings tied to the README examples were compared. No example was executed (no runtime import of the library was needed to find the defects below).
- Verifier additions (HEAD 4259e90): DOC-1 to DOC-3 confirmed (DOC-1 and DOC-2 lowered to P3), DOC-4 refuted, DOC-5 to DOC-15 added. The verifier ran the README examples that need no network, GPU kernel or database. Documentation defects already recorded elsewhere are not repeated: API-5, API-6, API-12, API-15, PKG-17 and PKG-24.
- Counts by severity: P0 0, P1 0, P2 2, P3 13 (one of the P3 findings, DOC-4, is refuted).

## Findings

### DOC-1 (P3) README describes the speedups extra as an empty alias, but it installs orjson - README.md:33
- **Disposition**: RESOLVED - fixed in 43927f2: README has one table of the extras, and speedups is described as what it installs (tests/test_meta/test_docs_inventory_parity.py::test_extras_group_descriptions_match_pyproject)
- **Verification**: CONFIRMED - pyproject.toml:348 is `speedups = ["orjson>=3"]`. Severity lowered from P2 to P3: below 3.13 the comment is right in effect, and from 3.13 on the reader only misses an optional faster backend.
- **Problem**: README.md:33 reads `pip install pyutilz[speedups]  # empty alias kept for install compatibility -- orjson is already a core dependency`. In pyproject.toml the extra is not empty: line 348 declares `speedups = ["orjson>=3"]`, and the comment at pyproject.toml:346-347 says the extra "adds orjson back wherever a wheel exists".
- **Failure scenario**: A user on Python 3.13 (where core installs msgspec, not orjson, see DOC-2) reads the README, concludes that `[speedups]` is a no-op, and skips it. Their JSON path stays on msgspec, with no error and no warning. Reading the README alone, the extra looks like it does nothing, which is the opposite of what pip installs. Not reproduced by running pip (no network); established by reading pyproject.toml:346-348 against README.md:33.
- **Suggested fix**: Replace the README comment with the real behaviour, for example "adds orjson on every Python version (orjson is a core dependency below 3.13 only)". A meta-test that compares the README extras comments with `[project.optional-dependencies]` would catch the regression; the existing install-extras check, if any, should be extended to cover non-empty aliases.
- **Corrected fix (verifier)**: change docs/index.md:32 as well, it has the same line. The existing parity gate reads README.md only.

### DOC-2 (P3) README says orjson is a core dependency on every Python version, but on 3.13+ core installs msgspec instead - README.md:17
- **Disposition**: RESOLVED - fixed in 43927f2: README names orjson and msgspec with the Python versions that get them (tests/test_meta/test_docs_inventory_parity.py::test_the_table_of_extras_names_the_core_and_the_python_versions)
- **Verification**: CONFIRMED - by reading the two version markers in pyproject.toml. Severity lowered from P2 to P3: pyutilz itself works on both backends, and only a reader who imports orjson directly is affected. API-15 in 13-api-consistency-compat.md covers the same sentence (it also omits threadpoolctl), so fix both together.
- **Problem**: README.md:17 says "The core installs nine hard dependencies -- `orjson`, `numba`, ..." and README.md:24 says "core only: orjson, numba, numpy, ...". pyproject.toml:67-70 says: "The JSON backend (core/jsonlib.py) is orjson below 3.13 and msgspec from 3.13 on", with the markers `"orjson>=3; python_version < '3.13'"` and `"msgspec>=0.22; python_version >= '3.13'"`. So on 3.13 and later orjson is not a core dependency at all, and the count of "nine hard dependencies" is only true below 3.13.
- **Failure scenario**: On Python 3.13 a user reads "orjson is a core dependency" and writes code that imports orjson directly, or assumes the orjson JSON backend in pyutilz.core.jsonlib. That import fails with ModuleNotFoundError after a plain `pip install pyutilz`. Not reproduced at runtime (no 3.13 interpreter used); established by reading pyproject.toml:67-70 against README.md:17 and 24.
- **Suggested fix**: State the marker in the README, for example "orjson below Python 3.13 and msgspec from 3.13 on", and say that the nine-dependency count is for Python below 3.13. Add the same marker note to the "core only" line at README.md:24.
- **Corrected fix (verifier)**: the list in README.md:17 and :24 and in docs/index.md:14 and :23 must name threadpoolctl too. Drop the word "nine" instead of correcting it.

### DOC-3 (P3) README hw_fingerprint example shows a key format the code does not produce - README.md:298
- **Disposition**: RESOLVED - fixed in 43927f2: the example shows a key as hw_fingerprint builds it
- **Verification**: CONFIRMED - executed on this host: `cpu_intel-core-i7-7700hq_p4l8_f28_gpu_nvidia-geforce-gtx-1050-ti_cc6.1_d0_cu768_vram4g_f16_drv12090_rt12090_nb0.65.1_cupy13.6.0_t8`.
- **Problem**: README.md:298 is `print(hw_fingerprint())  # "cpu_intel-i7-9700k_gpu_gtx-1050-ti_cc6.1"`. The format documented in the hw_fingerprint docstring (src/pyutilz/performance/kernel_tuning/cache/cache_base.py:443-444) is `cpu_<cpu>_p<cores>l<threads>_f<100 MHz>_gpu_<gpu>_cc<M.m>_d<device>_cu<cuda cores>_vram<N>g_f<100 MHz>_drv<driver>_rt<runtime>_nb<numba>_cupy<cupy>_t<threads>`. The README value has no `_p<cores>l<threads>`, `_f`, `_nb`, `_cupy` or `_t` segments, and no `_d<device>` or `_vram` segments, so it is not a string this function returns.
- **Failure scenario**: A user who copies the README output format to match or parse cache keys (for example to find their entry in the persisted tuning cache) builds a key that never matches, and gets cache misses with no error. Not reproduced at runtime; established by reading cache_base.py:443-444 against README.md:298.
- **Suggested fix**: Change the README comment to a value produced by the documented format, or to a shape description such as `# "cpu_<cpu>_p8l16_f...._gpu_<gpu>_cc6.1_..."`. A doctest-style check on the docstring format would cover it.
- **Corrected fix (verifier)**: correct docs/guides/kernel_tuning_cache.md:11 and :23 too, they show the same value.

### DOC-4 (P3) README kernel-tuning example indexes a lookup result that can be None - README.md:307-308
- **Disposition**: NOT A DEFECT - refuted by the verifier: the example stores a region for every size right before the lookup, so None cannot come back
- **Verification**: REFUTED - the example calls `cache.update(...)` with a catch-all region (both limits None) directly before the lookup. Executed with a scratch cache directory: the lookup returned `{'variant': 'shared', 'block_size': 512}`, so None is not reachable in the example as written. The Optional return is documented in the method docstring. A None check would be a style improvement, not a defect fix.
- **Problem**: README.md:307-308 is `region = cache.lookup("joint_hist_batched", n_samples=1_000_000, joint_size=100)` followed by `launch_kernel(variant=region["variant"], block=region["block_size"])`. The lookup signature at src/pyutilz/performance/kernel_tuning/cache/cache_class.py:256 is `def lookup(self, kernel_name: str, **dims) -> Optional[dict]:` and its docstring (lines 257-262) ends "None on cache miss". The example does not check for None before subscripting.
- **Failure scenario**: On a host with no stored entry for `joint_hist_batched`, or with dims outside every region, `region` is None and `region["variant"]` raises `TypeError: 'NoneType' object is not subscriptable`. The example is the first runtime dispatch code a reader will copy, so the miss path is the one they hit. Not reproduced at runtime; established by reading cache_class.py:256-262 against README.md:307-308.
- **Suggested fix**: Show the miss branch in the example, for example `if region is None: region = FALLBACK_CHOICE` before the launch, and keep the catch-all region in the `update` call as the README already does. A doc-example test that executes the README snippets against a scratch cache directory would catch it.

### DOC-5 (P2) README promises that optimize_dtypes loses no precision, but the default call rounds float64 to float32 - README.md:88
- **Disposition**: RESOLVED - already fixed: README and docs/index.md say which floats become float32 and how to keep them exact
- **Verification**: CONFIRMED - executed: `optimize_dtypes` on float64 `[1.1, 2.2, 3.3]` returned float32 with first value 1.100000023841858 (added by the verifier)
- **Problem**: README.md:87-88 and docs/index.md:73 say every column goes to "the narrowest type that holds the data without precision loss", and the example is a bare `optimize_dtypes(df)`. The function docstring says exact float values need `exact_float_roundtrip=True`, which is not the default. DATA-13 in 02-domain-data-stats.md covers the worse code-side case (integers held as float); this finding is the promise in the docs.
- **Failure scenario**: a user runs the README line on prices or coordinates, trusts the sentence, and stores values changed in the eighth significant digit. Equality joins and sums no longer match the source.
- **Suggested fix**: say that floats are reduced to float32 by default and that `exact_float_roundtrip=True` keeps them exact, in both files. If DATA-13 changes the default, update the text with it. Regression test: run the README call on `[1.1, 2.2, 3.3]` and compare with the documented promise.

### DOC-6 (P2) The LLM guide says Anthropic and Gemini do not support strict JSON schemas, but they do - docs/guides/llm_providers.md:26
- **Disposition**: RESOLVED - fixed in 43927f2: the guide lists the providers and models with strict schemas, Anthropic and Gemini included
- **Verification**: CONFIRMED - by reading: gemini_provider.py:243-245 returns True and anthropic_provider.py:332-335 returns the per-model `supports_structured_output` flag (added by the verifier)
- **Problem**: the guide says `supports_json_schema()` is "`False` on the base class, so Anthropic, Gemini and Claude Code report `False`". Both providers now override it. Only Claude Code still inherits False.
- **Failure scenario**: a reader who needs a guaranteed closed enum rules out Anthropic and Gemini, or adds a manual validation and retry layer that is not needed.
- **Suggested fix**: state True for Gemini, per model for Anthropic, False for Claude Code. Regression test: a table-driven test that compares the guide's provider list with the classes that override the method.

### DOC-7 (P3) README and module docs say hedging openers and parenthetical justifications are kept, but the code removes them - README.md:237
- **Disposition**: RESOLVED - fixed in d4062f1: README and docs/modules.md describe what the functions do
- **Verification**: CONFIRMED - executed: `strip_ai_patterns` on "Certainly! Use X [em dash] it works (more idiomatic)." returned "Use X [em dash] it works."; `humanize` returned "Use X - it works." (added by the verifier)
- **Problem**: README.md:236-238 says the feature does "NOT remove hedging openers ("Certainly!") or parenthetical justifications", and docs/modules.md:31 repeats it for openers. humanizer.py:185-187 removes both. The same README paragraph says em dashes are replaced, but `strip_ai_patterns`, the first call in the example, leaves them. Only `humanize` (through fix_dashes) replaces them.
- **Failure scenario**: a user relies on the note and runs text through the function where the opener or the parenthesis carries meaning, and it is deleted. TEXT-28 in 06-domain-text.md shows such a case. Another user calls strip_ai_patterns and ships text with em dashes.
- **Suggested fix**: describe what each function does: strip_ai_patterns removes openers, some parentheticals and filler phrases; fix_dashes and humanize replace dashes. Write it after TEXT-28 is settled. Regression test: assert the README example sentence for both functions.

### DOC-8 (P3) The kernel-tuning guide says compute_code_version records library and driver versions, but it hashes only source code and a salt - docs/guides/kernel_tuning_cache.md:13
- **Disposition**: RESOLVED - fixed in 43927f2: the guide says that compute_code_version hashes the sources and a salt, and that versions of libraries are not part of it
- **Verification**: CONFIRMED - by reading src/pyutilz/performance/kernel_tuning/code_versioning.py:144-167 (added by the verifier)
- **Problem**: the guide says it "stamps provenance (CUDA driver/runtime version, cupy/numba/numpy versions, GPU summary) into the cache key". The function returns a SHA-256 over the normalized source of the given functions plus `salt`. Provenance is a separate mechanism, read by `provenance_changed()`.
- **Failure scenario**: a kernel author passes only compute_code_version and expects a re-tune after a cupy or driver upgrade. The value does not change with the upgrade.
- **Suggested fix**: describe the two mechanisms in separate bullets: source hash and salt here, library and driver provenance under `provenance_changed()`.

### DOC-9 (P3) The install block in docs/index.md has drifted from README and pyproject again - docs/index.md:25
- **Disposition**: RESOLVED - fixed in 43927f2: docs/index.md takes the section from README, so there is one text; the site builds with --strict (tests/test_meta/test_docs_inventory_parity.py::test_every_page_of_the_site_is_in_its_navigation)
- **Verification**: CONFIRMED - line-by-line comparison of the two install blocks (added by the verifier)
- **Problem**: docs/index.md:25 omits filelock from `[database]`, :29 omits backports-zoneinfo from `[llm]`, and :38 omits hypothesis and jinja2 from `[dev]`. README.md:26, :30 and :39 have them. The 2026-09-03 documentation audit (05, F04) marked the same drift COMPLETED, but tests/test_meta/test_docs_inventory_parity.py checks the README only.
- **Failure scenario**: the published documentation site lists the wrong packages, and each new dependency widens the difference with no failing check.
- **Suggested fix**: run the existing extras parity test over docs/index.md too, or replace the block there with a link to the README section.

### DOC-10 (P3) TESTING.md describes test files, folders and a baseline that no longer exist - TESTING.md:62
- **Disposition**: RESOLVED - fixed in 43927f2: TESTING.md describes the present layout, and paths and test files named in the texts must exist (tests/test_meta/test_docs_inventory_parity.py::test_the_modules_test_files_and_extras_in_the_texts_exist, tests/test_meta/test_docs_inventory_parity.py::test_documented_paths_exist)
- **Verification**: CONFIRMED - checked against the worktree (added by the verifier)
- **Problem**: line 62 lists test_scanner_positive_and_negative_cases.py under the meta-tests, but it moved to py-ci-shared (line 125 says so). Line 98 says four subfolders exist; there are 13 besides the caches. Lines 107-116 say tests/code_audit/ mirrors the scanners one-for-one and name test_mutable_defaults.py and test_audit_20260903_scanner_fixes_a_l.py; neither exists, and the folder holds five pyutilz-bound test files. Lines 121-123 say over-limit files are grandfathered in `_loc_over_1k_baseline.json`, which is `{}`.
- **Failure scenario**: a contributor puts a new llm or database test at the flat root because the text says only four subfolders are for that, or looks for a scanner test in the wrong repository.
- **Suggested fix**: rewrite the "Test layout" section to state the rule (a test goes in the subfolder of its subpackage) without counts, and drop line 62. A small meta-test can check that every `test_*.py` name in TESTING.md exists.

### DOC-11 (P3) CONTRIBUTING.md says exactly three pytest markers are registered, but there are four - CONTRIBUTING.md:249
- **Disposition**: RESOLVED - fixed in 43927f2: the count is gone, and every marker in the texts must be declared (tests/test_meta/test_docs_inventory_parity.py::test_documented_pytest_markers_are_declared)
- **Verification**: CONFIRMED - pyproject.toml:447-452 registers slow, xdist_group, gpu and live (added by the verifier)
- **Problem**: the text names `slow`, `gpu` and `live` only. `xdist_group` is missing.
- **Failure scenario**: a contributor who needs tests kept on one worker does not learn that the marker exists, or removes it as undocumented.
- **Suggested fix**: list the four markers without a count, and compare the list with the pytest configuration in the docs parity meta-test.

### DOC-12 (P3) README says the meta-tests run only through pre-commit locally, but CI runs them - README.md:383
- **Disposition**: RESOLVED - already fixed: README says that CI runs the meta-tests inside its test job
- **Verification**: CONFIRMED - by reading: .github/workflows/ci.yml:170 runs the whole suite with only `not gpu` deselected, which includes tests/test_meta (added by the verifier)
- **Problem**: the deferred-work item says meta-test status "currently runs only via pre-commit locally". The local hook was also moved to pre-push, which PKG-17 in 15-packaging-ci.md covers for the other documents.
- **Failure scenario**: a maintainer adds a second workflow for checks that already block in CI, or believes a meta-test failure cannot turn CI red.
- **Suggested fix**: reword it to say that CI runs the meta-tests inside the main test job and only the separate badge is missing. Fix it together with PKG-17.

### DOC-13 (P3) The OpenRouter README example calls the first row the cheapest, but the list is sorted by uptime - README.md:159
- **Disposition**: RESOLVED - fixed in 43927f2: the example asks for the order by input price, and the text says how the rows are ordered without sort_by
- **Verification**: CONFIRMED - by reading the sort code in openrouter_provider/_health.py:468-483; no network call was made (added by the verifier)
- **Problem**: the comment says "Cheapest healthy Claude variant under $1/1M input, sorted by uptime", and the code takes `rows[0]` with `sort_by="uptime"`. That row has the highest uptime under the price cap, not the lowest price. README.md:153 also says the lookup "ranks by live latency", while without `sort_by` the order is the catalogue order.
- **Failure scenario**: a user copies the example to minimise cost and gets the most expensive model that still fits under the cap.
- **Suggested fix**: use `sort_by="input_price"` with the existing `min_uptime`, or change the comment to "highest-uptime". State that latency ranking needs an explicit `sort_by`.

### DOC-14 (P3) The module template in CONTRIBUTING.md has an import that fails and installs packages at import time - CONTRIBUTING.md:378
- **Disposition**: RESOLVED - fixed in 43927f2: the template imports what exists and installs nothing
- **Verification**: CONFIRMED - by reading: ensure_installed is defined in src/pyutilz/core/pythonlib/packages.py:44, and grep finds no module in src/pyutilz that calls it (added by the verifier)
- **Problem**: the template for new modules starts with `from .pythonlib import ensure_installed` and `ensure_installed("package1 package2")`. The relative import works only inside pyutilz.core. The call runs pip while the module is being imported, which no current module does.
- **Failure scenario**: a contributor copies the template into src/pyutilz/web/ and gets ModuleNotFoundError. After correcting the path, importing the module runs pip on the user's machine.
- **Suggested fix**: replace that part of the template with the current practice: declare the package in an extra and guard the import with a message that names the extra.

### DOC-15 (P3) The CI badges guide is missing from the documentation site navigation - mkdocs.yml:63
- **Disposition**: RESOLVED - fixed in 43927f2: the guide is in the navigation, and every page must be (tests/test_meta/test_docs_inventory_parity.py::test_every_page_of_the_site_is_in_its_navigation)
- **Verification**: CONFIRMED - mkdocs.yml has nav entries for three guides; docs/guides/ci_badges.md is the fourth file, and only CHANGELOG.md:35 links to it (added by the verifier)
- **Problem**: the nav lists llm_providers, kernel_tuning_cache and safe_pickle. No page on the site links to the badges guide.
- **Failure scenario**: a maintainer looking for how the `badges` branch works does not find the page on the site.
- **Suggested fix**: add it to the nav. A meta-test can compare docs/guides/*.md with the nav entries.

## Coverage notes

- Read: CLAUDE.md; CHANGELOG.md lines 1-100 (Unreleased and 1.1.0 entries); README.md install block and all python examples; pyproject.toml extras (lines 115-360) and dependency comments (53-116); llm/_retry.py lines 1-40 and 90-140; kernel_tuning cache_class.py lookup; cache_base.py hw_fingerprint docstring; web/proxy/base.py PortHealthTracker signature and pick_port; core/safe_pickle.py safe_dump header.
- Skimmed only: CONTRIBUTING.md, TESTING.md, docs/, mkdocs.yml, the bulk of CHANGELOG.md history. Links were checked mechanically across all of them.
- Not reviewed for this report: docstring Args/Returns/Raises across subpackages. The 2026-09-02 and 2026-09-03 documentation audits under audits/implemented/ were not re-read for this run.

## Found while the findings were being fixed

### DOC-16 (P3) The README lists the Message Batches API as missing although the provider has it - README.md:395

- **Disposition**: RESOLVED - fixed in b7c3563: the README no longer lists the batches as missing, and docs/guides/llm_providers.md has a section about thinking, temperature and message batches of Claude
- **Verification**: CONFIRMED - AnthropicProvider.generate_message_batch exists since 1.1.0 and is in no document. (added by the main session while fixing)
- **Problem**: The section about deferred work names the batches as the item with the highest return, and no guide mentions the method.
- **Failure scenario**: A reader takes half the price for unavailable, or writes a client of their own.
- **Fix**: The entry is gone, and the guide has a section about batches, thinking and the temperature of Claude.

### DOC-17 (P3) The CHANGELOG does not say that AnthropicProvider now repeats 402, 408, 409, 425 and nearly every 5xx - CHANGELOG.md:21

- **Disposition**: RESOLVED - fixed in f74def9: the section has a line about it
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. t2_402.py with virtual time. 402: old 1 request and no pause, new 9 requests and 514 s of pauses. 408, 409, 425 and 520: old 1 request, new 31 requests and 7114 s. Release 1.1.0 repeated only {429, 500, 502, 503, 504, 529} (S/exp/api/anthropic_110.py:299). (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A user of 1.1.0 whose account is empty (402) got the error at once. Now the call waits for minutes, and on a 408, 409, 425 or 520 for up to two hours. Line 21 describes this rule for OpenAI-compatible providers only.
- **Fix**: Add a line under "Behaviour change": AnthropicProvider repeats HTTP 402 (for the billing grace), 408, 409, 425, 429 and 5xx except 501 and 505.

### DOC-18 (P3) More behaviour changes that the CHANGELOG leaves out - CHANGELOG.md:12

- **Disposition**: RESOLVED - fixed in f74def9: the section has the lines, and the one about max_concurrent names GeminiProvider
- **Verification**: CONFIRMED - a second agent tried to refute it and could not. Ran the same script with the old and the new code (t6_changes.py, t8_gemini_conns.py) and compared the results with every line of the [Unreleased] section. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: A user who upgrades from 1.1.0 meets these without a word. (1) generate raises LLMProviderError "Anthropic returned no text" where an empty text block used to return ''. (2) The window of an unknown Claude model is 1,000,000 tokens instead of 200,000. (3) Batch entries: a refused item has a sentence as `error` instead of "stop_reason=refusal"; an item without a prompt gets an `error` entry instead of raising KeyError; the wait ends after 26 hours. (4) anthropic_thinking_field(False, ...) returns {'type': 'disabled'} instead of None, and anthropic_thinking_request(False, ...) for Sonnet 5.5 returns {'thinking': {'type': 'between_tools'}} instead of {}. (5) GeminiProvider also opens more than 100 connections now, while line 155 names only OpenAI-compatible providers.
- **Fix**: Add short lines for (1) to (4) and name GeminiProvider in line 155.

### DOC-19 (P3) CHANGELOG line 149 claims more than was wrong - CHANGELOG.md:149

- **Disposition**: NOT A DEFECT - release 1.1.0, with which the section compares, asked for 21,000 tokens by default and did not stream them, so the default was cut off as the line says
- **Verification**: REFUTED - The section compares with release 1.1.0 (version.py still says 1.1.0, and the next section is [1.1.0]). There the default was cut off exactly as line 149 says. I ran release 1.1.0 (commit 60c59c3, identical to exp/api/anthropic_110.py) with anthropic 0.41.0 against a server whose answer takes 2.5 s, with the 120 s limit scaled to 1 s and 3 attempts. Default settings: three requests, each with max_tokens=21000 and not streamed, then APITimeoutError. max_tokens 1000 and 21000: the same. Only an explicit 64000 was streamed: 1 request, answer returned. Source of 1.1.0: line 353-354 `if max_tokens <= 0: max_tokens = min(self.max_output_tokens, self._STREAMING_THRESHOLD_TOKENS)`, which is 21,000, and line 465 streams only above that. So the finding's premise, that streaming 'includes the default of 0', is false for the released version. It tested the last commit, where the unreleased commit 8e5a636 had already changed the default. A reader with default settings concludes the right thing. The sentence is broader than the fault only for callers who passed more than 21,000 themselves. What the first agent saw: t7_two_minutes.py with the old code and the time limit scaled down. max_tokens 0 and 64,000: streamed, 1 request, answer returned. max_tokens 21,000 and 1,000: not streamed, 3 requests, APITimeoutError. (from the review of commit b7c3563, the rewritten Claude provider)
- **Failure scenario**: "`AnthropicProvider` streams every answer; one that took longer than two minutes was cut off, repeated and billed again." A reader with default settings concludes that all long answers were billed several times. The old code already streamed when max_tokens was above 21,000, which includes the default of 0, and such answers were not cut off.
- **Fix**: Write "one with `max_tokens` up to 21,000 that took longer than two minutes was cut off, repeated and billed again".

### DOC-20 (P3) The CHANGELOG does not say that the default length of a Claude answer has changed - CHANGELOG.md:12

- **Disposition**: RESOLVED - fixed in f74def9: the section has a line about it
- **Verification**: CONFIRMED - release 1.1.0 asked for 21,000 tokens without max_tokens, and the code now asks for the maximum of the model, 128,000 on Sonnet 5. (from the review of commit b7c3563, the rewritten Claude provider)
- **Problem**: The change came with an older commit that did not touch the CHANGELOG.
- **Failure scenario**: The bill of a user who upgrades grows with the longer answers, and nothing tells why.
- **Fix**: The section has a line about it.

### DOC-21 (P3) README and docs/modules.md promise the network interfaces, which get_system_info does not return - README.md:226

- **Disposition**: RESOLVED - fixed in d4062f1: both name the external IP address
- **Verification**: CONFIRMED - by reading: return_network_info adds the external IP address and nothing else. (added by the main session while fixing)
- **Problem**: The sentence was written for a feature that was never there.
- **Failure scenario**: A reader looks for the interfaces in the answer.
- **Fix**: Both name the external IP address now.
