# Testing

Test counts and coverage percentages are deliberately not pinned in this file — they drift with
every commit and go stale silently. Run `pytest --collect-only -q` for the current count; the
codecov badges in [README.md](README.md) carry the current line coverage. Live LLM-provider
tests are gated behind `--run-live` and skip by default so CI never
spends real money.

Runtimes below were measured on one Windows developer box (2026-09-02) and are indicative only —
they scale with core count and disk speed.

## Running tests

```bash
pytest                                          # full suite
pytest tests/test_meta/                          # static meta-tests only, ~2 min
pytest tests/test_pandaslib.py -v                # one module
pytest --run-live -m live                        # live LLM smoke tests (real API calls)
pytest -m "not slow"                             # fast inner loop: drops the multi-second tests
pytest --cov=src/pyutilz --cov-report=term-missing
```

**On Windows, add `--no-cov` to every local run.** pytest-cov raises `PermissionError` when it
writes its data file here; coverage is measured in CI on `ubuntu-latest`, so the `--cov` recipe
above is the CI form. If you do need a local number, `python -m coverage run -m pytest --no-cov`
followed by `python -m coverage report` works, because it keeps coverage out of the pytest
plugin path entirely.

Coverage is uploaded to Codecov on every CI run. The CI gate is `--cov-fail-under`; the same
floor is mirrored as `fail_under` under `[tool.coverage.report]` in `pyproject.toml` so a local
`coverage report` enforces it too. Treat it as a ratchet: raise it when coverage rises, never
lower it to make a run pass.

`slow` marks the tests that spend seconds sleeping or driving real timeouts rather than doing
work -- deliberate `time.sleep` budgets, timeout-saturation loops, and child-interpreter spawns.
They stay in the default run (nothing is skipped by default); `-m "not slow"` is the documented
way to drop them while iterating. The `gpu` marker is deselected in CI (no GPU runner) and
`live` is skipped unless `--run-live` is passed.

## No test leaves this machine

`tests/conftest.py` puts a guard around every test without the mark `live`. A test that looks up or
connects to a host outside this machine fails, even when the code under test swallows the refusal.
Give the code a stub or a server on 127.0.0.1 (`tests/llm_server_support.py` and
`tests/web_site_support.py` have some), or mark the test `live` when a real server is the point of it.

Two fixtures are for tests that only happen to touch these: with `openrouter_lists_nothing` nobody asks
OpenRouter for its list of models, and with `every_byte_is_a_token` tiktoken need not download an
encoding, which it does once per machine, so the download is easy to miss.

The guard replaces functions of Python's `socket` module. libcurl, libpq and child processes open their
connections without them, so it does not see those.

## Static meta-tests

`tests/test_meta/` is a static-check suite catching package-level
drift without exercising runtime behaviour. Wired into
`.pre-commit-config.yaml`, so configuration regressions are caught before
a push. Selected entries:

| Test                                    | Polices                                                                                                                                              |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_provider_registration.py`         | Every canonical name in `llm.factory._PROVIDER_MODULES` resolves; every alias has a target; no key collisions.                                       |
| `test_module_alias_integrity.py`        | The 27-entry backward-compat module alias map imports cleanly and proxies real symbols.                                                              |
| `test_provider_contract.py`             | Every concrete LLM provider inherits from `LLMProvider`, overrides every abstract method, and signature-matches the base interface.                  |
| `test_optional_deps_isolation.py`       | `import pyutilz` succeeds with each optional-dep group masked; sub-process isolated.                                                                 |
| `test_no_top_level_side_effects.py`     | Importing pyutilz performs zero network I/O at module-load time. Sub-process socket block.                                                           |
| `test_api_stability.py`                 | Snapshots the public surface (top-level `__all__`, alias map, public symbol set with signatures, class MROs). Renames / removals fail.               |
| `test_resource_handle_safety.py`        | Every `open()` / `Popen()` / `NamedTemporaryFile()` call is context-managed.                                                                         |
| `test_encoding_consistency.py`          | Every builtin `open(...)` in production code passes `encoding=` (Windows cp1251 safety).                                                             |
| `test_provider_cache_concurrency.py`    | 20 concurrent `get_llm_provider()` callers share one instance; constructor runs exactly once.                                                        |
| `test_shared_gates_adopted.py`          | py-ci-shared gates, zero-tolerance: import cycles and import order, seed range, sentinel reads, stale citations, cache locks, swallowed failures. |
| `test_logger_lazy_formatting.py`        | Logger calls use `%`-style formatting (lazy) instead of f-strings (eager) so messages aren't formatted when level is disabled.                       |
| `test_deferred_drift.py`                | Counts every `_USER_DEFERRED_*` whitelist across the meta-test suite. Fails when a whitelist grows; refresh via `--refresh-debt-baseline`.           |
| `test_shared_checks_wired.py`           | Runs the cross-project checks py-ci-shared already ships: 1000-LOC module budget over `src/` **and** `tests/`, per-job CI `timeout-minutes`, reviewed `continue-on-error`, entry-point resolvability, markdown-link targets, git-dependency pinning, CI reachability of every `tests/` subdir. |
| `test_code_audit_tests_baseline.py`      | Points the TEST-QUALITY scanners at `tests/` itself — `nondiscriminating_test` and `source_text_assertion` included, so a test that asserts nothing, or asserts against source text instead of behaviour, fails here. Every baseline entry carries a written per-entry justification in the module docstring. |
| `test_no_module_reload.py`               | Requires every `importlib.reload()` and `sys.modules` pop or delete under `tests/` to restore the module in its own scope (shared gate), and bans unreviewed bare `sys.modules[...] = ...` writes — the three routes that split module identity or leave a stub package visible to the rest of the process. |
| `test_gate_integrity.py`                | Every blocking gate's scope narrowing carries a written reason; mypy runs through a wrapper that requires its completion line, not just exit 0; the CI coverage floor equals `[tool.coverage.report] fail_under`. |
| `test_prose_numeric_claims.py`          | Counted facts in prose (alias count, provider count, mypy source-file count) are computed, not typed. Rewording a claim's anchor is itself a failure. |
| `test_docs_inventory_parity.py`         | The core packages, the extras, the environment variables and the pytest markers in the texts are those of `pyproject.toml` and of the code; the modules, test files, paths and extras that they name exist; every guide is in the navigation of the site; every shipped module appears in some orientation doc (warn). |

Each meta-test exposes one or both whitelists at file scope:

- `_KNOWN_*` — items consumed via routes static analysis can't see; cite
  the consumer location.
- `_USER_DEFERRED_*` — items the maintainer surfaced and chose to defer
  cleanup on. Drain to zero over time.

Shared helpers (`consumer_corpus`, `public_top_level_symbols`,
`capture_signature`, `count_user_deferred_entries`, etc.) live in
`py_ci_shared.meta_test_utils` (the py-ci-shared package; moved out of `pyutilz.dev` with no re-export,
so a test that needs them runs only where py-ci-shared is installed or found through `PY_CI_SHARED_DIR`).

## Live LLM tests

Live tests (`tests/test_llm_live.py`) hit real provider APIs and cost a
fraction of a cent per run. Setup:

1. Copy `.env.example` to `.env` and fill in the keys you have, and set
   `PYUTILZ_LLM_ENV_FILE=.env`: without it no file is read, only the
   environment. Per-provider fixtures skip individually when a key is
   missing, so contributors with a subset of accounts still get partial
   coverage.
2. Run `pytest --run-live tests/test_llm_live.py`. Each test asserts
   `assert_under_budget` ($0.005 cap by default) so an accidental huge
   prompt fails the test rather than burning credits.

`.env` is gitignored; the [detect-secrets](https://github.com/Yelp/detect-secrets)
pre-commit hook blocks accidental commits of API keys to source files.

## Test layout

A new test file goes into the subfolder of the subpackage it tests: `tests/web/test_relay.py` for a module of
`src/pyutilz/web/`, `tests/performance/kernel_tuning/` for the kernel tuning. Many older files sit at the
`tests/` root as `test_<module_name>.py`; look there too before you add a test. `tests/test_meta/` holds the
static checks above, and `tests/code_audit/` the tests that tie the `code_audit` scanners of py-ci-shared to
this repository; the tests of the scanners themselves are in that repository, next to them. Helpers that
several test files share are modules named `tests/*_support.py`.

`tests/test_meta/test_shared_checks_wired.py::test_no_new_file_over_1k_loc` applies the 1000-LOC module
budget to `tests/` as well as `src/`. `_loc_over_1k_baseline.json` could list files that are allowed to be
longer; it is empty, so split a file that grows past the limit.

`_extra`/`_extra2`/`_extra3` suffixes on some files (e.g. `test_system_extra3.py`,
`test_pandaslib_extra2.py`) mark tests added later to close a specific coverage gap in the base
`test_<module>.py` file for the same module — check the base file first for existing coverage of
a function before adding a new test, regardless of which numbered file it ends up in.

Three separate "benchmark" surfaces exist, easy to confuse by name: `_benchmarks/bench_*.py`
(standalone scripts, `python -m _benchmarks.bench_*`, never run by pytest/CI — hard-coded
identity assertions comparing an old vs. new implementation) vs. `tests/test_kernel_tuning_benchmark.py`
(real, CI-collected pytest coverage for `pyutilz.performance.kernel_tuning.benchmark`) vs.
`tests/test_dev_benchmarking.py` (real, CI-collected pytest coverage for the unrelated
`pyutilz.dev.benchmarking` module). A fourth name looks like a surface and is not one: the
`pytest-benchmark` plugin is declared in `[dev]` and loads on every run (it appears in the pytest
header), but no test uses its `benchmark` fixture -- a `test_*_benchmark` name in `tests/` always
belongs to one of the three surfaces above, never to that plugin.

## Commit and push hooks

```bash
pip install pre-commit vulture yamllint uv interrogate deptry && pre-commit install
```

This installs both stages. The push hooks also need `host_gate_lock`, once per machine; the setup
instructions in `CONTRIBUTING.md` show how.

A push runs the meta-test suite — measured at ~2 min on the reference box
(2026-09-02), not the seconds-scale cost the name suggests. For tight inner-loop work, a
`manual`-stage variant skips the two sub-process-spawning tests
(`test_optional_deps_isolation.py`, `test_no_top_level_side_effects.py`) and roughly halves that,
to ~1 min:

```bash
pre-commit run --hook-stage=manual pyutilz-meta-tests-static-only
```

If a full meta-test run is too slow for your loop, run that manual variant while iterating and
let the blocking push hook do the full pass — `--no-verify` skips every
other gate too (Black, ruff, bandit, vulture, deptry) and is not the cheaper option it looks like.

## Local pip-audit on Windows

`pip-audit --desc` (the default text formatter) crashes with `UnicodeEncodeError`
on a Windows console using the cp1251 codepage -- some CVE descriptions contain
Unicode arrows the console can't encode. The `pip-audit` workflow runs it on Linux, where this does
not happen. To run it locally, write JSON instead of printing text:

```bash
pip-audit --desc -f json -o pip-audit-report.json
```
