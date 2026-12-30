"""PT-3 — meta-test: every non-trivial production module under
``src/pyutilz/`` should have at least one corresponding test file in
``tests/``.

Catches the failure mode where a new module is added to the package
without a test file. The audit is intentionally NAME-based — matching
``pyutilz/<sub>/<module>.py`` against any of:

  - ``tests/test_<module>.py``                (the convention pyutilz uses)
  - ``tests/test_<module>_extra.py``          (split-out coverage tests)
  - ``tests/test_<module>_extra2.py``         (further splits)
  - ``tests/<sub>/test_<module>.py``          (sub-package tests, future-proof)
  - ``tests/test_<sub>_<module>.py``          (collapsed-prefix variant)
  - ``tests/test_<sub>.py``                   (ONLY for the sub-package's
                                               namesake module, e.g.
                                               ``system/system.py``)
  - ``tests/test_<alias>.py``                 (where alias is in
                                               ``_MODULE_ALIASES``)

Modules under ``__init__.py`` / ``version.py`` / ``_<name>.py`` (private
helpers) are exempt — those don't need standalone tests.

The reverse direction (test_X.py with no corresponding source) is also
surfaced as a separate test, with a smaller alarm bell — sometimes
tests are intentionally cross-cutting (``test_serialization.py`` covers
``core/serialization.py``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pyutilz
from py_ci_shared.meta_test_utils import enumerate_test_files

PYUTILZ_DIR = Path(pyutilz.__file__).resolve().parent
REPO_ROOT = PYUTILZ_DIR.parent.parent  # src/pyutilz/ → repo root
TESTS_DIR = REPO_ROOT / "tests"

# Modules that don't need a dedicated test file. Cite reason.
# A key is either a bare module stem (exempts every module with that name) or a
# path relative to ``src/pyutilz/`` (exempts exactly that one module) -- use the
# path form whenever the stem is generic enough to collide, e.g. ``base``.
_TEST_EXEMPT_MODULES: dict[str, str] = {
    # Sub-package boundary modules are pure namespaces; behaviour lives
    # in the modules under them.
    # LLM provider modules are covered jointly by tests/test_llm_providers.py
    # which exercises every provider through a shared parametrize matrix.
    # Modules covered jointly by ``tests/test_smoke_untested_modules.py``
    # (parametrized smoke suite). Each will graduate to a dedicated
    # test file when behavioural coverage is added.
    # dev/code_audit was split from a single >1000-LOC module into a
    # subpackage; the tests were split the same way, into the
    # tests/code_audit/ package of one test_<family>.py per scanner
    # family. The positive+negative-case-per-scanner discipline these
    # exemptions rest on is no longer prose: it is enforced for every
    # registered scanner by
    # tests/test_meta/test_scanner_positive_and_negative_cases.py.
    # database/db was split from a single >1000-LOC module into a subpackage;
    # the pure/stateless helper submodules are exercised jointly by
    # tests/test_db_extra.py (facade re-export sensor + helper behaviour) and
    # tests/test_smoke_untested_modules.py (via the ``db`` facade).
    # data/pandaslib was split from a single >1000-LOC module into a subpackage;
    # every submodule is exercised jointly through the ``pandaslib`` facade by
    # tests/test_pandaslib.py (+ test_pandaslib_extra.py / test_pandaslib_extra2.py).
    # performance/kernel_tuning/cache was split from a single >1000-LOC module
    # into a subpackage; every submodule is exercised jointly through the
    # ``cache`` facade by tests/performance/kernel_tuning/* (test_cache.py,
    # test_cache_concurrency.py, test_cache_facade.py re-export sensor).
    # text/strings was split from a single >1000-LOC module into a subpackage;
    # every submodule is exercised jointly through the ``strings`` facade by
    # tests/test_strings*.py.
    # Path-keyed exemptions: modules that used to satisfy the gate only through
    # the (now removed) bare ``test_<sub>`` fallback -- ``tests/test_system.py`` /
    # ``tests/test_web.py`` waved through EVERY module under system/ and web/.
    # Each is really covered by the cited file(s), verified by word-boundary
    # references to the module's own public names.
    "performance/kernel_tuning/residency.py": "covered by tests/performance/kernel_tuning/test_residency_scenarios.py, which imports array_location, normalize_scenarios, operands_residency and scenario_suffix from this module",
}

# Test files (by stem — no .py) that don't have a 1:1 source counterpart
# but cover a real concern. Reverse-direction whitelist.
_TEST_FILES_WITHOUT_SOURCE: dict[str, str] = {
    "test_option_effects": "every option of the listed functions has an effect; cross-cutting",
    "test_second_implementations": "pairs of implementations over several modules, compared on input that tells them apart",
    "test_unlocked_reads": "meta-test over src for reads that a lock has to cover",
    "test_audit_20261015_silent_io_ops": "regressions of silent failures in data.pandaslib file input and output",
    "test_audit_20261015_sql": "Regression tests for audit finding X-08: alternate values in the insert builder are bound, not spliced",
    "test_audit_20261015_web_security": "Regression tests for the 2026-10-15 audit security/resource findings (X-01, X-02, R-05, X-06, X-12,",
    "test_ci_extras_alone": "scripts/ci_extras_alone.py: a module that needs a package of another extra is found, although it works where",
    "test_ci_publish_badge": "scripts/ci_publish_badge.py: the badge of one matrix reaches the branch even when the other matrix has just",
    "test_ci_tool_variables": "A variable that a tool's configuration reads is set in every CI job that runs the tool",
    "test_ci_workflows": "The workflows, the hooks and the metadata of the package agree where they repeat each other",
    "test_cli_audit_20260721_regressions": "The CLI test split out of test_audit_20260721_regressions.py: the CLI stays in pyutilz, the rest of that file",
    "test_facade_and_exception_root_integrity": "Meta-test: package facades and exception hierarchies stay consistent with what ships",
    "test_exported_exceptions_are_raised": "Meta-test: an exported exception class is raised somewhere in the package",
    "test_feature_values": "Values of the features that ``pyutilz.data.polarslib`` builds: the same numbers give the same features in",
    "test_generated_sql_property": "Property test: every SQL string the query builders can emit is parsed and checked, offline",
    "test_gpu_conditions_without_gputil": "Without GPUtil, neither a requested GPU nor its free RAM can be verified, so the check refuses them",
    "test_gpu_occupancy": "`occupancy_aware_block_size` must maximise resident threads from stated device limits, not guess",
    "test_gpu_probe_and_width": "A failed GPU probe is repeated, the current device stays selected, and block widths respect the limits",
    "test_gpu_timing_synchronize": "Meta-test: no wall-clock measurement in pyutilz times GPU work without synchronizing the device",
    "test_hook_setup": "The hooks, the tools they start and MANIFEST.in agree with what they describe",
    "test_io_ops_files": "What ``pyutilz.data.pandaslib.io_ops`` does to the files on disk: which ones it merges and in what order,",
    "test_io_ops_survivors": "Resave-decision pins for data.pandaslib.io_ops._optimize_and_maybe_resave (mutation survivors, first group)",
    "test_llm_no_artificial_output_cap": "No LLM call may carry a numeric output cap we chose. The ratchet itself lives in py_ci_shared.llm_output_caps",
    "test_message_images": "One table of images for every way to send them: as a chat message, as an Anthropic block, as a Gemini part,",
    "test_no_import_time_env_mutation": "Neither a test module nor the library must write ``os.environ`` at import time",
    "test_no_nonempty_only_asserts": "A test whose only assertion says that a result is not empty passes whatever the result holds",
    "test_per_call_state_on_shared_instance_warn": "Meta-test (WARN-ONLY): per-call state stored on a shared provider instance",
    "test_per_loop_clients": "An async HTTP or SDK client belongs to the event loop that opened its connections, so nothing may keep one",
    "test_printed_advice_coverage_meta": "meta-test that every advice the package prints has a test",
    "test_pyutilz_bound_audit_20260903_scanner_fixes_a_l": "The tests split out of test_audit_20260903_scanner_fixes_a_l.py that touch pyutilz-only code",
    "test_reexport_package_idiom": "One idiom for a re-export package's submodule reaching back into its own package",
    "test_shared_gates_no_debt": "Shared gates that hold with no baseline: what they report is fixed, or the line says why it is right",
    "test_shared_pin_covers_what_we_import": "Meta-test: py-ci-shared is pinned to one full commit SHA everywhere, and that commit carries every module",
    "test_typing_lint_hygiene_audit_20260903_meta": "meta-tests over the lint and typing configuration",
    "test_web": "Test suite for web.py",
    "test_web_concurrency": "Regression test for module-level scraping-state races in pyutilz.web.web",
    "test_web_extra": "Extended tests for pyutilz/web/web.py — covers uncovered lines with mocked network calls",
    "test_web_extra_part2": "Continuation of test_web_extra: split out to keep each test module under the 1k-LOC gate",
    "test_web_package": "``pyutilz.web`` and ``pyutilz.web.web`` show one and the same scraping state: what is set through one of them",
    "test_similarity_coverage": "second part of test_similarity (the coverage gate and text forms), split by size",
    "test_core_only_install": "every module of the package imported with no extra installed; cross-cutting",
    "test_core_values_and_pickles": "regressions over several core modules (values, named tuples, keys of lists, pickle sources); no single production module",
    "test_dev_logged_partial": "regression for dev.logginglib.logged around a callable without __name__",
    "test_llm_clients_inventory": "meta-test that every HTTP client module of pyutilz.llm is in the shared client table; cross-cutting",
    "test_llm_exports": "the names every subpackage promises against the names it lists; cross-cutting",
    "test_auto_refactor_script": "covers scripts/auto_refactor.py, which is not a module of the package",
    "test_shared_gates_adopted_hygiene": "cross-cutting: py-ci-shared source, test and CI-wiring gates wired at the 2026-11-04 pin, each over src/pyutilz or tests/",
    "test_shared_gates_adopted_more": "cross-cutting: the 2026-11-04 round of py-ci-shared gates over src/pyutilz or tests/ (one advisory-only)",
    "test_pyutilz_bound_redundant_test_fit": "cross-cutting: the py-ci-shared redundant-test-fit gate run against this repo's own test suite",
    "test_mutation_teeth": "cross-cutting meta-test: mutation teeth over the production lines a commit changed, via the py-ci-shared harness",
    "test_audit_20261015_runtime": "cross-cutting regression tests for the 2026-10-15 audit findings C-01, C-02, C-03, C-07, C-08, C-09, R-01, R-02, R-03, S-10, X-07, X-18, P-05 over the database, config, cache and resilience modules",
    "test_printed_advice_messages": "cross-cutting: the refusal messages that advise a keyword (load_file, _alternate_values_clause, build_upsert_query, _normalise_encryption), each pinned by the printed-advice gate",
    "test_audit_20261015_unassigned": "regression tests for the 2026-10-15 audit findings C-04 (system.parallel mmap unlink) and R-04 (pandaslib benchmark temp folder)",
    "test_pricing_tiers_20261003": "cross-cutting: pyutilz.llm._pricing (cache-write rates, long-context tiers) through the xAI, Gemini, OpenAI, Anthropic, DeepSeek and OpenRouter providers",
    "test_providers_live_20261003": "cross-cutting regression tests from the 2026-10-03 live verification of the PROV-* fixes, replaying recorded responses through five providers",
    "test_general_audit_20260926": "cross-cutting regression tests for audits/implemented/2026-09-26/50_general.md (GEN-1..15) over nine modules; one class per finding",
    "test_shared_gates_adopted": "meta-test running py_ci_shared gates over src/ and tests/ -- no single production module to pair with",
    "test_mypy_gate_floor": "meta-test over .pre-commit-config.yaml and mypy-full.yml -- the mypy_gate floor tracks the source-file count; no production module to pair with",
    "test_audit_rounds_countable": "meta-test over audits/ -- every finding has a disposition and rounds are filed by state, via py_ci_shared.audit_round_format; no production module to pair with",
    "test_gate_integrity": "meta-test over .pre-commit-config.yaml / .github/workflows / pyproject.toml -- no production module to pair with",
    "test_optional_dep_preconditions": "meta-test over the TEST suite itself -- pins that a test states the optional extra it needs; no production module to pair with",
    "test_markers_registered": "meta-test over the TEST suite and pyproject -- every pytest marker used is registered, via py_ci_shared.pytest_markers; no production module to pair with",
    "test_llm_factory": "covers pyutilz.llm.factory",
    "test_llm_base": "covers pyutilz.llm.base",
    "test_llm_providers": "cross-cutting — covers ALL provider modules together",
    "test_llm_retry": "covers pyutilz.llm._retry (private module)",
    "test_llm_live": "live LLM-provider smoke tests (opt-in via --run-live, cross-cutting)",
    "test_sibling_api_parity": "cross-cutting — covers pyutilz.data.pandaslib and pyutilz.data.polarslib API/mutation-contract parity together",
    "test_retry_predicate_matches_sdk_hierarchy": "cross-cutting — covers retry predicates in llm.anthropic_provider/gemini_provider and database.redislib together",
    "test_hardware_detection": "covers pyutilz.system.hardware_monitor",
    "test_proxy": "covers pyutilz.web.proxy/* sub-package",
    "test_dev_fixes_regression": "cross-cutting — regression tests spanning dev/logginglib, dev/notebook_init, system/monitoring, system/hardware_monitor, system/distributed",
    "test_llm_provider_audit_fixes": "cross-cutting — regression tests for the llm-providers quality audit (spans anthropic/gemini/openai-compat/claude-code provider modules)",
    "test_strings_facade": "sensor test for the text/strings subpackage split (facade re-export identity)",
    "test_core_audit_fixes": "cross-cutting - 2026-09-02 audit regression tests spanning core/pythonlib, core/serialization, core/matrix",
    "test_dev_audit_fixes": "cross-cutting - 2026-09-02 audit regression tests spanning dev/logginglib and dev/benchmarking",
    "test_system_audit_fixes": "cross-cutting - 2026-09-02 audit regression tests spanning system/config, system/parallel, system/resilience, system/distributed, system/single_flight_cache, system/hardware_monitor, system/scheduling/prefect",
    "test_data_domain_extra": "cross-cutting — 2026-07-21 audit regression tests spanning data/polarslib, data/pandaslib, data/numpylib, data/numbalib, stats/normality",
    "test_database_extra2": "cross-cutting — 2026-07-21 audit regression tests spanning database/db/sql_helpers, database/db/upsert, database/db/sqlite, database/redislib",
    "test_llm_domain_extra": "cross-cutting — 2026-07-21 audit regression tests spanning llm/gemini_provider, llm/anthropic_provider, llm/openai_provider, llm/base, llm/token_counter",
    "test_system_domain_extra": "cross-cutting — 2026-07-21 audit regression tests spanning system/parallel, system/system/fsutils, system/system/misc, system/config, performance/kernel_tuning/benchmark",
    # system.py was split into the system/system/ subpackage; test_system*.py cover it jointly.
    "test_system": "covers pyutilz.system.system/* sub-package",
    "test_system_extra": "covers pyutilz.system.system/* sub-package",
    "test_system_extra2": "covers pyutilz.system.system/* sub-package",
    "test_system_extra3": "covers pyutilz.system.system/* sub-package",
    "test_architecture_audit_20260902": "cross-cutting - architecture-audit regression tests spanning the package facade, llm/database/web exception hierarchies, core/openai relocation, text/strings star-export and dev/code_audit registry encapsulation",
    "test_architecture_audit_20260903": "cross-cutting - 2026-09-03 architecture-audit regression tests spanning subpackage attribute resolution, domain exception roots, provider pricing tuples and the code_audit test-file predicate",
    "test_similarity_kernel_twin_parity": "cross-cutting - pins the sequential/prange numba twins in text/similarity/_numba_kernels against each other",
    "test_similarity_coverage_gate_batch_kernel": "covers the batched with-matches kernel path in pyutilz.text.similarity",
    "test_performance_audit_20260902": "cross-cutting - performance-audit regression tests",
    "test_security_audit_20260902": "cross-cutting - security-audit regression tests",
    "test_security_audit_20260903": "cross-cutting - 2026-09-03 security-audit regression tests spanning web/browser, web/web/fetching and dev/logginglib",
    # Meta-tests test infrastructure, not a single source module.
    "test_provider_registration": "meta-test (PT-1)",
    "test_module_alias_integrity": "meta-test (PT-2)",
    "test_test_source_parity": "meta-test (PT-3) — this file",
    "test_api_stability": "meta-test (PT-6)",
    "test_lazy_import_safety": "meta-test (PT-7)",
    "test_optional_deps_isolation": "meta-test (PT-8)",
    "test_no_top_level_side_effects": "meta-test (PT-9)",
    "test_deferred_drift": "meta-test (A2) — drift tracker for deferred lists",
    "test_provider_contract": "meta-test (D1) — provider interface contract",
    "test_encoding_consistency": "meta-test (D2) — open() encoding kwargs",
    "test_provider_cache_concurrency": "meta-test (D3) — thread safety",
    "test_public_docstrings": "meta-test (E1) — docstring coverage snapshot",
    "test_public_annotations": "meta-test (E2) — type annotation snapshot",
    "test_version_consistency": "meta-test (E3) — version source-of-truth parity",
    "test_meta_meta": "meta-test (F1+F2+F3) — meta-tests on meta-tests",
    "test_logger_lazy_formatting": "meta-test (H1) — eager-format logger.debug/info",
    "test_resource_handle_safety": "meta-test (H2) — open/Popen outside with-block",
    "test_unused_parameter_baseline": "meta-test - ruff ARG001/ARG002 snapshot; the rule is ruff's, not one source module's",
    "test_smoke_untested_modules": "smoke suite — covers 8 untested modules under one parametrize",
    "test_llm_account_credits": "cross-cutting — covers OpenRouter check_account_limits across providers",
    "test_llm_supports_json_mode": "cross-cutting — pins supports_json_mode() across all providers",
    "test_publish_workflow_version_check": "CI-process test — covers .github/workflows/publish.yml's tag-vs-version check, not a source module",
    "test_verbose_param_consistency": "cross-cutting — pins `verbose: bool` annotation across pandaslib.dtypes/frames and polarslib's truthiness-only verbose family",
    "test_no_module_reload": "meta-test — requires a restore for every reload or sys.modules drop in tests and bans unreviewed sys.modules writes (module-identity-corruption guard)",
    "test_cache_bounded_or_invalidatable": "meta-test — flags unbounded/TTL-less @lru_cache functions across the whole src tree",
    "test_dict_cache_has_eviction": "meta-test — flags unbounded module-level dict/OrderedDict caches across the whole src tree",
    "test_exception_logging_preserves_traceback": "meta-test — flags logger.exception() calls outside an active except handler across the whole src tree",
    "test_thread_daemon_or_lifecycle_managed": "meta-test — flags non-daemon, unjoined, unmanaged threading.Thread() creations across the whole src tree",
    "test_lock_discipline_consistency": "meta-test — flags globals/self.attrs assigned both under and outside their own lock, across the whole src tree",
    "test_resource_reassignment_without_close": "meta-test — flags resource-holding globals/self.attrs reassigned without closing the previous value, across the whole src tree",
    "test_consistent_param_naming_per_annotated_type": "meta-test — flags a concrete annotated type spelled with different first-param names within one module",
    "test_naming_convention_consistency": "meta-test — flags non-snake_case public functions mixed into an otherwise snake_case module",
    "test_deprecation_warnings_present": "meta-test — flags docstring-only deprecation notices with no warnings.warn() call",
    "test_docs_inventory_parity": "meta-test over the documented inventories (extras descriptions, README tables, audit index) against their sources of truth; no production module to pair with",
    "test_resource_release_gate": "py-ci-shared resource-release gate applied to three reviewed modules; cross-cutting by design",
    "test_shared_checks_wired": "consumption point of the cross-project py-ci-shared checks plus this repository's allowlists; no single production module",
    "test_uncached_constant_cost_probe": "meta-test over the whole src/pyutilz tree for constant-cost work repeated on every call; cross-cutting",
    "test_uncalled_functions_gate": "meta-test over the whole src/pyutilz tree and its uncalled-functions classification file; cross-cutting",
}

# Source modules surfaced by the forward-direction audit but explicitly
# deferred — maintainer is aware, will add tests later. Drain over time.
# All 8 modules surfaced 2026-04-28 are now covered by the smoke
# suite at ``tests/test_smoke_untested_modules.py`` (parametrized
# import-and-public-surface check). Each will graduate to a dedicated
# ``test_X.py`` over time when behavioural coverage is added.
_USER_DEFERRED_MODULES: dict[str, str] = {}


def _production_modules() -> list[Path]:
    """Every .py under src/pyutilz/ excluding __init__.py / __pycache__ /
    private modules / .old backups."""
    out: list[Path] = []
    for py in PYUTILZ_DIR.rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        if py.name in {"__init__.py", "__main__.py"}:
            continue
        if py.name.startswith("_"):
            continue  # Private modules don't need standalone tests.
        if py.suffix != ".py":
            continue
        if py.name.endswith(".py.old"):
            continue
        out.append(py)
    return out


def _test_basenames() -> set[str]:
    """All test_*.py basenames in the tests/ tree (recursive)."""
    return enumerate_test_files(TESTS_DIR)


def _candidate_test_names(source: Path) -> list[str]:
    """All plausible test-file names that could test ``source``."""
    name = source.stem
    rel = source.relative_to(PYUTILZ_DIR)
    parts = rel.parts
    sub = parts[0] if len(parts) > 1 else None

    cands = [
        f"test_{name}",
        f"test_{name}_extra",
        f"test_{name}_extra2",
    ]
    if sub:
        cands.append(f"test_{sub}_{name}")
        # ``tests/test_<sub>.py`` only counts for the module that IS the
        # sub-package's namesake (e.g. system/system.py <- test_system.py).
        # Accepting it for every module under the sub-package waved through
        # any module whose own name appeared nowhere in tests/ -- that is how
        # system/psutil_compat.py stayed wholly untested behind test_system.py.
        if name == sub:
            cands.append(f"test_{sub}")

    # Aliases — if this module is exposed via _MODULE_ALIASES, the test
    # may be named after the alias instead of the canonical path.
    for alias, real_path in pyutilz._MODULE_ALIASES.items():
        if real_path.endswith(f".{name}"):
            cands.append(f"test_{alias}")
    return cands


def _is_moved_alias(source: Path) -> bool:
    """A module whose whole job is to alias a module that moved to py-ci-shared (its text says so)."""
    return "now lives in py_ci_shared." in source.read_text(encoding="utf-8")[:300]


def test_every_production_module_has_a_test_file():
    test_names = _test_basenames()
    if not test_names:
        pytest.skip("no test files found — repo layout broken?")

    untested: list[str] = []
    audited = 0
    for source in _production_modules():
        rel = source.relative_to(PYUTILZ_DIR).as_posix()
        if source.stem in _TEST_EXEMPT_MODULES or rel in _TEST_EXEMPT_MODULES:
            continue
        if _is_moved_alias(source):
            continue  # its code and its tests live in py-ci-shared; this file only aliases the old path
        if rel in _USER_DEFERRED_MODULES:
            continue
        audited += 1
        cands = _candidate_test_names(source)
        if any(c in test_names for c in cands):
            continue
        untested.append(f"{rel} (candidates: {', '.join(cands[:4])})")

    assert audited > 10, f"only {audited} modules audited — discovery broken?"
    if untested:
        pytest.fail(
            f"{len(untested)} production module(s) without a corresponding "
            f"test file. Either add ``tests/test_<name>.py``, OR document "
            f"the exemption in _TEST_EXEMPT_MODULES with reasoning:\n  " + "\n  ".join(untested)
        )


def _names_a_module(stem: str) -> bool:
    """True when the test file ``stem`` is named after a module, a package or an alias: the whole name, or a part of four letters or more that
    equals a part of such a name. A test may be named for a private module (``_retry`` -> ``test_retry``)."""
    private = [py for py in PYUTILZ_DIR.rglob("*.py") if py.name.startswith("_") and py.name != "__init__.py" and "__pycache__" not in py.parts]
    modules = {p.stem.lstrip("_") for p in [*_production_modules(), *private]}
    packages = {p.name for p in PYUTILZ_DIR.rglob("*") if p.is_dir() and p.name != "__pycache__"}
    aliases = set(pyutilz._MODULE_ALIASES)
    words = {word for name in modules | packages | aliases for word in name.strip("_").split("_") if len(word) >= 4}
    name = stem[len("test_") :]
    for suffix in ("_extra2", "_extra"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name in modules or name in aliases or any(len(part) >= 4 and part in words for part in name.split("_"))


@pytest.mark.parametrize("stem", ["test_no_such_thing", "test_old_thing", "test_is_gone", "test_a_thing_removed_long_ago"])
def test_an_invented_name_has_no_target(stem: str):
    assert not _names_a_module(stem)


def test_every_test_file_has_a_target():
    """Reverse direction — flag test files whose name doesn't correspond
    to a real production module. Looser test (warning-only at present —
    intentional, covered cases are real)."""
    stale = sorted(set(_TEST_FILES_WITHOUT_SOURCE) - _test_basenames())
    assert not stale, f"_TEST_FILES_WITHOUT_SOURCE lists test files that do not exist: {stale}"
    orphan = [f"tests/{stem}.py" for stem in sorted(_test_basenames()) if stem.startswith("test_") and stem not in _TEST_FILES_WITHOUT_SOURCE and not _names_a_module(stem)]

    if orphan:
        pytest.fail(
            f"{len(orphan)} test file(s) without an apparent target module "
            f"(or alias). Either add the target, OR document the cross-"
            f"cutting test in _TEST_FILES_WITHOUT_SOURCE:\n  " + "\n  ".join(orphan)
        )
