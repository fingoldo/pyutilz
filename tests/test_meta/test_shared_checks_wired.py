"""Wire the cross-project checks py-ci-shared already ships but pyutilz never ran.

Every rule below is implemented and unit-tested in ``py_ci_shared``; this module is
purely the consumption point plus this repo's own allowlists. Keeping them in one
file makes the "which shared checks does this repo actually run?" question answerable
by reading a single import block, which is the gap that let seven maintained,
directly-applicable checks sit unused while findings they cover kept landing.

Runtime: file reads plus one TOML parse, well under a second in total. No network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import py_ci_shared  # conftest ignores this module on python 3.8 only; elsewhere a missing install must fail  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
PYPROJECT = REPO_ROOT / "pyproject.toml"

# The four prose files the repo actually maintains. mkdocs' own ``docs/`` tree is
# deliberately out of scope for the link check: mkdocs resolves relative links against
# the built site, not the repo root, so a valid mkdocs link can look dead to a
# filesystem-relative resolver.
PROSE_FILES = ("README.md", "CONTRIBUTING.md", "TESTING.md", "CHANGELOG.md")

# ``ci-required`` is a pure aggregation job over ``needs`` results; it runs one bash
# comparison and nothing else. It is NOT exempt from the timeout rule -- it carries its
# own ``timeout-minutes`` -- and this set is deliberately empty so that any future job
# without one has to be justified here rather than silently inheriting the 6-hour
# platform default.
_JOBS_EXEMPT_FROM_TIMEOUT: frozenset[str] = frozenset()

# A ``continue-on-error`` job or step must be named here with the reason it may never block. The three below are
# the matrix and floor jobs, which report and do not gate: the CVE audit runs over the installed environment because
# pyutilz has no lock file; the floors job measures how many declared floors are optimistic before it can gate;
# pydoclint reports 86 open docstring findings that are to be fixed in the code, not added to a baseline.
_REVIEWED_ADVISORY_STEPS: set[str] = {
    "known CVEs in the locked graph (advisory)",  # dep-floors.yml: pip-audit over the graph resolved from pyproject (no lock file).
    "install + smoke at declared floors",  # dep-floors.yml: lowest-direct resolution, measures optimistic floors before it can gate.
}

# py-ci-shared stays OUT of [project] metadata (a git+https direct reference makes the distribution unpublishable on
# PyPI), so the pyproject assertion below allows no exemption and a git URL reappearing there fails immediately.

# ``tests/test_meta`` and the three domain subdirs are all reached by ci.yml's pathless
# ``pytest -m "not gpu" ...`` run, which collects from rootdir. Nothing is intentionally
# excluded from CI here.
_INTENTIONALLY_UNREACHED_TEST_DIRS: set[str] = set()


def _production_py_files() -> list[Path]:
    """Every shipped module: ``src/`` only, so tests/benchmarks/scripts are out of scope."""
    return sorted((REPO_ROOT / "src").rglob("*.py"))


def _test_py_files() -> list[Path]:
    """Every test module. The module-size rule is about what a human can hold in their head
    while editing, which does not stop at the ``src/`` boundary: ``tests/test_code_audit.py``
    reached 11306 lines while the production side of the same feature was being deliberately
    split into one module per scanner under ``src/py_ci_shared/code_audit/`` to respect it."""
    return sorted((REPO_ROOT / "tests").rglob("*.py"))


def test_no_new_file_over_1k_loc():
    """CLAUDE.md's module-size rule, enforced instead of remembered.

    ``src/`` and ``tests/`` share one budget and one baseline. The baseline grandfathers the
    four test files already over 1000 lines at their measured size -- reviewed individually,
    each is a flat list of independent test functions with no cheap seam, unlike the scanner
    suite -- so none of them may grow, and no NEW oversized file may appear on either side.

    The captured sizes were re-taken at the END of the 2026-09-03 test-quality wave: three of the
    four grew while that wave was in flight, entirely from adding the missing assertion to tests
    that already existed (the F01 drain), not from new bulk. Growth from here needs a split, not
    another refresh.
    """
    from py_ci_shared.loc_budget import assert_no_new_oversized_file

    assert_no_new_oversized_file(
        files=_production_py_files() + _test_py_files(),
        root=REPO_ROOT,
        baseline_path=Path(__file__).resolve().parent / "_loc_over_1k_baseline.json",
        growth_slack=0,
    )


@pytest.mark.parametrize("workflow_name", sorted(p.name for p in WORKFLOWS_DIR.glob("*.yml")))
def test_every_workflow_job_declares_a_timeout(workflow_name: str):
    """A job with no ``timeout-minutes`` inherits GitHub's 6-hour default."""
    from py_ci_shared.ci_workflow_timeout_gate import assert_all_jobs_have_timeout

    assert_all_jobs_have_timeout(WORKFLOWS_DIR / workflow_name, exempt_jobs=_JOBS_EXEMPT_FROM_TIMEOUT)


@pytest.mark.parametrize("workflow_name", sorted(p.name for p in WORKFLOWS_DIR.glob("*.yml")))
def test_no_undeclared_continue_on_error(workflow_name: str):
    """``continue-on-error: true`` turns a blocking gate into a green no-op."""
    from py_ci_shared.ci_workflow_gate import assert_continue_on_error_is_reviewed

    assert_continue_on_error_is_reviewed(WORKFLOWS_DIR / workflow_name, reviewed_advisory_steps=_REVIEWED_ADVISORY_STEPS)


def test_declared_entry_points_resolve():
    """Every console script / entry point imports and exposes its named attribute.

    pyutilz is a library and declares none today (min_entries=0); the check still resolves any that are added.
    """
    from py_ci_shared.entry_points_resolvable import assert_all_entry_points_resolvable

    assert_all_entry_points_resolvable(PYPROJECT, min_entries=0)


def test_no_phantom_markdown_links():
    """Every markdown link in the maintained prose files resolves to a real file."""
    from py_ci_shared.phantom_markdown_links import assert_no_phantom_markdown_links

    assert_no_phantom_markdown_links(md_files=[REPO_ROOT / name for name in PROSE_FILES], repo_root=REPO_ROOT)


def test_pyproject_declares_no_git_dependency_at_all():
    """A git+https direct reference anywhere in [project] makes the sdist/wheel
    unpublishable on PyPI, which is why py-ci-shared lives in requirements-dev.txt
    instead. Allowing no exemption here means a git URL reappearing in project
    metadata fails on the commit that introduces it."""
    from py_ci_shared.git_dependency_pins import assert_all_git_dependencies_pinned

    assert_all_git_dependencies_pinned(PYPROJECT)


def test_dev_requirements_git_dependencies_are_pinned_or_first_party():
    """Every git dependency in requirements-dev.txt, first-party included, carries a full commit SHA."""
    from py_ci_shared.git_dependency_pins import assert_all_git_dependencies_pinned

    # First-party upstreams are pinned too (no exemption): every py-ci-shared ref is held to one SHA by the pin test.
    assert_all_git_dependencies_pinned(REPO_ROOT / "requirements-dev.txt")


def test_every_test_subdir_is_reachable_from_ci():
    """A new tests/<subdir> that no CI job collects gates nothing."""
    from py_ci_shared.ci_test_dir_reachability import assert_every_test_subdir_reachable

    assert_every_test_subdir_reachable(
        repo_root=REPO_ROOT,
        workflows_dir=WORKFLOWS_DIR,
        intentionally_unreached=_INTENTIONALLY_UNREACHED_TEST_DIRS,
    )


# ── 2026-09-07: seven more shared checks, measured on this tree before wiring ──────────────
#
# Five reported nothing and are wired bare. Two reported, and what they reported is recorded
# below rather than hidden behind an allowlist with no reason.


def test_no_latched_availability_flags():
    """An optional dependency's availability must not be decided once and cached forever.

    A module-level `HAS_X = _probe()` latches whatever was true at import time, so a dependency
    that arrives (or a device that appears) later in the process is invisible until a restart --
    and the symptom is a silent fallback path, not an error.
    """
    from py_ci_shared.latched_availability_flags import assert_no_latched_availability_flags

    assert_no_latched_availability_flags([REPO_ROOT / "src"])


def test_no_epsilon_padded_power_denominators():
    """`x / (y + eps)` inside a power changes the result rather than guarding it.

    The padding is added to stop a division by zero and silently shifts every non-zero case too,
    which in an exponent compounds. Nothing here does it today; this keeps it that way.
    """
    from py_ci_shared.epsilon_padded_denominators import assert_no_epsilon_padded_power_denominators

    assert_no_epsilon_padded_power_denominators([REPO_ROOT / "src"])


def test_no_hash_fed_by_a_full_array_copy():
    """`h.update(a.tobytes())` allocates a second copy of the array purely to feed the hash.

    disk_cache is the reason this is gated here rather than left to review: it is the cache-KEY
    computation, so the copy is paid on every lookup including the hits, on arrays this library is
    pointed at in the tens of gigabytes. The eleven sites it had were rewritten to feed the buffer
    (`_buffer`), with every digest pinned unchanged in
    tests/test_disk_cache_digests_are_a_compatibility_contract.py.
    """
    from py_ci_shared.hash_fed_by_array_copy import assert_no_hash_fed_by_array_copy

    assert_no_hash_fed_by_array_copy([REPO_ROOT / "src"])


def test_no_stale_todos():
    """A TODO older than 30 days is a decision nobody made, wearing the clothes of one that was."""
    import os
    import shutil
    import subprocess

    from py_ci_shared.stale_comment_age import assert_no_stale_todos

    # ci.yml clones full history on the ubuntu 3.11 leg only (it runs on every push) and sets this variable on
    # the shallow legs. The skip needs BOTH the variable and a genuinely shallow clone, so a full clone, or a
    # local shallow clone without the opt-in, still fails loudly in py_ci_shared rather than passing vacuously.
    if os.environ.get("PYUTILZ_CI_SHALLOW_CLONE") == "1":
        shallow = subprocess.run(
            [shutil.which("git") or "git", "rev-parse", "--is-shallow-repository"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        ).stdout.strip()
        if shallow == "true":
            pytest.skip("shallow CI clone; the stale-TODO age check runs on ci.yml's full-history ubuntu 3.11 leg")

    assert_no_stale_todos(REPO_ROOT, ["src"])


def test_no_tracked_generated_files():
    """A committed `__pycache__` or `.pyc` shadows the source it was built from."""
    from py_ci_shared.repo_hygiene import find_tracked_generated_files

    tracked = find_tracked_generated_files(REPO_ROOT)
    assert tracked == [], f"generated files are tracked: {tracked}"


# Two optional numbers are tested for truth rather than for None, and both are deliberate.
# Listed verbatim with the reason rather than left out of the check: the point of a baseline is that
# a THIRD one has to be argued for here instead of appearing silently. Entries carry repo-relative paths.
#
#   connection.py  `itersize`  -- psycopg2 rejects a named-cursor itersize of 0, so 0 and None both
#                                 correctly mean "leave the driver default alone".
#   basics.py      `base`      -- the base64 variant (16/32/64). The docstring states that a falsy
#                                 base returns the hex digest, so 0 is the documented "off" value.
#
# Six were reported when this first ran. Three were redundant double-guards whose inner
# `> 0` already excluded zero, so the outer truthiness test decided nothing and only made the intent
# read wrong; those are simplified in the source. The sixth, `group_by_provider` in _health.py, says
# there itself what None and 0 mean.
_TRUTHINESS_BASELINE = (
    "src/pyutilz/database/db/connection.py: `itersize` is an optional number tested for TRUTH; 0 is a value a caller can mean, and this reads it as absent. Use `itersize is not None`.",
    "src/pyutilz/text/strings/basics.py: `base` is an optional number tested for TRUTH; 0 is a value a caller can mean, and this reads it as absent. Use `base is not None`.",
)


def test_optional_numbers_are_tested_for_none():
    """`if x:` on an optional number reads 0 as absent, and 0 is a value callers mean.

    The two that remain are deliberate and carry their reasons above. The value of the gate is the
    third: a new `if limit:` or `if seed:` on a parameter whose 0 is meaningful now has to be
    argued for in this file rather than landing unnoticed.
    """
    from py_ci_shared.optional_truthiness import assert_optionals_test_for_none

    assert_optionals_test_for_none(
        files=_production_py_files(),
        repo_root=REPO_ROOT,
        baseline=_TRUTHINESS_BASELINE,
        min_subjects=50,
    )


# `__dir__` and `__getattr__` are the PEP 562 lazy-module pattern, which every package __init__ in
# this repo implements. The five `__getattr__` variants were read side by side: they differ in what
# they resolve (submodules, a typed exception, a module-alias table) and each carries its own
# docstring saying why. The one real difference is that pyutilz/data caches the resolved module into
# globals() and the others re-enter import_module, which after the first call is a sys.modules dict
# lookup -- not worth converging five deliberate implementations over.
_DUPLICATE_FUNCTION_ALLOW = ("__dir__", "__getattr__")


def test_no_drifted_duplicate_functions():
    """One function copied into several files, then edited in some of them and not others."""
    from py_ci_shared.drifted_duplicate_functions import assert_no_drifted_duplicate_functions

    assert_no_drifted_duplicate_functions([REPO_ROOT / "src"], allow=_DUPLICATE_FUNCTION_ALLOW)


def test_every_database_effect_is_asserted_by_an_importing_test():
    """A module that commits or executes, whose importing tests never look at that call.

    Five were found when this first ran, all returning None or a row list so nothing observable
    changes when the write disappears: `managed_connection`'s commit -- the only thing between a
    block's writes and `release_connection`'s unconditional rollback -- the pool's liveness probe,
    `execute_alchemy`'s commit on the raw-SQL escape hatch, and the execute/execute_values dispatch
    in `basic_db_execute`, where the wrong branch is invisible in the result and shows up only in how
    long a bulk load takes. They are asserted in tests/test_db_execution_effects_reach_the_cursor.py
    and tests/test_pool_commits_and_probes_reach_the_connection.py.

    Zero now, so `accepted` is empty on purpose.

    The population assertion is not decoration: on a src layout this scan resolved no modules at all
    until a fix landed upstream, so it passed having measured nothing -- and this repo was reported
    clean on that basis. A count is the cheapest way to notice.
    """
    from py_ci_shared.effect_assertion_parity import assert_effects_are_asserted, build_import_map

    import_map = build_import_map(REPO_ROOT)
    assert len(import_map) > 100, f"only {len(import_map)} modules resolved -- the scan lost its subject and this gate would pass vacuously"

    assert_effects_are_asserted(REPO_ROOT, import_map, ())


def test_no_bare_double_reaches_the_attempt_archive():
    """`archive_provider` returns a provider unwrapped when `getattr(provider, "_pyutilz_attempt_archive_installed",
    False)` is truthy, and a bare mock answers every attribute truthily: it would come back unwrapped and archive
    nothing. No test passes one today (audits/implemented/2026-09-11/01-spec-bound-doubles.md); this keeps it so."""
    from py_ci_shared.spec_bound_doubles import assert_doubles_are_spec_bound

    files = sorted(p for p in (REPO_ROOT / "tests").rglob("test_*.py") if "__pycache__" not in p.parts)
    assert_doubles_are_spec_bound(files=files, entry_points={"archive_provider", "metadata_from_provider"}, name_hints=(), repo_root=REPO_ROOT, min_subjects=1)


@pytest.mark.parametrize("workflow_name", sorted(p.name for p in WORKFLOWS_DIR.glob("*.yml")))
def test_the_continue_on_error_gate_sees_every_step(workflow_name: str, tmp_path: Path):
    """The flag planted under each ``run:`` is found: a list layout that the gate cannot read would make it pass for any step."""
    from py_ci_shared.ci_workflow_gate import find_continue_on_error_steps

    lines = (WORKFLOWS_DIR / workflow_name).read_text(encoding="utf-8").splitlines()
    planted = tmp_path / workflow_name
    unseen = []
    for number, line in enumerate(lines):
        body = line.lstrip()
        key = body[2:] if body.startswith("- ") else body
        if not key.startswith(("run: ", "uses: ")):  # a bare run: is the key of job defaults
            continue
        column = len(line) - len(key)
        if len(line) - len(body) < 6:  # a job that calls a reusable workflow has no step
            continue
        flag = " " * column + "continue-on-error: true"
        # Before a block scalar, after a one-line value.
        at = number if key.rstrip().endswith(("|", ">", "|-", ">-")) and not body.startswith("- ") else number + 1
        planted.write_text("\n".join([*lines[:at], flag, *lines[at:]]) + "\n", encoding="utf-8")
        if not find_continue_on_error_steps(planted):
            unseen.append(f"line {number + 1}: {key.strip()}")
    assert not unseen, unseen


def test_no_sensitive_library_is_imported_through_a_sibling_module():
    """The security and hygiene gates read a file's own imports, so `from ._common import subprocess` hides what follows from them."""
    gate = pytest.importorskip("py_ci_shared.sensitive_reexports")  # not in the pinned release yet

    gate.assert_sensitive_reexports(REPO_ROOT / "src")
