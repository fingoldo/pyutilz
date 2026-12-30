"""Proof harness: for each new check, build the DEFECTIVE input reproducing a cited
2026-09-02 finding and show the check fires on it, while passing on the real tree.

Never mutates the real repo: every defective artefact is written into a temp copy.

A defect is planted at a pattern in one of the copied files. When a file has changed so far that its
pattern matches nothing, the case is reported as NOT PLANTED and the run fails: a check that was shown
an intact file proves nothing.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parent.parent
results: list[tuple[str, str, str, str]] = []


def record(check: str, finding: str, fired: bool, detail: str) -> None:
    """Note the outcome of one case."""
    results.append((check, finding, "CAUGHT" if fired else "MISSED", detail))


def prove(check: str, finding: str, paths: list[Path], pattern: str, replacement: str, examine: Callable[[], Any]) -> None:
    """Plant a defect in the copied files, note what the check says about it, and put the files back.

    ``examine`` runs the check and returns what it found. It has to find nothing in the intact copy: a check that reports in both
    cases does not recognise the defect.
    """
    originals = {path: path.read_text(encoding="utf-8") for path in paths}
    defective = {path: re.subn(pattern, replacement, text) for path, text in originals.items()}
    if not any(count for _, count in defective.values()):
        results.append((check, finding, "NOT PLANTED", f"nothing in {', '.join(path.name for path in paths)} matches {pattern!r} any more; adapt the pattern"))
        return
    before = examine()
    try:
        for path, (text, _) in defective.items():
            path.write_text(text, encoding="utf-8")
        found = examine()
    finally:
        for path, text in originals.items():
            path.write_text(text, encoding="utf-8")
    record(check, finding, bool(found) and not before, f"reported for the intact file as well: {before}" if before else str(found))


def copy_repo_shell(tmp: Path) -> Path:
    """A minimal but REAL copy of the repo's config/prose surface plus src/."""
    root = tmp / "repo"
    root.mkdir()
    for name in ("pyproject.toml", "README.md", "TESTING.md", "CONTRIBUTING.md", "CHANGELOG.md", "LICENSE", "mkdocs.yml", ".pre-commit-config.yaml", "requirements-dev.txt"):
        shutil.copy2(REPO / name, root / name)
    shutil.copytree(REPO / ".github" / "workflows", root / ".github" / "workflows")
    shutil.copytree(REPO / "docs", root / "docs")
    shutil.copytree(REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "_benchmarks", root / "_benchmarks", ignore=shutil.ignore_patterns("__pycache__"))
    # Empty stand-ins for the real test files, so a documented `tests/<name>.py` still resolves
    # without copying the whole suite.
    (root / "tests").mkdir()
    for test_file in (REPO / "tests").rglob("*.py"):
        stub = root / test_file.relative_to(REPO)
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text("", encoding="utf-8")
    return root


def number_in(path: Path, pattern: str) -> int:
    """The number that the pattern's group finds in the file, 0 when there is none (the case is then reported as not planted)."""
    match = re.search(pattern, path.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else 0


def prove_workflow_checks(root: Path) -> None:
    """The checks that read the workflows, the hooks and pyproject.toml."""
    from py_ci_shared import ci_test_dir_reachability, ci_workflow_gate, ci_workflow_timeout_gate, gate_integrity, git_dependency_pins, loc_budget
    from py_ci_shared.mypy_gate import check_mypy_output

    # The real declarations, read from the test that uses them.
    import test_gate_integrity as gates

    workflows = root / ".github" / "workflows"
    ci = workflows / "ci.yml"
    publish = workflows / "publish.yml"
    pyproject = root / "pyproject.toml"
    precommit = root / ".pre-commit-config.yaml"

    # ---- MT-1 / loc_budget : 01/F06 "Five modules exceed the 1000-LOC split threshold"
    oversized = root / "src" / "pyutilz" / "text" / "similarity_monolith.py"
    oversized.write_text("# padding\n" * 1200, encoding="utf-8")
    over = {p.name: loc_budget._loc(p) for p in (root / "src").rglob("*.py") if loc_budget._loc(p) > 1000}
    record("MT-1 loc_budget", "01/F06 module over the 1000-LOC split threshold", oversized.name in over, str(over))
    oversized.unlink()

    # ---- MT-1 / ci_workflow_timeout_gate : 03/F14 "publish.yml jobs have no timeout-minutes"
    prove(
        "MT-1 ci_workflow_timeout_gate",
        "03/F14 publish.yml jobs have no timeout-minutes",
        [publish],
        r"(?m)^ *timeout-minutes:.*\n",
        "",
        lambda: ci_workflow_timeout_gate.find_jobs_missing_timeout(publish),
    )

    # ---- MT-1 / ci_workflow_gate : a blocking gate step turned advisory
    prove(
        "MT-1 ci_workflow_gate",
        "gate-defeating continue-on-error on a blocking step",
        [ci],
        r"(?m)^( *)- name: Run tests with coverage\n",
        r"\g<0>\1  continue-on-error: true\n",
        lambda: ci_workflow_gate.find_continue_on_error_steps(ci),
    )

    # ---- MT-1 / git_dependency_pins : 03/F01 "[dev] extra carries a direct VCS URL dependency"
    prove(
        "MT-1 git_dependency_pins",
        "03/F01 [dev] extra carries a direct VCS URL",
        [pyproject],
        r"(?m)^dev = \[\n",
        r'\g<0>    "py-ci-shared @ git+https://github.com/fingoldo/py-ci-shared.git",\n',
        lambda: git_dependency_pins.find_unpinned_git_dependencies(pyproject),
    )

    # ---- MT-1 / ci_test_dir_reachability : 04/F01 shape, a test dir no CI job collects
    (root / "tests" / "orphan_tier").mkdir()
    # Every workflow's pathless `pytest` (which collects the whole tree) is given an explicit
    # path, so the fixture actually models "no job collects this subdir".
    prove(
        "MT-1 ci_test_dir_reachability",
        "04/F01 shape: a tests/ subdir no CI job collects",
        sorted(workflows.glob("*.yml")),
        r'pytest -m "not gpu"',
        r"\g<0> tests/test_meta",
        lambda: [name for name in ci_test_dir_reachability.find_unreachable_test_subdirs(root, workflows) if name == "orphan_tier"],
    )

    # ---- MT-2 rule 2 : 06/F01 mypy INTERNAL ERROR / narrowed scope
    internal_error = "src/pyutilz/x.py: error: INTERNAL ERROR --\nversion: 1.8.0\nTraceback (most recent call last):\n"
    record("MT-2 completion", "06/F01 mypy INTERNAL ERROR passes an exit-code-only gate", check_mypy_output(internal_error, 0) is not None, str(check_mypy_output(internal_error, 0)))
    record("MT-2 completion", "06/F01 sibling: a silently narrowed mypy scope", check_mypy_output("Success: no issues found in 3 source files\n", 0, min_files=200) is not None, str(check_mypy_output("Success: no issues found in 3 source files\n", 0, min_files=200)))
    record("MT-2 completion", "a completed clean run is accepted", check_mypy_output("Success: no issues found in 216 source files\n", 0, min_files=200) is None, "no problem reported")

    # ---- MT-2 rule 2 (static) : the hook invoking mypy directly again
    prove(
        "MT-2 completion (static)",
        "a blocking hook reverting to a bare `python -m mypy`",
        [precommit],
        r"python -m py_ci_shared\.mypy_gate --min-files \d+ src/pyutilz",
        "python -m mypy src/pyutilz",
        lambda: gate_integrity.find_gates_without_completion_assertion(precommit, {"python -m mypy": "py_ci_shared.mypy_gate"}),
    )

    # ---- MT-2 rule 3 : 06/F17 --ignore C901, and 06/F08 tests/ excluded from ruff
    declared = {key: reason for key, reason in gates._DECLARED_NARROWINGS.items() if "C901" not in key}
    undeclared, _ = gate_integrity.find_undeclared_narrowings(precommit, workflows, declared, pyproject, gates._GATE_CONFIG_TABLES)
    record("MT-2 rule 3", "06/F17 `--ignore C901` present with no declared reason", any("C901" in u for u in undeclared), f"{len(undeclared)} undeclared: {[u.split('   <-')[0] for u in undeclared]}")

    def excluded_tests() -> str:
        """What the gate reports for ruff's ``exclude`` when ``tests`` is in it."""
        value = gate_integrity.find_narrowings(precommit, workflows, pyproject, gates._GATE_CONFIG_TABLES).get("pyproject::[tool.ruff]::exclude", "")
        return value if "'tests'" in value else ""

    prove(
        "MT-2 rule 3",
        "06/F08 tests/ excluded from ruff (value change re-opens the declaration)",
        [pyproject],
        r"(?ms)^\[tool\.ruff\]$.*?^exclude = \[",
        r'\g<0>"tests", ',
        excluded_tests,
    )

    # ---- MT-2 rule 4 : 04/F08 CI coverage gate below the project floor
    prove(
        "MT-2 rule 4",
        "04/F08 CI coverage gate below the declared floor",
        [ci],
        r"--cov-fail-under=\d+",
        "--cov-fail-under=62",
        lambda: gate_integrity.find_coverage_gate_mismatches(pyproject, workflows),
    )


def prove_prose_checks(root: Path, tmp: Path) -> None:
    """The checks that compare the documentation with what it describes."""
    from py_ci_shared import docs_inventory_parity, phantom_markdown_links, prose_numeric_claims

    # The real declarations, read from the test that uses them.
    import test_docs_inventory_parity as docs

    pyproject = root / "pyproject.toml"
    readme = root / "README.md"
    testing = root / "TESTING.md"
    contributing = root / "CONTRIBUTING.md"

    # ---- MT-1 / phantom_markdown_links : a dead markdown link target
    prove(
        "MT-1 phantom_markdown_links",
        "dead markdown-link target",
        [readme],
        r"\Z",
        "\nSee [the architecture doc](docs/architecture.md).\n",
        lambda: phantom_markdown_links.find_phantom_markdown_links([readme], root),
    )

    # ---- MT-5 : 05/F08 / the recurring stale-count shape
    aliases = number_in(testing, r"The (\d+)-entry backward-compat")
    alias_claim = prose_numeric_claims.NumericClaim(testing, r"The (\d+)-entry backward-compat module alias map", lambda: aliases, "alias count")
    prove(
        "MT-5",
        f"cross-wave: TESTING.md claims {aliases - 3} aliases, the map holds {aliases}",
        [testing],
        r"The \d+-entry backward-compat",
        f"The {aliases - 3}-entry backward-compat",
        lambda: prose_numeric_claims.find_stale_claims([alias_claim]),
    )
    prove(
        "MT-5",
        "the prose is reworded so the claim silently stops being checked",
        [testing],
        r"The \d+-entry backward-compat",
        "The backward-compat",
        lambda: [text for text in prose_numeric_claims.find_stale_claims([alias_claim]) if "no longer matches" in text],
    )

    providers = number_in(readme, r"Unified LLM interface across (\d+) providers")
    provider_claim = prose_numeric_claims.NumericClaim(readme, r"Unified LLM interface across (\d+) providers", lambda: providers, "provider count")
    prove(
        "MT-5",
        "05/F08 shape: a hand-typed README count drifts from the registry",
        [readme],
        r"across \d+ providers",
        f"across {providers - 2} providers",
        lambda: prose_numeric_claims.find_stale_claims([provider_claim]),
    )

    volatile = tmp / "T.md"
    volatile.write_text("The meta-test suite runs in ~30 s.\n", encoding="utf-8")
    record("MT-5 (warn)", "05/F11 an undated measured runtime claim", bool(prose_numeric_claims.find_undated_volatile_claims([volatile])), "undated volatile figure reported")

    # ---- MT-6 rule (a) : 05/F12 / 05/F13 / 05/F14 / 05/F15
    def extras_drift() -> list[str]:
        """What the gate says about the extras in the README's table."""
        return docs_inventory_parity.find_extras_documentation_drift(
            pyproject,
            readme,
            docs._EXTRAS_ROW_RE,
            ignore_packages=docs._NOT_ENUMERATED_IN_PROSE,
            undocumented_groups=docs._GROUPS_DOCUMENTED_ELSEWHERE,
        )

    def two_drifts() -> list[str]:
        """The same, when exactly two extras have drifted."""
        drift = extras_drift()
        return drift if len(drift) == 2 else []

    prove(
        "MT-6 rule (a)",
        "05/F12 the row of [system] omits members and names non-members",
        [readme],
        r"(?m)^(\| `\[system\]` \| ).*$",
        r"\1scipy, Pillow, boto3 |",
        extras_drift,
    )
    prove(
        "MT-6 rule (a)",
        "05/F15 the table omits declared extras groups",
        [readme],
        r"(?m)^\| `\[(?:llm|docs)\]` .*\n",
        "",
        two_drifts,
    )
    prove(
        "MT-6 rule (a)",
        "03/F05 / 05/F05 the aggregate [all] composition sentence drifts",
        [readme],
        r"(`\[all\]` = `[\w,-]+)`",
        r"\1,dash,prefect,tensorflow`",
        lambda: docs_inventory_parity.find_aggregate_group_drift(pyproject, readme, docs._AGGREGATE_RE),
    )

    # ---- MT-6 rule (c) : 05/F04 undeclared marker, 05/F10 moved benchmark path
    invented = "\nTag integration tests with @pytest.mark.integration.\nBenchmarks live in `tests/benchmark_similarity.py`.\n"
    prove(
        "MT-6 rule (c)",
        "05/F04 documented @pytest.mark.integration is undeclared",
        [contributing],
        r"\Z",
        invented,
        lambda: docs_inventory_parity.find_undeclared_markers([contributing], pyproject),
    )
    prove(
        "MT-6 rule (c)",
        "05/F10 documented benchmark path does not exist",
        [contributing],
        r"\Z",
        invented,
        lambda: docs_inventory_parity.find_phantom_doc_paths([contributing], root, search_roots=[root / "src", root / "src" / "pyutilz"]),
    )

    # ---- the audit of 2026-12-22: what the checks of the documentation did not look at
    def package_table() -> list[str]:
        """What the gate says about the core and the Python versions in the table."""
        return docs.find_package_table_problems(pyproject, readme)

    package = root / "src" / "pyutilz"
    prove("docs: core", "API-15 a package of the core is not in the list", [readme], r"threadpoolctl, ", "", package_table)
    prove("docs: core", "DOC-2 a package that some Python versions do not get", [readme], r"orjson \(below Python 3\.13\)", "orjson", package_table)
    prove("docs: versions", "a floor is moved in pyproject.toml only", [pyproject], r"spacy>=3\.0 ; python_version >= '3\.10'", "spacy>=3.0 ; python_version >= '3.11'", package_table)

    def phantom_names() -> list[str]:
        """What the gate says about the modules and test files in the README."""
        return docs.find_phantom_names([readme], package, root / "tests")

    # The folder of the removed package is still there on a machine that has run it once, and `import` accepts a folder.
    (package / "dev" / "code_audit" / "__pycache__").mkdir(parents=True)
    prove("docs: names", "API-5 the texts advertise a removed module", [readme], r"\Z", "\nRun `python -m pyutilz.dev.code_audit --help`.\n", phantom_names)
    prove("docs: names", "DOC-10 the texts name a test file that is gone", [readme], r"\Z", "\nSee `test_scanner_positive_and_negative_cases.py`.\n", phantom_names)
    image = package / "core" / "image.py"
    prove("docs: extras", "PKG-6 a message names an extra that does not exist", [image], r"pyutilz\[system\]", "pyutilz[imaging]", lambda: docs.find_unknown_extras([image], pyproject))

    def environment_variables() -> list[str]:
        """What the gate says about the variables in the README."""
        return docs.find_environment_variable_problems(package, readme)

    prove("docs: variables", "MT-57 a variable that the code reads is in no document", [readme], r"(?m)^\| `PYUTILZ_LLM_ENV_FILE` .*\n", "", environment_variables)
    prove("docs: variables", "a documented variable that nothing reads", [readme], r"(?m)^\| `PYUTILZ_LLM_ENV_FILE` ", r"| `PYUTILZ_GONE` | | |\n\g<0>", environment_variables)
    mkdocs = root / "mkdocs.yml"
    prove("docs: navigation", "DOC-15 a guide that no menu entry leads to", [mkdocs], r"(?m)^.*guides/ci_badges\.md\n", "", lambda: docs.find_pages_outside_the_navigation(mkdocs, root / "docs"))

    # ---- MT-6 rule (b) : 05/F16 twelve shipped modules documented nowhere
    (root / "src" / "pyutilz" / "brandnew").mkdir()
    (root / "src" / "pyutilz" / "brandnew" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "pyutilz" / "brandnew" / "engine.py").write_text("", encoding="utf-8")
    undocumented = docs_inventory_parity.find_undocumented_modules(root / "src" / "pyutilz", [root / path.relative_to(REPO) for path in docs.MODULE_DOCS])
    record("MT-6 rule (b, warn)", "05/F16 a shipped subpackage appears in no documentation", "pyutilz.brandnew" in undocumented, str(undocumented))


def prove_source_checks(root: Path) -> None:
    """The checks of the package's own code that have the defect of an earlier state as their reason."""
    import test_per_loop_clients as per_loop

    llm = root / "src" / "pyutilz" / "llm"
    for finding, name, made, kept in (
        ("LLMA-24 one Anthropic client for all event loops", "anthropic_provider.py", "return anthropic.AsyncAnthropic(", "self.client = anthropic.AsyncAnthropic("),
        ("OLDB-7 one Gemini client for all event loops", "gemini_provider.py", " client = genai.Client(", " self.client = genai.Client("),
        ("LLMC-22 one decisions client for all event loops", "openrouter_decisions.py", "return httpx.AsyncClient(", "self._aclient = httpx.AsyncClient("),
    ):
        path = llm / name
        prove("clients per loop", finding, [path], re.escape(made), kept, lambda path=path: per_loop.find_kept_async_clients(ast.parse(path.read_text(encoding="utf-8"))))


def main() -> int:
    """Run every case on a copy of the repository and print the outcomes; the exit code is 1 when a defect was missed or could not be planted."""
    sys.path.insert(0, str(REPO / "tests" / "test_meta"))
    # Scratch dir is overridable (e.g. a larger drive); unset means the system temp dir.
    with tempfile.TemporaryDirectory(dir=os.environ.get("PYUTILZ_SCRATCH_DIR") or None) as raw_tmp:
        tmp = Path(raw_tmp)
        root = copy_repo_shell(tmp)
        prove_workflow_checks(root)
        prove_prose_checks(root, tmp)
        prove_source_checks(root)

    width = max(len(check) for check, _, _, _ in results)
    for check, finding, status, detail in results:
        print(f"[{status}] {check.ljust(width)}  {finding}")
        if detail:
            print(f"           -> {detail[:200]}")
    caught = sum(status == "CAUGHT" for _, _, status, _ in results)
    print(f"\n{caught}/{len(results)} defective inputs detected")
    return 0 if caught == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
