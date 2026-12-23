"""The workflows, the hooks and the metadata of the package agree where they repeat each other.

Each point below was wrong once and nothing turned red for it: a required check that did not wait for every job, a release that could not pass its own
tests, an extra that lacks a package on newer Pythons. No workflow is run here; the files are read and compared.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
if not WORKFLOWS.is_dir():
    pytest.skip("a source distribution has no workflows", allow_module_level=True)

yaml = pytest.importorskip("yaml")

INSTALL = re.compile(r"\b(?:pip|pipx|uv|uvx|npm|npx|conda) .*\b(?:install|sync|run)\b|\buvx ")
WHOLE_SUITE = re.compile(r'^\s*pytest -m "not gpu" -n auto', re.MULTILINE)


def _document(name: str) -> Dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))


def _jobs() -> Dict[str, Dict[str, Any]]:
    """Every job of every workflow, as "ci.yml::test"."""
    return {f"{path.name}::{name}": job for path in sorted(WORKFLOWS.glob("*.yml")) for name, job in _document(f".github/workflows/{path.name}")["jobs"].items()}


def _commands(job: Dict[str, Any]) -> str:
    """What the steps of a job run, without the comments of the scripts."""
    lines = "\n".join(step.get("run", "") for step in job.get("steps", [])).splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def _pyproject() -> Dict[str, Any]:
    try:
        import tomllib
    except ImportError:  # Python below 3.11
        tomllib = pytest.importorskip("tomli")
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _extras_of(command: str) -> List[str]:
    """The extras in the brackets of ``-e ".[a,b]"``."""
    found = re.search(r'-e "\.\[([\w,-]+)\]"', command)
    assert found, command
    return found.group(1).split(",")


def _version(text: str) -> List[int]:
    return [int(part) for part in text.split(".")]


class TestTheRequiredCheck:
    """``ci-required`` is the one check that a pull request has to pass."""

    def test_it_waits_for_every_job_that_is_not_advisory(self):
        jobs = _document(".github/workflows/ci.yml")["jobs"]
        assert set(jobs["ci-required"]["needs"]) == set(jobs) - {"ci-required", "lint-advisory"}

    @pytest.mark.parametrize(
        ("results", "passes"),
        [("success success", True), ("success skipped", False), ("success cancelled", False), ("failure success", False)],
    )
    def test_nothing_but_success_passes(self, results, passes):
        """When the matrix cannot be made, GitHub reports the tests as skipped."""
        bash = shutil.which("bash")
        environment = {**os.environ, "RESULTS": "a b", "NEEDS_JSON": "{}"}
        if bash is None or subprocess.run([bash, "-c", 'for r in $RESULTS; do printf "$r "; done'], env=environment, capture_output=True, text=True, check=False).stdout != "a b ":
            pytest.skip("no bash that sees the environment (the one of WSL does not)")
        (step,) = _document(".github/workflows/ci.yml")["jobs"]["ci-required"]["steps"]
        assert set(step["env"]) == {"NEEDS_JSON", "RESULTS"}
        run = subprocess.run([bash, "-e", "-c", step["run"]], env={**environment, "RESULTS": results}, capture_output=True, text=True, check=False)
        assert (run.returncode == 0) is passes, run.stdout + run.stderr


class TestTheJobsThatRunTheWholeSuite:
    def test_all_prepare_it_alike(self):
        """The release job downloaded no language data, so the tests that need it failed on every tag."""
        jobs = {name: job for name, job in _jobs().items() if WHOLE_SUITE.search(_commands(job))}
        assert set(jobs) == {"ci.yml::test", "publish.yml::test"}
        for name, job in jobs.items():
            before = _commands(job)[: WHOLE_SUITE.search(_commands(job)).start()]
            for preparation in ("-r requirements-dev.txt", "python scripts/ci_language_data.py", 'echo "PY_CI_SHARED_DIR='):
                assert preparation in before, f"{name} runs the suite without {preparation}"

    def test_the_extras_that_are_installed_are_the_extras_that_are_checked(self):
        commands = _commands(_jobs()["ci.yml::test"])
        checked = re.search(r"python scripts/ci_check_extras\.py ([\w,-]+)", commands)
        assert checked
        assert checked.group(1).split(",") == [extra for extra in _extras_of(commands) if extra != "dev"]


class TestTheRelease:
    def test_the_published_files_are_made_where_nothing_but_the_pinned_tools_is_installed(self):
        jobs = _document(".github/workflows/publish.yml")["jobs"]
        installs = [line.strip() for line in _commands(jobs["build"]).splitlines() if INSTALL.search(line)]
        assert installs == ["python -m pip install --require-hashes -r .github/release/requirements.txt"]
        assert "python -m build --no-isolation" in _commands(jobs["build"]), "an isolated build downloads its own setuptools"
        assert [name for name, job in jobs.items() if any("upload-artifact" in step.get("uses", "") for step in job["steps"])] == ["build"]

    def test_nothing_is_published_before_the_tag_is_checked_and_the_tests_have_passed(self):
        jobs = _document(".github/workflows/publish.yml")["jobs"]
        assert set(jobs["publish"]["needs"]) == {"test", "build"}
        assert jobs["test"]["needs"] == jobs["build"]["needs"] == "check-tag"

    def test_every_tool_is_pinned_by_version_and_hash(self):
        text = (REPO_ROOT / ".github" / "release" / "requirements.txt").read_text(encoding="utf-8").replace("\\\n", " ")
        requirements = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        assert requirements
        for line in requirements:
            assert re.match(r"^[\w.-]+==[\w.]+( ;[^#]*?)?\s+--hash=sha256:[0-9a-f]{64}", line), line

    def test_every_push_tries_the_same_build(self):
        commands = _commands(_jobs()["ci.yml::build"])
        assert "python -m pip install --require-hashes -r .github/release/requirements.txt" in commands
        assert "python -m build --no-isolation" in commands


def test_a_full_history_is_not_cut_again():
    """``git fetch --depth=1`` in a full clone makes it shallow, and an older commit is then no ancestor of the branch."""
    full = {
        name: _commands(job)
        for name, job in _jobs().items()
        for step in job.get("steps", [])
        if "actions/checkout" in step.get("uses", "") and re.fullmatch(r"0|.*'0'.*", str(step.get("with", {}).get("fetch-depth", "")))
    }
    assert full
    assert [name for name, commands in full.items() if re.search(r"git (?:fetch|pull|clone)[^\n]*--(?:depth|shallow)", commands)] == []


class TestTokens:
    def test_a_job_that_can_write_to_the_repository_installs_nothing(self):
        """An installed package runs code, and in such a job that code could use the token."""
        writing = {}
        for path in sorted(WORKFLOWS.glob("*.yml")):
            workflow = _document(f".github/workflows/{path.name}")
            for name, job in workflow["jobs"].items():
                permissions = job.get("permissions", workflow.get("permissions")) or {}
                if permissions == "write-all" or "write" in (permissions.get("contents"), permissions.get("id-token")):
                    writing[f"{path.name}::{name}"] = _commands(job)
        assert writing
        assert [name for name, commands in writing.items() if INSTALL.search(commands)] == []

    def test_no_step_has_a_token_and_installs_something(self):
        steps = [(name, step) for name, job in _jobs().items() for step in job.get("steps", [])]
        with_token = [(name, step) for name, step in steps if re.search(r"secrets\.|github\.token", " ".join(map(str, step.get("env", {}).values())))]
        assert with_token
        assert [f"{name}: {step.get('name')}" for name, step in with_token if INSTALL.search(_commands({"steps": [step]}))] == []

    def test_merged_coverage_comes_from_pushes_only(self):
        """The runs of a pull request from the ``master`` of a fork are listed for the branch ``master`` too, and its code writes the data file."""
        queries = re.findall(r"gh run list[^|)]*?--workflow ci\.yml[^)]*", _commands(_jobs()["codecov-full.yml::merge-and-upload"]))
        assert queries
        assert all("--event push" in query for query in queries)


def test_a_push_does_not_wait_in_the_group_of_the_weekly_run():
    """A group keeps one waiting run and cancels it for the next, so pushes that shared one group lost their results."""
    group = _document(".github/workflows/ci.yml")["concurrency"]["group"]
    assert "github.event_name }}" in group and "github.event_name == 'push' && format('-{0}', github.sha)" in group


class TestTheFloors:
    @pytest.mark.parametrize("job", ["lowest-direct", "lowest-direct-llm"])
    def test_the_test_tools_are_not_held_to_their_lowest_versions(self, job):
        """The lowest pytest is one from 2010, which cannot be installed."""
        commands = _commands(_jobs()[f"dep-floors.yml::{job}"])
        lowest = [line for line in commands.splitlines() if "--resolution=lowest-direct" in line]
        assert len(lowest) == 1 and "dev" not in _extras_of(lowest[0])
        assert not re.search(r"pytest|requirements-dev", lowest[0])

    def test_the_floors_of_the_llm_packages_are_installed_on_a_python_that_has_them_all(self):
        """The floor of google-genai has the marker ``python_version >= '3.10'`` and was wrong: no job installed it, and the one on 3.8 could not."""
        job = _jobs()["dep-floors.yml::lowest-direct-llm"]
        (python,) = [step["with"]["python-version"] for step in job["steps"] if "actions/setup-python" in step.get("uses", "")]
        needed = [entry.split("'")[-2] for entry in _pyproject()["project"]["optional-dependencies"]["llm"] if "python_version >=" in entry]
        assert needed and all(_version(python) >= _version(lowest) for lowest in needed)
        (line,) = [line for line in _commands(job).splitlines() if "--resolution=lowest-direct" in line]
        assert "llm" in _extras_of(line)

    def test_a_job_that_did_not_do_its_work_is_not_green(self):
        """The audit and the floor tests failed at their first step each week, and ``continue-on-error`` showed both as passed."""
        jobs = _document(".github/workflows/dep-floors.yml")["jobs"]
        assert not [name for name, job in jobs.items() if "continue-on-error" in job or any("continue-on-error" in step for step in job["steps"])]
        audit = [line for line in _commands(jobs["audit"]).splitlines() if "-m pip_audit" in line]
        assert audit and all("--no-deps" in line and "--disable-pip" in line for line in audit), "pip would build cupy to read its metadata"


class TestTheExtras:
    @pytest.mark.parametrize("package", ["gputil", "undetected-chromedriver"])
    def test_a_package_that_imports_distutils_comes_with_setuptools(self, package):
        """Python 3.12 has no distutils any more; setuptools puts its own copy in the place."""
        groups = {name: [entry.lower().replace(" ", "") for entry in entries] for name, entries in _pyproject()["project"]["optional-dependencies"].items()}
        using = [name for name, entries in groups.items() if any(re.match(rf"{package}\b", entry) for entry in entries)]
        assert using
        for name in using:
            assert any(re.match(r"setuptools[^;]*;python_version>='3\.12'", entry.replace('"', "'")) for entry in groups[name]), f"[{name}] has {package}"


class TestTheHooks:
    def _hooks(self) -> List[Dict[str, Any]]:
        return [{**hook, "repo": repo["repo"], "rev": repo.get("rev", "")} for repo in _document(".pre-commit-config.yaml")["repos"] for hook in repo["hooks"]]

    def test_the_documented_command_installs_every_stage_that_has_a_hook(self):
        """``pre-commit install`` alone sets up the commit stage, so a contributor never ran the hooks of the push."""
        used = {stage for hook in self._hooks() for stage in hook.get("stages", ["pre-commit"])} - {"manual"}
        assert set(_document(".pre-commit-config.yaml")["default_install_hook_types"]) == used

    def test_the_guide_names_what_the_hooks_need_and_no_requirement_installs(self):
        needed = any("host_gate_lock" in hook.get("entry", "") for hook in self._hooks())
        assert ("packages/host_gate_lock" in (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")) is needed

    def test_the_strict_type_check_covers_the_strict_modules(self):
        """The pattern of the hook still named a package that had moved out, and none of the modules that became strict after it."""
        (hook,) = [hook for hook in self._hooks() if hook["id"] == "mypy"]
        strict = [pattern for table in _pyproject()["tool"]["mypy"]["overrides"] if table.get("disallow_untyped_defs") for pattern in table["module"]]
        assert strict
        source = REPO_ROOT / "src"
        paths = [path.relative_to(REPO_ROOT).as_posix() for path in (source / "pyutilz").rglob("*.py")]

        def is_strict(path: str) -> bool:
            module = path[len("src/") : -len(".py")].replace("/", ".")
            module = module[: -len(".__init__")] if module.endswith(".__init__") else module
            return any(module == pattern or fnmatchcase(module, pattern) or f"{module}.*" == pattern for pattern in strict)

        assert {path for path in paths if re.search(hook["files"], path)} == {path for path in paths if is_strict(path)}

    def test_the_tools_have_the_versions_of_the_shared_checks(self):
        """A hook that runs another release of a tool than CI passes locally what fails there, or the other way round."""
        versions = pytest.importorskip("py_ci_shared.tool_versions")
        revisions = {hook["repo"].rsplit("/", 1)[-1]: hook["rev"].lstrip("v") for hook in self._hooks()}
        metadata = "\n".join(_pyproject()["project"]["optional-dependencies"]["dev"])
        workflow = _commands(_jobs()["ci.yml::complexity-blocking"])
        found = {
            "ruff in pyproject.toml": (re.findall(r"^ruff==([\d.]+)", metadata, re.MULTILINE), versions.RUFF_VERSION),
            "ruff in ci.yml": (re.findall(r"ruff==([\d.]+)", workflow), versions.RUFF_VERSION),
            "black in pyproject.toml": (re.findall(r"^black==([\d.]+)", metadata, re.MULTILINE), versions.BLACK_VERSION),
            "actionlint": ([revisions["actionlint-py"]], versions.ACTIONLINT_PY_VERSION),
            "codespell": ([revisions["codespell"]], versions.CODESPELL_VERSION),
            "zizmor": (re.findall(r"zizmor@([\d.]+)", " ".join(hook.get("entry", "") for hook in self._hooks())), versions.ZIZMOR_VERSION),
            "mypy": ([revisions["mirrors-mypy"]], re.search(r"^mypy==([\d.]+)", metadata, re.MULTILINE).group(1)),
        }
        assert {name: seen for name, (seen, expected) in found.items() if seen != [expected]} == {}
