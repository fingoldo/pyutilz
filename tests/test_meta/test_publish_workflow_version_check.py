"""Regression test for .github/workflows/publish.yml's tag-vs-version safety check.

Regression (2026-07-21 audit round 2, MEDIUM): the publish workflow never verified the pushed
git tag matched pyproject.toml's [project].version before building/publishing -- a maintainer
who bumped the CHANGELOG heading and tagged v2.0.0 but forgot the pyproject.toml edit would get
a wheel silently built and published under the OLD version, permanently mismatching the git tag
(and, since PyPI is immutable per-version, only fixable by picking a fresh, still-higher version
by hand). This test extracts the actual shell snippet from the workflow YAML and RUNS it (not
just checks for a string) so a future edit that breaks the comparison logic is caught.
"""

from __future__ import annotations

import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "publish.yml"
_STEP_NAME = "Verify tag matches pyproject.toml version"


def _find_step(name: str) -> dict:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if step.get("name") == name:
                return step
    raise AssertionError(f"step {name!r} not found in {_WORKFLOW_PATH}")


def _current_project_version() -> str:
    text = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version = "(.*)"$', text, re.MULTILINE)
    assert m is not None, 'pyproject.toml has no top-level version = "..." line'
    return m.group(1)


@lru_cache(maxsize=1)
def _bash_can_read_repo() -> bool:
    """Whether the `bash` on PATH can use the repo as its cwd and run command substitution.

    Split out and cached so the probe subprocess runs ONCE per session rather than once per test:
    the answer cannot change within a session, and on a host where WSL is cold or the probe hangs
    the serial cost is the full timeout multiplied by the number of tests. The boolean split is
    load-bearing -- caching a function that itself raises `Skipped` would memoise nothing, since the
    exception escapes before a result is ever stored.
    """
    try:
        probe = subprocess.run(["bash", "-c", 'V=$(echo ok); test -f pyproject.toml && test "$V" = ok'], cwd=str(_REPO_ROOT), capture_output=True, timeout=30, check=False)  # noqa: S607 - from PATH
    except subprocess.TimeoutExpired:
        return False  # a bash that cannot answer `echo ok` in 30 s (cold WSL, host under load) is not usable here
    return probe.returncode == 0


def _require_usable_bash() -> None:
    """Skip when the `bash` on PATH cannot see the repo working directory.

    On Windows the resolved `bash` may be WSL's, which both refuses a Windows path as its cwd
    and silently yields an empty string for every `$(...)` substitution -- the snippet then reads
    no version at all and the assertions below would report a workflow defect that does not exist.
    CI runs on Linux, where this probe always succeeds and the checks below really execute.
    """
    if not _bash_can_read_repo():
        pytest.skip("the `bash` on PATH cannot read the repo working directory or run command substitution; cannot execute the workflow snippet here")


def _run_check_script(script: str, ref_name: str) -> subprocess.CompletedProcess:
    _require_usable_bash()
    env = dict(os.environ)
    env["GITHUB_REF_NAME"] = ref_name
    return subprocess.run(
        ["bash", "-c", script],  # noqa: S607 - from PATH
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30, check=False,
    )


class TestPublishWorkflowVersionCheck:
    def test_step_exists_and_references_the_right_inputs(self):
        step = _find_step(_STEP_NAME)
        assert "GITHUB_REF_NAME" in step["run"]
        assert "pyproject.toml" in step["run"]

    def test_matching_tag_and_version_passes(self):
        step = _find_step(_STEP_NAME)
        current = _current_project_version()
        result = _run_check_script(step["run"], ref_name=f"v{current}")
        assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"

    def test_mismatched_tag_and_version_fails(self):
        step = _find_step(_STEP_NAME)
        current = _current_project_version()
        mismatched = f"{current}-does-not-exist"
        result = _run_check_script(step["run"], ref_name=f"v{mismatched}")
        assert result.returncode != 0
        assert mismatched in result.stdout or mismatched in result.stderr

    def test_tag_missing_v_prefix_is_treated_as_the_version_itself(self):
        """``${GITHUB_REF_NAME#v}`` only strips a LEADING literal "v" -- document that a
        malformed ref without the prefix is compared as-is (workflow triggers only on `v*` tags,
        so this is an edge case, not the primary contract)."""
        step = _find_step(_STEP_NAME)
        current = _current_project_version()
        result = _run_check_script(step["run"], ref_name=current)
        assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
