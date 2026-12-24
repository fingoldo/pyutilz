"""A variable that a tool's configuration reads is set in every CI job that runs the tool."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("py_ci_shared.tool_config_env_vars_set_in_every_tool_job")

from py_ci_shared.tool_config_env_vars_set_in_every_tool_job import assert_tool_config_env_vars_set_in_every_tool_job

REPO = Path(__file__).resolve().parents[2]


def test_tool_config_variables_are_set_in_every_job() -> None:
    # numba-coverage.yml runs four named test files that start no tool; the reader of the released gate misses names on continued lines
    assert_tool_config_env_vars_set_in_every_tool_job(REPO, allow_jobs=("numba-coverage.yml::numba-disabled-coverage",))
