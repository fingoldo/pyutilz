"""Every package the tests skip without is installed by some CI job, or says here why none does."""

from __future__ import annotations

from pathlib import Path

import pytest

gate = pytest.importorskip("py_ci_shared.ci_installs_skipped_imports")

REPO = Path(__file__).resolve().parents[2]
_NOT_IN_CI = {
    "cupy": "needs an NVIDIA GPU, and no runner has one",
    "cupy_backends": "part of cupy, which needs an NVIDIA GPU",
    "wmi": "exists on Windows only, and no test job runs there",
}


def test_every_skipped_package_is_installed_somewhere():
    gate.assert_ci_installs_skipped_imports(REPO, allow=_NOT_IN_CI, min_files=250)
