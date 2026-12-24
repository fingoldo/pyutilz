"""The hooks, the tools they start and MANIFEST.in agree with what they describe."""

from __future__ import annotations

from pathlib import Path

import pytest

gate = pytest.importorskip("py_ci_shared.hook_setup_consistency")

REPO = Path(__file__).resolve().parents[2]


def test_hook_setup_matches_what_it_describes():
    gate.assert_hook_setup_consistency(REPO, min_files=3)
