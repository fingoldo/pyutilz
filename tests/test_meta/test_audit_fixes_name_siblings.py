"""An audit finding closed by a fix says where else the same defect was looked for. Rounds from 2026-12-24 on."""

from __future__ import annotations

from pathlib import Path

import pytest

gate = pytest.importorskip("py_ci_shared.audit_round_format")

AUDITS = Path(__file__).resolve().parents[2] / "audits"


def test_closed_findings_name_their_siblings():
    check = getattr(gate, "assert_closed_findings_name_siblings", None)
    if check is None:
        pytest.skip("the installed py-ci-shared has no sibling check yet")
    assert check(AUDITS, since="2026-12-24") is None
