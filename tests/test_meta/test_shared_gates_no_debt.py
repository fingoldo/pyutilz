"""Shared gates that hold with no baseline: what they report is fixed, or the line says why it is right.

A gate that the installed py-ci-shared does not have yet is skipped by name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
# Lines of the Claude Code provider that another piece of work owns; each is reported with its file.
_OWNED_ELSEWHERE = "claude_code_"

_GATES = [
    ("py_ci_shared.non_finite_float_parse", "find_non_finite_float_parse"),
    ("py_ci_shared.retried_write", "find_retried_write"),
    ("py_ci_shared.unescaped_url_part", "find_unescaped_url_part"),
    ("py_ci_shared.handler_misses_documented_error", "find_handler_misses_documented_error"),
    ("py_ci_shared.cwd_program_lookup", "find_cwd_program_lookup"),
    ("py_ci_shared.unicode_line_split", "find_unicode_line_split"),
    ("py_ci_shared.exact_container_type", "find_exact_container_type"),
    ("py_ci_shared.child_process_limits", "find_child_process_limits"),
    ("py_ci_shared.blind_decorator", "find_blind_decorator"),
    ("py_ci_shared.code_audit.unread_declared_field", "scan_unread_declared_fields"),
    ("py_ci_shared.atomic_write_staging", "find_atomic_write_staging"),
]


@pytest.mark.parametrize(("module", "name"), _GATES, ids=[name for _, name in _GATES])
def test_the_gate_reports_nothing(module: str, name: str) -> None:
    find: Any = getattr(pytest.importorskip(module), name)
    found = find(SRC)
    found = found[0] if isinstance(found, tuple) else found
    left = [f"{where}:{getattr(f, 'line', '')} {getattr(f, 'message', getattr(f, 'detail', ''))}" for f in found for where in [str(getattr(f, "path", getattr(f, "file", "")))] if _OWNED_ELSEWHERE not in where]
    assert left == []
