"""A test whose only assertion says that a result is not empty passes whatever the result holds.

The shape is ``nonempty-only-assert`` of ``py_ci_shared.nondiscriminating_shapes``. There are none, so there is no baseline: the first one fails.
"""

from __future__ import annotations

import ast
from pathlib import Path

from py_ci_shared._core import Finding, ParsedFile, nodes_of, parse_text
from py_ci_shared._core.gate_scan import findings_over
from py_ci_shared.nondiscriminating_shapes import shape_reasons

TESTS_DIR = Path(__file__).resolve().parents[1]

_SHAPE = "nonempty-only-assert"


def _weak_tests(tree: ast.Module) -> list[ast.AST]:
    return [
        node
        for node in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef)
        if node.name.startswith("test") and any(_SHAPE in str(reason) for reason in shape_reasons(node, extra_shapes=[_SHAPE]))
    ]


def _weak_tests_in(parsed: ParsedFile) -> list[Finding]:
    if not parsed.path.name.startswith("test_") or "test_meta" in parsed.rel.split("/"):
        return []
    return [Finding(parsed.rel, node.lineno, _SHAPE, f"{parsed.rel}::{node.name}") for node in _weak_tests(parsed.tree)]


def _all_weak_tests(root: Path, min_files: int) -> list[str]:
    return [one.message for one in findings_over(root, _weak_tests_in, min_files=min_files, allow_unparsed=False, use_git=None)]


def test_no_test_asserts_only_that_something_is_there():
    weak = _all_weak_tests(TESTS_DIR, min_files=250)
    assert not weak, "assert what the result holds, not only that it is not empty: " + ", ".join(sorted(weak))


def test_the_rule_tells_a_count_from_a_value():
    assert [node.name for node in _weak_tests(parse_text("def test_a():\n    assert len(f()) > 0\n"))] == ["test_a"]
    assert _weak_tests(parse_text("def test_b():\n    assert f() == [1]\n")) == []


def test_the_scan_looks_into_the_tests_that_are_not_about_the_repository(tmp_path):
    weak = "def test_a():\n    assert len(f()) > 0\n"
    (tmp_path / "test_meta").mkdir()
    for name in ("test_work.py", "helpers.py", "test_meta/test_gate.py"):
        (tmp_path / name).write_text(weak, encoding="utf-8")
    assert _all_weak_tests(tmp_path, min_files=1) == ["test_work.py::test_a"]
