"""A test whose only assertion says that a result is not empty passes whatever the result holds.

The shape is ``nonempty-only-assert`` of ``py_ci_shared.nondiscriminating_shapes``. There are none, so there is no baseline: the first one fails.
"""

from __future__ import annotations

import ast
from pathlib import Path

from py_ci_shared.nondiscriminating_shapes import shape_reasons

TESTS_DIR = Path(__file__).resolve().parents[1]

_SHAPE = "nonempty-only-assert"


def _weak_tests(source: str) -> list[str]:
    return [
        node.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test") and any(_SHAPE in str(reason) for reason in shape_reasons(node, extra_shapes=[_SHAPE]))
    ]


def test_no_test_asserts_only_that_something_is_there():
    files = [path for path in TESTS_DIR.rglob("test_*.py") if "test_meta" not in path.parts]
    assert len(files) > 100
    weak = [f"{path.relative_to(TESTS_DIR).as_posix()}::{name}" for path in files for name in _weak_tests(path.read_text(encoding="utf-8-sig"))]
    assert not weak, "assert what the result holds, not only that it is not empty: " + ", ".join(sorted(weak))


def test_the_rule_tells_a_count_from_a_value():
    assert _weak_tests("def test_a():\n    assert len(f()) > 0\n") == ["test_a"]
    assert _weak_tests("def test_b():\n    assert f() == [1]\n") == []
