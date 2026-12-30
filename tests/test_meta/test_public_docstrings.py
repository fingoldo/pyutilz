"""E1 — meta-test that the set of public symbols WITHOUT a docstring
doesn't grow.

Snapshot-style: the baseline captures the current state on first run.
A future commit that adds a new public ``def`` / ``class`` without a
docstring fails the test. Removing a symbol from the missing-docstring
list (i.e. adding a docstring) is silent (and a refresh prompt is
printed for the user to commit). This lets the codebase grow toward
full coverage without blocking unrelated work on a 100+-item cleanup.

Refresh after intentionally accepting more missing docstrings (rare):

  pytest tests/test_meta/test_public_docstrings.py --refresh-docstring-baseline
"""

from __future__ import annotations

import ast
from pyutilz.core import jsonlib
import sys
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

PYUTILZ_DIR = Path(pyutilz.__file__).resolve().parent
_BASELINE_PATH = Path(__file__).resolve().parent / "_docstring_baseline.json"

_EXEMPT_FILES = {"version.py", "__init__.py", "__main__.py"}
def _refresh_requested() -> bool:
    return "--refresh-docstring-baseline" in sys.argv


def _has_docstring(node) -> bool:
    if not getattr(node, "body", None):
        return False
    first = node.body[0]
    return isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)


def _undocumented_in(parsed: ParsedFile) -> list[Finding]:
    if parsed.path.name in _EXEMPT_FILES:
        return []
    public = [node for node in parsed.tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_")]
    return [Finding(parsed.rel, node.lineno, "undocumented", f"{parsed.rel}::{node.name}") for node in public if not _has_docstring(node)]


def _build_missing_set(root: Path, min_files: int) -> set[str]:
    return {one.message for one in findings_over(root, _undocumented_in, min_files=min_files, allow_unparsed=False, use_git=None)}


def test_no_new_undocumented_public_symbols():
    current = _build_missing_set(PYUTILZ_DIR, min_files=150)

    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(
            jsonlib.dumps(sorted(current), indent=True),
            encoding="utf-8",
        )
        pytest.skip(f"docstring baseline refreshed at {_BASELINE_PATH.name} " f"({len(current)} undocumented symbols)")

    baseline = set(jsonlib.loads(_BASELINE_PATH.read_text(encoding="utf-8")))
    new = sorted(current - baseline)
    fixed = sorted(baseline - current)

    if fixed:
        sys.stderr.write(
            f"\n[test_no_new_undocumented_public_symbols] "
            f"{len(fixed)} symbol(s) DRAINED — they now have docstrings:\n  "
            + "\n  ".join(fixed[:15])
            + (f"\n  ... and {len(fixed) - 15} more" if len(fixed) > 15 else "")
            + f"\n  Refresh baseline to lock in: pytest "
            f"tests/test_meta/test_public_docstrings.py "
            f"--refresh-docstring-baseline\n"
        )

    if new:
        pytest.fail(
            f"{len(new)} new public symbol(s) WITHOUT a docstring — every "
            f"public def/class should have at least a one-line description. "
            f"Add a docstring, or refresh the baseline if intentional:\n  "
            + "\n  ".join(new[:30])
            + (f"\n  ... and {len(new) - 30} more" if len(new) > 30 else "")
        )


def test_the_scan_finds_a_public_symbol_that_lacks_it(tmp_path):
    source = "def told():\n    'It tells.'\ndef silent(): ...\nclass Silent: ...\ndef _private(): ...\n"
    for name in ("api.py", "__init__.py"):
        (tmp_path / name).write_text(source, encoding="utf-8")
    assert _build_missing_set(tmp_path, min_files=1) == {"api.py::silent", "api.py::Silent"}
