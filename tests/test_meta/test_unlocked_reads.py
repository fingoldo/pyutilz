"""Reads that a lock has to cover, which the gates for writes do not see.

1. Globals that one function writes together under a module lock are read together: a function that reads two of them outside of the lock can see one
   from before and one from after a write.
2. ``if key in d`` followed by ``d[key]`` outside of a lock, in a module that also takes entries out of ``d``: another thread can do so in between.

A site that is safe for a reason the code does not show is marked on its line: ``# unlocked-read-ok: <reason>``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable, List, Set

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of, walk
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

SRC = Path(pyutilz.__file__).resolve().parent
MARKER = "# unlocked-read-ok:"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _is_lock(value: ast.AST) -> bool:
    return isinstance(value, ast.Call) and getattr(value.func, "attr", getattr(value.func, "id", None)) in ("Lock", "RLock")


def _under_lock(tree: ast.AST) -> Set[int]:
    """The ids of the nodes inside a ``with`` whose context is named like a lock."""
    out: Set[int] = set()
    for node in nodes_of(tree, ast.With, ast.AsyncWith):
        if any("lock" in ast.dump(item.context_expr).lower() for item in node.items):
            out.update(id(sub) for stmt in node.body for sub in walk(stmt))
    return out


def find_torn_reads(tree: ast.Module) -> List[int]:
    """Lines of functions that read, without the lock, two globals that are written together under it."""
    if not any(isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _is_lock(node.value) for node in tree.body):
        return []
    locked = _under_lock(tree)
    functions = nodes_of(tree, *FUNCTIONS)
    together: List[Set[str]] = []
    for function in functions:
        declared = {name for node in nodes_of(function, ast.Global) for name in node.names}
        written = {node.id for node in nodes_of(function, ast.Name) if isinstance(node.ctx, ast.Store) and node.id in declared and id(node) in locked}
        if len(written) > 1:
            together.append(written)
    found = []
    for function in functions:
        reads = [node for node in nodes_of(function, ast.Name) if isinstance(node.ctx, ast.Load) and id(node) not in locked]
        for group in together:
            seen = [node for node in reads if node.id in group]
            if len({node.id for node in seen}) > 1:
                found.append(min(node.lineno for node in seen))
                break
    return sorted(set(found))


def _index(node: ast.Subscript) -> str:
    """The dump of what stands in the brackets; Python 3.8 wraps it in ``ast.Index``."""
    return ast.dump(node.slice.value if type(node.slice).__name__ == "Index" else node.slice)


def find_test_then_read(tree: ast.Module) -> List[int]:
    """Lines of ``if key in d`` whose body reads ``d[key]`` without a lock, where the module also removes from ``d``."""
    shrinking: Set[str] = set()
    for node in nodes_of(tree, ast.Call, ast.Delete):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("pop", "popitem", "clear"):
                shrinking.add(ast.dump(node.func.value))
        else:
            shrinking.update(ast.dump(target.value) for target in node.targets if isinstance(target, ast.Subscript))
    locked = _under_lock(tree)
    found = []
    for node in nodes_of(tree, ast.If):
        if not (isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.In)):
            continue
        key, container = ast.dump(node.test.left), ast.dump(node.test.comparators[0])
        if container not in shrinking or id(node) in locked:
            continue
        for stmt in node.body:
            if any(
                isinstance(sub.ctx, ast.Load) and id(sub) not in locked and ast.dump(sub.value) == container and _index(sub) == key
                for sub in nodes_of(stmt, ast.Subscript)
            ):
                found.append(node.lineno)
                break
    return sorted(set(found))


def _unlocked_reads(root: Path, finder: Callable[[ast.Module], List[int]], min_files: int) -> List[str]:
    """What *finder* says of the files below *root*, without the lines that carry the marker."""

    def reads_in(parsed: ParsedFile) -> List[Finding]:
        lines = parsed.lines
        return [Finding(parsed.rel, line, "unlocked-read", lines[line - 1].strip()) for line in finder(parsed.tree) if MARKER not in lines[line - 1]]

    return [f"{one.path}:{one.line}  {one.message}" for one in findings_over(root, reads_in, min_files=min_files, allow_unparsed=False, use_git=None)]


@pytest.mark.parametrize("finder", [find_torn_reads, find_test_then_read], ids=["torn-read", "test-then-read"])
def test_no_unlocked_read(finder):
    found = _unlocked_reads(SRC, finder, min_files=150)
    assert not found, "\n".join(found)


TORN = """
import threading
_lock = threading.Lock()
_pool = _dsn = None

def close():
    global _pool, _dsn
    with _lock:
        _pool = None
        _dsn = None

def get():
    return _pool, _dsn

def get_locked():
    with _lock:
        return _pool, _dsn
"""

TEST_THEN_READ = """
def drop(key):
    cache.pop(key, None)

def get(key):
    if key in cache:
        return cache[key]

def get_locked(key):
    with lock:
        if key in cache:
            return cache[key]
"""


def test_the_finders_report_the_unlocked_function_and_not_its_locked_twin():
    assert find_torn_reads(ast.parse(TORN)) == [13]
    assert find_test_then_read(ast.parse(TEST_THEN_READ)) == [6]


def test_the_scan_shows_the_place_and_passes_over_a_marked_line(tmp_path):
    (tmp_path / "torn.py").write_text(TORN, encoding="utf-8")
    (tmp_path / "cached.py").write_text(TEST_THEN_READ, encoding="utf-8")
    (tmp_path / "marked.py").write_text(TEST_THEN_READ.replace("if key in cache:", f"if key in cache:  {MARKER} one thread", 1), encoding="utf-8")
    assert _unlocked_reads(tmp_path, find_torn_reads, min_files=3) == ["torn.py:13  return _pool, _dsn"]
    assert _unlocked_reads(tmp_path, find_test_then_read, min_files=3) == ["cached.py:6  if key in cache:"]
