"""Meta-test proposed after the 2026-07-21 audit round 2 meta-test review: a module-level global
(or ``self.<attr>``) that's provably resource-holding (``.close()`` is called on it somewhere in
the module/class) must be closed BEFORE being reassigned to a freshly constructed replacement, not
just dropped.

Class this catches: this generalizes ``web.web``'s session-rotation leak fixed earlier this round
-- ``get_new_session()``'s ``sess = requests.Session()`` used to drop the previous
``requests.Session`` (owning an open urllib3 connection pool) with no ``.close()``, leaking
sockets every time a new session was rotated in. Implementing and running this check surfaced one
more real instance beyond the original audit: ``database.redislib.rconnect()`` reassigning the
module-level ``rc`` to a fresh ``redis.Redis`` client without closing the previous one -- now
fixed (mirrors ``web.init_vars()``'s ``old_sess.close()`` pattern).

Mechanism: for each name proven resource-holding (a bare global reassigned via ``global X`` with a
``X.close()`` call somewhere in the SAME module; or a ``self.<attr>`` with a
``self.<attr>.close()`` call somewhere in the SAME class), find every ``X = <Call>(...)``
reassignment to a FRESH constructed value (excluding ``__init__``/``__new__``, which are the
initial construction, not a rotation) and require SOME ``.close()`` call to exist in the same
function body -- proving the old value gets a chance to be released, even if via an intermediate
``old = X`` rename (the common "capture-then-null-out-then-close" idiom).

Deliberately restricted to bare module globals and ``self.<attr>`` (NOT arbitrary local
variables): an earlier, broader design also flagged local-variable reassignments sharing a name
with some OTHER function's ``.close()``-called local (e.g. ``llm.factory._schedule_provider_close``'s
purely-local ``loop = asyncio.get_running_loop()`` got flagged purely because a DIFFERENT function
in the same file, ``_close_cached_providers``, happens to have an unrelated local also named
``loop`` that it does close) -- a false positive from conflating same-named locals across
unrelated functions. Scoping to declared globals / instance attributes (persistent state that
genuinely gets "rotated" over a value's lifetime, unlike a fresh-each-call local) eliminates that
false positive and matches the actual bug class this test exists to catch.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_SRC_DIR = Path(pyutilz.__file__).resolve().parent


def _close_calls(node: ast.AST) -> list[ast.expr]:
    """What ``.close()`` is called on anywhere below *node*."""
    return [call.func.value for call in nodes_of(node, ast.Call) if isinstance(call.func, ast.Attribute) and call.func.attr == "close"]


def _module_scope_findings(tree: ast.Module, rel: str) -> list[str]:
    module_close_names = {recv.id for recv in _close_calls(tree) if isinstance(recv, ast.Name)}

    out: list[str] = []
    for fn in nodes_of(tree, ast.FunctionDef, ast.AsyncFunctionDef):
        globals_here = {name for stmt in nodes_of(fn, ast.Global) for name in stmt.names}
        relevant = globals_here & module_close_names
        if not relevant or any(isinstance(recv, ast.Name) for recv in _close_calls(fn)):
            continue
        for stmt in nodes_of(fn, ast.Assign):
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in relevant and isinstance(stmt.value, ast.Call):
                out.append(f"{rel}:{stmt.lineno} global {stmt.targets[0].id}")
    return out


def _class_scope_findings(tree: ast.Module, rel: str) -> list[str]:
    out: list[str] = []
    for cls in nodes_of(tree, ast.ClassDef):
        close_attrs = {recv.attr for recv in _close_calls(cls) if isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name) and recv.value.id == "self"}
        if not close_attrs:
            continue
        for method in cls.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) or method.name in ("__init__", "__new__") or _close_calls(method):
                continue
            for stmt in nodes_of(method, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.value, ast.Call):
                    continue
                t = stmt.targets[0]
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" and t.attr in close_attrs:
                    out.append(f"{rel}:{stmt.lineno} {cls.name}.self.{t.attr}")
    return out


def _leaked_reassignments_in(parsed: ParsedFile) -> list[Finding]:
    rel = f"src/pyutilz/{parsed.rel}"
    return [Finding(parsed.rel, 1, "leaked-resource", text) for text in _module_scope_findings(parsed.tree, rel) + _class_scope_findings(parsed.tree, rel)]


def _find_leaked_reassignments(root: Path, min_files: int) -> list[str]:
    return [one.message for one in findings_over(root, _leaked_reassignments_in, min_files=min_files, allow_unparsed=False, use_git=None)]


def test_no_resource_reassignment_without_close():
    found = _find_leaked_reassignments(_SRC_DIR, min_files=150)
    if found:
        pytest.fail(
            f"{len(found)} resource-holding global/self.attr reassigned to a fresh constructed "
            f"value with no .close() call anywhere in the same function -- the previous value's "
            f"underlying resource (socket, connection pool, file handle) leaks every time this "
            f"runs. Capture the old value before reassigning and close it (see "
            f"web.init_vars()'s old_sess.close() / database.redislib.rconnect()'s "
            f"old_rc.close()):\n  " + "\n  ".join(found)
        )


def test_the_scan_finds_a_replacement_that_closes_nothing(tmp_path):
    source = """
def rotate():
    global session
    session = Session()

def careful():
    global session
    old = session
    session = Session()
    old.close()

def stop():
    session.close()

class Pool:
    def __init__(self):
        self.client = Client()

    def renew(self):
        self.client = Client()

    def forget(self):
        self.client = None

    def close(self):
        self.client.close()
"""
    (tmp_path / "pool.py").write_text(source, encoding="utf-8")
    assert _find_leaked_reassignments(tmp_path, min_files=1) == ["src/pyutilz/pool.py:4 global session", "src/pyutilz/pool.py:20 Pool.self.client"]
