"""pyutilz supports python 3.8, and two ``ast`` differences there fail only on the 3.8 legs.

* ``ast.unparse`` exists only from 3.9: an unguarded call raises AttributeError on 3.8.
* Up to 3.8 the parser wraps a subscript's contents in ``ast.Index``; reading ``Subscript.slice`` and expecting
  the inner expression matches nothing there (a rule silently goes dead) or loops (a helper that returns its
  input unchanged, then recurses on it).

Both reached CI in the code_audit scanners. The fixes are ``getattr(ast, "unparse", ast.dump)`` and
``_base._subscript_index``; this test keeps new code on them, on every leg rather than only on 3.8.
"""
from __future__ import annotations

import ast
from pathlib import Path

from py_ci_shared._core import Finding, ParsedFile, nodes_of, parent_of, parse_text
from py_ci_shared._core.gate_scan import findings_over

_SRC = Path(__file__).resolve().parents[2] / "src" / "pyutilz"


def _mentions(node: ast.AST, needle: str) -> bool:
    """True if *needle* appears as a name, attribute or string anywhere under *node*."""
    return any(needle in (getattr(sub, "id", None), getattr(sub, "attr", None), getattr(sub, "value", None)) for sub in nodes_of(node, ast.Name, ast.Attribute, ast.Constant))


def _violations(tree: ast.Module) -> "list[tuple[int, str]]":
    """``(line, what)`` for each 3.8-unsafe ``ast.unparse`` call or ``Subscript.slice`` read in the module."""

    def enclosing(node: ast.AST, kinds: tuple) -> "list[ast.AST]":
        chain = []
        above = parent_of(tree, node)
        while above is not None:
            if isinstance(above, kinds):
                chain.append(above)
            above = parent_of(tree, above)
        return chain

    found = []
    for node in nodes_of(tree, ast.Attribute):
        if node.attr == "unparse" and isinstance(node.value, ast.Name) and node.value.id == "ast":
            # Guarded when an enclosing conditional tests hasattr(ast, "unparse").
            tests = [n.test for n in enclosing(node, (ast.If, ast.IfExp))]
            if not any(_mentions(t, "hasattr") and _mentions(t, "unparse") for t in tests):
                found.append((node.lineno, "ast.unparse"))
        elif node.attr == "slice" and isinstance(node.ctx, ast.Load):
            # Guarded when the enclosing function handles the 3.8 wrapper itself (or IS the shared helper).
            funcs = enclosing(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            if not (funcs and _mentions(funcs[0], "Index")):
                found.append((node.lineno, ".slice"))
    return sorted(found)  # the walk is breadth-first, not source order


def _unsafe_uses_in(parsed: ParsedFile) -> "list[Finding]":
    return [Finding(parsed.rel, line, "py38-ast", f"{parsed.rel}:{line} {what}") for line, what in _violations(parsed.tree)]


def test_the_check_tells_guarded_from_unguarded():
    unsafe = '''
def label(node):
    return ast.unparse(node)

def key(sub):
    return sub.slice
'''
    safe = '''
def label(node):
    return getattr(ast, "unparse", ast.dump)(node)

def label2(node):
    return ast.unparse(node) if hasattr(ast, "unparse") else ast.dump(node)

def key(sub):
    index = sub.slice
    return index.value if isinstance(index, ast.Index) else index
'''
    assert [what for _, what in _violations(parse_text(unsafe))] == ["ast.unparse", ".slice"]
    assert _violations(parse_text(safe)) == []


def test_no_py38_unsafe_ast_use_in_the_package():
    offenders = [one.message for one in findings_over(_SRC, _unsafe_uses_in, min_files=150, allow_unparsed=False, use_git=None)]
    assert offenders == [], (  # audit-exempt: source_text_assertion -- the source is parsed and the violations are AST findings; the assertion is on those, not on a text substring
        "python 3.8 is supported: use getattr(ast, 'unparse', ast.dump)(node) instead of ast.unparse, and "
        "_base._subscript_index(node) instead of reading Subscript.slice directly:\n  " + "\n  ".join(offenders)
    )
