"""An exception class that a package exports is raised somewhere below ``src/pyutilz``.

One that nothing raises is dead, or a promise that the code never keeps: ``LLMTruncationError`` was specified, exported and
raised nowhere for a whole wave. The roots of the domains are exempt, because they exist to be caught.
"""

from __future__ import annotations

import ast
import importlib
from functools import lru_cache
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of
from py_ci_shared._core.gate_scan import findings_over

import pyutilz
from tests.test_meta.test_facade_and_exception_root_integrity import exception_classes, exception_domains, unraised_exports

SRC_DIR = Path(pyutilz.__file__).resolve().parent

# Exception classes that are defined and exported here for a DOWNSTREAM project to raise. An entry names that project.
_RAISED_BY_DOWNSTREAM_ONLY: frozenset[str] = frozenset()


def _raises_in(parsed: ParsedFile) -> list[Finding]:
    """The names in ``raise <Name>(...)`` and ``raise <Name>`` of one file."""
    found = []
    for node in nodes_of(parsed.tree, ast.Raise):
        target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        name = getattr(target, "attr", getattr(target, "id", None)) if isinstance(target, (ast.Name, ast.Attribute)) else None
        if name is not None:
            found.append(Finding(parsed.rel, node.lineno, "raises", name))
    return found


@lru_cache(maxsize=2)
def _raised_names(root: Path, min_files: int) -> frozenset[str]:
    return frozenset(one.message for one in findings_over(root, _raises_in, min_files=min_files, allow_unparsed=False, use_git=None))


@pytest.mark.parametrize("domain", exception_domains())
def test_every_exported_exception_is_raised_somewhere(domain: str) -> None:
    package = importlib.import_module(f"pyutilz.{domain}")
    unraised = unraised_exports(exception_classes(domain), getattr(package, "__all__", ()), _raised_names(SRC_DIR, min_files=150), _RAISED_BY_DOWNSTREAM_ONLY)
    assert not unraised, (
        f"{domain}/exceptions.py exports {unraised} but nothing under src/pyutilz/ ever raises them -- "
        "either the raise site was lost, or add the class to _RAISED_BY_DOWNSTREAM_ONLY naming the consumer that raises it."
    )


def test_the_scan_finds_what_is_raised(tmp_path: Path) -> None:
    (tmp_path / "work.py").write_text("raise Called('x')\nraise errors.Dotted\ntry:\n    pass\nexcept Caught:\n    raise\nraise make()()\n", encoding="utf-8")
    assert _raised_names(tmp_path, min_files=1) == {"Called", "Dotted"}
