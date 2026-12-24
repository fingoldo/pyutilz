"""Every move that the tools of ``pyutilz.dev`` accept is made, and the program has to behave as before.

The tables are in ``tests/moved_code_samples.py``: one entry per construct that is easy to get wrong. A new construct needs a new entry and no new test.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import io
import re
import tokenize
from typing import List, Tuple

import pytest

from pyutilz.dev.reflow_prose import reflow_source
from tests.moved_code_samples import FUNCTIONS, METHODS, MODULES
from tests.moved_code_support import Workshop, try_extractions, try_moves

#: A function whose every statement uses a name declared ``global``, and one that asks for its own frame: no part of them means the same elsewhere.
NOTHING_MOVES = {"global_counter", "stack_and_frames"}


@pytest.mark.parametrize("name", [*FUNCTIONS, *METHODS])
def test_a_block_does_the_same_in_a_helper(name: str, tmp_path) -> None:
    """Each run of whole statements of the function is extracted if the plan has no problems."""
    with Workshop(tmp_path) as shop:
        accepted, wrong = try_extractions(shop, {**FUNCTIONS, **METHODS}[name])
    assert not wrong, "\n\n".join(wrong)
    assert bool(accepted) == (name not in NOTHING_MOVES), f"{accepted} ranges were accepted"


@pytest.mark.parametrize("name", [name for name, sample in FUNCTIONS.items() if "NameError" not in sample.source])
def test_a_block_does_the_same_with_the_variables_on_an_object(name: str, tmp_path) -> None:
    """State mode: the helper and the rest of the function use ``state.x`` for ``x``. (A missing attribute is an AttributeError, so functions that catch
    NameError are left out.)"""
    with Workshop(tmp_path) as shop:
        accepted, wrong = try_extractions(shop, FUNCTIONS[name], on_state=True)
    assert not wrong, "\n\n".join(wrong)
    assert bool(accepted) == (name not in NOTHING_MOVES), f"{accepted} ranges were accepted"


@pytest.mark.parametrize("name", MODULES)
def test_a_module_in_two_files_does_the_same(name: str, tmp_path) -> None:
    """Each run of definitions is split off and each function carved out; the module has to offer the same names and to answer the same calls."""
    with Workshop(tmp_path) as shop:
        accepted, wrong = try_moves(shop, MODULES[name])
    assert not wrong, "\n\n".join(wrong)
    assert accepted, "no move was accepted"


def _code_of(source: str) -> List[Tuple[int, str]]:
    """The tokens of the source without comments and layout, a docstring as its words."""
    out = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        text = token.string
        if token.type in (tokenize.COMMENT, tokenize.NL, tokenize.INDENT):
            continue
        if token.type == tokenize.STRING and text.lstrip("rRuU")[:3] in ('"""', "'''"):
            text = _words(ast.literal_eval(text))
        out.append((token.type, text))
    return out


def _words(text: str) -> str:
    """The words of a text; one that was broken at its hyphen at the end of a line counts as one word."""
    return re.sub(r"(?<=[A-Za-z])- (?=[A-Za-z])", "-", " ".join(text.split()))


def _comments_of(source: str) -> str:
    """The words of all comments."""
    return _words(" ".join(t.string.lstrip("#") for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type == tokenize.COMMENT))


@pytest.mark.parametrize(
    ("module", "width", "measure"), [("textwrap", 100, "line"), ("functools", 160, "text"), ("contextlib", 60, "line"), ("random", 160, "line")]
)
def test_a_rewrap_changes_no_code_and_no_word(module: str, width: int, measure: str) -> None:
    """Modules with all kinds of comments and docstrings: the code and the words stay, something is rewrapped, and a second pass finds nothing more to do."""
    source = inspect.getsource(importlib.import_module(module))
    refusals: List[str] = []

    new = reflow_source(source, width, measure, refusals)

    assert not refusals
    assert new.count("\n") != source.count("\n"), "nothing was rewrapped, so nothing was tested"  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
    assert _code_of(new) == _code_of(source)  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
    assert _comments_of(new) == _comments_of(source)  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
    assert reflow_source(new, width, measure) == new  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
