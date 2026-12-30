"""A batch method builds its requests on a path of its own, so options, limits and repairs can exist on one path only.

Every class of ``pyutilz.llm`` with a batch method names here the test that sends one request both ways and compares, or that shows what the batch does with
an option. A new batch method fails this until it has one.
"""

from __future__ import annotations

import ast
from pathlib import Path

from py_ci_shared._core import Finding, ParsedFile, nodes_of, parse_file
from py_ci_shared._core.gate_scan import findings_over

REPO = Path(__file__).resolve().parents[2]
LLM = REPO / "src" / "pyutilz" / "llm"
_BATCH_METHODS = frozenset({"generate_batch", "generate_message_batch"})

#: (class, method) -> the tests of it, ``path::function``, or why there is none yet.
_COMPARED = {
    ("LLMProvider", "generate_batch"): ["tests/llm/test_llm_core_audit_20260926_progress.py::test_unknown_keys_are_reported", "tests/llm/test_llm_core_audit_20260926_progress.py::test_forwards_optional_options_only_when_present"],
    ("MessageBatchesMixin", "generate_message_batch"): [
        "tests/llm/test_anthropic_batches.py::test_an_item_is_what_the_single_call_sends",
        "tests/llm/test_anthropic_batches.py::test_unknown_keys_are_named_once",
        "tests/llm/test_anthropic_batches.py::test_the_refused_requests_are_sent_again_as_the_model_takes_them",
    ],
    ("ClaudeCodeProvider", "generate_batch"): "the Claude Code provider is changed by another piece of work; the comparison comes with it",
}


def _batch_methods_in(parsed: ParsedFile) -> list[Finding]:
    """One finding for each batch method of the file: its class as the rule, its name as the message."""
    return [
        Finding(parsed.rel, item.lineno, node.name, item.name)
        for node in nodes_of(parsed.tree, ast.ClassDef)
        for item in node.body
        if isinstance(item, ast.AsyncFunctionDef) and item.name in _BATCH_METHODS
    ]


def _batch_methods(root: Path, min_files: int) -> set[tuple[str, str]]:
    return {(one.rule, one.message) for one in findings_over(root, _batch_methods_in, min_files=min_files, allow_unparsed=False, use_git=None)}


def test_every_batch_method_has_a_comparison_with_the_single_call():
    found = _batch_methods(LLM, min_files=40)
    assert found, "no batch method was found: the search is broken"
    assert found == set(_COMPARED), f"without a comparison: {sorted(found - set(_COMPARED))}; named for a method that is gone: {sorted(set(_COMPARED) - found)}"


def test_the_named_tests_exist():
    references = [reference for tests in _COMPARED.values() if not isinstance(tests, str) for reference in tests]
    assert references
    for reference in references:
        path, name = reference.split("::")
        functions = {node.name for node in nodes_of(parse_file(REPO / path), ast.FunctionDef, ast.AsyncFunctionDef)}
        assert name in functions, reference


def test_the_search_finds_a_batch_method_and_no_other(tmp_path):
    (tmp_path / "new.py").write_text("class New:\n    async def generate_batch(self): ...\n    async def generate(self): ...\n", encoding="utf-8")
    assert _batch_methods(tmp_path, min_files=1) == {("New", "generate_batch")}
