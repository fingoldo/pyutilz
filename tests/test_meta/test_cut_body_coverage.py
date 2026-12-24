"""A body can end early without an error: ``http.client`` read in pieces, urllib3 before 2 and a zlib object all take a part for the whole.

Every function of ``pyutilz`` that reads a body or unpacks a stream in pieces names here the test that gives it a cut one. A new such function fails this
until it has one.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "pyutilz"
_IN_PIECES = frozenset({"iter_content", "iter_bytes", "iter_raw", "aiter_bytes", "aiter_raw", "copyfileobj", "decompressobj", "_read_capped", "read_chunked", "stream"})

#: (module, function) -> the test with a cut body, ``path::function``, or why a cut body cannot reach it.
_CUT = {
    ("core/serialization.py", "_decompress_capped"): "tests/test_serialization_survivors.py::test_a_truncated_stream_raises_instead_of_looping",
    ("llm/_openai_compat_stream.py", "_stream_attempt"): "tests/llm/test_openai_compat_stream.py::test_a_stream_that_closes_in_the_middle_is_an_error",
    ("llm/openrouter_speech.py", "_read_capped"): "tests/llm/test_openrouter_speech_audit.py::test_e13_body_shorter_than_content_length_is_truncated_and_retried",
    ("llm/openrouter_speech.py", "_send"): "tests/llm/test_openrouter_speech_audit.py::test_e13_body_shorter_than_content_length_is_truncated_and_retried",
    ("web/cached_client.py", "_open_and_read"): "tests/test_cached_client_replies.py::test_half_a_document_is_neither_returned_nor_stored",
    ("web/web/downloads.py", "_copy_body"): "tests/web/test_downloads.py::test_a_failure_leaves_the_older_file_and_nothing_else",
    ("dev/attempt_archive.py", "_archived_stream"): "the stream is one of attempt records in memory, no body of a server",
    ("dev/attempt_archive.py", "archived_stream"): "the stream is one of attempt records in memory, no body of a server",
    ("system/incremental_backup.py", "_copy_hashed"): "it copies a local file and hashes what it copies; no length is announced by anyone",
}


def _readers() -> set[tuple[str, str]]:
    found = set()
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls = {getattr(call.func, "attr", getattr(call.func, "id", None)) for call in ast.walk(node) if isinstance(call, ast.Call)}
            if calls & _IN_PIECES:
                found.add((path.relative_to(SRC).as_posix(), node.name))
    return found


def test_every_reader_in_pieces_has_a_test_with_a_cut_body():
    found = _readers()
    assert found, "no reader was found: the search is broken"
    assert found == set(_CUT), f"without a cut-body test: {sorted(found - set(_CUT))}; named but gone: {sorted(set(_CUT) - found)}"


def test_the_named_tests_exist():
    references = [reference for reference in _CUT.values() if "::" in reference]
    assert references
    for reference in references:
        path, name = reference.split("::")
        nodes = ast.walk(ast.parse((REPO / path).read_text(encoding="utf-8-sig")))
        assert name in {node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}, reference
