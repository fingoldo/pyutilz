"""Every module of ``pyutilz.llm`` that makes an HTTP client is in the table that ``tests/llm/test_every_client.py`` runs through.

The rules for a client (which failure is asked for again, for how long, what an answer that was cut off becomes) used to be tested per client and per case that
somebody had reported, so each client knew another part of them. The table holds all to the same rules, and is worth as much as it is complete.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of, parse_text
from py_ci_shared._core.gate_scan import findings_over

pytest.importorskip("httpx")

from tests.llm_clients_support import LOOKUPS, WAYS

LLM = Path(__file__).resolve().parents[2] / "src" / "pyutilz" / "llm"
#: What makes a client, or sends a request with one that httpx or requests make for it.
_CLIENTS = frozenset({"Client", "AsyncClient", "AsyncAnthropic", "Anthropic", "OpenAI", "AsyncOpenAI", "Session", "ClientSession"})
_SENDERS = frozenset({"get", "post", "put", "patch", "delete", "head", "request", "stream"})
_LIBRARIES = frozenset({"httpx", "httpx2", "requests", "aiohttp"})
#: Makes a client without being one that answers: a count of tokens, whose failure gives an estimate.
_ONLY_COUNTS = "_claude_code_account"


def _makes_a_client(tree: ast.Module) -> bool:
    """Whether the module calls the constructor of an HTTP client or of an SDK, or a function of ``httpx`` or ``requests`` that sends a request."""
    for node in nodes_of(tree, ast.Call):
        if not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        library = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
        if node.func.attr in _CLIENTS or (library in _LIBRARIES and node.func.attr in _SENDERS):
            return True
    return False


def _client_makers_in(parsed: ParsedFile) -> list[Finding]:
    return [Finding(parsed.rel, 1, "makes-a-client", parsed.rel[: -len(".py")].replace("/", "."))] if _makes_a_client(parsed.tree) else []


def _modules_with_a_client(root: Path, min_files: int) -> set[str]:
    return {one.message for one in findings_over(root, _client_makers_in, min_files=min_files, allow_unparsed=False, use_git=None)}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("client = httpx.Client(timeout=1)", True),
        ("client = anthropic.AsyncAnthropic(api_key=key)", True),
        ("reply = pkg.httpx.get(url)", True),
        ("reply = requests.post(url)", True),
        ("limits = httpx.Limits()", False),
        ("value = headers.get('x')", False),
    ],
)
def test_the_scan_knows_a_client_when_it_sees_one(source, expected):
    assert _makes_a_client(parse_text(source)) is expected


def test_every_module_that_makes_a_client_is_tried_or_is_a_lookup():
    assert _modules_with_a_client(LLM, min_files=40) == {way.module for way in WAYS.values()} | set(LOOKUPS) | {_ONLY_COUNTS}


def test_every_provider_of_the_factory_is_tried():
    from pyutilz.llm.factory import _PROVIDER_MODULES

    names = {"anthropic": "Claude", "gemini": "Gemini", "deepseek": "DeepSeek, buffered", "xai": "xAI, buffered", "openai": "OpenAI, buffered", "openrouter": "OpenRouter, buffered"}
    assert set(_PROVIDER_MODULES) == {*names, "claude-code"}, "the last one starts a program and has no HTTP client"
    assert set(names.values()) <= set(WAYS)
