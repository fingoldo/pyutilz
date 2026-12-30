"""An async HTTP or SDK client belongs to the event loop that opened its connections, so nothing may keep one for all loops.

``PerLoopHTTPClient`` (``llm/_descriptors.py``) gives each loop a client of its own and closes it when the loop ends. It was written for the
providers that share one HTTP client, and three other classes went on keeping theirs in a plain attribute: the next ``asyncio.run`` on the
same object failed with "Event loop is closed". To assign a client to an attribute that has the descriptor is no better, because every loop
gets an assigned one as it is.

The rule reads the source. What a constructor of :data:`ASYNC_CLIENTS` makes must not go into an attribute, an item, or a name of a module or
a class. A function may return one, as the ``build`` method of the descriptor does, and may use one that it closes itself.
``tests/llm/test_per_loop_client.py`` tries the classes that have the descriptor on one loop after the other.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator

import pytest
from py_ci_shared._core import Finding, ParsedFile, child_nodes, nodes_of, parse_text
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_SRC_DIR = Path(pyutilz.__file__).resolve().parent

#: The constructors, by the end of their dotted name. A bare ``Client`` can be anything, so that of google-genai is named with its module.
ASYNC_CLIENTS = ("AsyncClient", "DefaultAsyncHttpxClient", "AsyncAnthropic", "AsyncOpenAI", "ClientSession", "genai.Client")


def _dotted(node: ast.AST) -> str:
    """``a.b.c`` for such an expression, else an empty string."""
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def _makes_a_client(value: ast.AST) -> bool:
    """Whether the expression calls such a constructor, also as a part of it; a lambda makes nothing yet."""
    if isinstance(value, ast.Lambda):
        return False
    if isinstance(value, ast.Call) and f".{_dotted(value.func)}".endswith(tuple(f".{name}" for name in ASYNC_CLIENTS)):
        return True
    return any(_makes_a_client(child) for child in child_nodes(value))


def _is_kept(target: ast.AST, shared_names: set[str] | None) -> bool:
    """Whether the target outlives the function that assigns it. ``shared_names`` are its ``global`` and ``nonlocal`` names, None outside a function."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_is_kept(element, shared_names) for element in target.elts)
    if isinstance(target, ast.Name):
        return shared_names is None or target.id in shared_names
    return isinstance(target, (ast.Attribute, ast.Subscript))


def _assignments(node: ast.AST, shared_names: set[str] | None = None) -> Iterator[tuple[int, ast.AST, list[ast.AST], set[str] | None]]:
    """``(line, value, targets, shared names)`` of every assignment below ``node``."""
    for child in child_nodes(node):
        if isinstance(child, ast.Assign):
            yield child.lineno, child.value, list(child.targets), shared_names
        elif isinstance(child, (ast.AnnAssign, ast.NamedExpr)) and child.value is not None:
            yield child.lineno, child.value, [child.target], shared_names
        names = shared_names
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = {name for part in nodes_of(child, ast.Global, ast.Nonlocal) for name in part.names}
        elif isinstance(child, ast.ClassDef):
            names = None
        yield from _assignments(child, names)


def find_kept_async_clients(tree: ast.Module) -> list[int]:
    """The lines of the module that keep an async client for whatever event loop comes next."""
    return [line for line, value, targets, names in _assignments(tree) if _makes_a_client(value) and any(_is_kept(target, names) for target in targets)]


def _kept_clients_in(parsed: ParsedFile) -> list[Finding]:
    return [Finding(parsed.rel, line, "kept-async-client", f"pyutilz/{parsed.rel}:{line}") for line in find_kept_async_clients(parsed.tree)]


def test_no_async_client_is_kept_for_all_event_loops():
    kept = [one.message for one in findings_over(_SRC_DIR, _kept_clients_in, min_files=150, allow_unparsed=False, use_git=None)]
    assert not kept, f"declare the attribute as a PerLoopHTTPClient and make the client in its build method: {kept}"


@pytest.mark.parametrize(
    "source",
    [
        "class P:\n    def __init__(self):\n        self.client = anthropic.AsyncAnthropic(api_key=self.api_key, max_retries=0)",
        "class P:\n    def __init__(self):\n        self.client = genai.Client(api_key=self.api_key)",
        "class P:\n    def _async_client(self):\n        if self._aclient is None:\n            self._aclient = httpx.AsyncClient(**self._aclient_kwargs)\n        return self._aclient",
        "class P:\n    def __init__(self, client=None):\n        self._client = client or AsyncClient(timeout=5)",
        "class P:\n    client: httpx.AsyncClient = httpx.AsyncClient()",
        "CLIENT = httpx.AsyncClient()",
        "def get():\n    global _client\n    _client = httpx.AsyncClient()\n    return _client",
        "def get(url):\n    _SESSIONS[url] = session = aiohttp.ClientSession()\n    return session",
        "class P:\n    def __init__(self):\n        self._sync, self._async = httpx.Client(), httpx.AsyncClient()",
    ],
    ids=["Anthropic", "Gemini", "decisions", "own or given", "class attribute", "module", "global", "one per address", "pair"],
)
def test_the_rule_finds_a_client_that_is_kept(source):
    assert len(find_kept_async_clients(parse_text(source))) == 1


@pytest.mark.parametrize(
    "source",
    [
        "class P:\n    _client = PerLoopHTTPClient()\n    def _new_client(self):\n        return httpx.AsyncClient(base_url=self._base_url)",
        "async def get(url):\n    async with httpx.AsyncClient() as client:\n        return await client.get(url)",
        "async def get(url):\n    client = httpx.AsyncClient()\n    try:\n        return await client.get(url)\n    finally:\n        await client.aclose()",
        "class P:\n    def __init__(self):\n        self._client = httpx.Client()",
        "class P:\n    def __init__(self):\n        self._make = lambda: httpx.AsyncClient()",
        "client = storage.Client()",
    ],
    ids=["build method", "async with", "closed by the function", "synchronous", "factory", "another Client"],
)
def test_the_rule_lets_these_pass(source):
    assert find_kept_async_clients(parse_text(source)) == []
