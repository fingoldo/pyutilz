"""Servers for the tests of the LLM providers. No test that uses them needs a network.

:class:`Server` answers inside the process, below the real httpx client and the real retry policy. :class:`LoopbackServer` is a real one on the loopback
address, for what depends on connections: who keeps them, who closes them, and which proxy they go through. :class:`ScriptedServer` is one that answers as it
is told, for a client that cannot be replaced.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import importlib
import math
import queue
import socket
import threading
import time
from typing import Any, Callable, Dict, NamedTuple

import pytest

from pyutilz.core import jsonlib

httpx = pytest.importorskip("httpx")
tenacity = pytest.importorskip("tenacity")

# anyio, which is under httpx, loads its half for asyncio with the first connection of the process, and that binds ``asyncio.sleep`` as it is at the moment.
# In a test with :class:`VirtualTime` it would be the replaced one, for all tests that follow. The pytest plugin of newer releases has loaded it by then, that of the
# last release for Python 3.8 has not.
with contextlib.suppress(ImportError):
    importlib.import_module("anyio._backends._asyncio")

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

#: The providers that share the OpenAI-compatible client, by the name in their messages.
COMPATIBLE_PROVIDERS = ("OpenAI", "DeepSeek", "xAI", "OpenRouter")


async def _sleep_by_name(seconds: float) -> None:
    """``asyncio.sleep`` as it is when the pause begins, so that :class:`VirtualTime` can replace it."""
    await asyncio.sleep(seconds)  # wallclock-ok: the real pause under the virtual clock's name


def _let_tenacity_sleep_by_name() -> None:
    """tenacity before 8.3 binds ``asyncio.sleep`` when it is imported: without this, its pauses are real ones whatever a test puts there."""
    init = tenacity.AsyncRetrying.__init__
    init.__defaults__ = tuple(_sleep_by_name if value is asyncio.sleep else value for value in init.__defaults__ or ())


_let_tenacity_sleep_by_name()


def without_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the proxies of the machine out of the environment: a server on the loopback address is not to be asked for through one."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def make_provider(monkeypatch: pytest.MonkeyPatch, name: str, **kwargs: Any) -> Any:
    """A provider with a made-up key. OpenRouter gets a catalogue with one model and an empty list of endpoints, so that nothing asks the network for them."""
    key = "test-key"  # pragma: allowlist secret
    if name == "OpenAI":
        from pyutilz.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(api_key=key, model="gpt-5-mini", **kwargs)
    if name == "DeepSeek":
        from pyutilz.llm.deepseek_provider import DeepSeekProvider

        return DeepSeekProvider(api_key=key, **kwargs)
    if name == "xAI":
        from pyutilz.llm.xai_provider import XAIProvider

        return XAIProvider(api_key=key, **kwargs)
    import pyutilz.llm.openrouter_provider as openrouter
    from pyutilz.llm.openrouter_provider import _endpoint_prices

    model = "vendor/model-1"
    entry = {
        "id": model,
        "supported_parameters": ["max_tokens", "temperature", "response_format", "structured_outputs", "tools", "tool_choice"],
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        "top_provider": {"context_length": 100_000, "max_completion_tokens": 8_000},
    }
    monkeypatch.setattr(openrouter, "_MODELS_CATALOGUE", {model: entry})
    monkeypatch.setattr(openrouter, "_MODELS_CATALOGUE_FETCHED_AT", math.inf)
    monkeypatch.setitem(_endpoint_prices._CACHE, model, (math.inf, []))
    return openrouter.OpenRouterProvider(api_key=key, model=model, **kwargs)


def reply(
    status: int = 200, body: Any = None, *, text: str | None = None, pieces: list[bytes] | None = None, headers: dict[str, str] | None = None
) -> Callable[[], Any]:
    """Builds one reply, anew for each request, because the body of an httpx response can be read only once. ``pieces``: a body that arrives bit by bit."""

    async def arriving() -> Any:
        for piece in pieces or []:
            yield piece

    def build() -> Any:
        if pieces is not None:
            return httpx.Response(status, content=arriving(), headers=headers)
        if text is not None:
            return httpx.Response(status, text=text, headers=headers)
        return httpx.Response(status, json=body, headers=headers)

    return build


def answer(message: dict[str, Any], finish_reason: str | None = "stop", *, usage: dict[str, Any] | None = USAGE, **top: Any) -> Callable[[], Any]:
    """An ordinary, not streamed completion."""
    choice = {"index": 0, "message": message, "finish_reason": finish_reason}
    return reply(body={"id": "gen-1", "choices": [choice], **({"usage": usage} if usage else {}), **top})


def events(*chunks: Any, done: bool = True, end: str = "\n\n") -> str:
    """The text of an event stream. A chunk is a dict, or the text of a data line that is no JSON."""
    lines = ["data: " + (chunk if isinstance(chunk, str) else jsonlib.dumps(chunk)) for chunk in chunks]
    return "".join(line + end for line in [*lines, *(["data: [DONE]"] if done else [])])


def delta(finish_reason: str | None = None, *, index: int = 0, **fields: Any) -> dict[str, Any]:
    """One chunk of a stream with a piece of the message."""
    return {"id": "gen-1", "choices": [{"index": index, "delta": fields, "finish_reason": finish_reason}]}


def streamed(*chunks: Any, done: bool = True) -> Callable[[], Any]:
    """A streamed reply that arrives in one piece."""
    return reply(pieces=[events(*chunks, done=done).encode("utf-8")], headers={"content-type": "text/event-stream"})


class Server:
    """Answers each request with the next of ``replies``, the last one again and again, and keeps what was asked. An exception among them is raised."""

    def __init__(self, *replies: Any) -> None:
        self._replies = list(replies)
        self.bodies: list[dict[str, Any]] = []
        self.paths: list[str] = []

    def __call__(self, request: Any) -> Any:
        self.bodies.append(jsonlib.loads(request.content))
        self.paths.append(request.url.path)
        current = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(current, BaseException):
            raise current
        return current()

    def serve(self, provider: Any) -> Any:
        """Connect ``provider`` to this server, and return it."""
        provider._client = httpx.AsyncClient(base_url="https://llm.example", transport=httpx.MockTransport(self))
        return provider


async def ask(provider: Any, stream: bool, prompt: str = "q", **kwargs: Any) -> str:
    """The whole answer of ``generate``, or of ``generate_stream`` put together."""
    if not stream:
        return str(await provider.generate(prompt, **kwargs))
    return "".join([piece async for piece in provider.generate_stream(prompt, **kwargs)])


#: What :class:`LoopbackServer` answers, by a part of the address. A list holds the events of a stream.
_LOOPBACK_ANSWERS: dict[str, Any] = {
    "/chat/completions": {"id": "gen-1", "choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}], "usage": USAGE},
    "/messages": [
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5", "content": [],
                                              "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ],
    ":generateContent": {
        "candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    },
    "/decisions": {"id": "gen-1", "answers": {"q": {"type": "noul", "noul": 0.5}}, "usage": {"input_tokens": 1, "output_tokens": 1, "cost": 0.0}},
}


class _KeepsConnections(http.server.BaseHTTPRequestHandler):
    """Answers every POST on a connection until the client closes it."""

    protocol_version = "HTTP/1.1"
    server: LoopbackServer

    def setup(self) -> None:
        super().setup()
        self.server.count_connection(1)

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            self.server.count_connection(-1)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        self.server.targets.append(self.path)
        found = next(found for part, found in _LOOPBACK_ANSWERS.items() if part in self.path)
        streams = isinstance(found, list)
        body = b"".join(b"event: %s\ndata: %s\n\n" % (event["type"].encode(), jsonlib.dumps_bytes(event)) for event in found) if streams else jsonlib.dumps_bytes(found)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream" if streams else "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        """Nothing: the output of a test is no access log."""


class LoopbackServer(http.server.ThreadingHTTPServer):
    """A server that keeps connections alive and knows how many are open. ``targets`` holds what was asked for, a whole address from a client that takes it for a proxy."""

    daemon_threads = True

    def __init__(self, handler: Any = _KeepsConnections) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.targets: list[str] = []
        self._open = 0
        self._changed = threading.Condition()

    def __enter__(self) -> LoopbackServer:
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()

    def count_connection(self, change: int) -> None:
        """One connection more, or one less."""
        with self._changed:
            self._open += change
            self._changed.notify_all()

    def all_closed(self, seconds: float = 10.0) -> bool:
        """Whether the clients close all their connections within ``seconds``."""
        with self._changed:
            return self._changed.wait_for(lambda: self._open == 0, seconds)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Nothing: a client that breaks its connection off is no news."""


class Asked(NamedTuple):
    """One request, as it arrived. The names of the headers are in lower case."""

    path: str
    headers: dict[str, str]
    body: dict[str, Any]


class Reply(NamedTuple):
    """What a :class:`ScriptedServer` sends, ``delay`` seconds after the request: a body of one or more pieces.

    Without ``whole`` the connection breaks after the last piece, and with a ``status`` of 0 before the first byte. With ``held`` it stays open after the last
    piece, without the end of the body, until the client closes it, for ten seconds at most.
    """

    status: int
    pieces: list[bytes]
    content_type: str = "application/json"
    headers: dict[str, str] = {}
    whole: bool = True
    delay: float = 0.0
    held: bool = False


#: Makes the reply to a request out of its body. Evaluated at import, also by Python 3.8.
Answer = Callable[[Dict[str, Any]], Reply]


class ScriptedServer(LoopbackServer):
    """Answers with the next of ``replies``, the last one again and again, and keeps what was ``asked``.

    ``hung_up`` gets an entry for each connection that was ``held``: whether the client has closed it.
    """

    def __init__(self, *replies: Answer) -> None:
        super().__init__(_AnswersAsTold)
        self._replies = list(replies)
        self.asked: list[Asked] = []
        self.hung_up: queue.Queue[bool] = queue.Queue()

    def begin_anew(self, *replies: Answer) -> None:
        """Answer with ``replies`` from now on, and forget what was ``asked``."""
        self._replies = list(replies)
        self.asked.clear()

    def answer(self, asked: Asked) -> Reply:
        """The reply to one request."""
        return self.next_reply(asked.body)

    def next_reply(self, body: dict[str, Any]) -> Reply:
        """The next of the replies, made out of the ``body`` of the request."""
        return (self._replies.pop(0) if len(self._replies) > 1 else self._replies[0])(body)


class _AnswersAsTold(http.server.BaseHTTPRequestHandler):
    """Hands every request to its :class:`ScriptedServer` and sends the reply piece by piece."""

    protocol_version = "HTTP/1.1"
    server: ScriptedServer

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["content-length"]))
        try:
            body = jsonlib.loads(raw)
        except ValueError:
            # Such as a NaN. The vendors refuse it like this.
            self._serve({}, Reply(400, [b'{"type": "error", "error": {"type": "invalid_request_error", "message": "the body is not valid JSON"}}']))
            return
        self._serve(body)

    def do_GET(self) -> None:
        self._serve({})

    def _serve(self, body: dict[str, Any], refusal: Reply | None = None) -> None:
        asked = Asked(self.path, {name.lower(): value for name, value in self.headers.items()}, body)
        self.server.asked.append(asked)
        reply = self.server.answer(asked) if refusal is None else refusal
        time.sleep(reply.delay)  # wallclock-ok: a server that answers late is what the tests ask for
        self.close_connection = not reply.whole or reply.held or reply.status == 0
        if reply.status == 0:
            return
        chunked = "content-length" not in reply.headers
        self.send_response(reply.status)
        for name, value in {"content-type": reply.content_type, **({"transfer-encoding": "chunked"} if chunked else {}), **reply.headers}.items():
            self.send_header(name, value)
        self.end_headers()
        for piece in reply.pieces:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece) if chunked else piece)
        if reply.held:
            self.server.hung_up.put(self._client_hangs_up(10.0))
        elif reply.whole and chunked:
            self.wfile.write(b"0\r\n\r\n")

    def _client_hangs_up(self, seconds: float) -> bool:
        """Whether the client closes the connection within ``seconds``."""
        self.connection.settimeout(seconds)
        try:
            return self.connection.recv(1) == b""
        except socket.timeout:
            return False
        except OSError:
            return True  # closed without a word

    def log_message(self, *_args: Any) -> None:
        """Nothing: the output of a test is no access log."""


def gemini_provider(monkeypatch: pytest.MonkeyPatch, url: str, **init: Any) -> Any:
    """A ``GeminiProvider`` that talks to ``url``, on a machine that has aiohttp, which the SDK prefers when it may choose."""
    pytest.importorskip("google.genai")
    from google.genai import _api_client

    from pyutilz.llm.gemini_provider import GeminiProvider

    monkeypatch.setattr(_api_client, "has_aiohttp", True)
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    key = "test-key"  # pragma: allowlist secret
    return GeminiProvider(api_key=key, **init)


class VirtualTime:
    """A clock that only a pause moves, and pauses without jitter. ``pauses`` keeps their lengths."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        self.pauses: list[float] = []
        monkeypatch.setattr("time.monotonic", lambda: self.now)
        monkeypatch.setattr("asyncio.sleep", self._sleep)
        monkeypatch.setattr("random.random", lambda: 0.0)
        monkeypatch.setattr("random.uniform", lambda low, high: float(low))

    def nap(self, seconds: float) -> None:
        """A pause of code that runs without an event loop, in the place of ``time.sleep``."""
        self.pauses.append(float(seconds))
        self.now += seconds

    async def _sleep(self, seconds: float) -> None:
        self.nap(seconds)


def run(coroutine: Any) -> Any:
    """``asyncio.run``: state that belongs to one call has to be read inside ``coroutine``."""
    return asyncio.run(coroutine)
