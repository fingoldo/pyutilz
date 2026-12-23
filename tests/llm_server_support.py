"""A scripted HTTP server for the LLM providers: the real httpx client and the real retry policy, without a network and without waiting."""

from __future__ import annotations

import asyncio
import math
from typing import Any, Callable

import pytest

from pyutilz.core import jsonlib

httpx = pytest.importorskip("httpx")

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

#: The providers that share the OpenAI-compatible client, by the name in their messages.
COMPATIBLE_PROVIDERS = ("OpenAI", "DeepSeek", "xAI", "OpenRouter")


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


class VirtualTime:
    """A clock that only a pause moves, and pauses without jitter. ``pauses`` keeps their lengths."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        self.pauses: list[float] = []
        monkeypatch.setattr("time.monotonic", lambda: self.now)
        monkeypatch.setattr("asyncio.sleep", self._sleep)
        monkeypatch.setattr("random.random", lambda: 0.0)
        monkeypatch.setattr("random.uniform", lambda low, high: float(low))

    async def _sleep(self, seconds: float) -> None:
        self.pauses.append(float(seconds))
        self.now += seconds


def run(coroutine: Any) -> Any:
    """``asyncio.run``: state that belongs to one call has to be read inside ``coroutine``."""
    return asyncio.run(coroutine)
