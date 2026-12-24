"""Every way in which this package asks a vendor of language models something, for the tests that hold all clients to one rule.

A client that is tested by itself is tested for what somebody thought of. The rules are the same for all of them (which failure is worth another attempt, what
an answer that was cut off becomes), so they are written down once, and :data:`WAYS` says who has to keep them. A new client belongs into it:
``tests/test_meta/test_llm_clients_inventory.py`` finds the modules that make one.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Callable, List, NamedTuple

import pytest

from tests.anthropic_server_support import KEY, batch_state, says, writes
from tests.llm_server_support import USAGE, Answer, Reply, VirtualTime, ask, delta, events, gemini_provider, make_provider, without_proxies

#: Makes one call, and gives back what the caller of the package gets. Evaluated at import, also by Python 3.8, like the next one.
Call = Callable[[], Any]
Opens = Callable[[pytest.MonkeyPatch, str, VirtualTime], Call]

MODEL = "vendor/model-1"
AUDIO = b"ID3" + b"\x01" * 100
#: How often each client is told to try.
ATTEMPTS = 3

_COMPATIBLE = {
    "OpenAI": "pyutilz.llm.openai_provider.OpenAIProvider",
    "DeepSeek": "pyutilz.llm.deepseek_provider.DeepSeekProvider",
    "xAI": "pyutilz.llm.xai_provider.XAIProvider",
    "OpenRouter": "pyutilz.llm.openrouter_provider.OpenRouterProvider",
}


class Way(NamedTuple):
    """One kind of request.

    ``module`` of ``pyutilz.llm`` makes the HTTP client. ``opens`` makes an object that talks to the server at an address, and gives back a function that makes
    one call, whose pauses only move the clock. ``good`` are the replies of a server at an address where nothing goes wrong, one per request of the call.
    """

    module: str
    opens: Opens
    good: Callable[[str], List[Answer]]


def _provider(name: str, stream: bool, **init: Any) -> Opens:
    """A chat with one of the providers that share the OpenAI-compatible client."""

    def opens(monkeypatch: pytest.MonkeyPatch, url: str, _clock: VirtualTime) -> Call:
        monkeypatch.setattr(f"{_COMPATIBLE[name]}._base_url", url)
        provider = make_provider(monkeypatch, name, **init)
        return lambda: asyncio.run(ask(provider, stream, max_tokens=100))

    return opens


def _claude(monkeypatch: pytest.MonkeyPatch, url: str) -> Any:
    pytest.importorskip("anthropic")
    from pyutilz.llm.anthropic_provider import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    return AnthropicProvider(api_key=KEY, model="claude-sonnet-5")


def _asks_claude(monkeypatch: pytest.MonkeyPatch, url: str, _clock: VirtualTime) -> Call:
    provider = _claude(monkeypatch, url)
    return lambda: asyncio.run(provider.generate("q", max_tokens=100))


def _makes_a_claude_batch(monkeypatch: pytest.MonkeyPatch, url: str, _clock: VirtualTime) -> Call:
    provider = _claude(monkeypatch, url)
    return lambda: asyncio.run(provider.generate_message_batch([{"id": "a", "prompt": "q"}], poll_interval=10.0, timeout=3600.0))


def _waits_for_a_claude_batch(monkeypatch: pytest.MonkeyPatch, url: str, _clock: VirtualTime) -> Call:
    provider = _claude(monkeypatch, url)
    return lambda: asyncio.run(provider.collect_message_batch("msgbatch_1", poll_interval=10.0, timeout=10.0 * (ATTEMPTS - 1)))


def _asks_gemini(monkeypatch: pytest.MonkeyPatch, url: str, _clock: VirtualTime) -> Call:
    provider = gemini_provider(monkeypatch, url)
    return lambda: asyncio.run(provider.generate("q", max_tokens=100))


def _naps(monkeypatch: pytest.MonkeyPatch, clock: VirtualTime) -> None:
    """Let ``time.sleep`` of this thread only move the clock. The server, which lives in threads of its own, goes on with the real one."""
    here, real = threading.get_ident(), time.sleep
    monkeypatch.setattr("time.sleep", lambda seconds: (clock.nap if threading.get_ident() == here else real)(seconds))


def _decides(asynchronous: bool) -> Opens:
    def opens(monkeypatch: pytest.MonkeyPatch, url: str, clock: VirtualTime) -> Call:
        from pyutilz.llm.openrouter_decisions import NoulQuestion, OpenRouterDecisionsClient

        _naps(monkeypatch, clock)
        client = OpenRouterDecisionsClient(KEY, base_url=url, max_attempts=ATTEMPTS)
        questions = {"q": NoulQuestion("is it?", "yes", "no")}
        return lambda: asyncio.run(client.adecide("state", questions)) if asynchronous else client.decide("state", questions)

    return opens


def _speaks(_monkeypatch: pytest.MonkeyPatch, url: str, clock: VirtualTime) -> Call:
    from pyutilz.llm.openrouter_speech import OpenRouterSpeech, SpeechRequest

    client = OpenRouterSpeech(KEY, base_url=url, max_retries=ATTEMPTS - 1, sleep=clock.nap)
    return lambda: client.synthesize(SpeechRequest(text="q", model=MODEL, voice="v"))


def _batch_client(url: str, clock: VirtualTime) -> Any:
    from pyutilz.llm.openrouter_batch import OpenRouterBatchClient

    return OpenRouterBatchClient(KEY, base_url=url, sleep=clock.nap, clock=lambda: clock.now)


def _submits_a_batch(_monkeypatch: pytest.MonkeyPatch, url: str, clock: VirtualTime) -> Call:
    from pyutilz.llm.openrouter_batch import BatchRequest

    client = _batch_client(url, clock)
    return lambda: client.submit(MODEL, [BatchRequest("a", {"messages": [{"role": "user", "content": "q"}]})])


def _waits_for_a_batch(_monkeypatch: pytest.MonkeyPatch, url: str, clock: VirtualTime) -> Call:
    client = _batch_client(url, clock)
    # The jitter is taken out by VirtualTime, which has each pause at its shortest, 0.9 of the interval.
    return lambda: client.wait("batch_1", deadline_s=9.0 * (ATTEMPTS - 1), initial_interval_s=10.0, backoff=1.0)


def _just(*replies: Answer) -> Callable[[str], list[Answer]]:
    return lambda _url: list(replies)


def _state(url: str, status: str) -> Answer:
    return lambda _body: batch_state(url, 1, status)


def _claude_answers(_body: dict[str, Any]) -> Reply:
    """The results of a batch that has one request."""
    whole = says("ok", model="claude-sonnet-5")({}).pieces[0]
    return Reply(200, [b'{"custom_id": "a", "result": {"type": "succeeded", "message": %s}}\n' % whole], "application/x-jsonl")


def _ended(url: str) -> list[Answer]:
    """The SDK asks for the state of the batch once more before it reads the results."""
    return [_state(url, "ended"), _state(url, "ended"), _claude_answers]


_CHAT = _just(writes(200, {"id": "gen-1", "choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}], "usage": USAGE}))
_CHAT_STREAM = _just(lambda _body: Reply(200, [events(delta(content="ok"), delta("stop"), {"choices": [], "usage": USAGE}).encode()], "text/event-stream"))
_SEARCH = _just(
    writes(
        200,
        {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )
)
_GEMINI = _just(
    writes(
        200,
        {
            "candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
        },
    )
)
_DECISION = _just(writes(200, {"id": "gen-1", "answers": {"q": {"type": "noul", "noul": 0.5}}, "usage": {"input_tokens": 1, "output_tokens": 1, "cost": 0.0}}))

WAYS: dict[str, Way] = {
    **{f"{name}, buffered": Way("openai_compat", _provider(name, False), _CHAT) for name in _COMPATIBLE},
    **{f"{name}, streamed": Way("openai_compat", _provider(name, True), _CHAT_STREAM) for name in _COMPATIBLE},
    "xAI, live search": Way("openai_compat", _provider("xAI", False, live_search=True), _SEARCH),
    "Claude": Way("anthropic_provider", _asks_claude, _just(says("ok"))),
    "Claude, a new batch": Way("anthropic_provider", _makes_a_claude_batch, lambda url: [_state(url, "in_progress"), *_ended(url)]),
    "Claude, waiting for a batch": Way("anthropic_provider", _waits_for_a_claude_batch, _ended),
    "Gemini": Way("gemini_provider", _asks_gemini, _GEMINI),
    "decisions": Way("openrouter_decisions", _decides(asynchronous=False), _DECISION),
    "decisions, async": Way("openrouter_decisions", _decides(asynchronous=True), _DECISION),
    # The second request is for the price of the model.
    "speech": Way("openrouter_speech", _speaks, _just(lambda _body: Reply(200, [AUDIO], "audio/mpeg"), writes(200, {"data": []}))),
    "OpenRouter, a new batch": Way("openrouter_batch", _submits_a_batch, _just(writes(202, {"id": "batch_1", "status": "validating"}))),
    "OpenRouter, waiting for a batch": Way("openrouter_batch", _waits_for_a_batch, _just(writes(200, {"id": "batch_1", "status": "completed", "results": []}))),
}

#: The modules of ``pyutilz.llm`` that make an HTTP client for something else than an answer of a model, and what becomes of a request of theirs that fails.
LOOKUPS = {
    "_tls": "the client of one lookup (the credits, the speech catalogue, the metadata of a generation), whose failure is logged and gives None",
    "openrouter_provider._catalogue": "the public list of models: a failure is remembered for a while, and prices and limits stay unknown",
    "openrouter_provider._endpoint_prices": "the endpoints of a model: the same",
    "openrouter_provider._health": "the health of the models: one that cannot be asked for is left out",
}


def prepared(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """No proxy of the machine, :data:`ATTEMPTS` attempts in the shared policy, no catalogue left over from another test, and a clock that only pauses move."""
    from pyutilz.llm import openrouter_speech

    without_proxies(monkeypatch)
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", ATTEMPTS)
    openrouter_speech.reset_speech_catalogue_cache()
    return VirtualTime(monkeypatch)
