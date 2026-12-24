"""What the three clients of OpenRouter that are no provider have in common: the batches, the decisions and the speech."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import pytest

from pyutilz.llm import openrouter_batch, openrouter_decisions, openrouter_speech
from pyutilz.llm._client_errors import may_have_been_served
from tests.llm_server_support import Answer, Asked, Reply, ScriptedServer, without_proxies

httpx = pytest.importorskip("httpx")

KEY = "test-key"  # pragma: allowlist secret
#: More threads than httpx opens connections by itself.
AT_ONCE = 110
CLIENTS = {
    "OpenRouterBatchClient": (openrouter_batch, openrouter_batch.OpenRouterBatchClient),
    "OpenRouterDecisionsClient": (openrouter_decisions, openrouter_decisions.OpenRouterDecisionsClient),
    "OpenRouterSpeech": (openrouter_speech, openrouter_speech.OpenRouterSpeech),
}


@pytest.mark.parametrize("name", CLIENTS)
def test_without_httpx_the_error_says_what_to_install(monkeypatch, name):
    """A core install can import the modules. Their classes used to end with "'NoneType' object has no attribute 'Client'"."""
    module, client = CLIENTS[name]
    monkeypatch.setattr(module, "httpx", None)
    with pytest.raises(ImportError, match=rf'{name} needs httpx: pip install "pyutilz\[llm\]"') as caught:
        client(KEY)
    assert caught.value.name == "httpx"


class _GathersAll(ScriptedServer):
    """Answers once ``AT_ONCE`` requests have arrived, each of them on a connection of its own."""

    request_queue_size = 2 * AT_ONCE

    def __init__(self, *replies: Answer) -> None:
        super().__init__(*replies)
        self._all_there = threading.Barrier(AT_ONCE)

    def answer(self, asked: Asked) -> Reply:
        """The regular reply, as soon as everybody is there. The question for the prices comes from one of them."""
        if not asked.path.startswith("/models"):
            self._all_there.wait(30)
        return super().answer(asked)


def _decides(url: str) -> Callable[[], Any]:
    client = openrouter_decisions.OpenRouterDecisionsClient(KEY, base_url=url, max_attempts=1)
    return lambda: client.decide("state", {"q": openrouter_decisions.NoulQuestion("is it?", "yes", "no")})


def _speaks(url: str) -> Callable[[], Any]:
    client = openrouter_speech.OpenRouterSpeech(KEY, base_url=url, max_retries=0)
    return lambda: client.synthesize(openrouter_speech.SpeechRequest(text="q", model="vendor/voice", voice="v"))


@pytest.mark.parametrize(
    ("opens", "reply"),
    [
        (_decides, Reply(200, [b'{"id": "gen-1", "answers": {"q": {"type": "noul", "noul": 0.5}}}'])),
        (_speaks, Reply(200, [b"ID3" + b"\x01" * 100], "audio/mpeg")),
    ],
    ids=["decisions", "speech"],
)
def test_every_thread_that_shares_a_client_has_a_connection(monkeypatch, opens, reply):
    """httpx opens a hundred at most unless it is told otherwise. The threads behind them waited for one of those, and their wait ended with a timeout."""
    without_proxies(monkeypatch)
    openrouter_speech.reset_speech_catalogue_cache()
    with _GathersAll(lambda _body: reply) as server, ThreadPoolExecutor(AT_ONCE) as threads:
        call = opens(server.url)
        results = [future.result(60) for future in [threads.submit(call) for _ in range(AT_ONCE)]]
    openrouter_speech.reset_speech_catalogue_cache()
    assert len(results) == AT_ONCE


@pytest.mark.parametrize(
    ("error", "served"),
    [
        (httpx.ReadTimeout("no answer"), True),
        (httpx.WriteTimeout("the upload stopped"), True),
        (httpx.ReadError("reset"), True),
        (httpx.WriteError("reset"), True),
        (httpx.RemoteProtocolError("closed"), True),
        (httpx.DecodingError("not gzip"), True),
        (httpx.ConnectError("refused"), False),
        (httpx.ConnectTimeout("nobody there"), False),
        (httpx.PoolTimeout("no free connection"), False),
        (httpx.UnsupportedProtocol("no address"), False),
        (httpx.LocalProtocolError("Illegal header value"), False),
        (ValueError("ours"), False),
        (KeyboardInterrupt(), True),
        (GeneratorExit(), True),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, BaseException) else str(value),
)
def test_a_lost_answer_may_have_been_paid_for(error, served):
    """After a connection that never came about there is nothing to pay. When the caller gives up, nobody knows how far the request had come."""
    assert may_have_been_served(error) is served


def test_an_error_that_became_one_of_a_provider_still_tells():
    from pyutilz.llm._client_errors import as_provider_error

    assert may_have_been_served(as_provider_error(httpx.ReadTimeout("no answer")))
    assert not may_have_been_served(as_provider_error(httpx.ConnectError("refused")))
