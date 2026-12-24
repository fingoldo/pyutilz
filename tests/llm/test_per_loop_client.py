"""Every event loop gets an HTTP client of its own, made the same way as the first, and closed when the loop ends."""

from __future__ import annotations

import asyncio
import gc
import importlib
import pkgutil
import threading
import weakref
from typing import Any, Callable, Coroutine

import pytest

from pyutilz.dev.logginglib import reset_log_throttles
from pyutilz.llm._descriptors import PerLoopHTTPClient
from tests.llm_server_support import COMPATIBLE_PROVIDERS, LoopbackServer, Server, answer, ask, gemini_provider, make_provider, without_proxies

httpx = pytest.importorskip("httpx")

KEY = "test-key"  # pragma: allowlist secret
#: The classes that hold an async client.
KINDS = {
    "shared client": "OpenAICompatibleProvider",
    "Anthropic": "AnthropicProvider",
    "Gemini": "GeminiProvider",
    "decisions": "OpenRouterDecisionsClient",
}


@pytest.fixture(autouse=True)
def direct_and_without_a_second_attempt(monkeypatch):
    """No proxy of the machine, and no retry that would hide a request lost to the connection of a finished loop."""
    without_proxies(monkeypatch)
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 1)


def _client(monkeypatch: pytest.MonkeyPatch, kind: str, url: str) -> tuple[Any, Callable[[], Coroutine[Any, Any, Any]]]:
    """An object of the class ``kind`` that talks to ``url``, and one call of it."""
    if kind == "shared client":
        from pyutilz.llm.deepseek_provider import DeepSeekProvider

        monkeypatch.setattr(DeepSeekProvider, "_base_url", url)
        client: Any = DeepSeekProvider(api_key=KEY)
    elif kind == "Anthropic":
        pytest.importorskip("anthropic")
        from pyutilz.llm.anthropic_provider import AnthropicProvider

        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        client = AnthropicProvider(api_key=KEY)
    elif kind == "decisions":
        from pyutilz.llm.openrouter_decisions import NoulQuestion, OpenRouterDecisionsClient

        client = OpenRouterDecisionsClient(KEY, base_url=url, max_attempts=1)
        return client, lambda: client.adecide("state", {"q": NoulQuestion("is it?", "yes", "no")})
    else:
        client = gemini_provider(monkeypatch, url)
    return client, lambda: client.generate("q", max_tokens=100)


@pytest.mark.parametrize("kind", KINDS)
def test_a_client_can_be_used_from_one_event_loop_after_the_other(monkeypatch, kind):
    with LoopbackServer() as server:
        _owner, call = _client(monkeypatch, kind, server.url)
        for _ in range(4):
            asyncio.run(call())
            assert server.all_closed(), "the end of a loop closes its connections"
    assert len(server.targets) == 4


def test_every_class_that_has_a_client_per_loop_is_tried_here():
    import pyutilz.llm

    owners = set()
    for info in pkgutil.walk_packages(pyutilz.llm.__path__, "pyutilz.llm."):
        classes = [value for value in vars(importlib.import_module(info.name)).values() if isinstance(value, type)]
        owners |= {cls.__name__ for cls in classes if any(isinstance(value, PerLoopHTTPClient) for value in vars(cls).values())}
    assert owners == set(KINDS.values())


@pytest.mark.parametrize(("kind", "path"), [("shared client", "chat/completions"), ("Gemini", "v1beta/models/gemini-3.5-flash-lite:generateContent")])
def test_the_client_of_every_event_loop_goes_through_the_proxy(monkeypatch, kind, path):
    with LoopbackServer() as proxy:
        monkeypatch.setenv("HTTP_PROXY", proxy.url)
        _provider, call = _client(monkeypatch, kind, "http://llm.example")
        for _ in range(3):
            assert asyncio.run(call()) == "ok"
    assert proxy.targets == [f"http://llm.example/{path}"] * 3


@pytest.mark.parametrize("kind", KINDS)
def test_every_call_that_the_provider_admits_has_a_connection(monkeypatch, kind):
    """An HTTP client that opens fewer lets the rest wait, and ends their wait with a timeout."""
    at_once = 120
    all_there = threading.Barrier(at_once)

    class Gathers(LoopbackServer):
        """Answers once all the calls have arrived."""

        request_queue_size = 2 * at_once

        def finish_request(self, request: Any, client_address: Any) -> None:
            """Each connection carries one call here."""
            all_there.wait(30)
            super().finish_request(request, client_address)

    with Gathers() as server:
        provider, call = _client(monkeypatch, kind, server.url)
        provider._max_concurrent = at_once

        async def together() -> list[Any]:
            return await asyncio.gather(*(call() for _ in range(at_once)))

        assert len(asyncio.run(together())) == at_once
    assert len(server.targets) == at_once


@pytest.mark.parametrize("by_hand", [False, True], ids=["asyncio.run", "a loop closed by hand"])
@pytest.mark.filterwarnings("ignore::ResourceWarning")  # a loop that is closed without its shutdown leaves the connection to the garbage collector
def test_a_finished_event_loop_is_let_go(monkeypatch, by_hand):
    """Its client and its semaphore refer to it. The semaphore only once somebody had to wait for it, so two calls share one place."""
    loops: weakref.WeakSet[Any] = weakref.WeakSet()
    with LoopbackServer() as server:
        provider, call = _client(monkeypatch, "shared client", server.url)
        provider._max_concurrent = 1

        async def two() -> None:
            loops.add(asyncio.get_running_loop())
            await asyncio.gather(call(), call())

        for _ in range(6):
            if by_hand:
                loop = asyncio.new_event_loop()
                loop.run_until_complete(two())
                loop.close()
                del loop
            else:
                asyncio.run(two())
        gc.collect()
        assert len(loops) <= 1, "only the last one can still be there, until the next one comes"
        assert len(type(provider)._client.clients(provider)) == 0
        gc.collect()
        assert server.all_closed()


def test_threads_that_share_a_provider_have_a_client_each(monkeypatch):
    clients: list[Any] = []
    all_there = threading.Barrier(3)
    with LoopbackServer() as server:
        provider, call = _client(monkeypatch, "shared client", server.url)

        async def use() -> None:
            await call()
            mine = provider._client
            await asyncio.get_running_loop().run_in_executor(None, all_there.wait, 30)
            await call()
            clients.extend({mine, provider._client})

        threads = [threading.Thread(target=lambda: asyncio.run(use())) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert server.all_closed()
    assert len(server.targets) == 6
    assert len(clients) == len(set(clients)) == 3, "one for each loop, and the same one all the time"


def test_a_provider_that_goes_away_gives_its_connection_back(monkeypatch):
    """The factory drops a provider from its cache while the loop of the program goes on."""

    async def drop_one(server: LoopbackServer) -> bool:
        provider, call = _client(monkeypatch, "shared client", server.url)
        await call()
        del provider, call
        gc.collect()
        return await asyncio.get_running_loop().run_in_executor(None, server.all_closed)

    with LoopbackServer() as server:
        assert asyncio.run(drop_one(server))


@pytest.mark.parametrize("kind", ["shared client", "Anthropic"])
def test_what_is_still_open_at_the_exit_is_closed_on_its_own_loop(monkeypatch, kind):
    from pyutilz.llm import factory

    with LoopbackServer() as server:
        provider, call = _client(monkeypatch, kind, server.url)
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        try:
            asyncio.run_coroutine_threadsafe(call(), loop).result(60)
            assert not server.all_closed(0.05), "a loop that goes on keeps its connection"
            monkeypatch.setattr(factory, "_provider_cache", {("x",): provider})
            monkeypatch.setattr(factory, "_uncached_providers", weakref.WeakSet())
            factory._close_cached_providers()
            assert server.all_closed()
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(10)
            loop.close()


class _Client:
    """Stands for a client; ``broken`` ones cannot be closed."""

    def __init__(self, broken: bool = False) -> None:
        self.is_closed = False
        self.broken = broken

    async def aclose(self) -> None:
        self.is_closed = True
        if self.broken:
            raise RuntimeError("cannot close")


class _Owner:
    """The least that the descriptor needs."""

    client = PerLoopHTTPClient()

    def __init__(self) -> None:
        self.made: list[_Client] = []

    def _new_client(self) -> _Client:
        self.made.append(_Client())
        return self.made[-1]


async def _get(owner: _Owner) -> Any:
    return owner.client


class TestTheDescriptor:
    def test_the_client_made_outside_a_loop_serves_the_first_one(self):
        owner = _Owner()
        first = owner.client
        assert owner.client is first
        assert asyncio.run(_get(owner)) is first
        assert first.is_closed
        second = asyncio.run(_get(owner))
        assert second is not first
        assert owner.made == [first, second]

    def test_a_client_that_somebody_assigns_is_used_on_every_loop_and_never_closed_by_one(self):
        owner = _Owner()
        mine = _Client()
        owner.client = mine
        assert [asyncio.run(_get(owner)), asyncio.run(_get(owner)), owner.client] == [mine, mine, mine]
        assert not mine.is_closed
        assert owner.made == []
        owner.client = None
        assert asyncio.run(_get(owner)) is owner.made[0]

    def test_closing_reaches_the_client_of_every_loop(self):
        owner = _Owner()
        idle = asyncio.new_event_loop()
        idle.run_until_complete(_get(owner))

        async def close_from_another_loop() -> list[bool]:
            await type(owner).client.aclose(owner)
            return [client.is_closed for client in owner.made]

        assert asyncio.run(close_from_another_loop()) == [True], "that of a loop which does not run at the moment"
        idle.close()

        async def use_and_close() -> list[bool]:
            await _get(owner)
            return await close_from_another_loop()

        assert asyncio.run(use_and_close()) == [True, True], "and its own"
        _ = owner.client
        assert asyncio.run(close_from_another_loop()) == [True, True, True], "and one that no loop has used"

    def test_an_error_of_the_own_client_is_raised_after_the_others_are_closed(self, caplog):
        owner = _Owner()
        idle = asyncio.new_event_loop()
        other = idle.run_until_complete(_get(owner))
        other.broken = True

        async def use_and_close() -> None:
            owner.client.broken = True
            await type(owner).client.aclose(owner)

        with caplog.at_level("DEBUG", logger="pyutilz.llm._descriptors"), pytest.raises(RuntimeError, match="cannot close"):
            asyncio.run(use_and_close())
        idle.close()
        assert other.is_closed
        assert "Closing the client of another event loop failed: RuntimeError: cannot close" in caplog.text


def test_the_certificates_are_read_once_for_all_clients(monkeypatch):
    """That is almost all of the time that making a client takes."""
    import ssl

    from pyutilz.llm import _tls
    from pyutilz.llm.openrouter_batch import OpenRouterBatchClient
    from pyutilz.llm.openrouter_decisions import OpenRouterDecisionsClient
    from pyutilz.llm.openrouter_speech import OpenRouterSpeech

    reads = []
    real = ssl.SSLContext.load_verify_locations

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        reads.append(args or kwargs)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", counting)
    _tls._context_for.cache_clear()
    made = [make_provider(monkeypatch, name) for name in COMPATIBLE_PROVIDERS]
    made += [client(KEY) for client in (OpenRouterDecisionsClient, OpenRouterBatchClient, OpenRouterSpeech)]
    assert len(made) == 7
    assert len(reads) == 1

    certifi = pytest.importorskip("certifi")
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    make_provider(monkeypatch, "OpenAI")
    assert len(reads) == 2, "other certificates, another context"
    _tls._context_for.cache_clear()


def test_the_headers_that_name_the_app_are_sent_from_every_loop(monkeypatch):
    provider = make_provider(monkeypatch, "OpenRouter", app_name="My App", site_url="https://app.example")

    async def sent() -> tuple[str, str]:
        headers = provider._client.headers
        return headers["X-Title"], headers["HTTP-Referer"]

    assert [asyncio.run(sent()), asyncio.run(sent())] == [("My App", "https://app.example")] * 2


def test_the_summary_of_a_call_is_unknown_outside_the_task_that_awaited_it(monkeypatch, caplog):
    provider = Server(answer({"content": "ok"}, usage={"prompt_tokens": 1200, "completion_tokens": 56, "cost": 0.0042})).serve(make_provider(monkeypatch, "OpenRouter"))

    async def ask_and_look() -> dict[str, Any]:
        await ask(provider, False)
        return dict(provider.last_call_summary())

    reset_log_throttles()
    with caplog.at_level("WARNING"):
        inside = asyncio.run(ask_and_look())
        assert caplog.text == ""
        outside = provider.last_call_summary()
        assert provider.last_call_summary() == outside
    assert (inside["cost_usd"], inside["input_tokens"], inside["generation_id"]) == (0.0042, 1200, "gen-1")
    assert outside.keys() == inside.keys()
    assert {name for name, value in outside.items() if value is not None} == {"requested_model"}, "a zero would book the call as free"
    assert caplog.text.count("no call of this provider was awaited in this task") == 1, "a loop over many items says it once"
