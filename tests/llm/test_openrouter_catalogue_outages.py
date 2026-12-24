"""OpenRouter's catalogue when it is old, cannot be reached, or is wanted by many at once. The server is a real one on the loopback address."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from functools import partial
from typing import Any, Callable

import pytest

from pyutilz.llm import _claude_models
from pyutilz.llm.openrouter_provider import _catalogue, _endpoint_prices, clear_openrouter_caches, list_openrouter_models
from tests.llm_server_support import Reply, VirtualTime, run
from tests.openrouter_listing_support import OpenRouterServer, is_a_page, is_away, lists, openrouter

#: How long a catalogue is taken for new.
TTL = 300.0


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    return VirtualTime(monkeypatch)


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[..., OpenRouterServer]:
    """Puts a server with the given replies in the place of openrouter.ai."""
    return partial(openrouter, monkeypatch)


def _models(**options: Any) -> list[str]:
    return list(_catalogue._fetch_models_catalogue(**options))


def _in_threads(count: int, call: Callable[[], Any]) -> list[Any]:
    """What ``call`` returns in each of ``count`` threads that begin at the same moment."""
    together, results = threading.Barrier(count), []

    def begin() -> None:
        together.wait(10)
        results.append(call())

    threads = [threading.Thread(target=begin) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    return results


class TestAnOutage:
    def test_at_the_start_costs_one_request_per_pause(self, serve, clock, caplog):
        """Every call asks for prices and limits. Each of them waited for the timeout, and wrote a warning."""
        with serve(is_away, is_away, lists("vendor/a")) as server:
            assert [_models() for _ in range(50)] == [[]] * 50
            assert len(server.asked) == 1
            clock.now += 5
            assert [_models() for _ in range(50)] == [[]] * 50
            assert len(server.asked) == 2
            clock.now += 9
            assert _models() == []
            clock.now += 1
            assert _models() == ["vendor/a"]
        warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert [text.rpartition("The next attempt")[2] for text in warnings] == [" is made in 5 s at the earliest.", " is made in 10 s at the earliest."]
        assert [("503" in text, "Prices and limits are unknown, and cost estimates are 0" in text) for text in warnings] == [(True, True)] * 2

    @pytest.mark.parametrize("failure", [is_away, is_a_page, lists()], ids=["503", "a page", "no model"])
    def test_later_leaves_the_catalogue_that_is_there(self, serve, clock, caplog, failure):
        """It is not thrown away before there is a new one: a price of five minutes ago is better than none."""
        with serve(lists("vendor/a"), failure, lists("vendor/b")) as server:
            assert _models() == ["vendor/a"]
            clock.now += TTL
            assert [_models() for _ in range(50)] == [["vendor/a"]] * 50
            assert len(server.asked) == 2
            assert "The one from before stays in use" in caplog.text
            clock.now += 5
            assert _models() == ["vendor/b"]

    def test_does_not_hold_up_a_thousand_prices_of_a_log(self, serve, clock):
        """The first of them asks. A firewall that drops the packets made each of them wait for ten seconds, which are three hours."""
        with serve(is_away) as server:
            assert {_claude_models.claude_model_listed_price("claude-2.1") for _ in range(1000)} == {None}
            assert len(server.asked) == 1

    def test_ends_for_eight_threads_with_one_request(self, serve):
        with serve(lambda body: Reply(503, [b"away"], delay=0.2)) as server:
            assert _in_threads(8, _models) == [[]] * 8
            assert len(server.asked) == 1


class TestManyAtOnce:
    def test_wait_for_the_first_catalogue(self, serve):
        with serve(lists("vendor/a", delay=0.2)) as server:
            assert _in_threads(8, _models) == [["vendor/a"]] * 8
            assert len(server.asked) == 1

    def test_go_on_with_the_old_one_while_one_of_them_asks(self, serve, monkeypatch):
        with serve(lists("vendor/a"), lists("vendor/b", delay=1.0)) as server:
            _models()
            monkeypatch.setattr("pyutilz.llm.openrouter_provider._MODELS_CATALOGUE_FETCHED_AT", time.monotonic() - TTL)
            found = _in_threads(8, lambda: (_models(), time.monotonic()))
            assert sorted(models for models, _ in found) == [["vendor/a"]] * 7 + [["vendor/b"]]
            assert len(server.asked) == 2
            last_of_the_old = max(moment for models, moment in found if models == ["vendor/a"])
            assert last_of_the_old < max(moment for models, moment in found if models == ["vendor/b"])


class TestARenewalOnDemand:
    def test_comes_at_once(self, serve, clock):
        with serve(lists("vendor/a"), lists("vendor/b")) as server:
            assert (_models(), _models(refresh=True), _models()) == (["vendor/a"], ["vendor/b"], ["vendor/b"])
            assert len(server.asked) == 2

    def test_does_not_heed_an_earlier_failure(self, serve, clock):
        with serve(is_away, lists("vendor/a")):
            assert (_models(), _models(), _models(refresh=True)) == ([], [], ["vendor/a"])

    def test_that_fails_loses_nothing(self, serve, clock):
        """``list_openrouter_models(refresh=True)`` threw the catalogue away first, and with it the prices and limits of every provider in the process."""
        with serve(lists("vendor/a"), is_away) as server:
            assert [row["id"] for row in list_openrouter_models()] == ["vendor/a"]
            assert [row["id"] for row in list_openrouter_models(refresh=True)] == ["vendor/a"]
            assert len(server.asked) == 2
            assert _models() == ["vendor/a"]

    def test_is_not_made_on_an_event_loop(self, serve, caplog):
        """It would stop everything that goes on in the loop, for ten seconds when nobody answers."""

        async def on_the_loop() -> list[str]:
            return _models(refresh=True)

        with serve(lists("vendor/a"), lists("vendor/b")) as server:
            assert run(on_the_loop()) == []
            _models()
            assert run(on_the_loop()) == ["vendor/a"]
            assert len(server.asked) == 1
        assert caplog.text.count("The OpenRouter catalogue is not renewed") == 2

    def test_after_all_was_forgotten(self, serve, clock):
        with serve(is_away, lists("vendor/a"), lists("vendor/b")) as server:
            assert _models() == []
            clear_openrouter_caches()
            assert _models() == ["vendor/a"]
            clear_openrouter_caches()
            assert _models() == ["vendor/b"]
            assert len(server.asked) == 3


def test_forgetting_the_models_forgets_the_prices_of_their_endpoints(monkeypatch):
    """They are what a call is billed at, and stayed for an hour."""
    monkeypatch.setitem(_endpoint_prices._CACHE, "vendor/a", (float("inf"), []))
    clear_openrouter_caches(models=False)
    assert "vendor/a" in _endpoint_prices._CACHE
    clear_openrouter_caches(health=False)
    assert "vendor/a" not in _endpoint_prices._CACHE


class TestAClaudeModelThatTheTableLacks:
    def test_is_looked_up_again_in_the_next_catalogue(self, serve, clock):
        """A model that OpenRouter did not list once had no price for as long as the process lived."""
        with serve(lists("anthropic/claude-haiku-5.6"), lists("anthropic/claude-haiku-5.6", "anthropic/claude-haiku-5.7")):
            assert _claude_models.claude_model_listed_price("claude-haiku-5-7") is None
            clock.now += TTL
            assert _claude_models.claude_model_listed_price("claude-haiku-5-7") == pytest.approx((2.0, 4.0))

    def test_that_was_not_asked_for_is_not_called_unlisted(self, serve, caplog):
        """On an event loop there is no request, so nobody knows whether OpenRouter lists it."""
        caplog.set_level(logging.INFO)

        async def on_the_loop() -> Any:
            return _claude_models.claude_model_spec("claude-haiku-5-7")

        listed = {"id": "anthropic/claude-haiku-5.7", "pricing": {"prompt": "0.000001", "completion": "0.000002"}, "top_provider": {"max_completion_tokens": 128_000}}
        with serve(lists(listed)) as server:
            assert run(on_the_loop()) == run(on_the_loop()) == _claude_models.UNKNOWN_CLAUDE_MODEL
            assert server.asked == []
            assert _claude_models.claude_model_spec("claude-haiku-5-7").max_output == 128_000
            _claude_models.claude_model_spec("claude-haiku-5-7")
        said = [record.getMessage() for record in caplog.records if "claude-haiku-5-7" in record.getMessage()]
        assert len(said) == 2, "one line for the default, and one when the listing takes its place"
        assert "the listing of OpenRouter, which may have it, has not been read; assuming" in said[0]
        assert "priced from the OpenRouter listing 'anthropic/claude-haiku-5.7' at $1/$2 per 1M, 128000 max output" in said[1]

    def test_that_openrouter_does_not_list_either_is_said_to_be_unlisted(self, serve, caplog):
        with serve(lists("vendor/a")):
            _claude_models.claude_model_spec("claude-haiku-5-7")
        assert "is not in the Claude model table, and OpenRouter does not list it; assuming" in caplog.text

    def test_can_be_looked_up_without_stopping_the_loop(self, serve):
        """Only the first of many calls asks, and the loop goes on meanwhile."""
        beats = []

        async def heart() -> None:
            while True:
                beats.append(1)
                await asyncio.sleep(0.01)  # wallclock-ok: a heartbeat that shows the loop goes on

        async def look_up() -> Any:
            beating = asyncio.ensure_future(heart())
            await asyncio.gather(*(_claude_models.look_up_unlisted("claude-haiku-5-7") for _ in range(5)))
            beating.cancel()
            return _claude_models.claude_model_spec("claude-haiku-5-7")

        with serve(lists("anthropic/claude-haiku-5.7", delay=0.3)) as server:
            assert run(look_up()).input_per_1m == pytest.approx(1.0)
            assert len(server.asked) == 1
        assert len(beats) > 5

    def test_is_not_looked_up_when_the_table_has_it(self, serve):
        with serve(lists("vendor/a")) as server:
            run(_claude_models.look_up_unlisted("claude-haiku-5-5"))
            assert server.asked == []
