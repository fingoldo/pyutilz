"""A Claude model that is newer than the table of this package. The first call reads OpenRouter's listing for its limits and prices, before it sends anything.

A call runs on an event loop, where nothing may wait for a request. So the listing was not read there, and the model had the limits and prices of the default.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

pytest.importorskip("anthropic")

from pyutilz.llm._claude_models import UNKNOWN_CLAUDE_MODEL
from tests.anthropic_server_support import MessagesServer, message, says
from tests.llm_server_support import run
from tests.openrouter_listing_support import is_away, lists, openrouter

MODEL = "claude-haiku-5-7"
#: Twice the price of Claude Haiku 5.5, so that no row of the table can stand in for it.
LISTED = {
    "id": "anthropic/claude-haiku-5.7",
    "context_length": 1_000_000,
    "pricing": {"prompt": "0.0000002", "completion": "0.000001"},
    "top_provider": {"context_length": 1_000_000, "max_completion_tokens": 128_000},
}
MILLION = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}


def test_a_call_asks_for_as_many_tokens_as_the_model_can_write(monkeypatch):
    """Five calls at once, and the listing is read once."""

    async def five_calls() -> Any:
        provider = server.provider(monkeypatch, MODEL)
        await asyncio.gather(*(provider.generate("q") for _ in range(5)))
        return provider

    with openrouter(monkeypatch, lists(LISTED, delay=0.2)) as listing, MessagesServer(says("ok", usage=MILLION)) as server:
        provider = run(five_calls())
        assert len(listing.asked) == 1
        assert {body["max_tokens"] for body in server.bodies} == {128_000} != {UNKNOWN_CLAUDE_MODEL.max_output}
        assert provider.get_session_cost()["total_cost_usd"] == pytest.approx(5 * (0.2 + 1.0))


def test_so_does_every_request_of_a_batch(monkeypatch):
    async def make_and_collect() -> Any:
        provider = server.provider(monkeypatch, MODEL)
        await provider.generate_message_batch([{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y"}], poll_interval=0.01)
        return provider

    with openrouter(monkeypatch, lists(LISTED)) as listing, MessagesServer() as server:
        server.outcome = lambda _params: {"type": "succeeded", "message": message("ok", usage=MILLION)}
        provider = run(make_and_collect())
        assert [one["params"]["max_tokens"] for one in server.batches[0]] == [128_000] * 2
        assert len(listing.asked) == 1
    assert provider.total_batch_cost_usd == pytest.approx(2 * (0.2 + 1.0) / 2)


def test_a_batch_that_another_process_has_made_is_priced_by_the_listing(monkeypatch):
    async def make() -> None:
        await server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch([{"id": "a", "prompt": "x"}], poll_interval=0.01)

    async def collect() -> Any:
        provider = server.provider(monkeypatch, MODEL)
        await provider.collect_message_batch("msgbatch_1", poll_interval=0.01)
        return provider

    with openrouter(monkeypatch, lists(LISTED)) as listing, MessagesServer() as server:
        server.outcome = lambda _params: {"type": "succeeded", "message": message("ok", usage=MILLION, model=MODEL)}
        run(make())
        assert listing.asked == [], "the table has the model of the first provider"
        assert run(collect()).total_batch_cost_usd == pytest.approx((0.2 + 1.0) / 2)


def test_a_listing_that_cannot_be_read_does_not_stop_the_calls(monkeypatch, caplog):
    """They have the default, which the log says once, and only the first of them waits for the listing."""

    async def three_calls() -> list[str]:
        provider = server.provider(monkeypatch, MODEL)
        return [await provider.generate("q") for _ in range(3)]

    with openrouter(monkeypatch, is_away) as listing, MessagesServer() as server:
        assert run(three_calls()) == ["ok"] * 3
        assert len(listing.asked) == 1
        assert {body["max_tokens"] for body in server.bodies} == {UNKNOWN_CLAUDE_MODEL.max_output}
    said = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING and record.name == "pyutilz.llm._claude_models"]
    assert len(said) == 1 and "has not been read" in said[0]


def test_a_model_in_the_table_needs_no_listing(monkeypatch):
    with openrouter(monkeypatch, lists(LISTED)) as listing, MessagesServer() as server:
        assert run(server.provider(monkeypatch, "claude-haiku-5-5").generate("q")) == "ok"
        assert listing.asked == []
