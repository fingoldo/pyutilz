"""What OpenRouter's listing says about prices, and what a call and a session cost by it."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any

import pytest

import pyutilz.llm.openrouter_provider as openrouter
from pyutilz.llm import _claude_models
from pyutilz.llm._pricing import LongContextTier, listed_price, listed_price_per_1m
from pyutilz.llm.openrouter_provider import _catalogue
from pyutilz.llm.openrouter_provider._catalogue import long_prompt_tier, request_pricing, usual_pricing
from tests.llm_server_support import Server, answer, ask, make_provider, run

BASE = {"prompt": "0.000001", "completion": "0.000004", "input_cache_read": "0.0000001"}
#: A Wednesday.
NOON = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
MODEL = "vendor/model-1"


def _lists(monkeypatch: pytest.MonkeyPatch, pricing: Any, model: str = MODEL, **fields: Any) -> None:
    """Put a catalogue with one model there, which stays fresh."""
    monkeypatch.setattr(openrouter, "_MODELS_CATALOGUE", {model: {"id": model, "pricing": pricing, **fields}})
    monkeypatch.setattr(openrouter, "_MODELS_CATALOGUE_FETCHED_AT", math.inf)


def _provider(monkeypatch: pytest.MonkeyPatch, pricing: Any, **arguments: Any) -> Any:
    """An OpenRouter provider for a model with these prices."""
    provider = make_provider(monkeypatch, "OpenRouter", **arguments)
    monkeypatch.setitem(openrouter._MODELS_CATALOGUE[MODEL], "pricing", pricing)
    return provider


class TestAListedPrice:
    @pytest.mark.parametrize(("raw", "price"), [("0.000001", 1e-6), ("0", 0.0), (0, 0.0), (2e-6, 2e-6), (" 0.5 ", 0.5)])
    def test_that_is_a_number(self, raw, price):
        assert listed_price(raw) == price

    @pytest.mark.parametrize("raw", [None, "", "-1", -1, "nan", "inf", "-inf", "free", [], {}, True], ids=repr)
    def test_that_is_unknown_and_not_zero(self, raw):
        """``-1`` is what OpenRouter gives to its routers. One ``nan`` would spoil every sum it gets into."""
        assert listed_price(raw) is None
        assert listed_price_per_1m(raw) is None

    def test_is_that_of_one_token(self):
        assert listed_price_per_1m("0.0000025") == pytest.approx(2.5)

    @pytest.mark.parametrize(
        "pricing",
        [{"prompt": "-1", "completion": "-1"}, {"prompt": "0.000001"}, {"completion": "0.000001"}, {"prompt": "nan", "completion": "0"}, {}, None, "free", []],
        ids=repr,
    )
    def test_a_model_without_both_prices_has_none(self, monkeypatch, caplog, pricing):
        """The router ``openrouter/auto`` cost minus a million dollars per million tokens, and a price that was left out counted as free."""
        _lists(monkeypatch, pricing)
        assert usual_pricing(MODEL) is None and request_pricing(MODEL, 5) is None
        assert _catalogue._per_token_cost_pair_or_none(MODEL) is None
        with caplog.at_level(logging.WARNING):
            assert _catalogue._per_token_cost_pair(MODEL) == _catalogue._per_token_cost_pair(MODEL) == (0.0, 0.0)
        assert [record.getMessage().split(":")[0] for record in caplog.records] == [f"OpenRouter names no price for '{MODEL}'"]

    def test_a_session_on_such_a_model_has_no_estimate(self, monkeypatch):
        provider = _provider(monkeypatch, {"prompt": "-1", "completion": "-1"})
        run(ask(Server(answer({"content": "ok"}, usage={"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.25})).serve(provider), False))
        cost = provider.get_session_cost()
        assert (cost["total_cost_usd"], cost["pricing_available"], cost["actual_cost_usd"]) == (None, False, 0.25)
        assert provider.estimate_cost(1000, 1000) == 0


#: Prices for long prompts: the entry for the longest one that a request exceeds counts, and what it does not name costs what it usually does.
STEPS = {**BASE, "overrides": [{"min_prompt_tokens": 200_000, "prompt": "0.000002", "completion": "0.000006"}, {"min_prompt_tokens": 500_000, "prompt": "0.000003"}]}


class TestTheLengthOfThePrompt:
    @pytest.mark.parametrize(
        ("prompt_tokens", "prices"),
        [(0, (1, 4)), (200_000, (1, 4)), (200_001, (2, 6)), (500_000, (2, 6)), (500_001, (3, 4))],
    )
    def test_decides_the_price(self, monkeypatch, prompt_tokens, prices):
        _lists(monkeypatch, STEPS)
        found = request_pricing(MODEL, prompt_tokens, NOON)
        assert found is not None
        assert (found.input, found.output, found.cache_hit) == pytest.approx((*prices, 0.1))
        usual = usual_pricing(MODEL)
        assert usual is not None and usual[:3] == pytest.approx((1, 4, 0.1))

    def test_is_in_the_estimate_for_one_call(self, monkeypatch):
        provider = _provider(monkeypatch, STEPS)
        assert provider.estimate_cost(100_000, 1000) == pytest.approx(0.1 + 0.004)
        assert provider.estimate_cost(300_000, 1000) == pytest.approx(0.6 + 0.006)

    def test_is_in_the_cost_of_the_session_for_the_calls_that_had_one(self, monkeypatch):
        """The totals of the session say nothing about the length of a single prompt."""

        async def three_calls(provider: Any) -> None:
            for _ in range(3):
                await ask(provider, False)

        usages = [{"prompt_tokens": tokens, "completion_tokens": 1000} for tokens in (150_000, 150_000, 300_000)]
        provider = _provider(monkeypatch, STEPS)
        run(three_calls(Server(*(answer({"content": "ok"}, usage=usage) for usage in usages)).serve(provider)))
        cost = provider.get_session_cost()
        assert cost["total_cost_usd"] == pytest.approx(2 * (0.15 + 0.004) + 0.6 + 0.006)
        assert (cost["long_context_calls"], cost["long_context_surcharge_usd"]) == (1, pytest.approx(0.3 + 0.002))

    def test_counts_for_a_variant_of_the_model_too(self, monkeypatch):
        """The listing has the model without the suffix."""
        provider = _provider(monkeypatch, STEPS)
        provider.model_name = f"{MODEL}:nitro"
        assert provider.estimate_cost(300_000, 1000) == pytest.approx(0.6 + 0.006)

    def test_is_priced_by_the_model_that_answered(self, monkeypatch):
        """The fallback costs more for a long prompt, the model that was asked for does not."""
        provider = _provider(monkeypatch, BASE, models_fallback=["vendor/model-2"])
        monkeypatch.setitem(openrouter._MODELS_CATALOGUE, "vendor/model-2", {"id": "vendor/model-2", "pricing": STEPS})
        reply = answer({"content": "ok"}, usage={"prompt_tokens": 300_000, "completion_tokens": 1000}, model="vendor/model-2")
        run(ask(Server(reply).serve(provider), False))
        cost = provider.get_session_cost()
        assert (cost["total_cost_usd"], cost["long_context_surcharge_usd"]) == pytest.approx((0.6 + 0.006, 0.3 + 0.002))

    def test_is_counted_with_what_came_from_the_cache(self, monkeypatch):
        pricing = {**BASE, "overrides": [{"min_prompt_tokens": 200_000, "prompt": "0.000002", "completion": "0.000004", "input_cache_read": "0.0000002"}]}
        provider = _provider(monkeypatch, pricing)
        usage = {"prompt_tokens": 300_000, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 200_000}}
        run(ask(Server(answer({"content": "ok"}, usage=usage)).serve(provider), False))
        assert provider.get_session_cost()["total_cost_usd"] == pytest.approx(100_000 * 2e-6 + 200_000 * 2e-7)

    @pytest.mark.parametrize("overrides", [None, "x", {}, ["x", None], [{"min_prompt_tokens": "many", "prompt": "9"}], [{"min_prompt_tokens": None, "prompt": "9"}]], ids=repr)
    def test_entries_that_cannot_be_read_change_nothing(self, monkeypatch, overrides):
        _lists(monkeypatch, {**BASE, "overrides": overrides})
        assert request_pricing(MODEL, 10**9, NOON) == usual_pricing(MODEL)
        assert long_prompt_tier({**BASE, "overrides": overrides}) is None


class TestTheHour:
    """Prices of the listing on 2026-12-23: MiniMax is cheaper from 15:00 to 1:00, DeepSeek dearer on weekdays from 1:00 to 4:00 and from 6:00 to 10:00."""

    NIGHT = {**BASE, "overrides": [{"utc_start": 1530, "utc_end": 100, "prompt": "0.0000005"}]}
    WEEKDAYS = {**BASE, "overrides": [{"utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"], "utc_start": 600, "utc_end": 1000, "prompt": "0.000002"}]}
    WEEKEND = {**BASE, "overrides": [{"utc_days": ["saturday", "sunday"], "prompt": "0.0000005"}]}

    @pytest.mark.parametrize(
        ("pricing", "moment", "price"),
        [
            (NIGHT, (23, 15, 29), 1.0),
            (NIGHT, (23, 15, 30), 0.5),
            (NIGHT, (24, 0, 59), 0.5),
            (NIGHT, (24, 1, 0), 1.0),
            (WEEKDAYS, (23, 5, 59), 1.0),
            (WEEKDAYS, (23, 6, 0), 2.0),
            (WEEKDAYS, (23, 9, 59), 2.0),
            (WEEKDAYS, (23, 10, 0), 1.0),
            (WEEKDAYS, (26, 7, 0), 1.0),
            (WEEKEND, (25, 23, 59), 1.0),
            (WEEKEND, (26, 0, 0), 0.5),
            (WEEKEND, (27, 23, 59), 0.5),
        ],
    )
    def test_decides_the_price(self, monkeypatch, pricing, moment, price):
        _lists(monkeypatch, pricing)
        found = request_pricing(MODEL, 10, datetime(2026, 12, *moment, tzinfo=timezone.utc))
        assert found is not None and found.input == pytest.approx(price)

    @pytest.mark.parametrize("window", [{"utc_start": 0}, {"utc_end": 2400}, {"utc_start": "x", "utc_end": "y"}], ids=repr)
    def test_half_a_window_is_none(self, monkeypatch, window):
        _lists(monkeypatch, {**BASE, "overrides": [{**window, "prompt": "0.000009"}]})
        assert request_pricing(MODEL, 10, NOON) == usual_pricing(MODEL)

    def test_a_long_prompt_comes_after_it(self, monkeypatch):
        """The price for the length counts where both name one, whatever their order in the listing is."""
        overrides = [{"min_prompt_tokens": 100, "prompt": "0.000005"}, {"utc_start": 0, "utc_end": 2400, "prompt": "0.000002", "completion": "0.000002"}]
        _lists(monkeypatch, {**BASE, "overrides": overrides})
        found = request_pricing(MODEL, 101, NOON)
        assert found is not None and (found.input, found.output) == pytest.approx((5.0, 2.0))

    def test_a_discount_lowers_the_cost_of_the_session(self, monkeypatch):
        """It is no surcharge for a long prompt, so no call is counted as one."""
        provider = _provider(monkeypatch, {**BASE, "overrides": [{"utc_start": 0, "utc_end": 2400, "prompt": "0.0000005"}]})
        run(ask(Server(answer({"content": "ok"}, usage={"prompt_tokens": 1_000_000, "completion_tokens": 0})).serve(provider), False))
        cost = provider.get_session_cost()
        assert (cost["total_cost_usd"], cost["long_context_surcharge_usd"], cost["long_context_calls"]) == pytest.approx((0.5, -0.5, 0))


class TestAClaudeModelThatTheTableLacks:
    LISTING = {"prompt": "0.0000001", "completion": "0.0000005", "input_cache_read": "0.00000001", "input_cache_write": "0.000000125"}
    LONG = {"min_prompt_tokens": 100_000, "prompt": "0.0000005", "completion": "0.0000025", "input_cache_read": "0.00000002"}

    def test_has_the_step_for_long_prompts(self, monkeypatch):
        """Without it 500,000 tokens of the next Haiku were a fifth of what they cost."""
        _lists(monkeypatch, {**self.LISTING, "overrides": [self.LONG]}, model="anthropic/claude-haiku-5.7")
        spec = _claude_models.claude_model_spec("claude-haiku-5-7")
        assert spec.long_prompt is not None
        assert spec.long_prompt.threshold_tokens == 100_000
        assert spec.long_prompt[1:5] == pytest.approx((5.0, 5.0, 2.0, 1.0))

    def test_has_none_where_the_listing_names_none(self, monkeypatch):
        _lists(monkeypatch, self.LISTING, model="anthropic/claude-haiku-5.7")
        assert _claude_models.claude_model_spec("claude-haiku-5-7").long_prompt is None

    @pytest.mark.parametrize("pricing", [{"prompt": "-1", "completion": "-1"}, None, "free", {}], ids=repr)
    def test_is_not_priced_by_a_listing_without_prices(self, monkeypatch, caplog, pricing):
        _lists(monkeypatch, pricing, model="anthropic/claude-haiku-5.7")
        with caplog.at_level(logging.WARNING):
            assert _claude_models.claude_model_listed_price("claude-haiku-5-7") is None
        assert "OpenRouter lists anthropic/claude-haiku-5.7 without a usable price" in caplog.text


def test_the_tier_of_a_listing_is_its_first_step():
    """A model with two steps is priced by the first one above it: the table of the Claude models has room for one."""
    assert long_prompt_tier(STEPS) == LongContextTier(200_000, pytest.approx(2.0), pytest.approx(1.5), 1.0, 1.0)
    at_night = [{"min_prompt_tokens": 5, "utc_start": 0, "utc_end": 100, "prompt": "0.000009"}]
    assert long_prompt_tier({**BASE, "overrides": at_night}) is None
