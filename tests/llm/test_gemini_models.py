"""What a call of Gemini costs on its day and by the model that answered it, and which thinking goes out with it."""

from __future__ import annotations

import logging
import warnings
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm import _model_names, gemini_provider
from pyutilz.llm._gemini_models import GEMINI_MODELS, gemini_model_spec
from pyutilz.llm._thinking import gemini_thinking_config
from tests.llm_server_support import Reply, ScriptedServer, VirtualTime, gemini_provider as provider_at, run

OLD_YEAR, NEW_YEAR, WRITES_PAID = date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 12)


def _provider(model: str) -> Any:
    """A provider that only counts and prices."""
    provider = gemini_provider.GeminiProvider.__new__(gemini_provider.GeminiProvider)
    provider.model_name = model
    provider.total_cached_content_tokens = provider.total_prompt_tokens = provider.total_completion_tokens = provider.total_reasoning_tokens = 0
    provider._call_count = 0
    return provider


def _answered(prompt: int, output: int = 0, cached: int = 0, thoughts: int = 0, version: Any = None) -> Any:
    """A response with its usage, and with the name of the model that answered."""
    usage = SimpleNamespace(prompt_token_count=prompt, candidates_token_count=output, cached_content_token_count=cached, thoughts_token_count=thoughts)
    return SimpleNamespace(usage_metadata=usage, model_version=version)


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Moves the clock to a day."""
    return lambda day: monkeypatch.setattr(_model_names, "today", lambda: day)


class TestThePricesOfTheDay:
    """Google announces a price months ahead. An estimate made from the table alone would be half of the bill from New Year on."""

    @pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-2.5-pro", "gemini-flash-latest"])
    @pytest.mark.parametrize(("day", "prices"), [(OLD_YEAR, (0.75, 3.75, 0.075)), (NEW_YEAR, (1.5, 7.5, 0.15)), (date(2028, 6, 1), (1.5, 7.5, 0.15))])
    def test_the_flash_models_cost_twice_as_much_from_2027_on(self, on, model, day, prices):
        on(day)
        provider = _provider(model)
        pricing = provider._current_pricing()
        assert (pricing.input, pricing.output, pricing.cache_hit) == prices
        assert provider._get_pricing() == prices[:2]
        assert provider.estimate_cost(1_000_000, 100_000) == pytest.approx(prices[0] + prices[1] / 10)

    @pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-3.1-pro-preview", "gemini-4-neon"])
    def test_the_other_prices_stay(self, on, model):
        prices = []
        for day in (OLD_YEAR, NEW_YEAR):
            on(day)
            prices.append(_provider(model)._get_pricing())
        assert prices[0] == prices[1]

    def test_gemma_costs_nothing(self, on):
        """It is served on the free tier only, and was priced like Gemini Flash-Lite."""
        on(NEW_YEAR)
        assert _provider("gemma-4-31b-it").estimate_cost(1_000_000, 1_000_000) == 0.0

    def test_writing_a_prompt_to_the_cache_costs_more_from_its_day_on(self, on):
        """Google: "Starting January 12, 2027, cache writes on all Gemini 4 models cost 1.25x your service tier's base input rate"."""
        provider = _provider("gemini-4-neon")
        on(date(2027, 1, 11))
        assert provider.estimate_cost(10_000, 0) == pytest.approx(10_000 * 3.00 / 1e6)
        on(WRITES_PAID)
        assert provider.estimate_cost(10_000, 0) == pytest.approx(10_000 * 3.75 / 1e6)

    @pytest.mark.parametrize(
        ("model", "prompt", "cached", "written"),
        [
            ("gemini-4-neon", 10_000, 0, 10_000),
            ("gemini-4-neon", 10_000, 6_000, 4_000),
            ("gemini-4-neon", 4_096, 0, 4_096),
            # "Gemini 4 requires at least 4,096 input tokens before implicit caching activates."
            ("gemini-4-neon", 4_095, 0, 0),
            ("gemini-4-neon", 5_000, 9_999, 0),
            ("gemini-3.8-flash", 10_000, 0, 0),
        ],
    )
    def test_what_counts_as_written(self, model, prompt, cached, written):
        assert GEMINI_MODELS[model].tokens_written(prompt, cached, WRITES_PAID) == written
        assert GEMINI_MODELS[model].tokens_written(prompt, cached, OLD_YEAR) == 0


class TestASession:
    """Each call is priced at the prices of its own day and by the model that answered it."""

    def test_over_new_year(self, on):
        provider = _provider("gemini-3.8-flash")
        call = _answered(1_000_000, 60_000, cached=200_000, thoughts=40_000)
        on(OLD_YEAR)
        provider._record_gemini_usage(call)
        # 800,000 * 0.75 + 200,000 * 0.075 = 0.615, and 100,000 * 3.75 = 0.375
        assert provider.get_session_cost()["total_cost_usd"] == pytest.approx(0.99)
        on(NEW_YEAR)
        provider._record_gemini_usage(call)
        cost = provider.get_session_cost()
        assert (cost["input_cost_usd"], cost["output_cost_usd"]) == pytest.approx((0.615 * 3, 0.375 * 3))
        assert cost["total_cost_usd"] == pytest.approx(0.99 * 3)
        assert (cost["calls"], cost["cache_write_tokens"]) == (2, 0)

    def test_with_paid_cache_writes(self, on):
        provider = _provider("gemini-4-hydrogen")
        on(WRITES_PAID)
        provider._record_gemini_usage(_answered(10_000, 1_000, cached=4_000))
        cost = provider.get_session_cost()
        # 6,000 written * 1.875 + 4,000 read * 0.075, and 1,000 * 7.50
        assert cost["input_cost_usd"] == pytest.approx((6_000 * 1.875 + 4_000 * 0.075) / 1e6)
        assert cost["output_cost_usd"] == pytest.approx(0.0075)
        assert (cost["cache_write_tokens"], cost["cache_miss_tokens"], cost["cache_hit_tokens"]) == (6_000, 6_000, 4_000)

    def test_a_long_prompt_is_not_charged_twice(self, on):
        """The dearer rates of 3.1 Pro are added call by call, and so is what the day changes."""
        on(NEW_YEAR)
        provider = _provider("gemini-3.1-pro-preview")
        provider._record_gemini_usage(_answered(300_000, 1_000))
        cost = provider.get_session_cost()
        assert cost["total_cost_usd"] == pytest.approx((300_000 * 4.00 + 1_000 * 18.00) / 1e6)
        assert provider.estimate_cost(300_000, 1_000) == pytest.approx(cost["total_cost_usd"])


class TestTheModelThatAnswered:
    """An alias moves from model to model, and Google answers the names of retired models with a newer one, at the prices of that one."""

    def test_its_prices_count_and_are_named_once(self, on, caplog):
        on(OLD_YEAR)
        provider = _provider("gemini-flash-latest")
        assert provider._get_pricing() == (0.75, 3.75)
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm.gemini_provider"):
            for _ in range(2):
                provider._record_gemini_usage(_answered(1_000_000, 1_000_000, version="gemini-4-hydrogen-001"))
        assert provider.get_session_cost()["total_cost_usd"] == pytest.approx(2 * (1.5 + 7.5))
        said = [record.getMessage() for record in caplog.records if "answered" in record.getMessage()]
        assert said == ["Gemini answered 'gemini-flash-latest' with 'gemini-4-hydrogen-001'; pricing this session at gemini-4-hydrogen rates."]

    @pytest.mark.parametrize(
        ("asked", "answered"),
        [("gemini-2.5-pro", "gemini-3.8-flash"), ("gemini-2.5-flash", "gemini-3.5-flash-lite"), ("gemini-4-argon", "gemini-4-carbon"), ("gemini-3.5-flash-lite",) * 2],
    )
    def test_nothing_is_said_when_the_prices_are_the_same(self, on, caplog, asked, answered):
        on(OLD_YEAR)
        provider = _provider(asked)
        before = provider._get_pricing()
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm.gemini_provider"):
            provider._record_gemini_usage(_answered(10, 10, version=answered))
        assert provider._get_pricing() == before
        assert caplog.records == []

    @pytest.mark.parametrize("version", [None, "", "gemini-9-xenon", object()])
    def test_a_name_that_says_nothing_changes_nothing(self, on, caplog, version):
        on(OLD_YEAR)
        provider = _provider("gemini-3.5-flash-lite")
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm.gemini_provider"):
            provider._record_gemini_usage(_answered(1_000_000, version=version))
        assert provider.get_session_cost()["total_cost_usd"] == pytest.approx(0.30)
        assert caplog.records == []


class TestTheThinkingThatGoesOut:
    """A level that the model lacks is a 400: the nearest one that it has is sent. "Off" is its first level, or a budget of 0."""

    @pytest.mark.parametrize(
        ("model", "thinking", "expected"),
        [
            ("gemini-4-neon", "max", {"thinking_level": "xhigh"}),
            ("gemini-4-neon", "xhigh", {"thinking_level": "xhigh"}),
            ("gemini-4-neon", "minimal", {"thinking_level": "low"}),
            ("gemini-4-neon", False, {"thinking_level": "low"}),
            ("gemini-4-carbon", "xhigh", {"thinking_level": "high"}),
            ("gemini-helium", False, {"thinking_level": "minimal"}),
            ("gemini-3.8-flash", False, {"thinking_level": "low"}),
            ("gemini-3.6-flash", False, {"thinking_level": "minimal"}),
            ("gemini-flash-latest", "high", {"thinking_level": "high"}),
            # Gemma thinks ("high") or it does not ("minimal"). It got a budget, which belongs to the 2.5 models.
            ("gemma-4-31b-it", "low", {"thinking_level": "high"}),
            ("gemma-4-31b-it", True, {"thinking_level": "high"}),
            ("gemma-4-31b-it", False, {"thinking_level": "minimal"}),
            # The 2.5 models: a number of tokens, within what the model takes.
            ("gemini-2.5-flash-lite", 100, {"thinking_budget": 512}),
            ("gemini-2.5-flash-lite", 100_000, {"thinking_budget": 24_576}),
            ("gemini-2.5-flash-lite", False, {"thinking_budget": 0}),
            ("gemini-2.5-pro", 100, {"thinking_budget": 128}),
            ("gemini-2.5-pro", 100_000, {"thinking_budget": 32_768}),
        ],
    )
    def test_the_nearest_that_the_model_takes(self, model, thinking, expected):
        assert gemini_thinking_config(thinking, model) == expected

    @pytest.mark.parametrize("level", ["minimal", "low", "medium", "high", "xhigh"])
    def test_every_level_reaches_the_api_through_the_sdk(self, monkeypatch, level):
        """google-genai before 2 knows only LOW and HIGH. It says so and sends the others all the same."""
        VirtualTime(monkeypatch)
        assert level in gemini_model_spec("gemini-helium").levels

        def says_ok(_body: dict[str, Any]) -> Reply:
            candidate = {"index": 0, "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
            return Reply(200, [jsonlib.dumps_bytes({"candidates": [candidate], "modelVersion": "gemini-helium"})])

        with ScriptedServer(says_ok) as server, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".* is not a valid ThinkingLevel", category=UserWarning)
            assert run(provider_at(monkeypatch, server.url, model="gemini-helium").generate("q", max_tokens=100, thinking=level)) == "ok"
        (asked,) = server.asked
        # The SDK writes thinking_level or thinkingLevel, as its version has it, and the API reads both.
        (sent,) = asked.body["generationConfig"]["thinkingConfig"].items()
        assert (sent[0].replace("_", "").lower(), sent[1].lower()) == ("thinkinglevel", level)
