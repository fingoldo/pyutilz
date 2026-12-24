"""A Claude model the table lacks is priced from OpenRouter's listing of it, not from the unknown-model default."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from pyutilz.llm import _claude_models as cm
from pyutilz.llm import openrouter_provider
from pyutilz.llm.openrouter_provider import _catalogue
from tests.llm_server_support import VirtualTime

_HAIKU_LISTING = {
    "anthropic/claude-haiku-5.6": {
        "pricing": {"prompt": "0.0000001", "completion": "0.0000005"},
        "top_provider": {"max_completion_tokens": 128000},
        "context_length": 1000000,
    },
    "anthropic/claude-haiku-5.6:batch": {
        "pricing": {"prompt": "0.00000005", "completion": "0.00000025"},
        "top_provider": {"max_completion_tokens": 128000},
        "context_length": 1000000,
    },
    "~anthropic/claude-haiku-latest": {
        "pricing": {"prompt": "0.0000009", "completion": "0.000009"},
        "top_provider": {"max_completion_tokens": 1},
        "context_length": 1,
    },
}


@pytest.fixture(autouse=True)
def _fresh_lookup_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cm, "_openrouter_specs", {})
    monkeypatch.setattr(cm, "_openrouter_specs_source", None)
    monkeypatch.setattr(cm, "_warned_unknown", set())


def _listing(monkeypatch: pytest.MonkeyPatch, catalogue: dict) -> None:
    monkeypatch.setattr(_catalogue, "_fetch_models_catalogue", lambda *a, **k: catalogue)


def test_an_unlisted_claude_model_takes_its_openrouter_price_and_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch, _HAIKU_LISTING)
    spec = cm.claude_model_spec("claude-haiku-5-6", provider_label="Claude Code")
    assert spec.input_per_1m == pytest.approx(0.10)
    assert spec.output_per_1m == pytest.approx(0.50)
    assert spec.max_output == 128000
    assert spec.context_window == 1000000


def test_variants_and_aliases_are_not_the_models_own_price(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch, {k: v for k, v in _HAIKU_LISTING.items() if k != "anthropic/claude-haiku-5.6"})
    spec = cm.claude_model_spec("claude-haiku-5-6")
    assert spec == cm.UNKNOWN_CLAUDE_MODEL, "only :batch and ~latest listings exist, neither is the model's own"


def test_a_failed_catalogue_falls_back_to_the_default_row(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch, {})
    assert cm.claude_model_spec("claude-haiku-5-6") == cm.UNKNOWN_CLAUDE_MODEL


class _Listing:
    """The reply of openrouter.ai."""

    def raise_for_status(self) -> None:
        """Nothing: the status is 200."""

    def json(self) -> dict[str, Any]:
        """The catalogue as the API sends it."""
        return {"data": [{"id": listing_id, **entry} for listing_id, entry in _HAIKU_LISTING.items()]}


def test_a_catalogue_that_was_not_there_is_no_answer_about_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the event loop none is fetched, and a fetch can fail. Neither says that OpenRouter does not list the model, so it is asked again after the pause."""
    fetches = []

    def fetch(_url: str, **_options: Any) -> _Listing:
        fetches.append(1)
        if len(fetches) == 1:
            raise OSError("no route to host")
        return _Listing()

    clock = VirtualTime(monkeypatch)
    monkeypatch.setattr(openrouter_provider, "_MODELS_CATALOGUE", None)
    monkeypatch.setattr(openrouter_provider.httpx, "get", fetch)

    async def on_the_loop() -> Any:
        return cm.claude_model_listed_price("claude-haiku-5-6")

    assert (asyncio.run(on_the_loop()), len(fetches)) == (None, 0)
    assert [cm.claude_model_listed_price("claude-haiku-5-6") for _ in range(3)] == [None] * 3
    assert len(fetches) == 1, "a listing that is away is left alone for a while"
    clock.now += 5
    assert cm.claude_model_listed_price("claude-haiku-5-6") == pytest.approx((0.10, 0.50))
    assert asyncio.run(on_the_loop()) == pytest.approx((0.10, 0.50))
    assert len(fetches) == 2


#: The models of Anthropic that OpenRouter listed on 2026-12-23, without their variants.
OPENROUTER_NAMES = (
    *("opus-5.6", "sonnet-5.6", "fable-5.2", "mythos-5.2", "haiku-5.5", "opus-5.5", "sonnet-5.5", "fable-5.1", "mythos-5.1", "opus-5", "sonnet-5", "fable-5"),
    *("mythos-5", "opus-4.8", "opus-4.7", "opus-4.6", "sonnet-4.6", "opus-4.5", "sonnet-4.5", "haiku-4.5", "opus-4.1"),
)


@pytest.mark.parametrize("name", OPENROUTER_NAMES)
def test_the_name_that_openrouter_has_for_a_model_finds_its_row(name: str) -> None:
    """With a dot in the version it found none, so those models had the price of an unknown one."""
    key = f"claude-{name.replace('.', '-')}"
    assert cm.resolve_claude_model(f"anthropic/claude-{name}") == (key, cm.CLAUDE_MODELS[key])


@pytest.mark.parametrize(
    ("name", "factor"),
    [
        ("claude-haiku-5.6", 1.0),
        ("claude-haiku-5-6-20270101", 1.0),
        ("vertex_ai/claude-haiku-5-6@20270101", 1.0),
        ("bedrock/us.anthropic.claude-haiku-5-6-20270101-v1:0", 1.1),
        ("us-gov.anthropic.claude-haiku-5-6-20270101-v1:0", 1.2),
    ],
)
def test_every_name_of_a_listed_model_finds_the_listing(monkeypatch: pytest.MonkeyPatch, name: str, factor: float) -> None:
    _listing(monkeypatch, _HAIKU_LISTING)
    assert cm.claude_model_listed_price(name) == pytest.approx((0.10 * factor, 0.50 * factor))
    spec = cm.claude_model_spec(name)
    assert (spec.input_per_1m, spec.max_output) == (pytest.approx(0.10 * factor), 128_000)


_ALL_LEVELS = ("low", "medium", "high", "xhigh", "max")


@pytest.mark.parametrize(
    ("says", "temperature", "off", "levels", "assumed"),
    [
        ({"supported_parameters": ["max_tokens"], "reasoning": {"mandatory": True, "supported_efforts": list(_ALL_LEVELS)}}, False, None, _ALL_LEVELS, False),
        ({"supported_parameters": ["temperature"], "reasoning": {"mandatory": False, "supported_efforts": ["high", "low"]}}, True, "disabled", ("low", "high"), False),
        ({"supported_parameters": ["temperature"]}, True, None, _ALL_LEVELS, True),
        ({"supported_parameters": None, "reasoning": None}, False, None, _ALL_LEVELS, True),
        ({}, False, None, _ALL_LEVELS, True),
    ],
    ids=["always thinks", "takes a temperature", "says nothing about thinking", "null", "nothing"],
)
def test_what_the_listing_says_about_the_model_counts(monkeypatch: pytest.MonkeyPatch, says, temperature, off, levels, assumed) -> None:
    """Where it says nothing the shape of the newest models stands in, and the log tells that from a fact."""
    _listing(monkeypatch, {"anthropic/claude-haiku-5.6": {**_HAIKU_LISTING["anthropic/claude-haiku-5.6"], **says}})
    spec = cm.claude_model_spec("claude-haiku-5-6")
    assert (spec.takes_temperature, spec.thinking_off, spec.effort_levels, spec.assumed) == (temperature, off, levels, assumed)


@pytest.mark.parametrize(("listed", "expected"), [("0.000000005", 0.05), ("0", 0.0), (None, 0.10)])
def test_the_rate_of_cached_tokens_comes_from_the_listing_too(monkeypatch: pytest.MonkeyPatch, listed: str | None, expected: float) -> None:
    """Without one the usual tenth of the input rate stands in."""
    pricing = {"prompt": "0.0000001", "completion": "0.0000005", **({} if listed is None else {"input_cache_read": listed})}
    _listing(monkeypatch, {"anthropic/claude-haiku-5.6": {"pricing": pricing}})
    spec = cm.claude_model_spec("claude-haiku-5-6")
    assert spec.cache_read_multiplier == pytest.approx(expected)
    assert (spec.max_output, spec.context_window) == (cm.UNKNOWN_CLAUDE_MODEL.max_output, cm.UNKNOWN_CLAUDE_MODEL.context_window)


def test_a_model_the_table_lists_is_never_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):  # the table row must answer without the network
        raise AssertionError("catalogue consulted for a table row")

    monkeypatch.setattr(_catalogue, "_fetch_models_catalogue", boom)
    assert cm.claude_model_spec("claude-sonnet-5").input_per_1m == cm.resolve_claude_model("claude-sonnet-5")[1].input_per_1m


def test_a_listing_is_searched_once_per_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search reads every id of the listing, hundreds of them. A new listing is searched again: its prices may be others."""
    searched = []
    place_and_name = cm._place_and_name

    def counting(model: str) -> tuple[str, str]:
        searched.append(model)
        return place_and_name(model)

    monkeypatch.setattr(cm, "_place_and_name", counting)
    _listing(monkeypatch, _HAIKU_LISTING)
    for _ in range(3):
        cm.claude_model_spec("claude-haiku-5-6")
    assert searched.count("anthropic/claude-haiku-5.6") == 1
    dearer = {**_HAIKU_LISTING["anthropic/claude-haiku-5.6"], "pricing": {"prompt": "0.0000002", "completion": "0.000001"}}
    _listing(monkeypatch, {**_HAIKU_LISTING, "anthropic/claude-haiku-5.6": dearer})
    assert cm.claude_model_spec("claude-haiku-5-6").input_per_1m == pytest.approx(0.20)
    assert searched.count("anthropic/claude-haiku-5.6") == 2


def test_the_listed_price_has_no_default_so_an_unlisted_model_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch, _HAIKU_LISTING)
    assert cm.claude_model_listed_price("claude-haiku-5-6") == pytest.approx((0.10, 0.50))
    assert cm.claude_model_listed_price("claude-sonnet-5") is not None, "a table row prices without the network"
    _listing(monkeypatch, {})
    assert cm.claude_model_listed_price("claude-no-such-model-9") is None


def test_haiku_5_5_is_a_table_row_at_the_documented_base_price(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):  # the table row must answer without the network
        raise AssertionError("catalogue consulted for a table row")

    monkeypatch.setattr(_catalogue, "_fetch_models_catalogue", boom)
    spec = cm.claude_model_spec("claude-haiku-5-5")
    assert (spec.input_per_1m, spec.output_per_1m, spec.max_output, spec.context_window) == (0.10, 0.50, 128_000, 1_000_000)
