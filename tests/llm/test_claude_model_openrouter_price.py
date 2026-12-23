"""A Claude model the table lacks is priced from OpenRouter's listing of it, not from the unknown-model default."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from pyutilz.llm import _claude_models as cm
from pyutilz.llm import openrouter_provider
from pyutilz.llm.openrouter_provider import _catalogue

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
    """On the event loop none is fetched, and a fetch can fail. Neither says that OpenRouter does not list the model, so the next lookup asks again."""
    fetches = []

    def fetch(_url: str, **_options: Any) -> _Listing:
        fetches.append(1)
        if len(fetches) == 1:
            raise OSError("no route to host")
        return _Listing()

    monkeypatch.setattr(openrouter_provider, "_MODELS_CATALOGUE", None)
    monkeypatch.setattr(openrouter_provider.httpx, "get", fetch)

    async def on_the_loop() -> Any:
        return cm.claude_model_listed_price("claude-haiku-5-6")

    assert (asyncio.run(on_the_loop()), len(fetches)) == (None, 0)
    assert (cm.claude_model_listed_price("claude-haiku-5-6"), len(fetches)) == (None, 1)
    assert cm.claude_model_listed_price("claude-haiku-5-6") == pytest.approx((0.10, 0.50))
    assert asyncio.run(on_the_loop()) == pytest.approx((0.10, 0.50))
    assert len(fetches) == 2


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


def test_the_lookup_happens_once_per_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def counting(*a, **k):
        calls["n"] += 1
        return dict(_HAIKU_LISTING)

    monkeypatch.setattr(_catalogue, "_fetch_models_catalogue", counting)
    cm.claude_model_spec("claude-haiku-5-6")
    cm.claude_model_spec("claude-haiku-5-6")
    assert calls["n"] == 1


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
