"""The prices in OpenRouter's listing of speech models, and what a call costs by them."""

from __future__ import annotations

import math
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

from pyutilz.llm import openrouter_speech
from pyutilz.llm.openrouter_speech import OpenRouterSpeech, SpeechRequest

MODEL = "vendor/voice"


@pytest.fixture(autouse=True)
def _no_listing_yet():
    openrouter_speech.reset_speech_catalogue_cache()
    yield
    openrouter_speech.reset_speech_catalogue_cache()


def _client(price: Any) -> Any:
    """A client of a server that lists one model at ``price`` per character, and speaks."""

    def answer(request: Any) -> Any:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, content=b'{"data": [{"id": "%s", "pricing": {"prompt": %s}}]}' % (MODEL.encode(), price.encode()))
        return httpx.Response(200, content=b"ID3" + b"\x01" * 100, headers={"content-type": "audio/mpeg"})

    return httpx.Client(transport=httpx.MockTransport(answer))


@pytest.mark.parametrize("price", ['"nan"', '"inf"', '"-inf"', '"-1"', "-1", '""', '"free"', "null", "[]"])
def test_what_is_no_price_leaves_the_cost_of_the_session_alone(price):
    """One ``nan`` made the total ``nan`` for the rest of the run, so a limit on it was never reached."""
    with OpenRouterSpeech("key", client=_client(price)) as speech:
        result = speech.synthesize(SpeechRequest(text="abc", model=MODEL, voice="v"))
        assert result.cost_usd is None
        assert speech.accounting.cost_usd == 0.0 and math.isfinite(speech.accounting.total_cost_usd)


@pytest.mark.parametrize(("price", "cost"), [('"0.00002"', 6e-5), ("0.00002", 6e-5), ('"0"', 0.0)])
def test_a_price_is_that_of_one_character(price, cost):
    with OpenRouterSpeech("key", client=_client(price)) as speech:
        assert speech.synthesize(SpeechRequest(text="abc", model=MODEL, voice="v")).cost_usd == pytest.approx(cost)


def test_the_listing_belongs_to_the_caller():
    """The first level was copied only, so a price that a caller changed was the price of every later call."""
    client = _client('"0.00002"')
    openrouter_speech.speech_catalogue(client)[MODEL]["pricing"]["prompt"] = "9"
    assert openrouter_speech.price_per_char(MODEL, client) == 0.00002
    assert openrouter_speech.speech_catalogue(client)[MODEL]["pricing"] == {"prompt": "0.00002"}
