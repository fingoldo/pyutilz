"""What a call to OpenRouter asks for: the names of providers, models and transforms, and whether an endpoint has to know every parameter."""

from __future__ import annotations

from typing import Any

import pytest

from pyutilz.llm.openrouter_provider._request import auto_require_parameters
from tests.llm_server_support import Server, answer, ask, make_provider, run

#: Keywords that take several names, with one name for each and the place in the request where it goes.
NAMES = [
    ("provider_order", "anthropic", ("provider", "order")),
    ("provider_ignore", "azure", ("provider", "ignore")),
    ("provider_only", "anthropic", ("provider", "only")),
    ("provider_quantizations", "fp8", ("provider", "quantizations")),
    ("models_fallback", "vendor/model-2", ("models",)),
    ("transforms", "middle-out", ("transforms",)),
]


@pytest.mark.parametrize(("keyword", "name", "place"), NAMES)
def test_one_name_as_plain_text_is_one_name(monkeypatch, keyword, name, place):
    """It was sent as the list of its letters, which OpenRouter refuses, or takes for providers that do not exist."""
    found = []
    for value in (name, (name,), [name]):
        provider = make_provider(monkeypatch, "OpenRouter", **{keyword: value})
        server = Server(answer({"content": "ok"}))
        run(ask(server.serve(provider), False))
        sent: Any = server.bodies[0]
        for key in place:
            sent = sent[key]
        found.append((sent, provider.route_fingerprint()))
    assert found[0][0] == [name]
    assert found[0] == found[1] == found[2]


class TestReasoningThatIsNotShown:
    """``exclude`` keeps the text of the reasoning out of the answer. The model reasons all the same, and has to be able to."""

    KNOWS = {"supported_parameters": ["reasoning", "temperature"]}

    @pytest.mark.parametrize("reasoning", [{"effort": "high"}, {"max_tokens": 2000}, {"enabled": True}], ids=repr)
    @pytest.mark.parametrize("hidden", [{}, {"exclude": True}, {"exclude": False}], ids=repr)
    def test_needs_an_endpoint_that_knows_it(self, reasoning, hidden):
        assert auto_require_parameters({"reasoning": {**reasoning, **hidden}, "temperature": 0.2}, self.KNOWS) is True

    @pytest.mark.parametrize("reasoning", [{"effort": "minimal", "exclude": True}, {"enabled": False}, {"effort": "none"}, {"exclude": True}], ids=repr)
    def test_that_was_not_asked_for_needs_none(self, reasoning):
        assert auto_require_parameters({"reasoning": reasoning}, self.KNOWS) is False

    def test_is_what_the_whole_request_says(self, monkeypatch):
        provider = make_provider(monkeypatch, "OpenRouter", extra_body={"reasoning": {"effort": "high", "exclude": True}})
        provider._catalogue_entry()["supported_parameters"].append("reasoning")
        server = Server(answer({"content": "ok"}))
        run(ask(server.serve(provider), False))
        assert server.bodies[0]["provider"] == {"require_parameters": True}
