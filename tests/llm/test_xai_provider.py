"""Tests for xAI (Grok) provider."""

from typing import Any

import pytest

pytest.importorskip("httpx")

from pyutilz.llm.xai_provider import XAIProvider


class TestXAIConfig:
    # xAI: "Override default timeout with longer timeout for reasoning models", with an hour in every example.
    def test_timeout_reasoning(self):
        p = XAIProvider.__new__(XAIProvider)
        assert p._get_timeout("grok-4-1-fast-reasoning") == 3600.0

    def test_timeout_non_reasoning(self):
        # Regression: "non-reasoning" must NOT match "reasoning" substring.
        # Pre-fix bug: this returned 1200.0 due to naive substring check.
        p = XAIProvider.__new__(XAIProvider)
        assert p._get_timeout("grok-4-1-fast-non-reasoning") == 240.0

    def test_timeout_grok4(self):
        # Premium reasoning model — long timeout
        p = XAIProvider.__new__(XAIProvider)
        for model in ("grok-4", "grok-4-0709", "grok-4.7", "grok-4.7-latest", "grok-4.20-0309-reasoning", "grok-5"):
            assert p._get_timeout(model) == 3600.0, model

    def test_timeout_code_model(self):
        p = XAIProvider.__new__(XAIProvider)
        assert p._get_timeout("grok-code-fast-1") == 240.0

    def test_timeout_grok3_mini(self):
        p = XAIProvider.__new__(XAIProvider)
        assert p._get_timeout("grok-3-mini") == 240.0

    def test_billed_output_includes_reasoning(self):
        p = XAIProvider.__new__(XAIProvider)
        assert p._compute_billed_output(100, 50) == 150

    # The names that xAI has retired and answers with grok-4.3 "at grok-4.3 pricing".
    @pytest.mark.parametrize(
        "model", ["grok-4-1-fast-reasoning", "grok-4-1-fast-non-reasoning", "grok-4-fast-reasoning", "grok-4-0709", "grok-4", "grok-3", "grok-4.3-latest"]
    )
    def test_a_retired_name_costs_what_the_model_costs_that_answers_it(self, model):
        p = XAIProvider.__new__(XAIProvider)
        assert (p._input_cost_per_1m(model), p._output_cost_per_1m(model), p._cache_hit_cost_per_1m(model)) == (1.25, 2.50, 0.20)

    def test_pricing_grok420_beta(self):
        # Regression: prior code had $2000/$6000 (1000x error). These ids are now aliases of the grok-4.20-0309
        # releases in GET /v1/language-models (2026-10-03) and billed at their $1.25 / $2.50 / $0.20 rates.
        p = XAIProvider.__new__(XAIProvider)
        for variant in (
            "grok-4.20-beta",
            "grok-4.20-multi-agent-beta-0309",
            "grok-4.20-beta-0309-reasoning",
            "grok-4.20-beta-0309-non-reasoning",
        ):
            assert p._input_cost_per_1m(variant) == 1.25, variant
            assert p._output_cost_per_1m(variant) == 2.50, variant
            assert p._cache_hit_cost_per_1m(variant) == 0.20, variant

    def test_cache_hit_cost(self):
        p = XAIProvider.__new__(XAIProvider)
        assert p._cache_hit_cost_per_1m("grok-4.7") == 0.50
        assert p._cache_hit_cost_per_1m("grok-4.5") == 0.30
        assert p._cache_hit_cost_per_1m("grok-3-mini") == 0.07
        # grok-code-fast-1 is served and billed as grok-build-0.1 (live, 2026-10-03).
        assert p._cache_hit_cost_per_1m("grok-code-fast-1") == 0.20

    @pytest.mark.parametrize(
        "model, window",
        [
            ("grok-4.7", 500_000),
            ("grok-4.7-latest", 500_000),
            ("grok-4.3", 1_000_000),
            ("grok-4-1-fast-reasoning", 1_000_000),
            ("grok-4-0709", 1_000_000),
            ("grok-code-fast-1", 256_000),
            ("grok-5", 500_000),
        ],
    )
    def test_context_window(self, model, window):
        """An alias such as grok-4.7-latest and every unknown Grok had 2,000,000 tokens, so that a prompt too long was noticed by the API only."""
        p = XAIProvider.__new__(XAIProvider)
        p.model_name = model
        assert p.context_window == window

    @pytest.mark.parametrize("model", ["grok-4.7", "grok-4-1-fast-reasoning", "future-model"])
    def test_no_model_has_an_output_limit(self, model):
        """xAI: "Defaults to 128,000 when unset; set a larger value to allow longer generations." 30,000 stood here."""
        p = XAIProvider.__new__(XAIProvider)
        p.model_name = model
        assert p.max_output_tokens is None

    def test_provider_name(self):
        assert XAIProvider._provider_name == "xAI"

    def test_base_url(self):
        assert XAIProvider._base_url == "https://api.x.ai/v1"

    def test_missing_api_key_raises(self):
        from unittest.mock import patch, MagicMock
        mock_settings = MagicMock()
        mock_settings.xai_api_key = None
        with patch("pyutilz.llm.xai_provider.get_llm_settings", return_value=mock_settings):
            with pytest.raises(ValueError, match="API key not provided"):
                XAIProvider(api_key=None)


def test_missing_api_key_error_names_pass_api_key_fallback():
    from unittest.mock import patch, MagicMock

    mock_settings = MagicMock()
    mock_settings.xai_api_key = None
    with patch("pyutilz.llm.xai_provider.get_llm_settings", return_value=mock_settings):
        with pytest.raises(ValueError, match=r"pass api_key="):
            XAIProvider(api_key=None)


@pytest.fixture
def clock(monkeypatch):
    """The tests below do not wait for real, not even when a call that must not be repeated is repeated."""
    from tests.llm_server_support import VirtualTime

    return VirtualTime(monkeypatch)


def _searched(status: str = "completed", text: str = "found", **top: Any) -> Any:
    """A reply of the Responses API, which the live search goes through."""
    from tests.llm_server_support import reply

    content = [{"type": "output_text", "text": text, "annotations": [{"url": "https://a.example"}]}] if text else []
    output = [{"type": "message", "content": content}]
    return reply(body={"id": "r1", "model": "grok-4.3", "status": status, "output": output, "usage": {"input_tokens": 10, "output_tokens": 5}, **top})


@pytest.mark.usefixtures("clock")
class TestLiveSearch:
    """The live search has an API of its own; what the caller sees must be what the chat path would give."""

    @staticmethod
    def _provider(monkeypatch, *replies, **kwargs):
        from tests.llm_server_support import Server, make_provider

        server = Server(*replies)
        return server.serve(make_provider(monkeypatch, "xAI", live_search=True, **kwargs)), server

    def test_a_stream_searches_too(self, monkeypatch):
        from tests.llm_server_support import run

        provider, server = self._provider(monkeypatch, _searched())

        async def call():
            return [piece async for piece in provider.generate_stream("news?")], provider.last_citations

        assert run(call()) == (["found"], [{"url": "https://a.example"}])
        assert server.paths == ["/responses"]
        assert [tool["type"] for tool in server.bodies[0]["tools"]] == ["web_search", "x_search"]

    def test_the_options_that_cannot_be_sent_are_named_and_the_rest_is_sent(self, monkeypatch, caplog):
        from tests.llm_server_support import ask, run

        provider, server = self._provider(monkeypatch, _searched())
        with caplog.at_level("WARNING"):
            run(ask(provider, False, json_mode=True, tool_choice="auto", extra_body={"seed": 7, "store": False}))
        assert (server.bodies[0]["seed"], server.bodies[0]["store"]) == (7, False)
        warnings = [record.getMessage() for record in caplog.records]
        assert warnings == ["xAI live search goes through the Responses API; not sent with it: json_mode, tool_choice"]

    @pytest.mark.parametrize("status, error", [("failed", {"code": "server_error", "message": "lost the connection"}), ("cancelled", None)])
    def test_a_fragment_is_no_answer(self, monkeypatch, status, error):
        from pyutilz.llm.exceptions import LLMStreamInterruptedError
        from tests.llm_server_support import ask, run

        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
        provider, server = self._provider(monkeypatch, _searched(status, "partial", error=error))
        with pytest.raises(LLMStreamInterruptedError, match=f"status='{status}': {'lost the connection' if error else 'no reason given'}") as caught:
            run(ask(provider, False))
        assert caught.value.partial_text == "partial"
        assert len(server.bodies) == 3

    def test_a_response_that_fails_for_good_is_asked_for_once(self, monkeypatch):
        from pyutilz.llm.exceptions import LLMStreamInterruptedError
        from tests.llm_server_support import ask, run

        provider, server = self._provider(monkeypatch, _searched("failed", "", error={"code": 400, "message": "unknown tool"}))
        with pytest.raises(LLMStreamInterruptedError, match="unknown tool"):
            run(ask(provider, False))
        assert len(server.bodies) == 1

    @pytest.mark.parametrize("reason, error_class", [("max_output_tokens", "LLMTruncationError"), ("content_filter", "LLMSafetyBlockError")])
    def test_an_incomplete_answer_says_why(self, monkeypatch, reason, error_class):
        from pyutilz.llm import exceptions
        from tests.llm_server_support import ask, run

        provider, _server = self._provider(monkeypatch, _searched("incomplete", "The first ha", incomplete_details={"reason": reason}))
        with pytest.raises(getattr(exceptions, error_class)) as caught:
            run(ask(provider, False))
        assert (getattr(caught.value, "partial_text", "") or getattr(caught.value, "raw_text", "")) == "The first ha"

    def test_a_refusal_is_a_refusal(self, monkeypatch):
        from pyutilz.llm.exceptions import LLMRefusalError
        from tests.llm_server_support import ask, run

        output = [{"type": "message", "content": [{"type": "refusal", "refusal": "I will not."}]}]
        provider, _server = self._provider(monkeypatch, _searched(output=output))
        with pytest.raises(LLMRefusalError, match=r"I will not\."):
            run(ask(provider, False))

    @pytest.mark.parametrize("live_search", [False, True], ids=["chat", "search"])
    @pytest.mark.parametrize(
        "status, words, requests",
        [(402, "no credit", 9), (429, "Your team has used all available credits", 1), (403, "monthly spending limit", 1), (413, "too large", 1)],
    )
    def test_both_paths_give_up_alike(self, monkeypatch, live_search, status, words, requests):
        from pyutilz.llm.exceptions import LLMProviderError
        from tests.llm_server_support import Server, ask, make_provider, reply, run

        server = Server(reply(status, {"error": f"{words}."}))
        with pytest.raises(LLMProviderError, match=words):
            run(ask(server.serve(make_provider(monkeypatch, "xAI", live_search=live_search)), False))
        assert len(server.bodies) == requests


@pytest.mark.usefixtures("clock")
def test_function_calling_works_as_with_every_other_provider(monkeypatch):
    from tests.llm_server_support import Server, answer, ask, make_provider, run

    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    server = Server(answer({"content": None, "tool_calls": [call]}, "tool_calls"))
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    assert run(ask(server.serve(make_provider(monkeypatch, "xAI")), False, tools=tools, tool_choice="auto", extra_body={"seed": 7})) == ""
    assert (server.bodies[0]["tools"], server.bodies[0]["tool_choice"], server.bodies[0]["seed"]) == (tools, "auto", 7)
