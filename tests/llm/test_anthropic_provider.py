"""``AnthropicProvider`` around its requests: the thinking fields by model, the price of cached tokens, structured answers, and token counts."""

from __future__ import annotations

import logging
import ssl
from typing import Any

import pytest

from pyutilz.llm.anthropic_provider import AnthropicProvider, anthropic_thinking_request
from pyutilz.llm.exceptions import LLMProviderError
from tests.anthropic_server_support import MessagesServer, fails, says
from tests.llm_server_support import run
from tests.token_encoding_support import count_bytes


class TestTheThinkingFields:
    def test_current_model_gets_adaptive_plus_effort_not_a_budget(self) -> None:
        assert anthropic_thinking_request("high", 20_000, model="claude-opus-5-5") == {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
        }

    def test_minimal_maps_to_claudes_lowest_effort(self) -> None:
        assert anthropic_thinking_request("minimal", 20_000, model="claude-sonnet-5")["output_config"] == {"effort": "low"}

    def test_true_is_adaptive_at_the_model_default(self) -> None:
        assert anthropic_thinking_request(True, 20_000, model="claude-fable-5-1") == {"thinking": {"type": "adaptive"}}

    def test_budget_only_model_keeps_the_budget_and_gets_no_effort(self) -> None:
        assert anthropic_thinking_request("high", 20_000, model="claude-sonnet-4-5-20250929") == {
            "thinking": {"type": "enabled", "budget_tokens": 8192},
        }

    def test_opus_4_5_takes_budget_and_effort(self) -> None:
        assert anthropic_thinking_request("low", 20_000, model="claude-opus-4-5-20251101") == {
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"effort": "low"},
        }


class TestThePriceOfCachedTokens:
    def _cost(self, model: str, **totals: int) -> dict[str, Any]:
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = model
        p.total_cache_creation_input_tokens = totals.get("write", 0)
        p.total_cache_creation_1h_input_tokens = totals.get("write_1h", 0)
        p.total_cache_read_input_tokens = totals.get("read", 0)
        return p.get_session_cost()

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("claude-fable-5-2", 0.20),
            ("claude-fable-5-1", 0.25),
            ("claude-fable-5", 1.0),
            ("claude-opus-5-6", 0.20),
            ("claude-opus-5-5", 0.20),
            ("claude-opus-5", 0.50),
            ("claude-sonnet-5-6", 0.10),
            ("claude-sonnet-5-5", 0.10),
            ("claude-sonnet-5", 0.20),
            ("claude-haiku-5-5", 0.01),
        ],
    )
    def test_cache_read_uses_the_models_own_multiplier(self, model: str, expected: float) -> None:
        assert self._cost(model, read=1_000_000)["input_cost_usd"] == pytest.approx(expected)

    def test_one_hour_writes_bill_double(self) -> None:
        cost = self._cost("claude-sonnet-5", write=1_000_000, write_1h=1_000_000)
        assert cost["input_cost_usd"] == pytest.approx(4.0)
        assert self._cost("claude-sonnet-5", write=1_000_000)["input_cost_usd"] == pytest.approx(2.5)


class TestStructuredAnswers:
    def test_generate_json_sends_the_bare_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
        with MessagesServer(says('{"a": 1}')) as server:
            provider = server.provider(monkeypatch, "claude-opus-5-5")
            assert run(provider.generate_json("q", json_schema={"name": "x", "strict": True, "schema": schema}, max_tokens=4096)) == {"a": 1}
            (body,) = server.bodies
        assert body["output_config"]["format"] == {"type": "json_schema", "schema": schema}

    def test_structured_output_support_follows_the_table(self) -> None:
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-sonnet-4-20250514"
        assert p.supports_json_schema() is False
        p.model = "claude-haiku-4-5-20251001"
        assert p.supports_json_schema() is True


class TestTokenCounts:
    """What becomes of each status is in ``test_token_counts_of_vendors.py``; here the count goes through the SDK."""

    def test_the_api_counts_the_prompt_and_the_system_prompt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with MessagesServer() as server:
            assert run(server.provider(monkeypatch).count_tokens("hello", system="be brief")) == 42
            (asked,) = server.asked
        assert asked.path == "/v1/messages/count_tokens"
        assert asked.body == {"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "hello"}], "system": "be brief"}

    def test_a_refusal_is_raised_and_an_outage_is_bridged(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        count_bytes(monkeypatch)
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            server.instead["count_tokens"] = [fails(404, "not_found_error", "model: claude-x"), fails(529, "overloaded_error")]
            with pytest.raises(LLMProviderError, match="model: claude-x"):
                run(provider.count_tokens("hello"))
            with caplog.at_level(logging.WARNING):
                assert run(provider.count_tokens("hello world")) == len("hello world")
        assert any("falling back" in record.getMessage() for record in caplog.records)


def test_every_client_shares_the_certificates_that_are_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """That is most of the time that making a client takes, and every event loop makes one."""
    with MessagesServer() as server:
        provider = server.provider(monkeypatch)
    reads = []
    real = ssl.SSLContext.load_verify_locations

    def counting(self: ssl.SSLContext, *args: Any, **kwargs: Any) -> None:
        reads.append(args or kwargs)
        real(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", counting)
    assert provider._new_client() is not provider.client
    assert reads == []
