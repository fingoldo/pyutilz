"""Anthropic extended thinking: the request must actually carry it.

Until ``AnthropicProvider.generate`` grew a ``thinking`` parameter, the
caller-side flag was silently DROPPED for Anthropic: ``llm_client`` only
forwards ``thinking=`` to providers whose signature declares it, so every
Anthropic call ran without reasoning no matter what the caller asked for --
including call sites whose comments explained why they were "disabling" it.
The provider already parsed ``thinking`` blocks out of the response, so it was
prepared to receive reasoning it had no way to request.

These tests are about the ``thinking`` fragment of a request, for the models that
take a budget; that it reaches the API, and what the other models get, is in
tests/llm/test_anthropic_request.py.
"""

from __future__ import annotations

import pytest

from pyutilz.llm.anthropic_provider import AnthropicProvider


def _provider(model: str = "claude-sonnet-4-20250514") -> AnthropicProvider:
    p = AnthropicProvider.__new__(AnthropicProvider)
    p.model = model
    return p


class TestThinkingRequestField:
    def test_off_by_default(self) -> None:
        assert _provider()._thinking_request_field(False, 8000) is None

    def test_empty_string_is_off(self) -> None:
        """Matches the shared normalize_thinking contract."""
        assert _provider()._thinking_request_field("", 8000) is None

    def test_true_uses_the_medium_budget(self) -> None:
        field = _provider()._thinking_request_field(True, 20_000)
        assert field == {"type": "enabled", "budget_tokens": 4096}

    @pytest.mark.parametrize(
        ("effort", "budget"),
        [("minimal", 1024), ("low", 2048), ("medium", 4096), ("high", 8192)],
    )
    def test_effort_selects_its_budget(self, effort: str, budget: int) -> None:
        field = _provider()._thinking_request_field(effort, 20_000)
        assert field == {"type": "enabled", "budget_tokens": budget}

    def test_effort_is_case_insensitive(self) -> None:
        assert _provider()._thinking_request_field("HIGH", 20_000) == {
            "type": "enabled", "budget_tokens": 8192,
        }

    def test_unknown_effort_leaves_thinking_off(self) -> None:
        """Substituting a different budget than the caller asked for would bill
        them for reasoning they did not request, while they believe their
        setting took effect."""
        assert _provider()._thinking_request_field("extreme", 20_000) is None

    def test_budget_is_capped_to_leave_room_for_the_answer(self) -> None:
        """Anthropic carves the budget OUT of max_tokens, so a budget at or above
        it leaves nothing for the response and the API rejects the request."""
        field = _provider()._thinking_request_field("high", 6000)
        assert field is not None
        assert field["budget_tokens"] == 6000 - 1024
        assert field["budget_tokens"] < 6000

    def test_too_small_max_tokens_leaves_thinking_off(self) -> None:
        assert _provider()._thinking_request_field("high", 1500) is None


class TestModuleLevelThinkingField:
    """A client that calls the SDK directly maps effort to budget through the same function as the provider."""

    def test_matches_the_provider_method(self) -> None:
        from pyutilz.llm.anthropic_provider import anthropic_thinking_field

        for effort in ("minimal", "low", "medium", "high", True, False, "off"):
            assert anthropic_thinking_field(effort, 20_000) == _provider()._thinking_request_field(effort, 20_000), effort

    def test_none_means_no_field(self) -> None:
        from pyutilz.llm.anthropic_provider import anthropic_thinking_field

        assert anthropic_thinking_field(None, 20_000) is None
