from __future__ import annotations
import logging
import pytest
from pyutilz.llm._claude_models import CLAUDE_CODE_ALIASES, CLAUDE_MODELS, UNKNOWN_CLAUDE_MODEL, claude_model_spec, resolve_claude_model
from pyutilz.llm.anthropic_provider import AnthropicProvider


class TestProv2Prov3ModelTable:
    @pytest.mark.parametrize(
        ("model", "price", "max_out", "ctx"),
        [
            ("claude-fable-5-2", (8.0, 40.0), 128_000, 1_000_000),
            ("claude-mythos-5-2", (8.0, 40.0), 128_000, 1_000_000),
            ("claude-fable-5-1", (10.0, 50.0), 128_000, 1_000_000),
            ("claude-opus-5-6", (4.0, 20.0), 128_000, 1_000_000),
            ("claude-opus-5-5", (4.0, 20.0), 128_000, 1_000_000),
            ("claude-sonnet-5-6", (2.0, 10.0), 128_000, 1_000_000),
            ("claude-sonnet-5-5", (2.0, 10.0), 128_000, 1_000_000),
            ("claude-sonnet-5", (2.0, 10.0), 128_000, 1_000_000),
            ("claude-sonnet-4-6", (3.0, 15.0), 128_000, 1_000_000),
            ("claude-haiku-4-5-20251001", (1.0, 5.0), 64_000, 200_000),
            ("claude-opus-4-5-20251101", (5.0, 25.0), 64_000, 200_000),
            ("claude-3-haiku-20240307", (0.25, 1.25), 4_096, 200_000),
            ("claude-3-5-haiku-20241022", (0.80, 4.0), 8_192, 200_000),
        ],
    )
    def test_real_ids_resolve(self, model: str, price: tuple, max_out: int, ctx: int) -> None:
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = model
        assert p._get_pricing() == price
        assert p.max_output_tokens == max_out
        assert p.context_window == ctx

    def test_a_future_model_is_not_priced_from_a_legacy_prefix(self, caplog: pytest.LogCaptureFixture) -> None:
        assert resolve_claude_model("claude-opus-4-9") is None, "claude-opus-4 is a prefix of it, but not the same model"
        with caplog.at_level(logging.WARNING):
            spec = claude_model_spec("claude-opus-4-9-20270101")
        assert (spec.input_per_1m, spec.output_per_1m) == (4.0, 20.0)
        assert any("not in the Claude model table" in r.getMessage() for r in caplog.records)

    def test_a_model_that_nobody_lists_has_the_shape_of_the_current_ones(self) -> None:
        """Its window is no cap of ours: a smaller one than the model has cuts the answer to a long prompt short."""
        newest = CLAUDE_MODELS["claude-opus-5-6"]
        assert (UNKNOWN_CLAUDE_MODEL.input_per_1m, UNKNOWN_CLAUDE_MODEL.output_per_1m) == (newest.input_per_1m, newest.output_per_1m)
        assert UNKNOWN_CLAUDE_MODEL.context_window == newest.context_window == 1_000_000
        assert 64_000 <= UNKNOWN_CLAUDE_MODEL.max_output <= newest.max_output
        for name in ("adaptive_thinking", "thinking_off", "takes_temperature", "supports_effort", "effort_levels", "supports_structured_output"):
            assert getattr(UNKNOWN_CLAUDE_MODEL, name) == getattr(newest, name), name


class TestTheNamesOfOneModel:
    """Other platforms and Claude Code have names of their own for a model. One that is not recognised is priced and sized like an unknown model."""

    @pytest.mark.parametrize("suffix", ["", "-v1:0", "[1m]", "-v1:0[1m]"])
    @pytest.mark.parametrize("prefix", ["", "anthropic/", "anthropic.", "us.anthropic.", "eu.anthropic.", "apac.anthropic.", "global.anthropic.", "us-gov.anthropic."])
    def test_the_platform_the_place_and_the_window(self, prefix: str, suffix: str) -> None:
        expected = ("claude-haiku-4-5", CLAUDE_MODELS["claude-haiku-4-5"])
        assert resolve_claude_model(f"{prefix}claude-haiku-4-5-20251001{suffix}") == expected
        assert resolve_claude_model(f"{prefix}claude-haiku-4-5{suffix}") == expected

    @pytest.mark.parametrize("alias", CLAUDE_CODE_ALIASES)
    def test_an_alias_of_claude_code_with_the_long_window(self, alias: str) -> None:
        name = CLAUDE_CODE_ALIASES[alias]
        assert resolve_claude_model(alias) == resolve_claude_model(f"{alias}[1m]") == (name, CLAUDE_MODELS[name])

    def test_vertex_puts_the_date_behind_an_at_sign(self) -> None:
        assert resolve_claude_model("claude-opus-4-5@20251101") == ("claude-opus-4-5", CLAUDE_MODELS["claude-opus-4-5"])

    @pytest.mark.parametrize("name", ["", "claude-opus-5-preview", "claude-opus-5-20261301-preview", "my-claude-opus-5", "other.claude-opus-5", "claude-opus-5[1m]-x"])
    def test_a_name_with_anything_else_is_another_model(self, name: str) -> None:
        assert resolve_claude_model(name) is None


class TestProv9DefaultModel:
    def test_default_is_a_current_model(self) -> None:
        assert AnthropicProvider(api_key="sk-fake").model == "claude-sonnet-5"  # pragma: allowlist secret -- dummy key
        assert resolve_claude_model("claude-sonnet-5") is not None
