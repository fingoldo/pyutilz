from __future__ import annotations
import logging
from dataclasses import replace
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
            ("claude-mythos-preview", (25.0, 125.0), 128_000, 1_000_000),
            ("claude-3-5-sonnet-20241022", (3.0, 15.0), 8_192, 200_000),
            ("claude-3-sonnet-20240229", (3.0, 15.0), 4_096, 200_000),
        ],
    )
    def test_real_ids_resolve(self, model: str, price: tuple, max_out: int, ctx: int) -> None:
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = model
        assert p._get_pricing() == price
        assert p.max_output_tokens == max_out
        assert p.context_window == ctx

    @pytest.mark.usefixtures("openrouter_lists_nothing")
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
    @pytest.mark.parametrize(
        ("prefix", "factor"),
        [
            ("", 1.0),
            ("anthropic/", 1.0),
            ("anthropic.", 1.0),
            ("global.anthropic.", 1.0),
            ("us.anthropic.", 1.1),
            ("eu.anthropic.", 1.1),
            ("apac.anthropic.", 1.1),
            ("us-gov.anthropic.", 1.2),
        ],
    )
    def test_the_platform_the_place_and_the_window(self, prefix: str, factor: float, suffix: str) -> None:
        """The place has a price of its own, and nothing else depends on it."""
        row = CLAUDE_MODELS["claude-haiku-4-5"]
        for name in ("claude-haiku-4-5-20251001", "claude-haiku-4-5"):
            found = resolve_claude_model(f"{prefix}{name}{suffix}")
            assert found is not None and found[0] == "claude-haiku-4-5"
            assert (found[1].input_per_1m, found[1].output_per_1m) == pytest.approx((1.0 * factor, 5.0 * factor))
            assert replace(found[1], input_per_1m=row.input_per_1m, output_per_1m=row.output_per_1m) == row

    @pytest.mark.parametrize(("place", "factor"), [("eu", 1.0), ("us-gov", 1.2)])
    def test_up_to_4_1_only_the_cloud_of_the_us_government_is_dearer(self, place: str, factor: float) -> None:
        for model in ("claude-opus-4-1", "claude-3-haiku"):
            row, found = CLAUDE_MODELS[model], resolve_claude_model(f"{place}.anthropic.{model}-v1:0")
            assert found is not None
            assert (found[1].input_per_1m, found[1].output_per_1m) == pytest.approx((row.input_per_1m * factor, row.output_per_1m * factor))

    @pytest.mark.parametrize(
        ("name", "key"),
        [
            ("vertex_ai/claude-haiku-4-5@20251001", "claude-haiku-4-5"),
            ("openrouter/anthropic/claude-haiku-4.5", "claude-haiku-4-5"),
            ("bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
            ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
            ("Anthropic/Claude-Opus-5.6 ", "claude-opus-5-6"),
            ("anthropic/claude-4.5-haiku-20251001", "claude-haiku-4-5"),
            ("claude-4-sonnet-20250514", "claude-sonnet-4"),
            ("anthropic/claude-3.5-sonnet", "claude-3-5-sonnet"),
            ("claude-3-5-sonnet-latest", "claude-3-5-sonnet"),
            ("claude-opus-4-0", "claude-opus-4"),
            ("claude-sonnet-4-0", "claude-sonnet-4"),
        ],
    )
    def test_a_gateway_has_names_of_its_own(self, name: str, key: str) -> None:
        found = resolve_claude_model(name)
        assert found is not None and found[0] == key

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
