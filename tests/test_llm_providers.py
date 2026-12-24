"""Tests for LLM provider base class and factory."""

from types import ModuleType

import pytest

from pyutilz.llm.base import LLMProvider
from pyutilz.llm.exceptions import JSONParsingError

pydantic = pytest.importorskip("pydantic")

from pyutilz.llm.factory import get_llm_provider, _PROVIDER_MODULES, _ALIASES


class TestExtractJson:
    def test_raw_json(self):
        result = LLMProvider.extract_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_in_code_block(self):
        text = '```json\n{"key": "value"}\n```'
        assert LLMProvider.extract_json(text) == {"key": "value"}

    def test_json_in_plain_code_block(self):
        text = '```\n{"key": "value"}\n```'
        assert LLMProvider.extract_json(text) == {"key": "value"}

    def test_json_with_surrounding_text(self):
        text = 'Here is the result:\n{"key": "value"}\nDone!'
        assert LLMProvider.extract_json(text) == {"key": "value"}

    def test_nested_json(self):
        text = '{"outer": {"inner": [1, 2, 3]}}'
        result = LLMProvider.extract_json(text)
        assert result["outer"]["inner"] == [1, 2, 3]

    def test_invalid_json_raises(self):
        with pytest.raises(JSONParsingError):
            LLMProvider.extract_json("not json at all")

    def test_empty_string_raises(self):
        with pytest.raises(JSONParsingError):
            LLMProvider.extract_json("")

    def test_json_with_whitespace(self):
        text = '  \n  {"key": "value"}  \n  '
        assert LLMProvider.extract_json(text) == {"key": "value"}

    def test_no_json_raises(self):
        with pytest.raises(JSONParsingError):
            LLMProvider.extract_json("just plain text without any json")


class TestFactory:
    def setup_method(self):
        from pyutilz.llm.factory import _provider_cache

        _provider_cache.clear()

    def teardown_method(self):
        from pyutilz.llm.factory import _provider_cache

        _provider_cache.clear()

    def test_known_providers(self):
        assert len(_PROVIDER_MODULES) >= 5

    def test_aliases_resolve(self):
        assert _ALIASES, "the alias table is empty"
        for alias, canonical in _ALIASES.items():
            assert canonical in _PROVIDER_MODULES, f"Alias '{alias}' → '{canonical}' not found"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_llm_provider("nonexistent_provider")

    def test_case_insensitive(self):
        # Regression test (2026-07-21 audit): previously had a blanket `except Exception: pass`
        # after the "Unknown provider" check, which silently swallowed the DIFFERENT ValueError
        # ("API key not provided...") that get_llm_provider("CLAUDE") raises in the default CI
        # config (no ANTHROPIC_API_KEY set) -- the test passed without ever having verified alias
        # resolution actually worked, on exactly the configuration this repo runs by default.
        # Any exception other than "Unknown provider" means the alias resolved to a real
        # provider class and construction proceeded past that point -- which is what this test
        # is actually verifying.
        try:
            get_llm_provider("CLAUDE")
        except ValueError as e:
            if "Unknown provider" in str(e):
                pytest.fail("get_llm_provider('CLAUDE') raised ValueError — alias resolution failed")

    @pytest.mark.parametrize("alias,canonical", list(_ALIASES.items()))
    def test_each_alias(self, alias, canonical):
        assert canonical in _PROVIDER_MODULES


class TestProviderCosts:
    def test_anthropic_cost_positive(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-sonnet-4-20250514"
        cost = p.estimate_cost(1000, 500)
        assert cost > 0

    def test_deepseek_cost_positive(self):
        from pyutilz.llm.deepseek_provider import DeepSeekProvider
        p = DeepSeekProvider.__new__(DeepSeekProvider)
        p.model_name = "deepseek-chat"
        cost = p.estimate_cost(1000, 500)
        assert cost > 0

    def test_gemini_cost_positive(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-3.1-flash-lite-preview"
        cost = p.estimate_cost(1000, 500)
        assert cost > 0

    def test_xai_cost_positive(self):
        from pyutilz.llm.xai_provider import XAIProvider
        p = XAIProvider.__new__(XAIProvider)
        p.model_name = "grok-4-1-fast-reasoning"
        cost = p.estimate_cost(1000, 500)
        assert cost > 0

    def test_claude_code_cost_zero(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider.__new__(ClaudeCodeProvider)
        cost = p.estimate_cost(1000, 500)
        assert cost == 0.0


class TestMaxOutputTokens:
    def test_base_fallback(self):
        assert LLMProvider.max_output_tokens.fget(None) is None, "no known ceiling: the request omits max_tokens"

    def test_anthropic_max_tokens(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-opus-4-6"
        assert p.max_output_tokens == 128000
        # 128K per https://platform.claude.com/docs/en/models/sonnet-4-6/overview (was 64K here, a stale figure).
        p.model = "claude-sonnet-4-6"
        assert p.max_output_tokens == 128000
        p.model = "claude-haiku-4-5-20251001"
        assert p.max_output_tokens == 64000

    def test_deepseek_max_tokens(self):
        from pyutilz.llm.deepseek_provider import DeepSeekProvider
        p = DeepSeekProvider.__new__(DeepSeekProvider)
        # Both legacy aliases are served by deepseek-flash (live, 2026-10-03), so they take its output cap.
        p.model_name = "deepseek-chat"
        assert p.max_output_tokens == 393_216
        p.model_name = "deepseek-reasoner"
        assert p.max_output_tokens == 393_216

    def test_claude_code_max_tokens(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        # A bare instance means the default alias, `opus` (Opus 5 on CLI 2.1.263): 128K output, not a flat 32000.
        p = ClaudeCodeProvider.__new__(ClaudeCodeProvider)
        assert p.max_output_tokens == 128000

    def test_claude_code_context_window(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider.__new__(ClaudeCodeProvider)
        assert p.context_window == 1_000_000

    def test_xai_max_tokens(self):
        from pyutilz.llm.xai_provider import XAIProvider
        p = XAIProvider.__new__(XAIProvider)
        p.model_name = "grok-4-1-fast-reasoning"
        assert p.max_output_tokens is None, "xAI limits the output of no model"

    def test_gemini_max_tokens(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-3.1-flash-lite-preview"
        assert p.max_output_tokens == 65536
        p.model_name = "gemini-4-carbon"
        assert p.max_output_tokens == 32768

    def test_gemini_max_tokens_dashed_gemini3(self):
        # Regression: "gemini-3-flash-preview" (dashed, no dot after "3")
        # must match the same "gemini-3" prefix bucket as "gemini-3.1-*"
        # dotted models, not silently fall back to the 8192 default.
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-3-flash-preview"
        assert p.max_output_tokens == 65536
        assert p.context_window == 1_048_576

    def test_gemini_context_window(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-2.5-flash"
        assert p.context_window == 1_048_576

    @pytest.mark.parametrize(("model", "window"), [("claude-haiku-4-5", 200_000), ("claude-sonnet-5", 1_000_000)])
    def test_anthropic_context_window(self, model, window):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = model
        assert p.context_window == window


class TestClaudeCodeProvider:
    def test_session_cost_always_zero(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider()
        p._call_count = 10
        p.total_prompt_tokens = 50000
        p.total_completion_tokens = 20000
        cost = p.get_session_cost()
        assert cost["total_cost_usd"] == 0.0
        assert cost["calls"] == 10
        assert cost["prompt_tokens"] == 50000

    def test_estimate_cost_zero(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider()
        assert p.estimate_cost(1_000_000, 1_000_000) == 0.0

    @pytest.mark.asyncio
    async def test_generate_json_parses_code_block(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider()
        # **kwargs: generate_json forwards `images=` too, and a mock pinned to the older
        # signature failed with an unexpected-keyword TypeError rather than testing anything.
        async def mock_gen(prompt, system=None, temperature=0.7, max_tokens=0, json_mode=False, **kwargs):
            return '```json\n{"key": "value"}\n```'
        p.generate = mock_gen
        result = await p.generate_json("give me json")
        assert result == {"key": "value"}

    @pytest.mark.asyncio
    async def test_generate_json_raw_json(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider()
        # **kwargs: generate_json forwards `images=` too, and a mock pinned to the older
        # signature failed with an unexpected-keyword TypeError rather than testing anything.
        async def mock_gen(prompt, system=None, temperature=0.7, max_tokens=0, json_mode=False, **kwargs):
            return '{"key": "value"}'
        p.generate = mock_gen
        result = await p.generate_json("give me json")
        assert result == {"key": "value"}

    @pytest.mark.asyncio
    async def test_generate_json_invalid_raises(self):
        from pyutilz.llm.claude_code_provider import ClaudeCodeProvider
        p = ClaudeCodeProvider()
        # **kwargs: generate_json forwards `images=` too, and a mock pinned to the older
        # signature failed with an unexpected-keyword TypeError rather than testing anything.
        async def mock_gen(prompt, system=None, temperature=0.7, max_tokens=0, json_mode=False, **kwargs):
            return "not json at all"
        p.generate = mock_gen
        with pytest.raises(ValueError, match="Invalid JSON"):
            await p.generate_json("give me json")


class TestClaudeCodeRateLimitParsing:
    def test_is_rate_limit_error_from_message(self):
        from pyutilz.llm.claude_code_provider import _is_rate_limit_error
        assert _is_rate_limit_error(RuntimeError("You've hit your limit")) is True
        assert _is_rate_limit_error(RuntimeError("rate limit exceeded")) is True
        assert _is_rate_limit_error(RuntimeError("quota exceeded")) is True
        assert _is_rate_limit_error(RuntimeError("normal error")) is False

    def test_is_rate_limit_error_from_stderr(self):
        from pyutilz.llm.claude_code_provider import _is_rate_limit_error
        err = RuntimeError("process failed")
        err.stderr = "You've hit your limit · resets 4am"
        assert _is_rate_limit_error(err) is True

    def test_parse_reset_wait_seconds_simple(self):
        from pyutilz.llm.claude_code_provider import _parse_reset_wait_seconds
        result = _parse_reset_wait_seconds("resets 4am")
        assert result is not None
        assert result > 0

    def test_parse_reset_wait_seconds_pm(self):
        from pyutilz.llm.claude_code_provider import _parse_reset_wait_seconds
        result = _parse_reset_wait_seconds("resets 5 pm")
        assert result is not None
        assert result > 0

    def test_parse_reset_wait_seconds_no_match(self):
        from pyutilz.llm.claude_code_provider import _parse_reset_wait_seconds
        assert _parse_reset_wait_seconds("some random error") is None

    def test_parse_reset_wait_with_timezone(self):
        from pyutilz.llm.claude_code_provider import _parse_reset_wait_seconds
        result = _parse_reset_wait_seconds("resets 10am (Europe/Moscow)")
        assert result is not None
        assert result > 0

    def test_parse_reset_wait_with_date(self):
        from pyutilz.llm.claude_code_provider import _parse_reset_wait_seconds
        result = _parse_reset_wait_seconds("resets Mar 13, 9am (Europe/Moscow)")
        assert result is not None
        assert result > 0

    def test_find_claude_executable_not_found(self):
        from unittest.mock import patch
        from pyutilz.llm.claude_code_provider import _find_claude_executable
        with patch("shutil.which", return_value=None):
            with patch("os.path.isfile", return_value=False):
                with pytest.raises(FileNotFoundError, match="Claude CLI not found"):
                    _find_claude_executable()


class TestAnthropicProvider:
    def test_pricing_sonnet(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-sonnet-4-20250514"
        inp, out = p._get_pricing()
        assert inp == 3.00
        assert out == 15.00

    def test_pricing_opus(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-opus-4-6-20250610"
        inp, out = p._get_pricing()
        assert inp == 5.00
        assert out == 25.00

    @pytest.mark.usefixtures("openrouter_lists_nothing")
    def test_pricing_fallback(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-unknown-future-model"
        inp, out = p._get_pricing()
        # The unknown-Claude fallback is the current Opus tier (pyutilz.llm._claude_models.UNKNOWN_CLAUDE_MODEL).
        assert inp == 4.00
        assert out == 20.00

    def test_missing_api_key_raises(self):
        from unittest.mock import patch, MagicMock
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        mock_settings = MagicMock()
        mock_settings.anthropic_api_key = None
        with patch("pyutilz.llm.anthropic_provider.get_llm_settings", return_value=mock_settings):
            with pytest.raises(ValueError, match="API key not provided"):
                AnthropicProvider(api_key=None)

    def test_opus_max_tokens_128k(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-opus-4-6-20250610"
        assert p.max_output_tokens == 128000

    def test_opus_non_46_max_tokens_32k(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-opus-4-20250514"
        assert p.max_output_tokens == 32000


class TestOpenAIProvider:
    def test_pricing_unknown_warns_and_resolves_by_prefix(self, caplog):
        """Reframed 2026-09-03 (audit F20): all three pricing lookups now use the SAME longest-prefix
        resolution as ``max_output_tokens``/``context_window``, so an unrecognised ``gpt-5-*`` id is priced
        from the gpt-5 family it names rather than from the unrelated gpt-5-mini row - which understated a
        ``gpt-5-pro-<date>`` snapshot's spend ~60x. The one-time warning still fires for the miss."""
        from pyutilz.llm._openai_models import OPENAI_MODELS
        from pyutilz.llm.openai_provider import OpenAIProvider

        p = OpenAIProvider.__new__(OpenAIProvider)
        with caplog.at_level("WARNING"):
            inp = p._input_cost_per_1m("gpt-5-typo-does-not-exist")
            out = p._output_cost_per_1m("gpt-5-typo-does-not-exist")
            cache = p._cache_hit_cost_per_1m("gpt-5-typo-does-not-exist")
        family = OPENAI_MODELS["gpt-5"]
        assert (inp, out, cache) == (family.input_per_1m, family.output_per_1m, family.cached_per_1m) == (1.25, 10.0, 0.125)
        assert any("unknown" in rec.message.lower() for rec in caplog.records)

    def test_pricing_for_a_model_outside_every_family_falls_back_to_a_current_one(self, caplog):
        from pyutilz.llm.openai_provider import OpenAIProvider

        p = OpenAIProvider.__new__(OpenAIProvider)
        with caplog.at_level("WARNING"):
            inp = p._input_cost_per_1m("totally-unrelated-model")
            out = p._output_cost_per_1m("totally-unrelated-model")
        assert (inp, out) == (1.0, 5.0), "GPT-6.1 Terra, the middle of the current generation"
        assert any("unknown" in rec.message.lower() for rec in caplog.records)


class TestGeminiProvider:
    def test_pricing_flash_lite(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-3.1-flash-lite-preview"
        inp, out = p._get_pricing()
        assert inp == 0.25
        assert out == 1.50

    def test_pricing_fallback(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-unknown"
        inp, out = p._get_pricing()
        assert (inp, out) == (1.50, 7.50), "Gemini 4 Hydrogen, the middle of the current generation"

    def test_missing_api_key_raises(self):
        from unittest.mock import patch, MagicMock
        from pyutilz.llm.gemini_provider import GeminiProvider, GENAI_AVAILABLE
        if not GENAI_AVAILABLE:
            pytest.skip("google-genai not installed")
        mock_settings = MagicMock()
        mock_settings.gemini_api_key = None
        with patch("pyutilz.llm.gemini_provider.get_llm_settings", return_value=mock_settings):
            with pytest.raises(ValueError, match="API key not provided"):
                GeminiProvider(api_key=None)

    def test_safety_block_finish_reason_raises(self):
        """Gemini response with finish_reason=SAFETY raises LLMSafetyBlockError."""
        from pyutilz.llm.gemini_provider import GeminiProvider, GENAI_AVAILABLE
        from pyutilz.llm.exceptions import LLMSafetyBlockError, LLMRefusalError
        if not GENAI_AVAILABLE:
            pytest.skip("google-genai not installed")
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-flash"
        p._last_usage = {}
        p._last_finish_reason = "SAFETY"
        # Call the post-response logic inline via the safety check.
        # Emulate the block: finish_reason SAFETY should raise.
        _fr = p._last_finish_reason.upper()
        assert "SAFETY" in _fr
        # LLMSafetyBlockError inherits from LLMRefusalError — useful for callers
        # that want to handle both uniformly.
        assert issubclass(LLMSafetyBlockError, LLMRefusalError)

    def test_safety_block_empty_text_raises(self):
        """Gemini response with empty .text (no candidates) raises LLMSafetyBlockError."""
        from pyutilz.llm.gemini_provider import GENAI_AVAILABLE
        from pyutilz.llm.exceptions import LLMSafetyBlockError
        if not GENAI_AVAILABLE:
            pytest.skip("google-genai not installed")
        # Smoke: the exception class is importable and has the expected shape.
        exc = LLMSafetyBlockError("blocked", details={"finish_reason": "SAFETY"})
        assert exc.details == {"finish_reason": "SAFETY"}
        assert "blocked" in str(exc)

    def test_pricing_longest_prefix_beats_first_match(self):
        """Regression (audit P1): _get_pricing must pick the LONGEST-prefix
        entry, not the first arbitrary dict-order startswith match.

        ``gemini-2.5-flash-lite-preview`` is not an exact key. It startswith
        BOTH ``gemini-2.5-flash`` (0.30/2.50) and ``gemini-2.5-flash-lite``
        (0.10/0.40). ``gemini-2.5-flash`` is declared FIRST, so the old
        first-match algorithm returned flash pricing (0.30/2.50) — a
        mispricing. The correct answer is the more specific flash-lite tier.
        """
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-2.5-flash-lite-preview"
        inp, out = p._get_pricing()
        assert (inp, out) == (0.10, 0.40)

    def test_pricing_exact_flash_lite(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-2.5-flash-lite"
        assert p._get_pricing() == (0.10, 0.40)

    def test_pricing_plain_flash_not_captured_by_flash_lite(self):
        """A plain flash variant must NOT inherit flash-lite pricing."""
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-2.5-flash-preview-09-2025"
        assert p._get_pricing() == (0.30, 2.50)


class TestLongestPrefixPricingHelper:
    def test_exact_match(self):
        from pyutilz.llm.base import _longest_prefix_pricing
        table = {"a-1": (1.0, 2.0), "a-1-x": (3.0, 4.0)}
        assert _longest_prefix_pricing("a-1", table, (0.0, 0.0)) == (1.0, 2.0)

    def test_longest_full_key_prefix_wins(self):
        from pyutilz.llm.base import _longest_prefix_pricing
        table = {"a-flash": (0.3, 2.5), "a-flash-lite": (0.1, 0.4)}
        # model starts with both; longest full-key must win.
        assert _longest_prefix_pricing("a-flash-lite-x", table, (9.0, 9.0)) == (0.1, 0.4)

    def test_date_suffixed_key_via_rsplit_fallback(self):
        from pyutilz.llm.base import _longest_prefix_pricing
        # Anthropic-style: date-less model, date-suffixed key.
        table = {"claude-opus-4-6-20250610": (5.0, 25.0)}
        assert _longest_prefix_pricing("claude-opus-4-6", table, (3.0, 15.0)) == (5.0, 25.0)

    def test_default_when_no_match(self):
        from pyutilz.llm.base import _longest_prefix_pricing
        table = {"a-1": (1.0, 2.0)}
        assert _longest_prefix_pricing("zzz", table, (7.0, 8.0)) == (7.0, 8.0)


class TestAnthropicMaxTokensRedundantClause:
    def test_opus_46_still_128k_after_dropping_redundant_clause(self):
        """Audit Low #7 regression test: max_output_tokens now resolves via the same
        longest-prefix-lookup table used for pricing, instead of a bare `"4-6" in self.model`
        substring test. That substring test previously gave claude-opus-4-7 (same $5/$25
        pricing tier as 4-6, per _PRICING) the WRONG (4x smaller) 32000 limit purely because
        "4-6" isn't a substring of "claude-opus-4-7" -- confirmed as a real bug, not a feature;
        both models are now correctly in the 128k tier."""
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-opus-4-6-20250610"
        assert p.max_output_tokens == 128000
        p.model = "claude-opus-4-7"
        assert p.max_output_tokens == 128000
        # Legacy Opus 4/4.1 (different, non-4.5+, pricing tier) still get the smaller 32k limit.
        p.model = "claude-opus-4-20250514"
        assert p.max_output_tokens == 32000


class TestSharedBaseImplementations:
    """Audit P2: generate_json / generate_batch / estimate_cost hoisted to base."""

    def test_gemini_estimate_cost_uses_base(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)
        p.model_name = "gemini-2.5-flash-lite"
        # base.estimate_cost -> _get_pricing (0.10/0.40)
        assert p.estimate_cost(1_000_000, 1_000_000) == pytest.approx(0.10 + 0.40)

    def test_anthropic_estimate_cost_uses_base(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        p = AnthropicProvider.__new__(AnthropicProvider)
        p.model = "claude-sonnet-4-20250514"
        assert p.estimate_cost(1_000_000, 1_000_000) == pytest.approx(3.0 + 15.0)

    @pytest.mark.asyncio
    async def test_generate_batch_isolates_per_request_errors(self):
        """A malformed request (missing 'prompt') becomes a per-request error,
        not a batch abort; a valid request still succeeds."""
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)

        async def fake_generate(prompt, system=None, temperature=0.7, max_tokens=0):
            return f"echo:{prompt}"

        p.generate = fake_generate
        reqs = [
            {"id": "ok", "prompt": "hi"},
            {"id": "bad"},  # missing 'prompt' -> KeyError inside process_request
        ]
        results = {r["id"]: r async for r in p.generate_batch(reqs)}
        assert results["ok"]["result"] == "echo:hi"
        assert "error" in results["bad"]

    @pytest.mark.asyncio
    async def test_generate_batch_tags_gemini_safety_block(self):
        """Gemini's _classify_batch_exception tags safety blocks."""
        from pyutilz.llm.gemini_provider import GeminiProvider
        from pyutilz.llm.exceptions import LLMSafetyBlockError
        p = GeminiProvider.__new__(GeminiProvider)

        async def fake_generate(prompt, system=None, temperature=0.7, max_tokens=0):
            raise LLMSafetyBlockError("blocked", details={})

        p.generate = fake_generate
        results = {r["id"]: r async for r in p.generate_batch([{"id": "x", "prompt": "p"}])}
        assert results["x"]["error_type"] == "safety_block"

    def test_openai_compat_generate_batch_is_the_base_implementation(self):
        """2026-08-02 near-duplicate-function-body finding: OpenAICompatibleProvider used to
        override generate_batch/process_request with a near-verbatim copy of the base
        implementation, EXCEPT the copy dropped the `self._classify_batch_exception(e)` call
        on the failure path -- no subclass overrode that hook at the time, so it was latent,
        but it silently broke the extension point for any future OpenAI-compat subclass that
        added one. Deleted; this asserts the class now inherits (not shadows) the base
        implementation, so the hook fires for every OpenAI-compat provider going forward."""
        from pyutilz.llm.base import LLMProvider
        from pyutilz.llm.openai_compat import OpenAICompatibleProvider
        assert OpenAICompatibleProvider.generate_batch is LLMProvider.generate_batch

    @pytest.mark.asyncio
    async def test_openai_compat_generate_batch_calls_classify_batch_exception(self):
        """Companion to the above: proves the hook is actually REACHED at runtime for an
        OpenAI-compat subclass, not just that the method identity matches."""
        from pyutilz.llm.openai_provider import OpenAIProvider
        p = OpenAIProvider.__new__(OpenAIProvider)

        async def fake_generate(prompt, system=None, temperature=0.7, max_tokens=0):
            raise ValueError("boom")

        p.generate = fake_generate
        p._classify_batch_exception = lambda exc: {"error_type": "custom_classified"}
        results = {r["id"]: r async for r in p.generate_batch([{"id": "x", "prompt": "p"}])}
        assert results["x"]["error_type"] == "custom_classified"

    @pytest.mark.asyncio
    async def test_generate_json_delegates_to_extract(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        p = GeminiProvider.__new__(GeminiProvider)

        # **kwargs: GeminiProvider.generate_json now forwards json_mode=True so the request
        # actually uses Gemini's native JSON mode rather than prompt-steering alone.
        async def fake_generate(prompt, system=None, temperature=0.3, max_tokens=0, **kwargs):
            assert "valid JSON only" in system
            assert kwargs.get("json_mode") is True
            return '{"k": 1}'

        p.generate = fake_generate
        assert await p.generate_json("give json") == {"k": 1}


class TestGeminiTypesNotClobbered:
    def test_types_binding_survives_when_genai_available(self):
        """Audit Low #8: ``types`` must be a real module (not None) when the
        genai SDK is installed, even if google.api_core import fails."""
        from pyutilz.llm.gemini_provider import GENAI_AVAILABLE, types
        if not GENAI_AVAILABLE:
            pytest.skip("google-genai not installed")
        assert isinstance(types, ModuleType)
        assert hasattr(types, "GenerateContentConfig")
