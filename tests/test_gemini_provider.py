"""Behavioral coverage for pyutilz.llm.gemini_provider (previously untested -- no test file existed
for this module at all, unlike every sibling provider in llm/)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import pyutilz.llm.gemini_provider as gemini_provider_module
from pyutilz.llm.exceptions import LLMSafetyBlockError, LLMTruncationError
from pyutilz.llm.gemini_provider import GeminiProvider, _is_retryable_genai_error


@pytest.fixture(autouse=True)
def _ensure_genai_types_available():
    """``types`` (``from google.genai import types``) is a module-level global set to None when
    GENAI_AVAILABLE is False -- e.g. on any CI leg without the real google-genai package
    installed. ``generate()`` calls ``types.GenerateContentConfig(...)`` unconditionally, so
    every test exercising it needs a real (or mocked) ``types`` regardless of whether the actual
    optional dependency is present. Individual tests that patch ``types`` themselves for a
    stricter assertion (e.g. checking constructor kwargs) simply nest their own patch inside
    this one -- harmless, not a conflict."""
    # GENAI_AVAILABLE is forced True for every test in this module: the constructor refuses to run without it, and
    # google-genai is not installed on Python 3.8 (its marker is >=3.10), so classes that build a provider directly
    # (not through _make_provider) would otherwise fail there. A test that needs the unavailable path patches it False itself.
    with patch("pyutilz.llm.gemini_provider.GENAI_AVAILABLE", True):
        # genai (the client) is None on 3.8 as well: the constructor calls genai.Client(...) and types.HttpOptions(...).
        with patch.multiple(
            "pyutilz.llm.gemini_provider",
            genai=gemini_provider_module.genai if gemini_provider_module.genai is not None else MagicMock(),
            types=gemini_provider_module.types if gemini_provider_module.types is not None else MagicMock(),
        ):
            yield


def _make_provider(**overrides):
    # GENAI_AVAILABLE is a module-level flag set once at import time from whether the real
    # google-genai package was importable -- False on any CI leg where it's not installed
    # (e.g. an unsupported Python version). Patched True here so these tests exercise
    # GeminiProvider's own logic via a mocked `genai` client regardless of whether the real
    # optional dependency is present in this environment.
    mock_settings = MagicMock()
    mock_settings.gemini_api_key = None
    with patch("pyutilz.llm.gemini_provider.get_llm_settings", return_value=mock_settings), patch("pyutilz.llm.gemini_provider.GENAI_AVAILABLE", True), patch(
        "pyutilz.llm.gemini_provider.genai"
    ) as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        p = GeminiProvider(api_key="test-key", **overrides)  # pragma: allowlist secret -- test placeholder, not a real credential
    return p


class TestInitAndConfig:
    def test_missing_api_key_raises(self):
        mock_settings = MagicMock()
        mock_settings.gemini_api_key = None
        with patch("pyutilz.llm.gemini_provider.get_llm_settings", return_value=mock_settings), patch("pyutilz.llm.gemini_provider.GENAI_AVAILABLE", True):
            with pytest.raises(ValueError, match="API key not provided"):
                GeminiProvider(api_key=None)

    def test_raises_when_genai_unavailable(self):
        with patch("pyutilz.llm.gemini_provider.GENAI_AVAILABLE", False):
            with pytest.raises(ImportError, match="google-genai package not installed"):
                GeminiProvider(api_key="test-key")  # pragma: allowlist secret -- test placeholder, not a real credential

    def test_default_model_and_candidate_count(self):
        p = _make_provider()
        assert p.model_name == "gemini-3.5-flash-lite"
        assert p._candidate_count == 1

    def test_candidate_count_clamped_to_at_least_one(self):
        p = _make_provider(candidate_count=0)
        assert p._candidate_count == 1

    def test_supports_json_mode_true(self):
        assert _make_provider().supports_json_mode() is True


class TestContextAndOutputLimits:
    def test_context_window_gemini_2_5(self):
        p = _make_provider(model="gemini-2.5-flash")
        assert p.context_window == 1_048_576

    def test_max_output_tokens_of_carbon(self):
        p = _make_provider(model="gemini-4-carbon")
        assert p.max_output_tokens == 32768, "what Google gives a request that is not streamed"

    def test_max_output_tokens_gemini_3(self):
        p = _make_provider(model="gemini-3-flash-preview")
        assert p.max_output_tokens == 65536

    def test_max_output_tokens_unknown_model_falls_back(self):
        p = _make_provider(model="some-future-model")
        assert p.max_output_tokens is None, "an unlisted model has no known ceiling: max_tokens is omitted"


class TestIsRetryableGenaiError:
    def test_connection_style_errors_not_classified_here(self):
        assert _is_retryable_genai_error(ConnectionError("x")) is False

    def test_server_error_retryable(self):
        errors = pytest.importorskip("google.genai.errors")

        err = errors.ServerError.__new__(errors.ServerError)
        err.code = 503
        assert _is_retryable_genai_error(err) is True

    def test_client_error_429_retryable(self):
        errors = pytest.importorskip("google.genai.errors")

        err = errors.ClientError.__new__(errors.ClientError)
        err.code = 429
        assert _is_retryable_genai_error(err) is True

    def test_client_error_400_not_retryable(self):
        errors = pytest.importorskip("google.genai.errors")

        err = errors.ClientError.__new__(errors.ClientError)
        err.code = 400
        assert _is_retryable_genai_error(err) is False


class TestGenerate:
    def _response(self, text="hello", finish_reason="STOP", usage=None, candidates=True):
        cand = SimpleNamespace(
            finish_reason=finish_reason,
            safety_ratings=[],
            grounding_metadata=None,
            citation_metadata=None,
            content=SimpleNamespace(parts=[]),
        )
        return SimpleNamespace(
            candidates=[cand] if candidates else [],
            usage_metadata=usage,
            text=text,
        )

    @pytest.mark.asyncio
    async def test_successful_generate_returns_text(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response(text="hi there"))
        out = await p.generate("prompt")
        assert out == "hi there"

    @pytest.mark.asyncio
    async def test_usage_metadata_captured(self):
        p = _make_provider()
        p.client = MagicMock()
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2, cached_content_token_count=3)
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response(usage=usage))
        await p.generate("prompt")
        assert p._last_usage["input_tokens"] == 10
        assert p._last_usage["output_tokens"] == 5
        assert p._last_usage["reasoning_tokens"] == 2
        assert p.last_cached_content_tokens == 3
        assert p.total_cached_content_tokens == 3

    @pytest.mark.asyncio
    async def test_safety_block_finish_reason_raises(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response(finish_reason="SAFETY"))
        with pytest.raises(LLMSafetyBlockError, match="blocked"):
            await p.generate("prompt")

    @pytest.mark.asyncio
    async def test_no_candidates_sets_unknown_finish_reason_then_empty_text_blocks(self):
        p = _make_provider()
        p.client = MagicMock()
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=None, thoughts_token_count=None, cached_content_token_count=None)
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response(text="", usage=usage, candidates=False))
        with pytest.raises(LLMSafetyBlockError):
            await p.generate("prompt")
        assert p._last_finish_reason == "unknown"

    @pytest.mark.asyncio
    async def test_accessing_text_raises_becomes_safety_block(self):
        p = _make_provider()
        p.client = MagicMock()
        resp = MagicMock()
        resp.candidates = [SimpleNamespace(finish_reason="STOP", safety_ratings=[], grounding_metadata=None, citation_metadata=None, content=SimpleNamespace(parts=[]))]
        resp.usage_metadata = None
        type(resp).text = property(lambda self: (_ for _ in ()).throw(ValueError("blocked")))
        p.client.aio.models.generate_content = AsyncMock(return_value=resp)
        with pytest.raises(LLMSafetyBlockError, match="no text"):
            await p.generate("prompt")

    @pytest.mark.asyncio
    async def test_empty_text_raises_safety_block(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response(text=""))
        with pytest.raises(LLMSafetyBlockError, match="empty text"):
            await p.generate("prompt")

    @pytest.mark.asyncio
    async def test_max_tokens_finish_reason_raises_truncation(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response(finish_reason="MAX_TOKENS"))
        with pytest.raises(LLMTruncationError):
            await p.generate("prompt")

    @pytest.mark.asyncio
    async def test_candidate_count_over_one_added_to_config(self):
        p = _make_provider(candidate_count=3)
        p.client = MagicMock()
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response())
        with patch("pyutilz.llm.gemini_provider.types") as mock_types:
            mock_types.GenerateContentConfig = MagicMock()
            await p.generate("prompt")
            _, kwargs = mock_types.GenerateContentConfig.call_args
            assert kwargs["candidate_count"] == 3

    @pytest.mark.asyncio
    async def test_cached_content_added_to_config(self):
        p = _make_provider(cached_content="cachedContents/abc")
        p.client = MagicMock()
        p.client.aio.models.generate_content = AsyncMock(return_value=self._response())
        with patch("pyutilz.llm.gemini_provider.types") as mock_types:
            mock_types.GenerateContentConfig = MagicMock()
            await p.generate("prompt")
            _, kwargs = mock_types.GenerateContentConfig.call_args
            assert kwargs["cached_content"] == "cachedContents/abc"


class TestCaptureCandidateMetadata:
    def test_extracts_safety_ratings_and_function_calls(self):
        p = _make_provider()
        rating = SimpleNamespace(category="HARASSMENT", probability="LOW", blocked=False)
        fc = SimpleNamespace(name="lookup", args={"q": "x"})
        part = SimpleNamespace(function_call=fc)
        cand = SimpleNamespace(
            safety_ratings=[rating],
            grounding_metadata="grounding",
            citation_metadata="citation",
            content=SimpleNamespace(parts=[part]),
        )
        response = SimpleNamespace(candidates=[cand])
        p._capture_candidate_metadata(response)
        assert p.last_safety_ratings == [{"category": "HARASSMENT", "probability": "LOW", "blocked": False}]
        assert p.last_grounding_metadata == "grounding"
        assert p.last_citation_metadata == "citation"
        assert p.last_function_calls == [{"name": "lookup", "args": {"q": "x"}}]

    def test_no_candidates_resets_metadata(self):
        p = _make_provider()
        p.last_safety_ratings = ["stale"]
        response = SimpleNamespace(candidates=[])
        p._capture_candidate_metadata(response)
        assert p.last_safety_ratings == []
        assert p.last_grounding_metadata is None

    def test_capture_failure_is_swallowed_and_preserves_previous_snapshot(self):
        p = _make_provider()
        p.last_safety_ratings = ["kept"]
        broken_response = MagicMock()
        broken_response.candidates = property(lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
        p._capture_candidate_metadata(broken_response)
        assert p.last_safety_ratings == ["kept"]


class TestClassifyBatchException:
    def test_safety_block_tagged(self):
        p = _make_provider()
        out = p._classify_batch_exception(LLMSafetyBlockError("blocked"))
        assert out == {"error_type": "safety_block"}

    def test_other_exception_returns_none(self):
        p = _make_provider()
        assert p._classify_batch_exception(ValueError("x")) is None


@pytest.mark.usefixtures("every_byte_is_a_token")
class TestCountTokens:
    @pytest.mark.asyncio
    async def test_uses_gemini_api(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.count_tokens = AsyncMock(return_value=SimpleNamespace(total_tokens=42))
        assert await p.count_tokens("hello") == 42

    @pytest.mark.asyncio
    async def test_falls_back_to_tiktoken_on_none_total(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.count_tokens = AsyncMock(return_value=SimpleNamespace(total_tokens=None))
        out = await p.count_tokens("hello world")
        assert isinstance(out, int)
        assert out > 0

    @pytest.mark.asyncio
    async def test_falls_back_to_tiktoken_on_api_failure(self):
        p = _make_provider()
        p.client = MagicMock()
        p.client.aio.models.count_tokens = AsyncMock(side_effect=RuntimeError("down"))
        out = await p.count_tokens("hello")
        assert isinstance(out, int)
        assert out > 0


class TestUnsupportedEndpoints:
    @pytest.mark.asyncio
    async def test_get_account_credits_raises(self):
        p = _make_provider()
        with pytest.raises(NotImplementedError, match="GCP"):
            await p.get_account_credits()

    @pytest.mark.asyncio
    async def test_check_account_limits_raises(self):
        p = _make_provider()
        with pytest.raises(NotImplementedError, match="GCP"):
            await p.check_account_limits()

    @pytest.mark.asyncio
    async def test_close_closes_both_halves_of_the_sdk_client(self):
        p = _make_provider()
        sdk_client = p.client
        sdk_client.aio.aclose = AsyncMock()
        assert await p._close() is None
        sdk_client.close.assert_called_once_with()
        sdk_client.aio.aclose.assert_awaited_once_with()


def test_missing_api_key_error_names_pass_api_key_fallback():
    mock_settings = MagicMock()
    mock_settings.gemini_api_key = None
    with patch("pyutilz.llm.gemini_provider.get_llm_settings", return_value=mock_settings), patch("pyutilz.llm.gemini_provider.GENAI_AVAILABLE", True):
        with pytest.raises(ValueError, match=r"pass api_key="):
            GeminiProvider(api_key=None)


class TestGeminiRetryPredicateAndSafetyReasons:
    """The zero-quota pattern is a whole word, the retry predicate retries server errors and an ordinary 429 only, and the
    policy-withheld finish reasons are exact (gemini_provider 35-77). Uses the real google-genai error classes."""

    def test_genai_is_available_when_the_package_is_installed(self):
        pytest.importorskip("google.genai")
        from pyutilz.llm import gemini_provider as gp

        assert gp.GENAI_AVAILABLE is True

    def test_the_zero_quota_pattern_matches_a_whole_limit_zero_only(self):
        from pyutilz.llm import gemini_provider as gp

        assert gp._ZERO_QUOTA.search("quota limit: 0") is not None
        assert gp._ZERO_QUOTA.search("xlimit: 0") is None
        assert gp._ZERO_QUOTA.search("limit: 05") is None
        assert gp._ZERO_QUOTA.search("limit: 0.5") is None

    def test_a_server_error_is_retryable_and_a_zero_quota_429_is_not(self):
        pytest.importorskip("google.genai")
        from google.genai.errors import ClientError, ServerError
        from pyutilz.llm import gemini_provider as gp

        assert gp._is_retryable_genai_error(ServerError(503, {"error": {"message": "down"}})) is True
        assert gp._is_retryable_genai_error(ClientError(429, {"error": {"message": "quota exceeded, limit: 0"}})) is False

    def test_an_ordinary_429_is_retryable_and_other_client_errors_are_not(self):
        pytest.importorskip("google.genai")
        from google.genai.errors import ClientError
        from pyutilz.llm import gemini_provider as gp

        assert gp._is_retryable_genai_error(ClientError(429, {"error": {"message": "slow down"}})) is True
        assert gp._is_retryable_genai_error(ClientError(400, {"error": {"message": "bad request"}})) is False
        assert gp._is_retryable_genai_error(ValueError("not genai")) is False

    def test_the_policy_withheld_finish_reasons_are_exact(self):
        from pyutilz.llm import gemini_provider as gp

        assert gp._BLOCKING_FINISH_REASONS == ("SAFETY", "BLOCK", "PROHIBITED_CONTENT", "RECITATION", "SPII")


class TestFreshGeminiProviderDefaults:
    """A new Gemini provider starts with zero per-call and session accounting, empty per-call collections, the documented
    per-call usage keys and the default model and concurrency (gemini_provider 160-213)."""

    def _provider(self):
        from pyutilz.llm import gemini_provider as gp

        return gp.GeminiProvider(api_key="test-key")  # pragma: allowlist secret

    def test_the_per_call_usage_has_its_three_keys_at_zero(self):
        assert self._provider()._last_usage == {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

    def test_the_per_call_scalars_and_collections_start_empty(self):
        provider = self._provider()
        assert provider._last_finish_reason is None
        assert provider.last_cached_content_tokens == 0
        assert provider.last_safety_ratings == []
        assert provider.last_function_calls == []
        assert provider.last_all_candidates == []
        assert provider.last_grounding_metadata is None
        assert provider.last_citation_metadata is None

    def test_the_session_totals_start_at_zero(self):
        provider = self._provider()
        assert (provider._call_count, provider.total_prompt_tokens, provider.total_completion_tokens) == (0, 0, 0)
        assert (provider.total_reasoning_tokens, provider.total_cached_content_tokens) == (0, 0)
        assert provider._long_context_surcharge_usd == 0.0
        assert provider._long_context_calls == 0

    def test_the_default_model_and_concurrency_are_pinned(self):
        import inspect

        from pyutilz.llm import gemini_provider as gp

        params = inspect.signature(gp.GeminiProvider.__init__).parameters
        assert params["model"].default == "gemini-3.5-flash-lite"
        assert params["max_concurrent"].default == 10


class _GeminiWarnLog:
    def __init__(self):
        self.calls: list = []

    def warning(self, fmt, *args, **kwargs):
        self.calls.append((fmt, args))


class TestGeminiLimitsAndUnknownPricing:
    """The window and the output limit come from the row of the model or of the nearest one, and an unknown model's price warns once with its exact text."""

    def _provider(self, model):
        from pyutilz.llm import gemini_provider as gp

        return gp.GeminiProvider(api_key="test-key", model=model)  # pragma: allowlist secret

    @pytest.mark.parametrize(
        "model, window, output",
        [
            ("gemini-2.5-flash", 1_048_576, 65_536),
            ("gemini-3.1-flash-lite-preview", 1_048_576, 65_536),
            ("gemini-4-carbon", 1_048_576, 32_768),
            # An alias of Google's, and a size that the table knows in an older version.
            ("gemini-flash-latest", 1_048_576, 65_536),
            ("gemini-5-flash", 1_048_576, 65_536),
            # Like none in the table: no limit of the output is known, and a call without max_tokens sends none.
            ("gemini-4-krypton", 1_048_576, None),
            ("some-future-model", 1_048_576, None),
            # Google names a window for Gemma, but no limit of the output.
            ("gemma-4-31b-it", 262_144, None),
            ("gemma-unlisted", 262_144, None),
        ],
    )
    def test_the_window_and_the_output_limit(self, model, window, output):
        provider = self._provider(model)
        assert (provider.context_window, provider.max_output_tokens) == (window, output)

    def test_json_mode_and_json_schema_are_supported(self):
        provider = self._provider("gemini-2.5-flash")
        assert provider.supports_json_mode() is True
        assert provider.supports_json_schema() is True

    @pytest.mark.parametrize("model, nearest, prices", [("gemini-4-krypton", "gemini-4-hydrogen", (1.5, 7.5)), ("gemini-3.1-pro-x", "gemini-3.1-pro-preview", (2.0, 12.0))])
    def test_an_unknown_model_is_priced_as_the_nearest_one_with_one_warning(self, monkeypatch, model, nearest, prices):
        from pyutilz.llm import gemini_provider as gp

        log = _GeminiWarnLog()
        monkeypatch.setattr(gp, "logger", log)
        provider = self._provider(model)
        assert provider._get_pricing() == provider._get_pricing() == prices
        assert log.calls == [("Gemini pricing for %r is unknown; pricing it at %s rates. Cost estimates may be off.", (model, nearest))]


class TestGeminiLongContextTierAndSurcharge:
    """Only 3.1 Pro still has dearer rates for long prompts, and a surcharge is tallied only above the threshold, per call."""

    def _provider(self, model):
        from pyutilz.llm import gemini_provider as gp

        return gp.GeminiProvider(api_key="test-key", model=model)  # pragma: allowlist secret

    @pytest.mark.parametrize("model, has_it", [("gemini-3.1-pro-preview", True), ("gemini-3.1-pro-preview-customtools", True), ("gemini-2.5-pro", False), ("gemini-4-neon", False)])
    def test_which_models_have_the_tier(self, model, has_it):
        """The name gemini-2.5-pro had such rates of its own until it was routed to 3.8 Flash, which has none."""
        assert (self._provider(model)._current_pricing().long_context is not None) is has_it

    def test_the_current_pricing_carries_the_cache_rate_and_the_tier_of_its_row(self):
        priced = self._provider("gemini-3.1-pro-preview")._current_pricing()
        assert priced.cache_hit == pytest.approx(0.2)
        assert priced.long_context is not None and priced.long_context.threshold_tokens == 200_000

    def test_no_surcharge_is_tallied_below_the_threshold(self):
        provider = self._provider("gemini-3.1-pro-preview")
        provider._add_long_context_surcharge(100, 0, 10)
        assert provider._long_context_calls == 0

    def test_a_surcharge_is_tallied_per_call_above_the_threshold_on_pro(self):
        provider = self._provider("gemini-3.1-pro-preview")
        provider._add_long_context_surcharge(250_000, 0, 1000)
        provider._add_long_context_surcharge(250_000, 0, 1000)
        assert provider._long_context_calls == 2
        assert provider._long_context_surcharge_usd > 0.0

    def test_a_flash_model_above_the_threshold_gets_no_surcharge(self):
        provider = self._provider("gemini-2.5-flash")
        provider._add_long_context_surcharge(250_000, 0, 1000)
        assert provider._long_context_calls == 0
        assert provider._long_context_surcharge_usd == 0.0


@pytest.mark.skipif(gemini_provider_module.types is None, reason="asserts on the real google-genai types, not installed on this Python")
class TestGeminiClientTimeoutAndCandidateCount:
    """The client's timeout is the request timeout in milliseconds, and the candidate count is at least one (gemini_provider 189, 213)."""

    def test_the_client_timeout_is_the_request_timeout_in_milliseconds(self):
        from pyutilz.llm import gemini_provider as gp

        provider = gp.GeminiProvider(api_key="test-key", model="gemini-2.5-flash")  # pragma: allowlist secret
        assert provider.client._api_client._http_options.timeout == int(provider._request_timeout_seconds * 1000)

    def test_a_candidate_count_below_one_is_raised_to_one(self):
        from pyutilz.llm import gemini_provider as gp

        assert gp.GeminiProvider(api_key="test-key", model="gemini-2.5-flash", candidate_count=0)._candidate_count == 1  # pragma: allowlist secret
        assert gp.GeminiProvider(api_key="test-key", model="gemini-2.5-flash", candidate_count=3)._candidate_count == 3  # pragma: allowlist secret


class TestGeminiSurchargeArithmetic:
    """The surcharge of 3.1 Pro is the extra input on the uncached tokens and on the cached reads, plus the extra output, at
    the tier multipliers; estimate_cost charges the tiered rates above the threshold."""

    def _pro(self):
        from pyutilz.llm import gemini_provider as gp

        return gp.GeminiProvider(api_key="test-key", model="gemini-3.1-pro-preview")  # pragma: allowlist secret

    def test_an_uncached_long_prompt_is_surcharged_on_its_input_and_output(self):
        provider = self._pro()
        provider._add_long_context_surcharge(250_000, 0, 1000)
        # extra input 250000 * 2.0 * (2.0 - 1) / 1e6 = 0.5; extra output 1000 * 12.0 * (1.5 - 1) / 1e6 = 0.006
        assert provider._long_context_surcharge_usd == pytest.approx(0.506, abs=1e-12)

    def test_cached_reads_are_surcharged_at_the_cache_rate_and_only_the_misses_at_input(self):
        provider = self._pro()
        provider._add_long_context_surcharge(250_000, 100_000, 1000)
        # miss 150000 * 2.0 * 1 / 1e6 = 0.3; read 100000 * 0.2 * 1 / 1e6 = 0.02; output 0.006
        assert provider._long_context_surcharge_usd == pytest.approx(0.326, abs=1e-12)

    def test_the_surcharge_accumulates_across_calls(self):
        provider = self._pro()
        provider._add_long_context_surcharge(250_000, 0, 1000)
        provider._add_long_context_surcharge(250_000, 0, 1000)
        assert provider._long_context_surcharge_usd == pytest.approx(1.012, abs=1e-12)
        assert provider._long_context_calls == 2

    def test_an_estimate_above_the_threshold_uses_the_tiered_rates(self):
        # input 250000 * 2.0 * 2.0 / 1e6 = 1.0; output 1000 * 12.0 * 1.5 / 1e6 = 0.018
        assert self._pro().estimate_cost(250_000, 1000) == pytest.approx(1.018, abs=1e-12)


def test_without_google_genai_the_module_marks_it_unavailable_and_still_imports():
    """Run in a subprocess with google.genai blocked: the import falls back and GENAI_AVAILABLE is False (gemini_provider 35-37)."""
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import sys
        sys.modules["google.genai"] = None
        sys.modules["google"] = None
        import pyutilz.llm.gemini_provider as gp
        assert gp.GENAI_AVAILABLE is False, gp.GENAI_AVAILABLE
        print("OK")
        """
    )
    env = dict(os.environ)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, env=env, check=False)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "OK" in result.stdout
