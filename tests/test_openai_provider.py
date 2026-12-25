"""Behaviour of ``pyutilz.llm.openai_provider``: the reasoning-model family test, the per-family timeouts, the request
body reshaped for OpenAI (``max_tokens`` renamed, ``temperature`` dropped for reasoning models), the reasoning-effort
mapping for ``thinking=``, the learned repair of a rejected ``temperature``, and the refusal to report credits.
No network is used: the provider is built with a test key and only its pure helpers are exercised."""

from __future__ import annotations

import asyncio

import pytest

from pyutilz.llm import openai_provider as op
from pyutilz.llm.exceptions import LLMProviderError

_FAKE_KEY = "sk-test-key"  # pragma: allowlist secret


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(op, "_MODELS_REJECTING_TEMPERATURE", set())
    return op.OpenAIProvider(api_key=_FAKE_KEY, model="gpt-5-mini")


class TestReasoningFamily:
    @pytest.mark.parametrize("model", ["o3-mini", "o1", "gpt-5-mini"])
    def test_reasoning_families_are_recognised(self, model):
        assert op.is_reasoning_model(model) is True

    @pytest.mark.parametrize("model", ["gpt-4o", "gpt-4.1-mini"])
    def test_non_reasoning_models_are_not(self, model):
        assert op.is_reasoning_model(model) is False


class TestTimeouts:
    def test_the_o_series_gets_the_longest_non_pro_timeout(self, provider):
        assert provider._get_timeout("o3") == 1200.0

    def test_a_pro_model_gets_the_pro_timeout(self, provider):
        assert provider._get_timeout("gpt-5-pro") == 600.0

    def test_an_ordinary_model_gets_the_default_timeout(self, provider):
        assert provider._get_timeout("gpt-4o") == 240.0


class TestRequestBody:
    def test_max_tokens_is_renamed_for_the_current_api(self, provider):
        out = provider._openai_body({"model": "gpt-4o", "max_tokens": 50})
        assert out == {"model": "gpt-4o", "max_completion_tokens": 50}

    def test_temperature_is_kept_for_a_non_reasoning_model(self, monkeypatch):
        monkeypatch.setattr(op, "_MODELS_REJECTING_TEMPERATURE", set())
        plain = op.OpenAIProvider(api_key=_FAKE_KEY, model="gpt-4o")
        out = plain._openai_body({"model": "gpt-4o", "temperature": 0.7})
        assert out["temperature"] == 0.7

    def test_temperature_is_dropped_for_a_reasoning_model(self, provider):
        out = provider._openai_body({"model": "gpt-5-mini", "temperature": 0.7})
        assert "temperature" not in out

    def test_temperature_is_kept_while_the_model_does_not_reason(self):
        """OpenAI: "When reasoning effort is not `none`, remove `temperature`". At ``none`` the model takes it."""
        provider = op.OpenAIProvider(api_key=_FAKE_KEY, model="gpt-6-luna")
        assert provider._openai_body({"temperature": 0.7, "reasoning_effort": "none"}) == {"temperature": 0.7, "reasoning_effort": "none"}
        assert provider._openai_body({"temperature": 0.7, "reasoning_effort": "low"}) == {"reasoning_effort": "low"}

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna"])
    def test_tools_switch_off_the_reasoning_of_a_model_that_takes_them_only_without(self, model):
        """OpenAI: these two "support function calling in Chat Completions only with `reasoning_effort: "none"`"; their default is ``medium``, a 400."""
        provider = op.OpenAIProvider(api_key=_FAKE_KEY, model=model)
        assert provider._openai_body({"tools": [{}]}) == {"tools": [{}], "reasoning_effort": "none"}
        assert provider._openai_body({"tools": [{}], "reasoning_effort": "high"}) == {"tools": [{}], "reasoning_effort": "high"}, "what the caller asks for counts"
        assert provider._openai_body({"tools": []}) == {"tools": []}

    @pytest.mark.parametrize("model", ["gpt-5.5", "gpt-4o", "zzz-unknown"])
    def test_tools_change_nothing_for_the_other_models(self, model):
        assert op.OpenAIProvider(api_key=_FAKE_KEY, model=model)._openai_body({"tools": [{}]}) == {"tools": [{}]}

    def test_the_caller_body_is_not_mutated(self, provider):
        original = {"max_tokens": 10, "temperature": 0.1}
        provider._openai_body(original)
        assert original == {"max_tokens": 10, "temperature": 0.1}


class TestThinkingField:
    def test_thinking_on_a_reasoning_model_asks_for_medium_effort(self, provider):
        assert provider._thinking_request_field(True) == {"reasoning_effort": "medium"}

    @pytest.mark.parametrize(
        "model, lowest",
        [
            ("gpt-6-luna", "none"),
            ("gpt-6.1-terra", "none"),
            ("gpt-6.1-sol", "low"),
            ("gpt-6.2-astra", "low"),
            ("gpt-6.3-astra", "low"),
            ("gpt-5.5-2026-04-23", "none"),
            ("gpt-5-mini", "minimal"),
            ("gpt-5.5-pro", "medium"),
            ("gpt-5-pro", "high"),
            ("o3", "low"),
            ("gpt-9-unheard", "low"),
        ],
    )
    def test_thinking_off_asks_for_the_lowest_effort_that_the_model_takes(self, model, lowest):
        """A model that has no such level answers it with a 400, and the repair of that would leave the effort at its default, which is far above "off"."""
        provider = op.OpenAIProvider(api_key=_FAKE_KEY, model=model)
        assert provider._thinking_request_field(False) == {"reasoning_effort": lowest}

    @pytest.mark.parametrize(
        "model, asked, sent",
        [
            ("gpt-6-luna", "minimal", "low"),
            ("gpt-5-mini", "minimal", "minimal"),
            ("gpt-6.2-sol", "max", "max"),
            ("gpt-6.3-astra", "max", "xhigh"),
            ("gpt-5.5", "max", "xhigh"),
            ("o3", "xhigh", "high"),
            ("gpt-5.5-pro", "low", "medium"),
            ("gpt-6-luna", "deepest", "deepest"),
        ],
    )
    def test_an_effort_that_the_model_lacks_becomes_the_next_one_that_it_has(self, model, asked, sent):
        """OpenAI: "If your existing request uses `minimal`, start with `low`." A word that nobody knows goes out as it is: the API may know it."""
        provider = op.OpenAIProvider(api_key=_FAKE_KEY, model=model)
        assert provider._thinking_request_field(asked) == {"reasoning_effort": sent}

    def test_a_non_reasoning_model_sends_no_reasoning_field(self, monkeypatch):
        plain = op.OpenAIProvider(api_key=_FAKE_KEY, model="gpt-4o")
        assert plain._thinking_request_field(True) is None


class TestBilledOutput:
    def test_completion_tokens_already_include_reasoning_and_are_returned_as_is(self, provider):
        assert provider._compute_billed_output(completion_tokens=120, reasoning_tokens=80) == 120


class TestCreditsRefusal:
    def test_the_credit_query_raises_rather_than_returning_a_guess(self, provider):
        with pytest.raises(NotImplementedError, match="remaining credit"):
            asyncio.run(provider.get_account_credits())


class TestLearnedTemperatureRepair:
    def test_a_400_naming_temperature_drops_it_and_remembers_the_model(self, provider):
        body = {"model": "gpt-5-mini", "temperature": 0.7, "messages": []}
        repaired = provider._body_after_rejected_request(body, 400, "Unsupported parameter: temperature")
        assert repaired == {"model": "gpt-5-mini", "messages": []}
        assert provider.model_name in op._MODELS_REJECTING_TEMPERATURE

    def test_a_non_400_status_is_not_repaired(self, provider):
        assert provider._body_after_rejected_request({"temperature": 0.7}, 500, "temperature") is None

    def test_a_400_about_something_else_is_not_repaired(self, provider):
        assert provider._body_after_rejected_request({"temperature": 0.7}, 400, "bad messages") is None


class TestConstruction:
    def test_a_missing_key_is_refused_with_a_clear_message(self, monkeypatch):
        class _Settings:
            openai_api_key = None

        monkeypatch.setattr(op, "get_llm_settings", lambda **kwargs: _Settings())
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            op.OpenAIProvider(api_key=None)


class TestErrorBodiesAndEndpoint:
    """The error object of a body, the 429 policy (quota versus ordinary limit), the missing-key message, the endpoint and the timeouts (openai_provider 254-300)."""

    def _resp(self, status, body=None, text=""):
        import httpx

        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        if body is None:
            return httpx.Response(status, text=text, request=request)
        return httpx.Response(status, json=body, request=request)

    def test_a_body_that_is_not_json_gives_no_error_object_and_is_logged(self, monkeypatch):
        recorder: list = []

        class _DebugLog:
            def debug(self, fmt, *args, **kwargs):
                recorder.append((fmt, args))

        monkeypatch.setattr(op, "logger", _DebugLog())
        assert op._error_object(self._resp(500, text="<html>")) == {}
        fmt, args = recorder[0]
        assert fmt == "_error_object: error response body is not JSON: %s: %s"
        assert args[0] == "JSONDecodeError"

    def test_an_object_without_an_error_or_a_non_object_body_gives_no_error_object(self):
        assert op._error_object(self._resp(400, body={"other": 1})) == {}
        assert op._error_object(self._resp(400, body=[1, 2])) == {}

    def test_the_error_object_is_returned_as_is(self):
        assert op._error_object(self._resp(400, body={"error": {"type": "x", "code": "y"}})) == {"type": "x", "code": "y"}

    def test_an_exhausted_quota_429_is_refused_with_the_reason_and_message(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        with pytest.raises(LLMProviderError) as info:
            provider._handle_special_status(self._resp(429, body={"error": {"type": "insufficient_quota", "message": "top up"}}))
        assert str(info.value) == "OpenAI account has no credit left (HTTP 429 insufficient_quota): top up"

    def test_a_credit_balance_code_names_the_code_as_the_reason(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        with pytest.raises(LLMProviderError) as info:
            provider._handle_special_status(self._resp(429, body={"error": {"code": "credit_balance_exhausted", "message": "m"}}))
        assert "(HTTP 429 credit_balance_exhausted)" in str(info.value)

    def test_an_ordinary_429_is_not_refused(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        assert provider._handle_special_status(self._resp(429, body={"error": {"type": "rate_limit_exceeded"}})) is None

    def test_a_non_429_status_is_ignored_by_the_policy(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        assert provider._handle_special_status(self._resp(402, body={"error": {"type": "insufficient_quota"}})) is None

    def test_a_missing_key_is_refused_with_the_exact_message(self, monkeypatch):
        class _Settings:
            openai_api_key = None

        monkeypatch.delenv("PYUTILZ_LLM_ENV_FILE", raising=False)
        monkeypatch.setattr(op, "get_llm_settings", lambda **kwargs: _Settings())
        with pytest.raises(ValueError) as info:
            op.OpenAIProvider(api_key=None)
        assert str(info.value) == (
            "OpenAI API key not provided: pass api_key=, set OPENAI_API_KEY in the environment, or name a .env file that holds it in PYUTILZ_LLM_ENV_FILE."
        )

    def test_the_endpoint_and_provider_name_are_pinned(self):
        assert op.OpenAIProvider._base_url == "https://api.openai.com/v1"
        assert op.OpenAIProvider._provider_name == "OpenAI"

    def test_reasoning_families_get_the_long_timeouts(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        assert provider._get_timeout("o3-mini") == 1200.0
        assert provider._get_timeout("gpt-5.5-pro") == 600.0
        assert provider._get_timeout("gpt-5-mini") == 240.0

    def test_the_default_model_and_concurrency_are_pinned(self):
        import inspect

        params = inspect.signature(op.OpenAIProvider.__init__).parameters
        assert params["model"].default == "gpt-6-luna"
        assert params["max_concurrent"].default == 10


class TestQuotaRefusalDetails:
    """The quota refusal carries its status and error type and code, and an ordinary 429 is only logged (openai_provider 309-312)."""

    def _resp(self, status, body):
        import httpx

        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        return httpx.Response(status, json=body, request=request)

    def test_the_quota_refusal_details_carry_the_status_type_and_code(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        with pytest.raises(LLMProviderError) as info:
            provider._handle_special_status(self._resp(429, {"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted", "message": "m"}}))
        assert info.value.details == {"status_code": 429, "type": "insufficient_quota", "code": "credit_balance_exhausted"}

    def test_the_quota_refusal_details_hold_none_for_absent_fields(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        with pytest.raises(LLMProviderError) as info:
            provider._handle_special_status(self._resp(429, {"error": {"code": "credit_balance_exhausted"}}))
        assert info.value.details == {"status_code": 429, "type": None, "code": "credit_balance_exhausted"}

    def test_an_ordinary_429_logs_the_retry_warning(self, monkeypatch):
        recorded: list = []

        class _WarnLog:
            def warning(self, msg, *args, **kwargs):
                recorded.append(msg)

        monkeypatch.setattr(op, "logger", _WarnLog())
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        provider._handle_special_status(self._resp(429, {"error": {"type": "rate_limit_exceeded"}}))
        assert recorded == ["OpenAI rate limit hit (HTTP 429). Retrying via tenacity loop."]


class _PriceWarnLog:
    def __init__(self):
        self.calls: list = []

    def warning(self, fmt, *args, **kwargs):
        self.calls.append((fmt, args))


@pytest.fixture
def price_log(monkeypatch):
    from pyutilz.dev.logginglib import reset_log_throttles

    reset_log_throttles()
    log = _PriceWarnLog()
    monkeypatch.setattr(op, "logger", log)
    yield log
    reset_log_throttles()


_UNKNOWN = "OpenAI pricing for %r is unknown; pricing it at %s rates. Cost estimates may be off."


class TestPricingLookupAndUnknownModels:
    """A model has the prices of its row, also with a snapshot date behind its name. One that the table lacks is priced as the nearest, with one warning."""

    def _provider(self, model="gpt-6-luna"):
        return op.OpenAIProvider(api_key="sk-test", model=model)  # pragma: allowlist secret

    @pytest.mark.parametrize("model", ["gpt-5.5", "gpt-5.5-2026-02-01", "gpt-5.5-20260201", "gpt-5.5-latest"])
    def test_a_known_model_has_the_prices_of_its_row_without_a_word(self, price_log, model):
        priced = self._provider()._resolve_pricing(model)
        assert (priced.input, priced.output, priced.cache_hit, priced.cache_write) == (5.0, 30.0, 0.5, None)
        assert price_log.calls == []

    def test_a_name_that_continues_a_known_one_is_priced_like_it_with_one_warning(self, price_log):
        provider = self._provider()
        priced = provider._resolve_pricing("gpt-5.5-typo")
        assert (priced.input, priced.output, priced.cache_hit) == (5.0, 30.0, 0.5)
        provider._resolve_pricing("gpt-5.5-typo")
        assert provider._long_context_tier("gpt-5.5-typo") is not None
        assert price_log.calls == [(_UNKNOWN, ("gpt-5.5-typo", "gpt-5.5"))]

    def test_a_name_like_none_in_the_table_is_priced_at_the_middle_of_the_current_generation(self, price_log):
        priced = self._provider()._resolve_pricing("zzz-unknown")
        assert (priced.input, priced.output, priced.cache_hit) == (1.0, 5.0, 0.05)
        assert price_log.calls == [(_UNKNOWN, ("zzz-unknown", "gpt-6.1-terra"))]

    def test_a_new_model_is_priced_like_the_newest_one_of_its_size(self, price_log):
        priced = self._provider()._resolve_pricing("gpt-7-luna")
        assert (priced.input, priced.output) == (0.1, 0.5)
        assert price_log.calls == [(_UNKNOWN, ("gpt-7-luna", "gpt-6-luna"))]

    def test_the_warning_is_throttled_for_each_model_under_its_own_key(self, price_log):
        from pyutilz.core import _log_throttle

        provider = self._provider()
        provider._priced_as("zzz-keyed")
        provider._priced_as("zzz-keyed")
        assert "openai.unknown_model:zzz-keyed" in _log_throttle._log_throttle_last
        assert len(price_log.calls) == 1

    def test_a_model_that_bills_cache_writes_has_a_rate_for_them(self):
        assert self._provider()._resolve_pricing("gpt-6-astra").cache_write == 12.50

    def test_the_dearer_rates_for_long_prompts_go_by_model(self):
        provider = self._provider()
        for model in ("gpt-5.5", "gpt-5.5-2026-02-01", "gpt-6.2-sol"):
            tier = provider._long_context_tier(model)
            assert tier is not None and tuple(tier) == (272_000, 2.0, 1.5, 2.0, 2.0, False), model
        assert provider._long_context_tier("gpt-5.4-mini") is None

    def test_the_rate_accessors_use_the_same_row(self):
        provider = self._provider()
        assert (provider._input_cost_per_1m("gpt-6.1-sol"), provider._output_cost_per_1m("gpt-6.1-sol")) == (2.0, 10.0)
        assert provider._cache_hit_cost_per_1m("gpt-6.1-sol") == 0.1


class TestRejectedParametersAndReasoningField:
    """A 400 over temperature or reasoning_effort drops that field (temperature is remembered per model), thinking becomes reasoning_effort for reasoning models, and a non-reasoning model is warned and sent nothing (openai_provider 343-377)."""

    def _provider(self, model="gpt-5.5"):
        return op.OpenAIProvider(api_key="sk-test", model=model)  # pragma: allowlist secret

    def test_a_non_400_status_repairs_nothing(self):
        assert self._provider()._body_after_rejected_request({"temperature": 0.5}, 422, "temperature") is None

    def test_a_400_over_temperature_drops_it_and_remembers_the_model(self):
        op._MODELS_REJECTING_TEMPERATURE.discard("gpt-5.5")
        out = self._provider()._body_after_rejected_request({"temperature": 0.5, "model": "gpt-5.5"}, 400, "Unsupported temperature")
        assert out == {"model": "gpt-5.5"}
        assert "gpt-5.5" in op._MODELS_REJECTING_TEMPERATURE
        op._MODELS_REJECTING_TEMPERATURE.discard("gpt-5.5")

    def test_a_400_that_names_temperature_but_the_body_has_none_repairs_nothing(self):
        assert self._provider()._body_after_rejected_request({"model": "gpt-5.5"}, 400, "temperature is wrong") is None

    def test_a_400_over_reasoning_effort_drops_it(self):
        out = self._provider()._body_after_rejected_request({"reasoning_effort": "minimal", "model": "gpt-5.5"}, 400, "reasoning_effort not supported")
        assert out == {"model": "gpt-5.5"}

    def test_an_unrelated_400_repairs_nothing(self):
        assert self._provider()._body_after_rejected_request({"model": "gpt-5.5"}, 400, "bad model") is None

    def test_thinking_on_a_reasoning_model_is_medium_unless_an_effort_is_named(self):
        provider = self._provider("gpt-5.5")
        assert provider._thinking_request_field(True) == {"reasoning_effort": "medium"}
        assert provider._thinking_request_field("high") == {"reasoning_effort": "high"}

    def test_thinking_on_a_non_reasoning_model_is_warned_and_not_sent(self, monkeypatch):
        log = _PriceWarnLog()
        monkeypatch.setattr(op, "logger", log)
        assert self._provider("gpt-4.1")._thinking_request_field(True) is None
        assert log.calls == [("OpenAI %r is not a reasoning model; thinking=%r is not sent.", ("gpt-4.1", True))]

    def test_thinking_off_on_a_non_reasoning_model_is_silent(self, monkeypatch):
        log = _PriceWarnLog()
        monkeypatch.setattr(op, "logger", log)
        assert self._provider("gpt-4.1")._thinking_request_field(False) is None
        assert log.calls == []


class TestOutputAndContextLimits:
    """The output limit and the context window of a model come from its row, or from the row of the nearest model."""

    def _provider(self, model):
        return op.OpenAIProvider(api_key="sk-test", model=model)  # pragma: allowlist secret

    @pytest.mark.parametrize("model", ["gpt-5.5", "gpt-5.5-2026-02-01", "gpt-5.5-typo"])
    def test_a_model_and_what_continues_its_name_have_the_limits_of_its_row(self, model):
        provider = self._provider(model)
        assert (provider.max_output_tokens, provider.context_window) == (128_000, 1_050_000)

    def test_an_older_model_keeps_its_smaller_limits(self):
        provider = self._provider("gpt-4o-2024-08-06")
        assert (provider.max_output_tokens, provider.context_window) == (16_384, 128_000)

    def test_a_model_like_none_in_the_table_has_no_known_output_limit_and_the_window_of_the_current_generation(self):
        """A window of 128,000 tokens, as assumed before, refused prompts that every current model reads."""
        provider = self._provider("zzz-unknown")
        assert (provider.max_output_tokens, provider.context_window) == (None, 1_050_000)


class TestOpenAIBodyShaping:
    """The chat body renames max_tokens, drops temperature for reasoning models and for models that refused it, keeps it otherwise; the streaming builder passes its keywords through; an unlisted family's reasoning effort is low (openai_provider 343-377)."""

    def _provider(self, model):
        return op.OpenAIProvider(api_key="sk-test", model=model)  # pragma: allowlist secret

    def test_max_tokens_is_renamed_to_max_completion_tokens(self):
        out = self._provider("gpt-4.1")._openai_body({"max_tokens": 50, "model": "gpt-4.1"})
        assert out == {"max_completion_tokens": 50, "model": "gpt-4.1"}

    def test_temperature_is_kept_for_a_non_reasoning_model_that_accepts_it(self):
        op._MODELS_REJECTING_TEMPERATURE.discard("gpt-4.1")
        assert self._provider("gpt-4.1")._openai_body({"temperature": 0.7})["temperature"] == 0.7

    def test_temperature_is_dropped_for_a_reasoning_model(self):
        assert "temperature" not in self._provider("gpt-5.5")._openai_body({"temperature": 0.7})

    def test_temperature_is_dropped_for_a_model_that_refused_it_before(self):
        op._MODELS_REJECTING_TEMPERATURE.add("gpt-4.1")
        try:
            assert "temperature" not in self._provider("gpt-4.1")._openai_body({"temperature": 0.7})
        finally:
            op._MODELS_REJECTING_TEMPERATURE.discard("gpt-4.1")

    def test_the_streaming_builder_passes_its_keywords_to_the_shared_builder(self):
        out = self._provider("gpt-4.1")._build_stream_body(
            prompt="hi", system=None, temperature=0.7, max_tokens=50, json_mode=False, thinking=None, json_schema=None, images=None
        )
        assert out["max_completion_tokens"] == 50
        assert "max_tokens" not in out


class TestCreditHint:
    """The credit query refuses with the exact billing hint."""

    def test_the_credit_query_refuses_with_the_exact_billing_hint(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        with pytest.raises(NotImplementedError) as info:
            asyncio.run(provider.get_account_credits())
        assert str(info.value) == (
            "OpenAI has no public API to fetch remaining credit. Check platform.openai.com/usage or platform.openai.com/account/billing/overview."
        )


class TestRemainingRepairPaths:
    """An error that names the effort repairs only a body that carries the field, and a request is not a repaired one unless told so."""

    def test_an_error_that_names_reasoning_effort_repairs_nothing_when_the_body_lacks_it(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        assert provider._body_after_rejected_request({"model": "gpt-5.5"}, 400, "reasoning_effort is not supported") is None

    def test_the_repairing_flag_defaults_to_false(self):
        import inspect

        assert inspect.signature(op.OpenAIProvider._post_and_unwrap).parameters["repairing"].default is False


class TestQuotaCodes:
    """The error codes that say that the money is gone, and not that a window is momentarily full."""

    def test_the_quota_codes_are_exactly_the_two_documented_ones(self):
        assert op._QUOTA_EXHAUSTED_CODES == frozenset({"insufficient_quota", "credit_balance_exhausted"})


class TestReasoningEffortRepairNeedsTheMention:
    """A 400 repairs reasoning_effort only when its error names that field, even when the body carries it (openai_provider 359)."""

    def test_an_unrelated_400_over_a_body_with_reasoning_effort_repairs_nothing(self):
        provider = op.OpenAIProvider(api_key="sk-test")  # pragma: allowlist secret
        assert provider._body_after_rejected_request({"reasoning_effort": "low", "model": "gpt-5.5"}, 400, "bad model") is None
