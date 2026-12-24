"""OpenAI LLM provider via the official OpenAI-compatible chat/completions API."""

from __future__ import annotations

import logging
from typing import Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.llm.base import normalize_thinking
from pyutilz.llm._model_names import announce_shutdown
from pyutilz.llm._openai_compat_http import error_message, error_object
from pyutilz.llm._openai_models import (
    OPENAI_MODELS,
    UNKNOWN_OPENAI_MODEL,
    OpenAIModelSpec,
    is_reasoning_model as is_reasoning_model,
    known_openai_model,
    nearest_openai_model,
    openai_efforts,
    openai_model_spec,
)
from pyutilz.llm._thinking import levels_named_in, nearest_level, thinking_level
from pyutilz.llm.config import get_llm_settings, resolve_api_key
from pyutilz.core._log_throttle import ONCE, log_throttle
from pyutilz.llm.exceptions import LLMProviderError
from pyutilz.llm._pricing import LongContextTier
from pyutilz.llm.openai_compat import OpenAICompatibleProvider, Pricing

logger = logging.getLogger(__name__)

# Models whose API answered a `temperature` with a 400, learned at runtime (see `_body_after_rejected_request`).
_MODELS_REJECTING_TEMPERATURE: set[str] = set()


# 429 error codes that mean the account is out of money or quota, not that a window is momentarily full.
_QUOTA_EXHAUSTED_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted"})


def _error_object(resp: httpx.Response) -> dict[str, Any]:
    """The ``error`` object of an OpenAI error body, or an empty dict when the body is not one."""
    try:
        body = resp.json()
    except (ValueError, httpx.ResponseNotRead) as exc:
        logger.debug("_error_object: error response body is not JSON: %s: %s", type(exc).__name__, exc)
        return {}
    return (error_object(body) if isinstance(body, dict) else None) or {}


class OpenAIProvider(OpenAICompatibleProvider):
    """OpenAI provider via the native OpenAI chat/completions API.

    Inherits the OpenAI-compatible base implementation since the public
    OpenAI HTTP API IS the canonical OpenAI-compatible API. Subclassing
    is mostly for the default base_url, prices, limits and the levels of
    reasoning (``_openai_models``).

    The Pro and Codex models answer on the Responses API only, which this class does not call. The newer flagships (GPT-6 Astra, 6.1 Sol and Terra, 6.2)
    take ``tools`` only there too. GPT-6 Sol and Luna take them here, but only while they do not reason: ``tools`` without ``thinking`` switches it off.
    """

    _base_url = "https://api.openai.com/v1"
    _provider_name = "OpenAI"
    #: The efforts that the API named when it refused another one. They count more than the table, which can be out of date.
    _efforts_named_by_api: tuple[str, ...] = ()

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-6-luna",
        max_concurrent: int = 10,
    ):
        resolved_key = resolve_api_key("OpenAI", "OPENAI_API_KEY", api_key, get_llm_settings().openai_api_key)
        super().__init__(api_key=resolved_key, model=model, max_concurrent=max_concurrent)
        known = known_openai_model(model)
        announce_shutdown(self._provider_name, model, None if known is None else OPENAI_MODELS[known].shutdown)

    def _get_timeout(self, model: str) -> float:
        """Return the request timeout (seconds) for a given model, scaled up for slow reasoning models."""
        # Reasoning models (o-series, gpt-5-pro / 5.5-pro) need long timeouts.
        if model.startswith(("o1", "o3", "o4")):
            return 1200.0
        if "pro" in model:
            return 600.0
        return 240.0

    def _handle_special_status(self, resp: httpx.Response) -> None:
        """Fail at once on an exhausted account; log a warning on an ordinary rate limit (HTTP 429), which is retried.

        OpenAI reports an empty credit balance as a 429 too (``"type": "insufficient_quota"``, ``"code":
        "credit_balance_exhausted"``, measured live 2026-10-03). The shared retry predicate retries every 429, so
        such a call never returned: it slept and re-sent until someone topped the account up.
        """
        if resp.status_code != 429:
            return
        error = _error_object(resp)
        if error.get("type") == "insufficient_quota" or error.get("code") in _QUOTA_EXHAUSTED_CODES:
            reason = error["code"] if error.get("code") else error.get("type")
            raise LLMProviderError(
                f"OpenAI account has no credit left (HTTP 429 {reason}): {error_message(error)}",
                details={"status_code": 429, "type": error.get("type"), "code": error.get("code")},
            )
        logger.warning("OpenAI rate limit hit (HTTP 429). Retrying via tenacity loop.")

    def _compute_billed_output(self, completion_tokens: int, reasoning_tokens: int) -> int:  # unused-ok: Override kept explicit for the same base-class hook signature: OpenAI bills reasoning inside completion_tokens, so the e
        """Return the output token count OpenAI actually bills for (completion_tokens already includes reasoning_tokens)."""
        # OpenAI bills reasoning tokens as part of output for o-series
        # (verified in API response payload's ``usage.completion_tokens``
        # which already includes reasoning_tokens). Return completion
        # tokens as-is to avoid double-counting.
        return completion_tokens

    def _openai_body(self, body: dict[str, Any]) -> dict[str, Any]:
        """The chat/completions body in the shape OpenAI's current models take.

        ``max_tokens`` is deprecated for ``max_completion_tokens`` and "not compatible with o-series models", which
        answered it with a 400 (a non-retryable ``LLMProviderError``): the shared body builder writes ``max_tokens``
        for every OpenAI-compatible upstream, so the rename happens here. A model that reasons also rejects a non-default
        ``temperature``, which this library defaults to 0.7, so it is not sent unless reasoning is off ("When reasoning
        effort is not `none`, remove `temperature`").
        """
        out = dict(body)
        if "max_tokens" in out:
            out["max_completion_tokens"] = out.pop("max_tokens")
        spec = openai_model_spec(self.model_name)
        if out.get("tools") and "reasoning_effort" not in out and spec is not None and spec.tools_without_reasoning:
            out["reasoning_effort"] = "none"
        reasons = bool(self._efforts()) and out.get("reasoning_effort") != "none"
        if "temperature" in out and (reasons or self.model_name in _MODELS_REJECTING_TEMPERATURE):
            out.pop("temperature")
        return out

    async def _post_and_unwrap(self, body: dict[str, Any], repairing: bool = False) -> str | None:
        """The shared POST, with the body reshaped for OpenAI first (see ``_openai_body``)."""
        return await super()._post_and_unwrap(self._openai_body(body), repairing=repairing)

    def _build_stream_body(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The shared streaming body, reshaped for OpenAI (see ``_openai_body``)."""
        return self._openai_body(super()._build_stream_body(*args, **kwargs))

    def _body_after_rejected_request(self, body: dict[str, Any], status: int, detail: str) -> dict[str, Any] | None:
        """Repair a 400 over ``temperature`` (learned per model) or over a ``reasoning_effort`` value the model lacks.

        The refusal of an effort names the ones that the model takes. The nearest of them is sent, and they are remembered. Without such a list
        the field is left out, and the model reasons as much as it does by default.
        """
        if status != 400:
            return None
        text = detail.lower()
        if "temperature" in body and "temperature" in text:
            _MODELS_REJECTING_TEMPERATURE.add(self.model_name)
            return {k: v for k, v in body.items() if k != "temperature"}
        if "reasoning_effort" not in body or "reasoning_effort" not in text:
            return None
        repaired = {k: v for k, v in body.items() if k != "reasoning_effort"}
        named = levels_named_in(detail)
        level = nearest_level(str(body["reasoning_effort"]), named)
        if named:
            self._efforts_named_by_api = named
        if level is not None and level != body["reasoning_effort"]:
            repaired["reasoning_effort"] = level
        return self._openai_body(repaired)

    def _efforts(self) -> tuple[str, ...]:
        """The ``reasoning_effort`` values that the model takes, in rising order. Empty: it does not reason."""
        return self._efforts_named_by_api if self._efforts_named_by_api else openai_efforts(self.model_name)

    def _thinks_unasked(self) -> bool:
        """A model that can reason does so by itself, as far as this class knows: some newer ones start at ``none``."""
        return bool(self._efforts())

    def _thinking_request_field(self, thinking: bool | str | int) -> dict[str, Any] | None:
        """``{"reasoning_effort": ...}`` for a reasoning model, None otherwise.

        ``True`` asks for ``medium``. Off asks for the lowest effort of the model, since reasoning cannot be switched off
        on every one. An effort that the model lacks becomes the next one that it has (``minimal`` becomes ``low``, ``max``
        the highest); a word that nobody knows is sent as it is, because the API may know it. A model that does not
        reason has no such control: a request for reasoning there is warned about and not sent.
        """
        levels = self._efforts()
        if not levels:
            if normalize_thinking(thinking)[0]:
                logger.warning("OpenAI %r is not a reasoning model; thinking=%r is not sent.", self.model_name, thinking)
            return None
        enabled, effort = thinking_level(thinking, self.model_name, levels)
        if not enabled:
            return {"reasoning_effort": levels[0]}
        wanted = "medium" if effort is None else effort
        level = nearest_level(wanted, levels)
        if level is not None and level != wanted and log_throttle(f"openai.effort:{self.model_name}:{wanted}", ONCE):
            logger.info("%s takes the efforts %s; sending %r instead of %r.", self.model_name, ", ".join(levels), level, wanted)
        return {"reasoning_effort": wanted if level is None else level}

    async def get_account_credits(self) -> dict:
        """Always raise: OpenAI has no public API endpoint to fetch remaining account credit."""
        # OpenAI dropped the only "remaining balance" endpoint
        # (/v1/dashboard/billing/credit_grants) for regular user keys. The
        # modern Usage API reports SPEND under an admin/org-key, not the
        # remaining credit. Long-standing community feature request without
        # an ETA.
        raise NotImplementedError(
            "OpenAI has no public API to fetch remaining credit. " "Check platform.openai.com/usage or platform.openai.com/account/billing/overview."
        )

    def _priced_as(self, model: str) -> OpenAIModelSpec:
        """The row whose prices apply to ``model``: its own, or for a model that the table lacks that of the nearest one, with one warning.

        ``gpt-5.5-2026-04-23`` is gpt-5.5 and is priced without a word, while ``gpt-5.5-x`` only begins like it.
        """
        known = known_openai_model(model)
        if known is not None:
            return OPENAI_MODELS[known]
        nearest = nearest_openai_model(model)
        name = UNKNOWN_OPENAI_MODEL if nearest is None else nearest
        if log_throttle(f"openai.unknown_model:{model}", ONCE):
            logger.warning("OpenAI pricing for %r is unknown; pricing it at %s rates. Cost estimates may be off.", model, name)
        return OPENAI_MODELS[name]

    def _resolve_pricing(self, model: str) -> Pricing:
        """The prices of ``model`` in USD per 1M tokens, with its rates for cached input, for cache writes and for long prompts."""
        spec = self._priced_as(model)
        return Pricing(spec.input_per_1m, spec.output_per_1m, spec.cached_per_1m, spec.cache_write_per_1m, spec.long_prompt)

    def _long_context_tier(self, model: str) -> LongContextTier | None:
        """The dearer rates of ``model`` for a prompt above 272,000 tokens; None when it has none."""
        return self._priced_as(model).long_prompt

    def _input_cost_per_1m(self, model: str) -> float:  # audit-exempt: duplicate_function_body -- identical by coincidence: the tuples differ in arity and meaning, sharing would couple price tables
        """Return USD cost per 1M input tokens for `model`, see ``_priced_as``."""
        return self._resolve_pricing(model).input

    def _output_cost_per_1m(self, model: str) -> float:  # audit-exempt: duplicate_function_body -- identical by coincidence: the tuples differ in arity and meaning, sharing would couple price tables
        """Return USD cost per 1M output tokens for `model`, see ``_priced_as``."""
        return self._resolve_pricing(model).output

    @property
    def max_output_tokens(self) -> int | None:
        """How many tokens one answer of the configured model has at most, its reasoning included; None for a model that is like none in the table."""
        spec = openai_model_spec(self.model_name)
        return None if spec is None else spec.max_output

    @property
    def context_window(self) -> int:
        """How many tokens the configured model reads and writes at most. A model that is like none in the table counts as one of the current generation."""
        spec = openai_model_spec(self.model_name)
        return OPENAI_MODELS[UNKNOWN_OPENAI_MODEL].context_window if spec is None else spec.context_window
