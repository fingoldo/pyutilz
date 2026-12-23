"""Google Gemini LLM provider using the new google.genai SDK."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping
from typing import Any

from pyutilz.llm.config import get_llm_settings, resolve_api_key
from pyutilz.llm.exceptions import LLMSafetyBlockError, LLMTruncationError
from pyutilz.llm._client_errors import is_transport_error
from pyutilz.llm._retry import lazy_retry, retry_if
from pyutilz.llm._messages import build_gemini_parts
from pyutilz.llm._pricing import LongContextTier, Pricing, long_context_surcharge, price_call
from pyutilz.llm._tls import tls_context
from pyutilz.llm.base import LLMProvider, PerCallAttr, PerLoopHTTPClient, longest_prefix_lookup
from pyutilz.llm._thinking import gemini_thinking_budget  # noqa: F401 -- re-exported: callers import it from here
from pyutilz.llm._thinking import gemini_thinking_config

logger = logging.getLogger(__name__)

# Import google.genai at module level to check availability
genai: Any
types: Any

try:
    from google import genai  # type: ignore[no-redef]
    from google.genai import types  # type: ignore[no-redef]
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    genai = None
    # Only the genai import failure invalidates ``types``. A later failure
    # to import google.api_core must NOT clobber a valid ``types`` binding.
    types = None

# A quota violation whose limit is zero: the model is not available on this key's tier at all, so waiting cannot help.
_ZERO_QUOTA = re.compile(r"\blimit:\s*0(?![\d.])")

# Regression fix (2026-07-21 audit): the installed google-genai SDK (the only Gemini client this
# module imports -- `from google import genai` above) raises its OWN google.genai.errors
# ClientError/ServerError (both inherit directly from Exception), NOT google.api_core.exceptions
# -- that's a separate library used by older, gRPC-based Google client SDKs, and google-genai
# doesn't even depend on it. The previous predicate matched nothing a real google-genai call ever
# raises, so a rate-limited (429) or briefly-down (5xx) Gemini call was never actually retried.
try:
    from google.genai.errors import ClientError as _GenaiClientError, ServerError as _GenaiServerError

    def _is_retryable_genai_error(exc: BaseException) -> bool:  # unused-ok: ImportError fallback stub for the real predicate above it: with google.genai absent there is nothing to classify, and the signature must mat
        """5xx (ServerError) always retryable; ClientError only for a 429 that can clear -- other 4xx
        (400 bad request, 401/403 auth) are permanent and must not be retried.

        A 429 whose quota is ``limit: 0`` is permanent too: measured live 2026-10-03, a free-tier key calling
        gemini-3.1-pro-preview gets ``RESOURCE_EXHAUSTED ... generate_content_free_tier_requests, limit: 0`` with a
        five-hour ``retryDelay``, and retrying it kept the call asleep forever instead of failing it.
        """
        if isinstance(exc, _GenaiServerError):
            return True
        if isinstance(exc, _GenaiClientError):
            return getattr(exc, "code", None) == 429 and not _ZERO_QUOTA.search(str(exc))
        return False
except ImportError:

    def _is_retryable_genai_error(exc: BaseException) -> bool:  # unused-ok: ImportError fallback stub for the real predicate above it: with google.genai absent there is nothing to classify, and th
        """google.genai.errors unavailable -- nothing to classify as retryable."""
        return False


# Finish reasons that mean the response was withheld by a policy filter. PROHIBITED_CONTENT, RECITATION, SPII and
# IMAGE_SAFETY were missed by the old "SAFETY"/"BLOCK" test and fell through to the generic empty-text error.
_BLOCKING_FINISH_REASONS = ("SAFETY", "BLOCK", "PROHIBITED_CONTENT", "RECITATION", "SPII")


def _may_pass(exc: BaseException) -> bool:
    """Whether a call that failed with ``exc`` may succeed when it is repeated: a status that passes, or a connection that failed.

    The errors of a connection come from the HTTP client that the SDK has under it, and only some of them are an ``OSError``: neither the ``ReadTimeout``
    of httpx nor a connection that the server closes, in any of the clients.
    """
    return isinstance(exc, (OSError, asyncio.TimeoutError)) or is_transport_error(exc) or _is_retryable_genai_error(exc)


async def _close_sdk_client(client: Any) -> None:
    """Close a ``genai.Client``, whose synchronous half has connections of its own, and the HTTP client that it was given, which it leaves alone."""
    client.close()
    await client.aio.aclose()
    await client.given_http_client.aclose()


class GeminiProvider(LLMProvider):
    """Google Gemini provider using the new google.genai SDK."""

    _provider_name = "Gemini"
    client = PerLoopHTTPClient(close=_close_sdk_client)

    # Pricing per 1M tokens: (input, output)
    # Source: https://ai.google.dev/gemini-api/docs/pricing
    # Verified 2026-05-01.
    #
    # NOTE: Gemini Pro models (2.5-pro and 3.1-pro-preview) have TIERED
    # pricing — prompts ≤200K tokens billed at the lower tier, >200K at
    # the higher tier. This table holds the lower tier; the upper one is
    # ``_LONG_CONTEXT_TIERS`` below, applied per call and by ``estimate_cost``.
    _PRICING: dict[str, tuple[float, float]] = {  # noqa: RUF012 -- intentional shared class-level pricing table, not a per-instance mutable-default bug
        # Re-checked 2026-09-26 against the same page. 3.7 / 3.8 Flash are priced through 2026-12-31; the page
        # announces $1.50 / $7.50 from 2027-01-01.
        "gemini-3.8-flash": (0.75, 3.75),
        "gemini-3.7-flash": (0.75, 3.75),
        # Re-checked 2026-10-03; these three are served (GET /v1beta/models) but had no row: 3.6 Flash took the
        # $0.25/$1.50 default, 3.5 Flash-Lite matched the 3.5 Flash prefix (5x its price), and the GA 3.1 Flash-Lite id
        # only resolved through the preview row's prefix with a warning.
        "gemini-3.6-flash": (0.75, 3.75),
        "gemini-3.5-flash-lite": (0.30, 2.50),
        "gemini-3.1-flash-lite": (0.25, 1.50),
        "gemini-3.5-flash": (1.50, 9.00),
        # Tier-2 (>200K): ($4.00, $18.00) — 2x input, 1.5x output.
        "gemini-3.1-pro-preview": (2.00, 12.00),
        "gemini-3.1-flash-lite-preview": (0.25, 1.50),
        "gemini-3-flash-preview": (0.50, 3.00),
        # Tier-2 (>200K): ($2.50, $15.00).
        "gemini-2.5-pro": (1.25, 10.00),
        "gemini-2.5-flash": (0.30, 2.50),
        "gemini-2.5-flash-lite": (0.10, 0.40),
    }
    # Cached input prices per 1M tokens (90% discount on input miss).
    # Plus storage at $1-4.50/hour depending on model.
    _CACHE_HIT_COST: dict[str, float] = {  # noqa: RUF012 -- intentional shared class-level pricing table, not a per-instance mutable-default bug
        "gemini-3.8-flash": 0.075,
        "gemini-3.7-flash": 0.075,
        "gemini-3.6-flash": 0.075,
        "gemini-3.5-flash-lite": 0.03,
        "gemini-3.1-flash-lite": 0.025,
        "gemini-3.5-flash": 0.15,
        "gemini-3.1-pro-preview": 0.20,
        "gemini-3.1-flash-lite-preview": 0.025,
        "gemini-3-flash-preview": 0.05,
        "gemini-2.5-pro": 0.125,
        "gemini-2.5-flash": 0.03,
        "gemini-2.5-flash-lite": 0.01,
    }
    _DEFAULT_PRICING = (0.25, 1.50)

    # The >200K-prompt tier of the Pro models, as multipliers on the <=200K rates (input x2, output x1.5, cached x2):
    # 2.5 Pro $2.50 / $15 / $0.25 against $1.25 / $10 / $0.125, 3.1 Pro $4 / $18 / $0.40 against $2 / $12 / $0.20,
    # applied to the whole request. Gemini bills no cache writes, so the write multiplier is never used.
    # A request's tier is set by ITS prompt size, so it is charged per call (``_add_long_context_surcharge``).
    _LONG_CONTEXT_THRESHOLD = 200_000
    _LONG_CONTEXT_TIERS: dict[str, LongContextTier] = {  # noqa: RUF012 -- intentional shared class-level pricing table
        "gemini-2.5-pro": LongContextTier(_LONG_CONTEXT_THRESHOLD, 2.0, 1.5, 2.0, 2.0),
        "gemini-3.1-pro-preview": LongContextTier(_LONG_CONTEXT_THRESHOLD, 2.0, 1.5, 2.0, 2.0),
    }

    # Per-request timeout. google-genai's own default is none at all, so a stalled connection held its semaphore
    # slot indefinitely; every other provider here pins one. Generous because a thinking model can think for minutes.
    _request_timeout_seconds: float = 600.0

    # Per-call "last successful call" state -- backed by contextvars via PerCallAttr, NOT plain
    # instance attributes. Regression fix (2026-07-21 audit round 2, HIGH): see identical
    # PerCallAttr usage + docstring in openai_compat.py / base.py -- generate_batch() fires N
    # concurrent self.generate() calls on one shared/cached provider instance, so a plain
    # attribute write from one in-flight request used to be visible to every other
    # concurrently-running request. ``total_cached_content_tokens`` is NOT converted -- it is
    # intentionally cumulative/summed across all calls.
    _last_usage: PerCallAttr = PerCallAttr(lambda: {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0})
    _last_finish_reason: PerCallAttr = PerCallAttr(lambda: None)
    last_safety_ratings: PerCallAttr = PerCallAttr(list)
    last_grounding_metadata: PerCallAttr = PerCallAttr(lambda: None)
    last_citation_metadata: PerCallAttr = PerCallAttr(lambda: None)
    last_function_calls: PerCallAttr = PerCallAttr(list)
    last_all_candidates: PerCallAttr = PerCallAttr(list)
    last_cached_content_tokens: PerCallAttr = PerCallAttr(lambda: 0)

    # A stored document stands in front of the prompt, and more candidates are a bigger request with a bigger bill.
    _ROUTE_KEYWORDS: Mapping[str, Any] = {"cached_content": None, "candidate_count": 1}

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.1-flash-lite-preview",
        max_concurrent: int = 10,
        candidate_count: int = 1,
        cached_content: str | None = None,
    ):
        if not GENAI_AVAILABLE:
            raise ImportError("google-genai package not installed. Run: pip install google-genai")

        self.api_key = resolve_api_key("Gemini", "GEMINI_API_KEY", api_key, get_llm_settings().gemini_api_key)

        _ = self.client  # makes the first one, so that settings which the SDK refuses are reported here
        self.model_name = model
        self._max_concurrent = max_concurrent
        # Per-call usage/safety/grounding/citation/function-call/candidate metadata:
        # PerCallAttr class-level descriptors (declared above __init__) provide the defaults;
        # nothing to initialize here.
        self.total_cached_content_tokens = 0
        # Cumulative session accounting, so get_session_cost() can report spend the same way every
        # other provider does. Without these the class had no get_session_cost at all, and a
        # provider-agnostic cost dashboard raised AttributeError on Gemini alone.
        self._call_count = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self._long_context_surcharge_usd = 0.0
        self._long_context_calls = 0
        # Phase-4 multi-candidate + cache support.
        # ``candidate_count``: how many response candidates to ask for in
        # one call (Gemini supports up to ~8). The first is returned by
        # ``generate()``; ``last_all_candidates`` holds the rest.
        # ``cached_content``: pass a Cached Content resource name (from
        # the Caching API) to skip re-paying the prompt-input rate on
        # cached prefixes; usage_metadata.cached_content_token_count
        # surfaces the saving in ``last_cached_content_tokens``.
        self._candidate_count = max(1, int(candidate_count))
        self._cached_content = cached_content

    def _new_client(self) -> Any:
        """An SDK client for this provider; each event loop gets one (see ``PerLoopHTTPClient``)."""
        import httpx

        tls = tls_context()
        # Left to itself the SDK takes aiohttp wherever that is installed. An aiohttp before 3.10 turned every error of the API into an AttributeError there,
        # a later one has the SDK repeat a call by itself, and both send the key on when they are redirected. The semaphore limits the connections.
        http_client = httpx.AsyncClient(verify=tls, limits=httpx.Limits())
        options = types.HttpOptions(
            # v1 has no cached contents and no names such as gemini-flash-latest, and it is what the SDK asks for by itself from 3.0 on
            # (https://aistudio.google.com/api-reference/api-versions).
            api_version="v1beta",
            timeout=int(self._request_timeout_seconds * 1000),  # MILLISECONDS
            httpx_async_client=http_client,
            # For its synchronous client and for websockets, which would read the certificates again, each of them.
            client_args={"verify": tls},
            async_client_args={"ssl": tls},
        )
        client = genai.Client(api_key=self.api_key, http_options=options)
        client.given_http_client = http_client
        return client

    def _family_limit(self, limits: "tuple[tuple[str, int], ...]", default: int | None) -> int | None:
        """The limit of the first model-name prefix in ``limits`` that the configured model matches, else ``default``."""
        for prefix, limit in limits:
            if self.model_name.startswith(prefix):
                return limit
        return default

    @property
    def context_window(self) -> int:
        """Maximum input context size in tokens for the configured model."""
        limit = self._family_limit((("gemini-2.5", 1_048_576), ("gemini-2.0", 1_048_576), ("gemini-3", 1_048_576)), None)
        return limit if limit is not None else 1_048_576

    @property
    def max_output_tokens(self) -> int | None:
        """The configured model's output ceiling for the families listed here, else None (``max_tokens`` is then omitted)."""
        return self._family_limit((("gemini-3", 65536), ("gemini-2.5", 65536), ("gemini-2.0", 8192)), None)

    def supports_json_mode(self) -> bool:
        """Gemini 2.0+ accepts ``response_mime_type="application/json"``
        (mapped from our ``json_mode=True`` kwarg in ``generate``).
        Earlier 1.x models did not — but pyutilz no longer ships
        defaults pointing there, so True is safe across the supported
        catalogue."""
        return True

    def supports_json_schema(self) -> bool:
        """Gemini constrains output to a JSON schema (``response_json_schema``) on the 2.x and 3.x models this provider targets."""
        return True

    def _get_pricing(self) -> tuple[float, float]:
        """``(input, output)`` per 1M, warning ONCE per unknown model before the default is used.

        The shared resolver warns on a prefix match but returns the default silently on a complete miss, so an
        unknown model was priced at the Flash-Lite default with nothing in the log.
        """
        model = self.model_name
        if longest_prefix_lookup(model, self._PRICING, None) is None and model not in GeminiProvider._warned_unknown_models:
            GeminiProvider._warned_unknown_models.add(model)
            logger.warning("Gemini pricing for %r is unknown; using the default %s per 1M. Cost estimates may be off.", model, self._DEFAULT_PRICING)
        return super()._get_pricing()

    _warned_unknown_models: set[str] = set()  # noqa: RUF012 -- intentional shared class-level dedupe set (warn once per model name)

    def _current_pricing(self) -> Pricing:
        """The current model's :class:`Pricing`: ``_get_pricing`` rates, the prefix-matched cached rate, and the Pro tier."""
        in_rate, out_rate = self._get_pricing()
        cache_rate = longest_prefix_lookup(self.model_name, self._CACHE_HIT_COST, in_rate)
        return Pricing(in_rate, out_rate, cache_rate, long_context=self._long_context_tier())

    def _long_context_tier(self) -> LongContextTier | None:
        """The current model's tier: its own row or a versioned id of it (``gemini-2.5-pro-002``), never a sibling.

        Not ``longest_prefix_lookup``: its trimmed-prefix stage turns ``gemini-2.5-pro`` into ``gemini-2.5`` and so gave
        every 2.5 Flash / Flash-Lite call above 200K the Pro surcharge, though Flash has no long-context tier.
        """
        model = self.model_name
        keys = [k for k in self._LONG_CONTEXT_TIERS if model == k or model.startswith(k + "-")]
        return self._LONG_CONTEXT_TIERS[max(keys, key=len)] if keys else None

    def _add_long_context_surcharge(self, prompt_tokens: int, cached: int, output_tokens: int) -> None:
        """Charge a >200K-prompt call the difference between the Pro long-context tier and the base rates."""
        tier = self._long_context_tier()
        if tier is None or not tier.applies(prompt_tokens):
            return
        extra_in, extra_out = long_context_surcharge(self._current_pricing(), prompt_tokens, output_tokens, cache_read=cached)
        self._long_context_surcharge_usd = getattr(self, "_long_context_surcharge_usd", 0.0) + extra_in + extra_out
        self._long_context_calls = getattr(self, "_long_context_calls", 0) + 1

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost in USD (cache-miss pricing), at the Pro long-context tier when ``input_tokens`` exceeds 200K."""
        tier = self._long_context_tier()
        if tier is not None and tier.applies(input_tokens):
            return sum(price_call(self._current_pricing(), input_tokens, output_tokens))
        return super().estimate_cost(input_tokens, output_tokens)

    async def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.3,
        max_tokens: int = 0,
        images: list[str] | None = None,
        thinking: bool | str | int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate structured JSON output, using Gemini's NATIVE JSON mode (and, given ``json_schema``, a constrained schema).

        Without this override, base.generate_json forwarded no generate_kwargs, so ``json_mode``
        stayed False and ``response_mime_type="application/json"`` was never sent: a caller
        branching on ``supports_json_mode()`` got prompt-steering only, and any prose-wrapped
        output that extract_json then mis-parsed looked like a model failure.
        """
        # Gemini IS a vision model, and since 2026-09-04 this provider inlines pictures properly
        # rather than refusing them. Forwarded only when non-empty, so a text-only call reaches
        # `generate` with the identical argument list it always did. The images NotImplementedError
        # that origin/master added here alongside `thinking` is deliberately NOT taken: it predates
        # the vision path and would re-refuse what this provider now supports.
        extra: dict[str, Any] = {"images": images} if images else {}
        if thinking is not None:
            extra["thinking"] = thinking
        if json_schema is not None:
            extra["json_schema"] = json_schema
        return await self._generate_json_via(prompt, system, temperature, max_tokens, json_mode=True, **extra)

    def get_session_cost(self) -> dict[str, Any]:
        """Return cumulative token usage and cost breakdown for this session.

        Cached prompt tokens are billed at the ``_CACHE_HIT_COST`` rate (which was otherwise
        unreferenced dead code) rather than the full input rate.
        """
        in_rate, out_rate = self._get_pricing()
        cache_hit = min(self.total_cached_content_tokens, self.total_prompt_tokens)
        cache_miss = self.total_prompt_tokens - cache_hit
        # Prefix-matched, like the base rates from ``_get_pricing`` just above: an exact
        # ``dict.get`` silently fell back to the FULL input rate for any versioned id
        # (``gemini-2.5-flash-002``), over-reporting a heavily cached session ~10x with no log
        # line (2026-09-03 audit F33).
        cache_rate = longest_prefix_lookup(self.model_name, self._CACHE_HIT_COST, in_rate)
        input_cost = (cache_miss / 1_000_000) * in_rate + (cache_hit / 1_000_000) * cache_rate
        output_cost = ((self.total_completion_tokens + self.total_reasoning_tokens) / 1_000_000) * out_rate
        surcharge = getattr(self, "_long_context_surcharge_usd", 0.0)
        return {
            "calls": self._call_count,
            "prompt_tokens": self.total_prompt_tokens,
            "cache_hit_tokens": cache_hit,
            "cache_miss_tokens": cache_miss,
            "completion_tokens": self.total_completion_tokens,
            "reasoning_tokens": self.total_reasoning_tokens,
            "input_cost_usd": input_cost,
            "output_cost_usd": output_cost,
            "long_context_surcharge_usd": surcharge,
            "long_context_calls": int(getattr(self, "_long_context_calls", 0) or 0),
            "total_cost_usd": input_cost + output_cost + surcharge,
        }

    def _build_generate_config(
        self,
        max_tokens: int | None,
        temperature: float | None,
        system: str | None,
        json_mode: bool,
        json_schema: dict[str, Any] | None,
        thinking: bool | str | int | None,
    ) -> types.GenerateContentConfig:
        """The ``GenerateContentConfig`` for one call: sampling, system instruction, JSON constraints, thinking and cache options."""
        config_kwargs: dict[str, Any] = {
            **({} if temperature is None else {"temperature": temperature}),  # `None` lets Gemini apply its own
            **({} if max_tokens is None or max_tokens == 0 else {"max_output_tokens": max_tokens}),  # None: the model's own limit applies
            "system_instruction": system if system else None,
            "response_mime_type": "application/json" if json_mode or json_schema is not None else None,
        }
        if json_schema is not None:
            inner = json_schema.get("schema")
            config_kwargs["response_json_schema"] = inner if isinstance(inner, dict) and ("name" in json_schema or "strict" in json_schema) else json_schema
        # Phase-4 multi-candidate + cached-content support. Skip
        # ``candidate_count`` when 1 (the SDK default) so the request
        # body stays unchanged for the common path.
        if self._candidate_count > 1:
            config_kwargs["candidate_count"] = self._candidate_count
        if self._cached_content:
            config_kwargs["cached_content"] = self._cached_content
        thinking_kwargs = gemini_thinking_config(thinking, self.model_name)
        if thinking_kwargs is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)
        return types.GenerateContentConfig(**config_kwargs)

    def _record_gemini_usage(self, response: Any) -> None:
        """Fold the response's ``usage_metadata`` into the last-call usage and the running totals (no-op when absent)."""
        um = getattr(response, "usage_metadata", None)
        if um:
            self._last_usage = {
                "input_tokens": getattr(um, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(um, "candidates_token_count", 0) or 0,
                "reasoning_tokens": getattr(um, "thoughts_token_count", 0) or 0,
                "cached_content_token_count": (getattr(um, "cached_content_token_count", 0) or 0),
            }
            self.last_cached_content_tokens = self._last_usage["cached_content_token_count"]
            self.total_cached_content_tokens += self.last_cached_content_tokens
            self._call_count += 1
            self.total_prompt_tokens += self._last_usage["input_tokens"]
            self.total_completion_tokens += self._last_usage["output_tokens"]
            self.total_reasoning_tokens += self._last_usage["reasoning_tokens"]
            self._add_long_context_surcharge(
                self._last_usage["input_tokens"],
                self._last_usage["cached_content_token_count"],
                self._last_usage["output_tokens"] + self._last_usage["reasoning_tokens"],
            )

    def _raise_if_blocked(self, response: Any, fr: str) -> None:
        """Raise LLMSafetyBlockError when the prompt or the response was blocked by a safety filter (``fr`` is the upper-cased finish reason)."""
        if not response.candidates:
            # The PROMPT was blocked before any candidate existed; the reason lives on prompt_feedback, which was
            # never read, so the error said only "likely safety block".
            feedback = getattr(response, "prompt_feedback", None)
            block_reason = getattr(feedback, "block_reason", None)
            if block_reason is not None:
                raise LLMSafetyBlockError(
                    f"Gemini blocked the prompt (block_reason={block_reason})",
                    raw_text=None,
                    details={
                        "finish_reason": self._last_finish_reason,
                        "block_reason": str(block_reason),
                        "block_reason_message": getattr(feedback, "block_reason_message", None),
                        "safety_ratings": self.last_safety_ratings,
                    },
                )
        if any(marker in fr for marker in _BLOCKING_FINISH_REASONS):
            raise LLMSafetyBlockError(
                f"Gemini blocked response by safety filter (finish_reason={self._last_finish_reason})",
                raw_text=None,
                details={
                    "finish_reason": self._last_finish_reason,
                    "safety_ratings": self.last_safety_ratings,
                },
            )

    @lazy_retry(retry_if(_may_pass))
    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int = 0,
        json_mode: bool = False,
        images: list[str] | None = None,
        thinking: bool | str | int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Generate text using Gemini.

        Args:
            prompt: The user message to send.
            system: Optional system instruction.
            temperature: Sampling temperature.
            max_tokens: Output-token ceiling; 0 uses the model's own ceiling, and when none is known the field is omitted.
            json_mode: Ask for `application/json` back.
            images: ``data:`` URIs to show the model, inlined as google-genai ``Part`` objects --
                neither the OpenAI ``image_url`` shape nor Anthropic's ``source`` block, both of
                which this SDK rejects. Absent or empty, ``contents`` stays the plain string it has
                always been and the request body is unchanged.
            thinking: Reasoning request (see `normalize_thinking`). Gemini 3 takes it as ``thinking_level``
                (minimal/low/medium/high; "off" is the model's lowest level, since Gemini 3 cannot disable thinking),
                Gemini 2.5 as ``thinking_budget`` with the budgets the Claude providers use. None leaves the model's
                default. See `gemini_thinking_config`.
            json_schema: A JSON schema (bare, or OpenAI's ``{"name", "strict", "schema"}`` wrapper) the answer is
                constrained to, sent as ``response_json_schema`` with ``application/json``.

        Returns:
            the text of the model's answer.
        """
        self._reset_per_call_state()
        budget: int | None = max_tokens if max_tokens > 0 else None  # no ceiling substituted: the field is omitted and the route decides
        budget = self.fit_max_tokens_to_context(budget, prompt, system)
        async with self.semaphore:
            contents = build_gemini_parts(prompt, images)
            config = self._build_generate_config(budget, temperature, system, json_mode, json_schema, thinking)

            # Native async client (google-genai's own .aio surface) instead of offloading the
            # sync client to a dedicated ThreadPoolExecutor: avoids consuming a thread-pool
            # worker per concurrent call and integrates more naturally with asyncio cancellation.
            response = await self.client.aio.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config,
            )

            if response.candidates:
                self._last_finish_reason = str(getattr(response.candidates[0], "finish_reason", "unknown"))
            else:
                self._last_finish_reason = "unknown"

            # Capture safety ratings, grounding, citations, function calls
            # from candidate[0]. Saves callers from re-parsing the raw
            # response object themselves.
            self._capture_candidate_metadata(response)

            self._record_gemini_usage(response)

            # Safety-filter detection: Gemini returns finish_reason=SAFETY
            # when the response is blocked. response.text may be empty or
            # raise when accessed; handle both. We surface the per-category
            # safety_ratings (HARASSMENT / HATE_SPEECH / SEXUALLY_EXPLICIT
            # / DANGEROUS_CONTENT) so callers know WHICH category fired.
            _fr = self._last_finish_reason.upper() if isinstance(self._last_finish_reason, str) else ""
            self._raise_if_blocked(response, _fr)
            # Checked BEFORE the empty-text branches below: a thinking-enabled model with a tight
            # max_tokens returns finish_reason=MAX_TOKENS with empty text, and reporting that as
            # LLMSafetyBlockError ("do not retry") permanently abandoned a call whose documented
            # remedy is "double max_tokens and re-issue".
            if "MAX_TOKENS" in _fr:
                # partial_text carries whatever was already generated (and paid for) so a caller
                # catching this can salvage it, exactly as Anthropic and openai_compat do --
                # Gemini alone used to hand back an empty string (2026-09-03 audit F34).
                try:
                    partial = response.text or ""
                except (ValueError, AttributeError) as text_exc:
                    # WARNING, not a silent "": an empty partial_text otherwise reads downstream as
                    # "the model generated nothing before the cap", which is a measurement, when in
                    # fact the salvage attempt itself failed and the truth is simply unknown.
                    logger.warning("Could not read partial text off a truncated Gemini response; reporting it as empty: %s", text_exc)
                    partial = ""
                raise LLMTruncationError(
                    f"Gemini response truncated by max_tokens (finish_reason={self._last_finish_reason})",
                    finish_reason=self._last_finish_reason,
                    partial_text=partial,
                )
            try:
                text_out = response.text
            except (ValueError, AttributeError) as exc:
                # Accessing .text on a blocked/empty candidate raises
                raise LLMSafetyBlockError(
                    f"Gemini response has no text (likely safety block): {exc}",
                    details={
                        "finish_reason": self._last_finish_reason,
                        "safety_ratings": self.last_safety_ratings,
                    },
                )
            if not text_out:
                raise LLMSafetyBlockError(
                    "Gemini returned empty text (likely safety block)",
                    details={
                        "finish_reason": self._last_finish_reason,
                        "safety_ratings": self.last_safety_ratings,
                    },
                )
            return text_out  # type: ignore[no-any-return]  # untyped upstream source (google.genai response text); return value verified correct at runtime

    def _capture_candidate_metadata(self, response: Any) -> None:
        """Stash safety ratings / grounding / citation / function-call info
        from ``response.candidates[0]`` onto ``last_*`` attributes.

        Without this, Google Search grounding sources, citation segments,
        and function_calls all silently disappear -- pyutilz's previous
        wrapper extracted only ``.text``. Best-effort: any failure leaves
        the previous snapshot in place.
        """
        try:
            candidates = getattr(response, "candidates", None) or []
            if not candidates:
                self.last_safety_ratings = []
                self.last_grounding_metadata = None
                self.last_citation_metadata = None
                self.last_function_calls = []
                # Cleared too (2026-09-03 audit F35): assigned only on the success path below, it
                # used to leave a safety-blocked call reading the PREVIOUS call's candidates.
                self.last_all_candidates = []
                return
            cand = candidates[0]
            ratings = getattr(cand, "safety_ratings", None) or []
            self.last_safety_ratings = [
                {
                    "category": str(getattr(r, "category", "")),
                    "probability": str(getattr(r, "probability", "")),
                    "blocked": bool(getattr(r, "blocked", False)),
                }
                for r in ratings
            ]
            grounding = getattr(cand, "grounding_metadata", None)
            self.last_grounding_metadata = grounding
            citation = getattr(cand, "citation_metadata", None)
            self.last_citation_metadata = citation

            calls: list[dict[str, Any]] = []
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    calls.append({
                        "name": getattr(fc, "name", ""),
                        "args": dict(getattr(fc, "args", {}) or {}),
                    })
            self.last_function_calls = calls
            # Preserve raw additional candidates for callers that requested
            # multi-candidate generation.
            self.last_all_candidates = list(candidates)
        except Exception as exc:
            logger.debug("Gemini candidate metadata capture failed: %s", exc)

    def _classify_batch_exception(self, exc: Exception) -> dict[str, Any] | None:
        """Tag safety-block exceptions with an ``error_type`` so batch callers can branch without parsing error strings; returns None for other exception types."""
        # Safety blocks are the single most common Gemini failure mode.
        # Tag them so batch callers can branch on ``error_type`` without
        # re-parsing the error string.
        if isinstance(exc, LLMSafetyBlockError):
            return {"error_type": "safety_block"}
        return None

    async def count_tokens(self, text: str) -> int:
        """Count tokens using Gemini's tokenizer.

        Makes a network call to the Gemini API. Falls back to tiktoken on any
        transient API failure so a temporary outage doesn't block calling
        code (cl100k_base diverges from Gemini's tokenizer but is a usable
        estimate for budgeting), with a WARNING the first time. A permanent refusal
        (bad key, unknown model) is raised, as in ``AnthropicProvider.count_tokens``.
        """
        try:
            result = await self.client.aio.models.count_tokens(
                model=self.model_name,
                contents=text,
            )
            if result.total_tokens is None:
                raise ValueError("Gemini count_tokens returned no total_tokens")
            return int(result.total_tokens)
        except Exception as exc:
            return self._estimate_after_failed_count(text, exc)

    async def get_account_credits(self) -> dict:
        """Not supported for Gemini: always raises NotImplementedError since account balance lives in GCP Cloud Billing, not the Gemini API."""
        # Gemini billing rides on Google Cloud — credit / spend lives in the
        # Cloud Billing API, which uses GCP service-account auth, not the
        # Gemini API key we're holding. Mixing the two would expand scope
        # significantly and isn't symmetric with what other providers offer.
        raise NotImplementedError(
            "Gemini billing is GCP-based — there is no balance endpoint "
            "reachable with a Gemini API key. Check console.cloud.google.com/billing "
            "or use the Cloud Billing API with separate GCP credentials."
        )

    async def check_account_limits(self) -> dict:
        """Not supported for Gemini: always raises NotImplementedError since per-key rate limits are managed via GCP quotas, not exposed by the API."""
        raise NotImplementedError("Gemini does not expose per-key rate limits via API. " "Quotas are GCP-side at console.cloud.google.com/iam-admin/quotas.")
