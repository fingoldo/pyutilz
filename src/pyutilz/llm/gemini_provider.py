"""Google Gemini LLM provider using the new google.genai SDK."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping
from typing import Any

from pyutilz.core._log_throttle import ONCE, log_throttle
from pyutilz.llm import _model_names
from pyutilz.llm.config import get_llm_settings, resolve_api_key
from pyutilz.llm.exceptions import LLMSafetyBlockError, LLMTruncationError, LLMUnparseableResponseError
from pyutilz.llm._client_errors import is_transport_error
from pyutilz.llm._gemini_models import GEMINI_MODELS, GeminiModelSpec, gemini_model_spec, gemini_row_name, known_gemini_model, nearest_gemini_model
from pyutilz.llm._openai_compat_http import status_is_transient, unparseable_reply
from pyutilz.llm._retry import lazy_retry, retry_if
from pyutilz.llm._messages import build_gemini_parts
from pyutilz.llm._pricing import Pricing, long_context_surcharge, price_call
from pyutilz.llm._tls import tls_context
from pyutilz.llm.base import LLMProvider, PerCallAttr, PerLoopHTTPClient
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
        """Whether an error of the API has a status that passes. The rule is the one of all providers, see ``status_is_transient``.

        A 429 whose quota is ``limit: 0`` is permanent: measured live 2026-10-03, a free-tier key calling
        gemini-3.1-pro-preview gets ``RESOURCE_EXHAUSTED ... generate_content_free_tier_requests, limit: 0`` with a
        five-hour ``retryDelay``, and retrying it kept the call asleep forever instead of failing it.
        """
        code = getattr(exc, "code", None) if isinstance(exc, (_GenaiServerError, _GenaiClientError)) else None
        return isinstance(code, int) and status_is_transient(code) and not (code == 429 and _ZERO_QUOTA.search(str(exc)))
except ImportError:

    def _is_retryable_genai_error(exc: BaseException) -> bool:  # unused-ok: ImportError fallback stub for the real predicate above it: with google.genai absent there is nothing to classify, and th
        """google.genai.errors unavailable -- nothing to classify as retryable."""
        return False


# Finish reasons that mean the response was withheld by a policy filter. PROHIBITED_CONTENT, RECITATION, SPII and
# IMAGE_SAFETY were missed by the old "SAFETY"/"BLOCK" test and fell through to the generic empty-text error.
_BLOCKING_FINISH_REASONS = ("SAFETY", "BLOCK", "PROHIBITED_CONTENT", "RECITATION", "SPII")


def _may_pass(exc: BaseException) -> bool:
    """Whether a call that failed with ``exc`` may succeed when it is repeated: a status that passes, a connection that failed, or a reply without an answer.

    The errors of a connection come from the HTTP client that the SDK has under it, and only some of them are an ``OSError``: neither the ``ReadTimeout``
    of httpx nor a connection that the server closes, in any of the clients.
    """
    return isinstance(exc, (OSError, asyncio.TimeoutError, LLMUnparseableResponseError)) or is_transport_error(exc) or _is_retryable_genai_error(exc)


async def _close_sdk_client(client: Any) -> None:
    """Close a ``genai.Client``, whose synchronous half has connections of its own, and the HTTP client that it was given, which it leaves alone.

    A client that a caller has assigned has none from here.
    """
    client.close()
    await client.aio.aclose()
    http_client = getattr(client, "given_http_client", None)
    if http_client is not None:
        await http_client.aclose()


class GeminiProvider(LLMProvider):
    """Google Gemini provider using the new google.genai SDK."""

    _provider_name = "Gemini"
    client = PerLoopHTTPClient(close=_close_sdk_client)

    #: The key in the table of the model that answered (see ``_note_served_model``); None before the first answer.
    _served_model: str | None = None
    #: What the calls of the session cost beyond the prices in the table (see ``_add_price_change``).
    _extra_input_usd: float = 0.0
    _extra_output_usd: float = 0.0
    total_cache_write_tokens: int = 0

    # Per-request timeout. google-genai's own default is none at all, so a stalled connection held its semaphore
    # slot indefinitely; every other provider here pins one. Generous because a thinking model can think for minutes:
    # Google asks for "at least 15 minutes" for Gemini Carbon.
    _request_timeout_seconds: float = 1200.0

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
        model: str = "gemini-3.5-flash-lite",
        max_concurrent: int = 10,
        candidate_count: int = 1,
        cached_content: str | None = None,
    ):
        if not GENAI_AVAILABLE:
            raise ImportError("google-genai package not installed. Run: pip install google-genai")

        self.api_key = resolve_api_key("Gemini", "GEMINI_API_KEY", api_key, get_llm_settings().gemini_api_key)

        _ = self.client  # makes the first one, so that settings which the SDK refuses are reported here
        self.model_name = model
        known = known_gemini_model(model)
        _model_names.announce_shutdown(self._provider_name, model, None if known is None else GEMINI_MODELS[known].shutdown)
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
        # one call (up to 8 on the 2.5 models; Gemini 3 and later do not support it). The first is returned by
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
        if getattr(client, "vertexai", False) is True:
            # Switched on in the environment. Vertex AI has other versions, and there the SDK asks for the right one by itself.
            client.close()
            client = genai.Client(api_key=self.api_key, http_options=options.model_copy(update={"api_version": None}))
        client.given_http_client = http_client
        return client

    @property
    def context_window(self) -> int:
        """How many tokens the configured model reads at most."""
        return gemini_model_spec(self.model_name).context_window

    @property
    def max_output_tokens(self) -> int | None:
        """How many tokens one answer of the configured model has at most, its thinking included; None when that is not known."""
        known = known_gemini_model(self.model_name) is not None or nearest_gemini_model(self.model_name) is not None
        return gemini_model_spec(self.model_name).max_output if known else None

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

    def _priced_as(self) -> GeminiModelSpec:
        """The row whose prices apply: that of the model which answered, or of the configured one before the first answer.

        A model that the table lacks is priced as the nearest one, with one warning.
        """
        if self._served_model is not None:
            return GEMINI_MODELS[self._served_model]
        name = gemini_row_name(self.model_name)
        if known_gemini_model(self.model_name) is None and log_throttle(f"gemini.unknown_model:{self.model_name}", ONCE):
            logger.warning("Gemini pricing for %r is unknown; pricing it at %s rates. Cost estimates may be off.", self.model_name, name)
        return GEMINI_MODELS[name]

    def _current_pricing(self) -> Pricing:
        """What the model costs today, with its rates for long prompts and for cache writes."""
        return self._priced_as().pricing(_model_names.today())

    def _get_pricing(self) -> tuple[float, float]:
        """``(input, output)`` per 1M tokens, as of today."""
        pricing = self._current_pricing()
        return pricing.input, pricing.output

    def _note_served_model(self, response: Any) -> None:
        """Remember which model answered, since its prices are the ones that are billed.

        Google answers the names of several older models with a newer one "at" the rates of that one, and moves an alias such as ``gemini-flash-latest``
        from model to model.
        """
        version = getattr(response, "model_version", None)
        served = known_gemini_model(version) if isinstance(version, str) else None
        if served is None or served == self._served_model:
            return
        self._served_model = served
        if GEMINI_MODELS[served].listed != gemini_model_spec(self.model_name).listed:
            logger.warning("Gemini answered %r with %r; pricing this session at %s rates.", self.model_name, version, served)

    def _add_long_context_surcharge(self, prompt_tokens: int, cached: int, output_tokens: int) -> None:
        """Charge a call with a long prompt the difference between the dearer rates of its model and the usual ones."""
        pricing = self._current_pricing()
        if pricing.long_context is None or not pricing.long_context.applies(prompt_tokens):
            return
        extra_in, extra_out = long_context_surcharge(pricing, prompt_tokens, output_tokens, cache_read=cached)
        self._long_context_surcharge_usd = getattr(self, "_long_context_surcharge_usd", 0.0) + extra_in + extra_out
        self._long_context_calls = getattr(self, "_long_context_calls", 0) + 1

    def _add_price_change(self, prompt_tokens: int, cached: int, output_tokens: int) -> None:
        """Add what a call costs today beyond the prices in the table: an announced change that applies by now, and tokens written to the cache."""
        spec, day = self._priced_as(), _model_names.today()
        written = spec.tokens_written(prompt_tokens, cached, day)
        usual_in, usual_out = price_call(spec.listed._replace(long_context=None), prompt_tokens, output_tokens, cached)
        now_in, now_out = price_call(spec.pricing(day)._replace(long_context=None), prompt_tokens, output_tokens, cached, written)
        self.total_cache_write_tokens += written
        self._extra_input_usd += now_in - usual_in
        self._extra_output_usd += now_out - usual_out

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """What a call costs today in USD when nothing of its prompt is in the cache."""
        spec, day = self._priced_as(), _model_names.today()
        return sum(price_call(spec.pricing(day), input_tokens, output_tokens, cache_write=spec.tokens_written(input_tokens, 0, day)))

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
        """Return cumulative token usage and cost breakdown for this session, each call at the prices of its day.

        Cached prompt tokens are billed at the cached rate. ``cache_write_tokens`` are those among the ``cache_miss_tokens`` that count as written to the
        cache at the dearer rate for that (from 2027-01-12, on Gemini 4): the API does not report them.
        """
        cache_hit = min(self.total_cached_content_tokens, self.total_prompt_tokens)
        # The listed prices on the totals are exact, since they are linear. What depends on the prompt or the day of a call was added call by call.
        listed = self._priced_as().listed._replace(long_context=None)
        input_cost, output_cost = price_call(
            listed, self.total_prompt_tokens, self.total_completion_tokens, cache_read=cache_hit, reasoning=self.total_reasoning_tokens
        )
        input_cost += self._extra_input_usd
        output_cost += self._extra_output_usd
        surcharge = getattr(self, "_long_context_surcharge_usd", 0.0)
        return {
            "calls": self._call_count,
            "prompt_tokens": self.total_prompt_tokens,
            "cache_hit_tokens": cache_hit,
            "cache_miss_tokens": self.total_prompt_tokens - cache_hit,
            "cache_write_tokens": self.total_cache_write_tokens,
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
        self._note_served_model(response)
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
            billed = (
                self._last_usage["input_tokens"],
                self._last_usage["cached_content_token_count"],
                self._last_usage["output_tokens"] + self._last_usage["reasoning_tokens"],
            )
            self._add_long_context_surcharge(*billed)
            self._add_price_change(*billed)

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
                raw_text=self._text_before_block(response),
                details={
                    "finish_reason": self._last_finish_reason,
                    "safety_ratings": self.last_safety_ratings,
                },
            )

    @staticmethod
    def _text_before_block(response: Any) -> str | None:
        """What had been written when a filter cut the answer: it is paid for. None when there is none."""
        try:
            return response.text or None
        except (ValueError, AttributeError) as exc:  # the SDK refuses .text on a candidate without parts
            logger.warning("The text of a blocked Gemini answer cannot be read: %s: %s", type(exc).__name__, exc)
            return None

    async def _response_to(self, contents: Any, config: Any) -> Any:
        """What the API answers to one request, as an object of the SDK.

        Args:
            contents: The contents of the request.
            config: The generation config.

        Returns:
            The response object.

        Raises:
            LLMUnparseableResponseError: the status is 200, but the body is empty or no JSON, such as the page of a proxy. The SDK makes a response with
                nothing in it out of an empty one. A prompt that is blocked has a reason in its feedback, and tokens that were read.
        """
        try:
            # Native async client (google-genai's own .aio surface) instead of offloading the
            # sync client to a dedicated ThreadPoolExecutor: avoids consuming a thread-pool
            # worker per concurrent call and integrates more naturally with asyncio cancellation.
            response = await self.client.aio.models.generate_content(model=self.model_name, contents=contents, config=config)
        except json.JSONDecodeError as exc:
            raise unparseable_reply(f"Gemini returned a non-JSON body: {exc}", exc.doc) from exc
        if not any(getattr(response, name, None) for name in ("candidates", "prompt_feedback", "usage_metadata")):
            raise LLMUnparseableResponseError("Gemini returned a response with nothing in it", status_code=200)
        return response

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
            thinking: Reasoning request (see `normalize_thinking`). Gemini 3 and later take it as ``thinking_level``
                (minimal/low/medium/high/xhigh; one that the model lacks becomes the next one that it has, and "off" is its
                lowest level, since these models cannot disable thinking), Gemini 2.5 as ``thinking_budget`` with the budgets
                the Claude providers use. None leaves the model's default. See `gemini_thinking_config`.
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

            response = await self._response_to(contents, config)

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
