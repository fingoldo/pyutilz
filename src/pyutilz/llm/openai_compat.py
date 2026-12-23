"""Base class for OpenAI-compatible LLM providers (DeepSeek, xAI, etc.).

Consolidates the shared HTTP + retry + token-tracking logic that was
duplicated across deepseek_provider.py and xai_provider.py.
Subclasses override a small set of hooks for provider-specific behaviour.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.dev.logginglib import ONCE, log_throttle
from pyutilz.llm._openai_compat_body import RequestBodyMixin
from pyutilz.llm._openai_compat_stream import StreamingMixin
from pyutilz.llm.exceptions import LLMProviderError, LLMRefusalError, LLMTruncationError
from pyutilz.llm._retry import lazy_retry
from pyutilz.llm._thinking import ThinkingControlMixin
from pyutilz.llm._timeouts import DerivedTimeoutMixin
from pyutilz.llm import _reasoning
from pyutilz.llm.base import LLMProvider, PerCallAttr
from pyutilz.llm._openai_compat_http import (  # noqa: F401 -- re-exported: this module stays the public facade for these helpers
    _JSONDecodeError,
    LLMStreamInterruptedError,
    _accumulate_stream_tool_calls,
    _is_retryable_http_error,
    _json_loads,
    content_text,
    first_choice,
    http_retry_policy,
    merge_extra_body,
    parse_response_envelope,
    parse_retry_after,
    raise_for_error_in_body,
    raise_for_finish_reason,
    raise_for_status_with_reason,
    reason_in_body,
    refused_request_error,
    status_is_transient,
    wait_honoring_retry_after,
)

# Also the public home the providers import `Pricing` from; it lives in `_pricing.py` for the line budget.
from pyutilz.llm._pricing import LongContextTier, Pricing, long_context_surcharge, price_call
from pyutilz.text.secrets_scrub import log_excerpt

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider(RequestBodyMixin, _reasoning.ReasoningCaptureMixin, StreamingMixin, DerivedTimeoutMixin, ThinkingControlMixin, LLMProvider):
    """Base for providers exposing an OpenAI-compatible chat/completions API.

    Subclasses MUST define:
        _base_url          — e.g. "https://api.deepseek.com"
        _provider_name     — e.g. "DeepSeek"
        _max_tokens_map    — dict[model_name, max_output_tokens]
        _default_max_tokens — fallback when model not in map; None = unknown, the request omits max_tokens
        _input_cost_per_1m(model)  — input pricing
        _output_cost_per_1m(model) — output pricing
        _cache_hit_cost_per_1m(model) — cache-hit input pricing

    Subclasses MAY override:
        _handle_special_status(resp) — raise on provider-specific HTTP codes
        _compute_billed_output(compl, reasoning) — billing semantics
        _get_timeout(model) — request timeout in seconds
    """

    # ── subclass configuration (override in subclass) ────────────────
    _base_url: str
    _provider_name: str
    _max_tokens_map: dict[str, int] = {}  # noqa: RUF012 -- intentional shared class-level lookup table (subclasses override with their own), not a per-instance mutable-default bug
    _default_max_tokens: int | None = None  # None: no catalogue ceiling known, so max_tokens is omitted from the request

    # Per-call "last successful call" state -- backed by contextvars via PerCallAttr, NOT plain
    # instance attributes. Regression fix (2026-07-21 audit round 2, HIGH): generate_batch() fires
    # N concurrent self.generate() calls on one shared/cached provider instance
    # (llm.factory.get_llm_provider's cache); a plain attribute write from one in-flight request
    # was visible to every other concurrently-running request reading the same attribute (see
    # PerCallAttr's docstring in base.py for the confirmed repro). A direct, non-batched
    # ``await provider.generate(...)`` is unaffected -- no task boundary is crossed between the
    # write and the caller's immediately-following read.
    _last_usage: PerCallAttr = PerCallAttr(lambda: {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0})
    # The reasoning tokens of the MOST RECENT POST alone. `_last_usage` sums a call's POSTs (a re-issue
    # is billed too), and a diagnostic about one empty completion must name that completion's own count.
    _last_post_reasoning_tokens: PerCallAttr = PerCallAttr(lambda: 0)
    _last_finish_reason: PerCallAttr = PerCallAttr(lambda: None)
    last_tool_calls: PerCallAttr = PerCallAttr(list)
    last_citations: PerCallAttr = PerCallAttr(list)
    # Same treatment: as a plain attribute this flag reported another concurrent call's
    # strict-schema outcome, so a caller skipping enum validation on True could accept
    # unvalidated output.
    _last_json_schema_applied: PerCallAttr = PerCallAttr(lambda: False)

    # True when a json_mode call came back with NO content and was re-issued without response_format.
    last_json_mode_fallback: PerCallAttr = PerCallAttr(bool)

    # Rate-limit headers of the response THIS call received (audit F32): as a plain attribute on a
    # shared instance, a concurrent request's 429 window was readable as this one's.
    last_rate_limits: PerCallAttr = PerCallAttr(dict)

    _PERCALL_METADATA_ATTRS: tuple[str, ...] = (*LLMProvider._PERCALL_METADATA_ATTRS, "_last_json_schema_applied", "last_json_mode_fallback")

    def __init__(
        self,
        api_key: str,
        model: str,
        max_concurrent: int = 10,
    ):
        if httpx is None:
            raise ImportError(f'{self._provider_name} needs httpx: pip install "pyutilz[llm]"', name="httpx")
        # A key read from a file or a console often ends in a line break. No HTTP header can hold one: every request would fail, and be repeated.
        self.api_key = api_key.strip()
        self.model_name = model
        self._max_concurrent = max_concurrent

        timeout_s = self._get_timeout(model)
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

        # Cumulative token counters
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cache_hit_tokens = 0
        self.total_reasoning_tokens = 0
        # Prompt-cache WRITE tokens (part of prompt_tokens), from the usage block when the provider reports them.
        self.total_cache_write_tokens = 0
        self._call_count = 0
        # Calls of that number whose reply named no token counts, see `_note_call_without_usage`.
        self._calls_without_usage = 0
        # What the long-context tier added, summed per call (a session total cannot tell which calls crossed it).
        self._long_context_surcharge_usd = 0.0
        self._long_context_calls = 0
        # Per-call usage/tool_calls/citations/finish_reason: PerCallAttr class-level descriptors
        # (declared above __init__) provide the defaults; nothing to initialize here.
        # ``last_rate_limits`` is a PerCallAttr declared above -- captured automatically from
        # x-ratelimit-* (OpenAI-family) and the legacy ratelimit-* form some providers use, and
        # read from ``check_account_limits()``. Nothing to initialize here.

    # ── hooks for subclasses ─────────────────────────────────────────

    def _get_timeout(self, model: str) -> float:  # unused-ok: Base-class hook returning a flat 120s default; per-model timeouts are an override's job (OpenRouter keys off model).
        """Return request timeout in seconds. Override for model-specific."""
        return 120.0

    def _handle_special_status(self, resp: httpx.Response) -> None:
        """Raise on provider-specific non-retryable HTTP status codes.

        Called *before* the generic raise_for_status().
        """
        pass

    def _compute_billed_output(self, completion_tokens: int, reasoning_tokens: int) -> int:  # unused-ok: Base-class hook: the OpenAI-family default is reasoning-included-in-completion, so only completion_tokens is billed; xAI
        """Return the number of output tokens that count toward billing.

        DeepSeek: reasoning ⊂ completion → return completion_tokens
        xAI:      reasoning separate     → return completion + reasoning
        """
        return completion_tokens

    def _track_provider_specific_usage(self, usage: dict[str, Any]) -> None:  # unused-ok: Documented no-op hook; OpenRouter's override reads usage.cost.
        """Hook for providers exposing extra usage fields beyond OpenAI's standard.

        Called after standard token tracking, with the raw ``usage`` dict from
        the response. OpenRouter uses this to capture ``usage.cost`` (USD
        billed by upstream — authoritative for meta-provider routing where
        per-token tables don't apply). Default: no-op.
        """
        return None

    def _track_provider_specific_response(self, data: dict[str, Any]) -> None:  # unused-ok: Documented no-op hook; OpenRouter's override reads data for generation id / upstream provider / resolved model.
        """Hook for response-level metadata outside the ``usage`` block.

        Called once per response with the full decoded JSON. OpenRouter uses
        this to record the generation ``id`` (for async ``/generation``
        lookup), the actual upstream ``provider`` that served the request,
        and the resolved ``model`` (which may differ from the requested one
        when ``models_fallback`` kicked in). Default: no-op.
        """
        return None

    # No ``_reset_per_call_state`` override: LLMProvider's derives the reset from
    # ``_PERCALL_METADATA_ATTRS``. The hand-written version that used to live here reset only
    # five of the seven attributes it declared -- ``last_json_mode_fallback`` latched True for the
    # rest of the context (2026-09-03 audit F09), which is exactly the drift the derived
    # implementation makes impossible.

    async def _async_prepare(self) -> None:
        """Async hook called (only when ``max_tokens<=0``, i.e. before ``self.max_output_tokens``
        is read) at the START of every ``generate()`` / ``generate_stream()``, BEFORE the sync
        ``self.max_output_tokens`` property is accessed.

        Default no-op. A subclass whose ``max_output_tokens``/``context_window`` properties do
        network I/O on a cache miss (e.g. OpenRouterProvider's catalogue fetch) should override
        this to pre-warm that cache via a genuinely async path (``asyncio.to_thread`` or an async
        HTTP client) -- properties can't themselves be async, so without this hook a sync network
        call reachable from an async property blocks the WHOLE event loop with no ``await`` point.
        """
        return None

    def _capture_rate_limit_headers(self, headers: Any) -> None:
        """Snapshot rate-limit headers from the most recent response.

        OpenAI-family providers send ``x-ratelimit-{requests,tokens,
        input-tokens,output-tokens}-{limit,remaining,reset}``; some send
        the legacy ``ratelimit-*`` (no x prefix). We capture both forms
        case-insensitively. Read via ``check_account_limits()``.
        """
        if headers is None:
            return
        try:
            mapping = {k.lower(): v for k, v in dict(headers).items()}
        except Exception as e:
            logger.warning("Could not parse response headers for rate-limit capture: %s", e)
            return
        # Assigned unconditionally: the snapshot describes THIS response, so a response carrying
        # no rate-limit headers must read as "none", not silently keep the previous call's window.
        self.last_rate_limits = {k: v for k, v in mapping.items() if k.startswith("x-ratelimit-") or k.startswith("ratelimit-")}

    async def check_account_limits(self) -> dict[str, Any]:
        """Return rate-limit info from the most recent response headers.

        Most OpenAI-compatible upstreams (OpenAI, xAI, DeepSeek) lack a
        standalone introspection endpoint, so per-call headers are the
        only source. After at least one ``generate()`` call has
        succeeded, this returns the captured snapshot. Subclasses with
        a real introspection endpoint (OpenRouter) override.
        """
        # ``getattr`` not direct attr — covers tests that bypass __init__.
        rl = getattr(self, "last_rate_limits", {}) or {}
        if not rl:
            raise NotImplementedError(
                f"{self._provider_name}: no rate-limit snapshot captured yet -- "
                "issue at least one generate() call first; the headers are "
                "captured automatically. Standalone introspection endpoints "
                "are not exposed for regular keys on this provider."
            )
        out: dict[str, Any] = {"raw": dict(rl)}
        for key, value in rl.items():
            short = key.replace("x-ratelimit-", "").replace("ratelimit-", "").replace("-", "_")
            out[short] = value
        return out

    @abstractmethod
    def _input_cost_per_1m(self, model: str) -> float:
        """Return USD cost per 1M input tokens for ``model``. Implemented by subclasses per their pricing table."""
        ...

    @abstractmethod
    def _output_cost_per_1m(self, model: str) -> float:
        """Return USD cost per 1M output tokens for ``model``. Implemented by subclasses per their pricing table."""
        ...

    def _resolve_pricing(self, model: str) -> Pricing:
        """Return the :class:`Pricing` record for ``model``.

        Providers with a pricing table override this and implement the three accessors in terms of
        it. The default derives the record from the accessors, so a provider that only implements
        those keeps working unchanged.
        """
        return Pricing(self._input_cost_per_1m(model), self._output_cost_per_1m(model))

    def _cache_hit_cost_per_1m(self, model: str) -> float:
        """Return the cached-input price per 1M tokens, falling back to the uncached input rate
        when the provider publishes no cached-input rate (``Pricing.cache_hit`` is None)."""
        cache_hit = self._resolve_pricing(model).cache_hit
        if cache_hit is None:
            return self._input_cost_per_1m(model)
        return float(cache_hit)

    def _cache_write_cost_per_1m(self, model: str) -> float:
        """Return the cache-WRITE price per 1M tokens, falling back to the uncached input rate
        when the provider publishes none (``Pricing.cache_write`` is None)."""
        cache_write = self._resolve_pricing(model).cache_write
        if cache_write is None:
            return self._input_cost_per_1m(model)
        return float(cache_write)

    def _long_context_tier(self, model: str) -> LongContextTier | None:  # unused-ok: Base-class hook returning no tier; OpenAI's override looks the model up, xAI's applies one tier to every model.
        """The long-context tier of ``model``, None when it has none (the default).

        A cheap gate checked on every recorded response before ``_resolve_pricing`` is consulted, so a provider whose
        pricing lookup is expensive (OpenRouter's catalogue) is never asked for it per call. A provider with tiers
        overrides this and puts the same tier on ``Pricing.long_context``.
        """
        return None

    # ── LLMProvider interface ────────────────────────────────────────

    @property
    def max_output_tokens(self) -> int | None:
        """Max output tokens for the current model, from ``_max_tokens_map`` or ``_default_max_tokens``.

        Returns None when neither knows the model: the caller then omits ``max_tokens`` and the provider
        applies its own limit. Exact lookup: a subclass whose default is deliberately LARGER than its listed
        entries (xAI, where the unlisted fast models carry the 2M window) must not have a shorter family
        prefix silently override it. Subclasses whose table is prefix-safe override this.
        """
        return self._max_tokens_map.get(self.model_name, self._default_max_tokens)

    # Subclasses override for per-model context windows
    _context_window_map: dict[str, int] = {}  # noqa: RUF012 -- intentional shared class-level lookup table (subclasses override with their own), not a per-instance mutable-default bug
    _default_context_window: int = 128_000

    @property
    def context_window(self) -> int:
        """Context window size for the current model, from ``_context_window_map`` or ``_default_context_window``.

        Exact lookup, for the same reason as :attr:`max_output_tokens`.
        """
        return self._context_window_map.get(self.model_name, self._default_context_window)

    async def _close(self):
        """Close the underlying httpx client and every per-event-loop copy of it (see ``base.PerLoopHTTPClient``).

        Only the current loop's client is reachable as ``self._client``; the copies made for other loops are
        closed here too. Closing the current one fails loudly as before; a copy whose loop is already gone can
        fail to close its sockets from this loop, which is logged rather than raised.
        """
        from pyutilz.llm.base import PerLoopHTTPClient

        current = self._client
        if not getattr(current, "is_closed", False):
            await current.aclose()
        descriptor = LLMProvider.__dict__.get("_client")
        others = descriptor.all_clients(self) if isinstance(descriptor, PerLoopHTTPClient) else []
        for client in others:
            if client is current or getattr(client, "is_closed", False):
                continue
            try:
                await client.aclose()
            except Exception as exc:
                logger.debug("Closing a per-loop HTTP client failed: %s", exc)

    def _record_usage(self, usage: dict[str, Any]) -> None:
        """Shared token-usage accounting for both ``generate()`` and
        ``generate_stream()``.

        Updates cumulative totals, ``_last_usage``, invokes the
        provider-specific usage hook, and logs the same cumulative-usage
        message from both call paths — this used to be duplicated
        (``generate()`` inline vs. ``_track_streaming_usage()``) and had
        drifted (only the non-streaming path logged; the cache_hit/
        reasoning-token default computation differed in style).
        """
        # ``or 0``, matching the cache_hit/reasoning lines below: an upstream or proxy that emits
        # an explicit JSON ``null`` for either field used to yield None here and blow up on the
        # ``+=`` a few lines down with total_prompt_tokens already advanced and _call_count not --
        # a TypeError no retry predicate matches, failing a call the model already billed
        # (2026-09-03 audit F12).
        prompt_tok = usage.get("prompt_tokens") or 0
        compl_tok = usage.get("completion_tokens") or 0
        # DeepSeek reports cache hits under the legacy "prompt_cache_hit_tokens" key. OpenAI's
        # actual Chat Completions response (and xAI, whose API is explicitly OpenAI-compatible)
        # instead nests it under "prompt_tokens_details.cached_tokens" -- a DIFFERENT key one
        # level deeper. Without this fallback, OpenAIProvider/XAIProvider never see any cache-hit
        # tokens at all (total_cache_hit_tokens stays 0 forever), making their entire
        # _CACHE_HIT_COST pricing table unreachable dead code and silently over-reporting cost by
        # treating every cache-hit token as a full-price cache-miss.
        prompt_details = usage.get("prompt_tokens_details") or {}
        cache_hit = usage.get("prompt_cache_hit_tokens") or prompt_details.get("cached_tokens", 0) or 0  # audit-exempt: default_via_or -- every falsy branch resolves to the same 0; a caller-supplied 0 cannot change
        details = usage.get("completion_tokens_details", {}) or {}
        reasoning_tok = details.get("reasoning_tokens", 0) or 0
        # Cache writes: chat completions nests them under prompt_tokens_details (OpenRouter, verified live), the
        # Responses API under input_tokens_details (OpenAI's prompt-caching guide).
        cache_write = int(prompt_details.get("cache_write_tokens") or (usage.get("input_tokens_details") or {}).get("cache_write_tokens") or 0)

        self.total_prompt_tokens += prompt_tok
        self.total_completion_tokens += compl_tok
        self.total_cache_hit_tokens += cache_hit
        self.total_reasoning_tokens += reasoning_tok
        self.total_cache_write_tokens = int(getattr(self, "total_cache_write_tokens", 0) or 0) + cache_write
        self._call_count += 1

        # ACCUMULATED within one call (realtime_applications audit 2026-09-10, LLM-7): a re-issued
        # POST inside the same `generate()` is billed too, and assigning kept only the last one.
        # `_last_usage` is a `PerCallAttr` reset at the start of every call, so the sum is per call.
        # `cached_tokens` is carried here as well (LLM-5): the dict is what callers read, and cache
        # hits used to be reachable only through a provider-specific attribute.
        self._last_post_reasoning_tokens = reasoning_tok
        prev = self._last_usage if isinstance(self._last_usage, dict) else {}
        self._last_usage = {
            "input_tokens": int(prev.get("input_tokens") or 0) + prompt_tok,
            "output_tokens": int(prev.get("output_tokens") or 0) + self._compute_billed_output(compl_tok, reasoning_tok),
            "reasoning_tokens": int(prev.get("reasoning_tokens") or 0) + reasoning_tok,
            "cached_tokens": int(prev.get("cached_tokens") or 0) + cache_hit,
        }

        self._track_provider_specific_usage(usage)
        # After the hook: a provider may learn from the response which model to price this call at (xAI's redirects).
        self._add_long_context_surcharge(prompt_tok, self._compute_billed_output(compl_tok, reasoning_tok), cache_hit, cache_write)

        logger.info(
            "%s [call #%d] %d prompt (%d cached) + %d completion" "%s | cumulative: %d in, %d out",
            self._provider_name,
            self._call_count,
            prompt_tok,
            cache_hit,
            compl_tok,
            f" ({reasoning_tok} reasoning)" if reasoning_tok else "",
            self.total_prompt_tokens,
            self.total_completion_tokens,
        )

    def _note_call_without_usage(self, *, answered: bool = True) -> None:
        """Count a paid call whose reply named no token counts, so that the session totals show what they lack.

        The tokens are unknown, and a guess among measured numbers would look measured: ``get_session_cost()`` has the call in ``calls`` and in
        ``calls_without_usage``. The warning comes once per provider and model. A stream that broke off (``answered=False``) never gets as far as its
        usage, so nothing is said about the provider then.
        """
        self._call_count = getattr(self, "_call_count", 0) + 1
        self._calls_without_usage = getattr(self, "_calls_without_usage", 0) + 1
        if answered and log_throttle(f"llm.no_usage:{self._provider_name}:{self.model_name}", ONCE):
            logger.warning(
                "%s/%s answered without token counts: such calls are missing in the token and cost totals, see calls_without_usage in get_session_cost().",
                self._provider_name, self.model_name,
            )

    @lazy_retry(http_retry_policy)
    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int = 0,
        json_mode: bool = False,
        thinking: bool | str | None = None,
        json_schema: dict[str, Any] | None = None,
        images: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """Generate text using OpenAI-compatible chat/completions API.

        ``tools`` / ``tool_choice``: OpenAI function-calling definitions, sent as given; the model's calls are read
        from ``last_tool_calls`` (a tool-call-only reply returns ``""``). ``extra_body``: any other request field
        (``seed``, ``stop``, ``logprobs``, ``top_logprobs``, ``user``, ``parallel_tool_calls``, ...), merged LAST so it
        wins; a dict value merges one level into a dict already in the body (``provider``, ``reasoning``).

        ``json_schema``: a strict OpenAI-style schema dict (``{"name":..., "strict": True, "schema":
        {...}}``). When the model supports it, generation is CONSTRAINED to that schema, so closed enums
        cannot be violated; otherwise the call degrades to plain JSON mode with a warning and
        ``last_json_schema_applied`` stays False. It is False too after an empty answer that was asked for
        again without ``response_format``.

        A request that fails for good, and an answer that is not whole, raise an ``LLMProviderError``:
        ``LLMTruncationError`` at ``max_tokens``, ``LLMSafetyBlockError`` when the content filter cut the
        answer, ``LLMRefusalError`` when the model declined, and after all repeats the last error of the
        HTTP client, which is still an ``httpx`` error too.

        ``thinking``: provider-specific chain-of-thought toggle. Accepts
        bool OR effort string for finer control (provider-normalised).
        - ``None`` (default): use the provider's/model's default behavior.
        - ``True``: explicitly request thinking mode (effort-string
          upstreams default to ``"medium"``; bool upstreams enable
          their flag).
        - ``False`` / ``""``: explicitly disable thinking. Useful when a
          tight ``max_tokens`` budget would otherwise be consumed entirely
          by reasoning (DeepSeek V4 returns ``finish_reason='length'``
          with an empty completion in that case).
        - ``"low" | "medium" | "high" | "minimal"``: effort string for
          providers that route to OpenRouter's unified ``reasoning.effort``
          or OpenAI's ``reasoning_effort``. Bool-flag upstreams (DeepSeek
          V4) coerce a non-empty string to ``True``.
        Providers that don't support a thinking toggle ignore this flag.
        """
        self._reset_per_call_state()
        # Awaited unconditionally: BOTH the auto-budget (``max_output_tokens``) and the context clamp
        # (``context_window``) are sync properties that may hit the network on a catalogue miss.
        await self._async_prepare()
        budget: int | None = max_tokens if max_tokens > 0 else None  # no ceiling substituted: the field is omitted and the route decides
        # `fit_max_tokens_to_context`'s reserve now scales with input size (see `base.py`'s
        # `_context_reserve_tokens`), not a flat 1024-token constant - fixes a measured incident
        # (2026-08-08, autopsia pilot): a real ~23,617-token prompt was undercounted by `count_tokens` at
        # ~20,864 (an ~11.8% gap), so the OLD flat reserve produced a clamped budget that, added to the
        # REAL input, still overflowed the context window by ~1,729 tokens - the upstream rejected the
        # whole call with HTTP 400 before generating a single token. A proportional reserve absorbs a
        # tokeniser-estimation error that grows with the prompt instead of staying pinned to a constant
        # that was only ever sized for small prompts. (Omitting `max_tokens` entirely instead of clamping
        # was tried and reverted: OpenRouter's own docs confirm there is no universal fixed default across
        # models when the field is absent - "the provider applies its own default," unspecified in detail
        # - and only one model/route was verified live before this fix landed. Widening the reserve keeps
        # the guaranteed, provider-agnostic behavior instead of an unproven cross-model assumption.)
        budget = self.fit_max_tokens_to_context(budget, prompt, system)
        rf = self._response_format(json_mode, json_schema)
        async with self.semaphore:
            body = self._request_body(prompt, system, temperature, budget, rf, thinking, images, tools, tool_choice, extra_body)
            try:
                content = await self._post_and_unwrap(body)
            except LLMTruncationError as truncation:
                # A length-capped EMPTY answer under response_format is the same failure the
                # re-issue below exists for, wearing a different finish_reason: the model burned
                # the whole budget on a response_format it cannot honour and returned nothing.
                # Raising truncation first made that branch unreachable, so a caller whose
                # truncation handler only doubles max_tokens re-issued the identical broken shape
                # and paid twice (2026-09-03 audit F38). A truncation carrying partial text or a
                # tool call is a genuine budget cutoff and still propagates untouched.
                if rf is None or truncation.partial_text or self.last_tool_calls:
                    raise
                self._note_dropped_response_format()
                logger.warning(
                    "%s/%s returned an EMPTY completion cut off by max_tokens under response_format "
                    "- re-issuing once without it before reporting truncation",
                    self._provider_name, self.model_name,
                )
                content = await self._post_and_unwrap({k: v for k, v in body.items() if k != "response_format"})
                if not content:
                    raise
            if content is None and rf is not None:
                # Measured live 2026-09-02 on OpenRouter ``z-ai/glm-4.7-flash``: the catalogue lists
                # ``response_format`` as supported, the call returns ``finish_reason="stop"``, ``content=None``,
                # 52 reasoning tokens (with ``reasoning.exclude`` requested) - and the same prompt without
                # ``response_format`` answers in a fenced JSON block. 58 of 60 benchmark questions were lost to
                # this before it was caught, each reported by the caller as "unparsable JSON" rather than as an
                # empty completion. The catalogue check cannot see it, so the fallback keys on the response.
                self._note_dropped_response_format()
                logger.warning(
                    "%s/%s returned an empty completion under response_format - re-issuing once without it",
                    self._provider_name, self.model_name,
                )
                content = await self._post_and_unwrap({k: v for k, v in body.items() if k != "response_format"})
            if content is None:
                # This completion's own count, not the call's sum across POSTs (see `_record_usage`).
                reasoning = self._last_post_reasoning_tokens
                sent = "dropped" if self.last_json_mode_fallback else ("sent" if rf is not None else "not sent")
                raise LLMProviderError(
                    f"{self._provider_name}/{self.model_name} returned an empty completion "
                    f"(finish_reason={self._last_finish_reason!r}, reasoning_tokens={reasoning}, response_format={sent})"
                )
            return content

    def _note_dropped_response_format(self) -> None:
        """Record that the call goes out again without ``response_format``: whatever comes back is held to no schema."""
        self.last_json_mode_fallback = True
        self._last_json_schema_applied = False

    def _body_after_rejected_request(self, _body: dict[str, Any], _status: int, _detail: str) -> dict[str, Any] | None:
        """A replacement body for a request this upstream refused over a PARAMETER, or ``None`` to raise.

        The catalogue says which parameters a model accepts, never which VALUES of them its resolved endpoint
        will take, so this is keyed on the rejection itself. Default: no repair, the error propagates - the
        parameters are named for the subclasses that read them.
        """
        return None

    async def _post_and_unwrap(self, body: dict[str, Any], repairing: bool = False) -> str | None:
        """One POST plus envelope unwrapping. ``None`` means the model returned no text and no tool calls -
        an empty completion, which the caller decides how to treat; a tool-call-only reply returns ``""``.

        ``repairing`` marks the single re-issue `_body_after_rejected_request` is allowed, so a repaired body
        that is itself refused raises instead of looping.
        """
        resp = await self._client.post("/chat/completions", json=body, timeout=self._timeout_for(body))

        # Snapshot rate-limit headers before any status check, so a
        # 429/5xx error response's headers are captured too — that's
        # exactly when they matter most for backoff/quota decisions.
        self._capture_rate_limit_headers(resp.headers)

        # Provider-specific status handling (e.g. DeepSeek 402)
        self._handle_special_status(resp)

        if resp.status_code >= 300 and not status_is_transient(resp.status_code):
            return await self._post_and_unwrap(self._repaired_body_or_raise(resp, body, repairing), repairing=True)
        raise_for_status_with_reason(resp, self._provider_name)
        data = parse_response_envelope(resp, self._provider_name)

        # Response metadata FIRST: the usage hook prices a call by the model that served it (OpenRouter's `models`
        # fallback), and that model is read from the envelope here.
        self._track_provider_specific_response(data)

        # Token usage tracking
        usage = data.get("usage")
        if usage and isinstance(usage, dict):
            self._record_usage(usage)
        elif data.get("choices"):
            self._note_call_without_usage()

        return self._unwrap_completion(data, resp)

    def _repaired_body_or_raise(self, resp: httpx.Response, body: dict[str, Any], repairing: bool) -> dict[str, Any]:
        """Return the adjusted body for a parameter-rejection (once), or raise the API error for a non-retryable status."""
        detail = reason_in_body(resp)
        repaired = self._body_after_rejected_request(body, resp.status_code, detail)
        if repaired is not None and not repairing:
            logger.warning(
                "%s/%s rejected a request parameter (HTTP %s) - re-issuing once with it adjusted: %s",
                self._provider_name, self.model_name, resp.status_code, log_excerpt(detail, 160),
            )
            return repaired
        raise refused_request_error(resp, self._provider_name)

    def _capture_message_extras(self, message: dict[str, Any]) -> None:
        """Store tool calls, citations and reasoning fragments read off a completion message."""
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            self.last_tool_calls = tool_calls
        else:
            self.last_tool_calls = []
        # xAI live-search citations + OpenAI annotations (which OR also
        # uses for web-search) live on the message.
        citations = message.get("citations")
        if isinstance(citations, list):
            self.last_citations = citations
        else:
            self.last_citations = []
        self._reasoning_fragments = _reasoning.collect(self._reasoning_fragments, _reasoning.from_message(message))

    def _unwrap_completion(self, data: dict[str, Any], resp: httpx.Response) -> str | None:
        """Turn a parsed completion envelope into its text (``""`` for tool-call-only, ``None`` for empty).

        An answer that is not whole, or none, is raised: see ``raise_for_finish_reason``, and ``LLMRefusalError`` for a refusal in its own field.
        """
        choice = first_choice(data.get("choices"))
        message = (choice or {}).get("message") or {}
        text = content_text(message.get("content"))
        # A response double without ``.request`` must still reach the error check; the request only labels a raised error.
        request = getattr(resp, "request", None)
        if not isinstance(request, httpx.Request):
            request = httpx.Request("POST", "/chat/completions")
        self._raise_for_error_in_body(data, request, [text])
        if choice is None:
            raise LLMProviderError(f"{self._provider_name} returned no choices")

        self._last_finish_reason = choice.get("finish_reason", "unknown")
        # Capture function-calling output before unwrapping content -- these
        # silently disappeared previously; pyutilz returned only the bare
        # text (often empty when the model chose tool_calls path).
        self._capture_message_extras(message)
        self._raise_for_refusal(message.get("refusal"), text)
        # ORDER MATTERS: a length-capped answer with NO text is still a truncation, and reporting it as an
        # empty completion sent the caller looking for a broken model rather than a spent budget. Measured
        # 2026-09-02: z-ai/glm-4.7-flash spent all 15,775 output tokens on reasoning and returned nothing.
        # So is one that was cut inside the arguments of a tool call: nobody may run that call.
        raise_for_finish_reason(self._provider_name, self._last_finish_reason, text)
        if text:
            return text
        # Tool-call-only response (no assistant text). Return empty string but keep tool_calls accessible via the attribute.
        return "" if self.last_tool_calls else None

    def _raise_for_refusal(self, refusal: Any, text: str) -> None:
        """Raise ``LLMRefusalError`` when the model declined in the field that OpenAI has for it, next to an empty ``content`` (``text``).

        Without this the refusal looked like an empty answer, and the request was paid for again without its schema.
        """
        if refusal and not text and isinstance(refusal, str):
            raise LLMRefusalError(f"{self._provider_name}/{self.model_name} declined to answer: {log_excerpt(refusal)}", raw_text=refusal)

    async def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.3,
        max_tokens: int = 0,
        # FIFTH, matching `LLMProvider.generate_json`: after this override's own extra parameters it
        # would be a Liskov violation, and the same position would mean different things per provider.
        images: list[str] | None = None,
        thinking: bool | str | int | None = None,
        force_json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate structured JSON output.

        ``force_json_mode=True`` (default) sends ``response_format={"type":
        "json_object"}`` to the provider — strictest, safest for parsing.
        Set ``False`` for attention-check / honeypot scenarios where the
        LLM must be able to emit non-JSON sentinels like ``[REFUSE]``:
        falls back to prompt-only JSON steering plus ``extract_json``.
        """
        # `thinking` only when asked for: this provider's `generate` defaults it to None and a
        # model with no reasoning control must not receive the field at all.
        extra: dict[str, Any] = {} if thinking is None else {"thinking": thinking}
        return await self._generate_json_via(
            prompt, system, temperature, max_tokens, json_mode=force_json_mode, json_schema=json_schema, images=images, **extra
        )

    # 2026-08-02 near-duplicate-function-body finding: generate_batch/process_request used to be
    # duplicated here near-verbatim from LLMProvider.generate_batch, EXCEPT the duplicate's except
    # branch dropped the `self._classify_batch_exception(e)` call the base version has. No
    # OpenAICompatibleProvider subclass overrides that hook today, so the drop was latent, but it
    # silently broke the extension point for any future one (anthropic/deepseek/openai/xai
    # providers) that adds one -- their override would simply never fire, since this override
    # shadowed the only generate_batch that calls it. Deleted; this class now inherits the base
    # implementation, restoring the hook and removing the duplication in one fix.

    def _add_long_context_surcharge(self, prompt_tokens: int, billed_output: int, cache_hit: int, cache_write: int) -> None:
        """Add what the long-context tier charges ONE response on top of its short-context price (see ``_pricing``)."""
        tier = self._long_context_tier(self.model_name)
        if tier is None or not tier.applies(prompt_tokens):
            return
        extra_in, extra_out = long_context_surcharge(self._resolve_pricing(self.model_name), prompt_tokens, billed_output, cache_hit, cache_write)
        self._long_context_surcharge_usd = getattr(self, "_long_context_surcharge_usd", 0.0) + extra_in + extra_out
        self._long_context_calls = getattr(self, "_long_context_calls", 0) + 1

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost in USD (cache miss pricing), at the long-context tier when ``input_tokens`` reaches it."""
        tier = self._long_context_tier(self.model_name)
        if tier is not None and tier.applies(input_tokens):
            return sum(price_call(self._resolve_pricing(self.model_name), input_tokens, output_tokens))
        input_cost = (input_tokens / 1_000_000) * self._input_cost_per_1m(self.model_name)
        output_cost = (output_tokens / 1_000_000) * self._output_cost_per_1m(self.model_name)
        return input_cost + output_cost

    def get_session_cost(self) -> dict[str, Any]:
        """Return cumulative token usage and cost breakdown for this session.

        ``calls_without_usage`` counts the calls whose reply named no token counts: their tokens and cost are in none of the other numbers.
        """
        # Cache writes are part of the prompt count but billed at their own rate (1.25x input on Anthropic-family
        # routes); a provider that tracks them sets total_cache_write_tokens, the others bill none.
        cache_write = int(getattr(self, "total_cache_write_tokens", 0) or 0)
        cache_miss = self.total_prompt_tokens - self.total_cache_hit_tokens - cache_write
        input_cost = (cache_miss / 1_000_000) * self._input_cost_per_1m(self.model_name) + (
            self.total_cache_hit_tokens / 1_000_000
        ) * self._cache_hit_cost_per_1m(self.model_name)
        if cache_write:
            input_cost += (cache_write / 1_000_000) * self._cache_write_cost_per_1m(self.model_name)
        billed_output = self._compute_billed_output(self.total_completion_tokens, self.total_reasoning_tokens)
        output_cost = (billed_output / 1_000_000) * self._output_cost_per_1m(self.model_name)
        # Short-context rates on the totals are exact (linear); the tier is per call, see ``_pricing``.
        surcharge = float(getattr(self, "_long_context_surcharge_usd", 0.0) or 0.0)
        return {
            "calls": self._call_count,
            "calls_without_usage": int(getattr(self, "_calls_without_usage", 0) or 0),
            "prompt_tokens": self.total_prompt_tokens,
            "cache_hit_tokens": self.total_cache_hit_tokens,
            "cache_miss_tokens": cache_miss,
            "completion_tokens": self.total_completion_tokens,
            "reasoning_tokens": self.total_reasoning_tokens,
            "input_cost_usd": input_cost,
            "output_cost_usd": output_cost,
            "long_context_surcharge_usd": surcharge,
            "long_context_calls": int(getattr(self, "_long_context_calls", 0) or 0),
            "total_cost_usd": input_cost + output_cost + surcharge,
        }

    async def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken (encoding resolved per-model, e.g. o200k_base for
        gpt-4o/o1, not always cl100k_base) or len//4 fallback. An APPROXIMATION, not exact --
        see token_counter.count_tokens's own docstring."""
        from pyutilz.llm.token_counter import count_tokens
        return count_tokens(text, model=self.model_name)
