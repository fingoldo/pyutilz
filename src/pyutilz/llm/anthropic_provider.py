"""Anthropic Claude LLM provider.

What goes into a request is in ``_anthropic_request``, how a reply is read in ``_anthropic_answer``, and the Message Batches are in ``_anthropic_batches``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any, ClassVar

from pyutilz.llm.config import get_llm_settings, resolve_api_key
from pyutilz.llm._anthropic_answer import (
    StreamedMessage,
    answer_text,
    is_streamed,
    may_pass,
    message_in_one_piece,
    message_texts,
    plain,
    tokens_used,
)
from pyutilz.llm._anthropic_batches import MessageBatchesMixin
from pyutilz.llm._anthropic_request import (
    _LEARNED_THINKING_MODE as _LEARNED_THINKING_MODE,
    _MODELS_REJECTING_TEMPERATURE as _MODELS_REJECTING_TEMPERATURE,
    anthropic_thinking_field as anthropic_thinking_field,
    anthropic_thinking_request as anthropic_thinking_request,
    learn_from_refusal,
    message_fields,
    sdk_arguments,
    uses_adaptive_thinking as uses_adaptive_thinking,
)
from pyutilz.llm._retry import lazy_retry, retry_if
from pyutilz.llm._pricing import CACHE_WRITE_1H_MULT, CACHE_WRITE_5M_MULT, Pricing, price_call
from pyutilz.llm._tls import tls_context
from pyutilz.llm.base import LLMProvider, PerCallAttr, PerLoopHTTPClient
from pyutilz.llm._thinking import MIN_THINKING_BUDGET, THINKING_BUDGETS  # re-exported: callers import them from here
from pyutilz.llm._claude_models import CLAUDE_MODELS, UNKNOWN_CLAUDE_MODEL, ClaudeModelSpec, claude_model_spec, look_up_unlisted
from pyutilz.llm.exceptions import LLMStreamInterruptedError

logger = logging.getLogger(__name__)


#: How long a stream may take to end once the model has said why it stopped. Reading it to its end keeps the connection for the next request.
_SECONDS_AFTER_THE_ANSWER = 0.5


async def _close_sdk_client(client: Any) -> None:
    """Close an ``anthropic.AsyncAnthropic``."""
    await client.close()


async def _next_event(events: Any) -> Any:
    """The next event of a stream, None at its end."""
    try:
        return await events.__anext__()
    except StopAsyncIteration:
        return None


class AnthropicProvider(MessageBatchesMixin, LLMProvider):
    """Anthropic Claude provider with async support and retry logic.

    ``cache_ttl``: lifetime of the system-prompt cache entry, ``"5m"`` (writes billed 1.25x input) or ``"1h"``
    (writes billed 2x input, worth it when the same system prompt is reused over more than five minutes).

    Args:
        api_key: Anthropic API key; falls back to the ``ANTHROPIC_API_KEY`` setting when not given.
        model: Claude model identifier used for requests.
        max_concurrent: maximum number of requests in flight at once.
        cache_ttl: system-prompt cache lifetime, ``"5m"`` or ``"1h"``.
    """

    _provider_name = "Anthropic"
    client = PerLoopHTTPClient(close=_close_sdk_client)

    # Seconds for a request with a short answer, a count of tokens or a question about a batch. Set here, so that the ceiling is one
    # this package controls rather than the SDK's own default.
    _request_timeout_seconds: float = 120.0

    # The longest silence of a message, which is always streamed: ten minutes, as in the SDK. A buffered request says nothing until the whole answer is
    # there, so any such limit cut the long answers off, three times in a row, and each time they may have been billed. A stream is silent only before its
    # first event, for minutes with a very long prompt; after that something comes at least every thirty seconds.
    _silence_seconds: float = 600.0
    _connect_seconds: float = 10.0

    # Pricing per 1M tokens: (input, output), DERIVED from the shared Claude model table
    # (pyutilz.llm._claude_models, sourced from https://platform.claude.com/docs/en/about-claude/pricing).
    # Kept as a class attribute for callers and tests that read it; `_get_pricing` resolves through the
    # table's own matcher, which only accepts an exact ID or a snapshot suffix of one.
    _PRICING: dict[str, tuple[float, float]] = {  # noqa: RUF012 -- intentional shared class-level pricing table, not a per-instance mutable-default bug
        key: (spec.input_per_1m, spec.output_per_1m) for key, spec in CLAUDE_MODELS.items()
    }
    _DEFAULT_PRICING = (UNKNOWN_CLAUDE_MODEL.input_per_1m, UNKNOWN_CLAUDE_MODEL.output_per_1m)

    # Per-call "last successful call" state -- backed by contextvars via PerCallAttr, NOT plain
    # instance attributes. Regression fix (2026-07-21 audit round 2, HIGH): see identical
    # PerCallAttr usage + docstring in openai_compat.py / base.py -- generate_batch() fires N
    # concurrent self.generate() calls on one shared/cached provider instance, so a plain
    # attribute write from one in-flight request used to be visible to every other
    # concurrently-running request. Cumulative session totals (total_input_tokens etc.) are
    # NOT converted -- they are intentionally shared/summed across all calls.
    _last_usage: PerCallAttr = PerCallAttr(lambda: {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0})
    _last_finish_reason: PerCallAttr = PerCallAttr(lambda: None)
    last_cache_creation_input_tokens: PerCallAttr = PerCallAttr(lambda: 0)
    last_cache_read_input_tokens: PerCallAttr = PerCallAttr(lambda: 0)
    last_thinking_tokens: PerCallAttr = PerCallAttr(lambda: 0)
    last_thinking_tokens_estimated: PerCallAttr = PerCallAttr(lambda: False)
    # The refusal details the API attaches to `stop_reason == "refusal"` (`{"type", "category"}`), else None.
    last_stop_details: PerCallAttr = PerCallAttr(lambda: None)
    # How many answers broke off in the middle. They are in the totals of the session: what a caller has paid for does not depend on what became of it.
    _interrupted_calls = 0
    # Response-scoped, same reasoning as every attribute above (audit F32).
    last_rate_limits: PerCallAttr = PerCallAttr(dict)
    last_organization_id: PerCallAttr = PerCallAttr(lambda: None)

    _ROUTE_EXCLUDED: Mapping[str, str] = {
        **LLMProvider._ROUTE_EXCLUDED,
        "cache_ttl": "how long the API keeps the prompt; it changes the bill, not the answer",
    }

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-5",
        max_concurrent: int = 5,
        cache_ttl: str = "5m",
    ):
        self.api_key = resolve_api_key("Anthropic", "ANTHROPIC_API_KEY", api_key, get_llm_settings().anthropic_api_key)
        if cache_ttl not in ("5m", "1h"):
            raise ValueError(f"cache_ttl must be '5m' or '1h', got {cache_ttl!r}")

        self.model = model
        self.cache_ttl = cache_ttl
        _ = self.client  # makes the first one, so that a missing package is reported here
        self._max_concurrent = max_concurrent
        # Cumulative session accounting (mirrors OpenAICompatibleProvider).
        # ``get_session_cost`` reports these across ALL calls in the session;
        # without them it would silently report calls=0 and the last call's
        # tokens only. Incremented in ``generate()`` once usage is parsed.
        self._call_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_creation_input_tokens = 0
        # The part of total_cache_creation_input_tokens written to the 1-hour cache, billed at 2x input, not 1.25x.
        self.total_cache_creation_1h_input_tokens = 0
        self.total_cache_read_input_tokens = 0
        self.total_thinking_tokens = 0
        # Message Batches spend, already at the 50% batch discount: its tokens are billed at a different rate,
        # so they are costed per batch rather than folded into the synchronous totals above.
        self._batch_costs = {}
        # What the calls with a long prompt have cost on top of the usual rates. It depends on the prompt of each one, so the totals above cannot tell it.
        self._long_context_surcharge_usd = 0.0
        self._long_context_calls = 0
        # Per-call usage/cache/thinking/finish_reason: PerCallAttr class-level descriptors
        # (declared above __init__) provide the defaults; nothing to initialize here.
        # ``last_rate_limits`` / ``last_organization_id`` are PerCallAttr descriptors declared
        # above, captured from each response's headers; nothing to initialize here.

    def _new_client(self) -> Any:
        """An SDK client for this provider; each event loop gets one (see ``PerLoopHTTPClient``)."""
        import anthropic

        # max_retries=0: _retry.py's tenacity policy is the single retry authority here. The SDK
        # default (2 internal retries) multiplied every tenacity attempt, so a sustained 529
        # produced several times the upstream calls PYUTILZ_LLM_MAX_RETRIES documents. An explicit
        # timeout replaces the SDK default, matching every other provider's pinned timeout.
        # No redirect is followed: the host that it names would get the prompt, and before 2.0 of the SDK the key as well.
        http_client = anthropic.DefaultAsyncHttpxClient(verify=tls_context(), follow_redirects=False)
        return anthropic.AsyncAnthropic(api_key=self.api_key, max_retries=0, timeout=self._request_timeout_seconds, http_client=http_client)

    @property
    def _long_timeout(self) -> Any:
        """The timeouts of a request whose reply may take minutes to begin: a message, or the making of a batch."""
        import anthropic

        return anthropic.Timeout(self._silence_seconds, connect=self._connect_seconds)

    # Kept as class attributes for subclasses and tests that read them; the table itself lives at module level
    # beside anthropic_thinking_field, which is where the rule is implemented.
    _THINKING_BUDGETS: ClassVar[dict[str, int]] = THINKING_BUDGETS
    _MIN_THINKING_BUDGET = MIN_THINKING_BUDGET

    @property
    def _spec(self) -> ClaudeModelSpec:
        """This model's row in the shared Claude table (an unknown model gets the documented fallback and a warning)."""
        return claude_model_spec(getattr(self, "model", "") or "", provider_label="Anthropic")

    def _thinking_request_field(self, thinking: bool | str | int | None, max_tokens: int) -> dict[str, Any] | None:
        """The ``thinking`` request fragment for this provider's model, or None when reasoning is off or cannot fit."""
        return anthropic_thinking_field(thinking, max_tokens, model=self.model)

    def _get_pricing(self) -> tuple[float, float]:
        """``(input, output)`` USD per 1M for this model, from the shared Claude table."""
        spec = self._spec
        return (spec.input_per_1m, spec.output_per_1m)

    @property
    def max_output_tokens(self) -> int:
        """Maximum output tokens of ``self.model`` (synchronous Messages API limit), from the shared Claude table."""
        return self._spec.max_output

    @property
    def context_window(self) -> int:
        """Context window of ``self.model``: 1M on Claude 4.6 and later, 200K before. It used to be 200K for every
        model, so ``fit_max_tokens_to_context`` clamped or refused prompts a current model accepts."""
        return self._spec.context_window

    def supports_json_mode(self) -> bool:
        """Anthropic Messages API has NO native JSON-mode toggle. We
        get reliable JSON via ``generate_json()`` (the steer plus
        ``extract_json``, or a strict schema where the model supports
        one), not by passing a kwarg to ``generate()``. Callers should
        branch: if False, use ``generate_json()`` instead of passing
        ``json_mode=True``."""
        return False

    def supports_json_schema(self) -> bool:
        """True where the model takes structured outputs (``output_config.format``), which CONSTRAINS generation to
        the schema: https://platform.claude.com/docs/en/build-with-claude/structured-outputs lists the models."""
        return self._spec.supports_structured_output

    @lazy_retry(retry_if(may_pass))
    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int = 0,
        thinking: bool | str | int | None = False,
        images: list[str] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Generate text using Claude.

        Args:
            prompt: The user message to send.
            system: Optional system prompt; omitted from the request when None.
            temperature: Sampling temperature. ``None`` sends no ``temperature`` field, so the API applies its own default: a
                caller comparing providers must be able to ask for "no temperature" and get it, rather than this library's 0.7.
                Claude 4.7 and later models take none, and no model takes one while it thinks: it is not sent there, and the
                log says so once per model.
            max_tokens: Output-token ceiling; 0 means "derive it", and any value is clamped
                to what the model's context leaves after the prompt.
            thinking: Reasoning toggle. ``False`` (default) turns it off, also on the models that think unless they are told not to.
                Fable, Mythos, and Opus and Sonnet 5.6 cannot answer without it, and neither can Opus 5.5: there it has no effect.
                ``None`` leaves the choice to the model. ``True`` turns it on at the model's
                default depth; an effort string ("minimal"/"low"/"medium"/"high"/
                "xhigh"/"max") selects one. Adaptive-thinking models get
                ``thinking.type="adaptive"`` plus ``output_config.effort``; older ones a
                token budget. Until this parameter existed the caller-side
                ``thinking=`` flag was DROPPED for Anthropic: llm_client only
                forwards it to providers whose signature declares it, so every
                Anthropic call ran without reasoning regardless of the setting,
                including the ones whose docstrings claimed to be disabling it.
            images: URLs or ``data:`` URIs to show the model, in Anthropic's own block shape --
                NOT the OpenAI ``image_url`` form, which this API rejects with a 400. Absent or
                empty, the request body is byte-identical to the text-only one it has always sent.

                This parameter was missing while `LLMProvider.generate_json` already forwarded
                `images` to `generate`, so on any deployment configured for Anthropic a posting
                with a picture attachment raised ``TypeError: generate() got an unexpected keyword
                argument 'images'`` -- the whole evaluation, not just the picture. Found by a live
                integration test on 2026-09-04; no unit test could see it, because the parameter's
                absence is exactly what the mocks were modelled on.
            json_schema: A JSON schema (bare, or OpenAI's ``{"name", "strict", "schema"}`` wrapper) the answer must
                conform to, sent as ``output_config.format`` on models that support structured outputs. On any
                other model it is not sent and a warning says so.

        Raises:
            LLMTruncationError: ``stop_reason`` was ``max_tokens`` or ``model_context_window_exceeded``.
            LLMRefusalError: ``stop_reason`` was ``refusal``; ``details["stop_details"]`` carries the category.
            JSONParsingError: ``stop_reason`` was ``schema_enforcement_failed``: the answer does not follow ``json_schema``.
                It is billed; the same request can succeed when it is sent again.

        Returns:
            the text of the model's answer.
        """
        self._reset_per_call_state()
        async with self.semaphore:
            message = await self._answer(
                prompt=prompt, system=system, temperature=temperature, max_tokens=max_tokens, thinking=thinking, images=images, json_schema=json_schema
            )
        self._account(message)
        return answer_text(message, self.model)

    def _request_fields(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int | None = 0,
        thinking: bool | str | int | None = False,
        images: list[str] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The request for one set of ``generate``'s arguments. A batch builds its requests here too, so an item of it is what the single call would send."""
        # The API requires ``max_tokens``. The ceiling of the model is a documented value, no number of ours. JSON does not take the integers of numpy.
        wanted = self.max_output_tokens if max_tokens is None or max_tokens <= 0 else int(max_tokens)
        fitted = self.fit_max_tokens_to_context(wanted, prompt, system)
        return message_fields(
            self.model, prompt, wanted if fitted is None else fitted,
            system=system, temperature=temperature, thinking=thinking, images=images, json_schema=json_schema, cache_ttl=self.cache_ttl,
        )  # fmt: skip

    async def _answer(self, **question: Any) -> dict[str, Any]:
        """The message that answers ``question``. A request that the model refuses for its ``temperature`` or its thinking mode is built anew and sent once more.

        This is the safety net of the model table: a model that the table has wrong, or one that it does not know, answers with the documented 400, and
        ``learn_from_refusal`` keeps what it says. Once is enough, because no request has both: nothing that thinks takes a ``temperature``.
        """
        import anthropic

        await look_up_unlisted(self.model)
        fields = self._request_fields(**question)
        try:
            return await self._create(fields)
        except anthropic.APIStatusError as exc:
            if not learn_from_refusal(fields, exc.status_code, str(exc)):
                raise
        return await self._create(self._request_fields(**question))

    async def _create(self, fields: dict[str, Any]) -> dict[str, Any]:
        """One request, and the whole message that it streams back. The headers of the reply carry the rate limits and the id of the organization.

        The answer is there, and paid for, as soon as the model has said why it stopped. What goes wrong with the connection after that is no failure.
        """
        message = StreamedMessage()
        try:
            async with await self.client.messages.create(**sdk_arguments(fields), stream=True, timeout=self._long_timeout) as events:
                self._capture_response_headers(events.response.headers)
                if not is_streamed(events.response):
                    return await message_in_one_piece(events.response)
                await self._read_events(events, message)
            if not message.complete:
                raise self._broken_off(message, "it ended without a stop reason")
        except (Exception, asyncio.CancelledError) as exc:
            if not message.complete or isinstance(exc, asyncio.CancelledError):
                self._note_failed_attempt(exc, message)
                raise
            logger.debug("The end of the stream after Anthropic's whole answer is missing (%s: %s)", type(exc).__name__, exc)
        return message.message()

    async def _read_events(self, events: Any, message: StreamedMessage) -> None:
        """Take the events of a stream into ``message``. Some servers keep the connection open after the last one, so nobody waits for long then."""
        reading = events.__aiter__()
        try:
            while True:
                following = _next_event(reading)
                event = await (asyncio.wait_for(following, _SECONDS_AFTER_THE_ANSWER) if message.complete else following)
                if event is None:
                    return
                message.add(plain(event))
        except ValueError as exc:
            raise self._broken_off(message, f"an event of it cannot be read ({exc})") from exc

    @staticmethod
    def _broken_off(message: StreamedMessage, how: str) -> LLMStreamInterruptedError:
        """The error for a stream that did not come to its end. What has arrived is no answer, but the caller has paid for it."""
        return LLMStreamInterruptedError(f"The stream of Anthropic's answer broke off: {how}", partial_text="".join(message_texts(message.message())))

    def _note_failed_attempt(self, exc: BaseException, message: StreamedMessage) -> None:
        """Keep what a failed request tells all the same: the limits in the headers of a refusal, and what an answer has cost that broke off.

        Such an answer counts as a call, and the error gets its text as ``partial_text``.
        """
        response = getattr(exc, "response", None)
        if response is not None:
            self._capture_response_headers(response.headers)
        begun = message.begun()
        if begun is not None:
            self._account(begun)
            self._interrupted_calls += 1
            exc.__dict__.setdefault("partial_text", "".join(message_texts(begun)))

    def _account(self, message: dict[str, Any]) -> None:
        """Keep what ``message`` has cost and why it ended: for this call in the ``last_*`` attributes, for the session in the totals."""
        used = tokens_used(message)
        self._last_finish_reason = message.get("stop_reason")
        self.last_stop_details = message.get("stop_details")
        self.last_cache_creation_input_tokens = used["cache_creation_input_tokens"]
        self.last_cache_read_input_tokens = used["cache_read_input_tokens"]
        self.last_thinking_tokens = used["reasoning_tokens"]
        self.last_thinking_tokens_estimated = used["reasoning_estimated"]
        if used["reasoning_estimated"]:
            logger.debug("Anthropic thinking tokens are estimated (chars//4=%d), not API-reported.", used["reasoning_tokens"])
        self._last_usage = {k: v for k, v in used.items() if k not in ("reasoning_estimated", "cache_creation_1h_input_tokens")}

        # Cumulative session totals (for get_session_cost).
        self._call_count += 1
        self.total_input_tokens += used["input_tokens"]
        self.total_output_tokens += used["output_tokens"]
        self.total_thinking_tokens += used["reasoning_tokens"]
        self.total_cache_creation_input_tokens += used["cache_creation_input_tokens"]
        self.total_cache_creation_1h_input_tokens += used["cache_creation_1h_input_tokens"]
        self.total_cache_read_input_tokens += used["cache_read_input_tokens"]
        _cost, surcharge = self._message_cost_usd(used)
        if surcharge:
            self._long_context_surcharge_usd += surcharge
            self._long_context_calls += 1

    async def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.3,
        max_tokens: int = 0,
        images: list[str] | None = None,
        thinking: bool | str | int | None = False,
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate structured JSON output, see ``LLMProvider.generate_json``.

        ``thinking`` means what it means for ``generate``: None leaves the choice to the model, and False, the default, turns it off. The inherited method
        takes None for "not given" and does not pass it on, so None would turn thinking off here.
        """
        return await self._generate_json_via(prompt, system, temperature, max_tokens, images=images, thinking=thinking, json_schema=json_schema)

    def _capture_response_headers(self, headers: Any) -> None:
        """Snapshot rate-limit headers + org id from the latest response, that of a refusal included.

        ``check_account_limits()`` reads from this snapshot rather than
        raising NotImplementedError when at least one call has been made.
        Anthropic doesn't expose a standalone introspection endpoint for
        regular keys, so the per-call headers are the best source.
        """
        try:
            mapping = dict(headers) if headers is not None else {}
        except Exception as exc:
            logger.warning("Anthropic response-header capture failed: %s", exc)
            return
        # Lower-case the keys for case-insensitive lookup downstream.
        lower = {k.lower(): v for k, v in mapping.items()}
        # Assigned unconditionally: the snapshot describes THIS response, so a response carrying
        # no rate-limit headers must read as "none", not silently keep the previous call's window.
        self.last_rate_limits = {k: v for k, v in lower.items() if k.startswith("anthropic-ratelimit-")}
        org = lower.get("anthropic-organization-id")
        self.last_organization_id = org if isinstance(org, str) else None

    async def count_tokens(
        self,
        text: str,
        system: str | None = None,
    ) -> int:
        """Count tokens via Anthropic's native ``messages.count_tokens`` API.

        Tiktoken — the previous fallback — uses OpenAI's tokenizer, which
        is the WRONG tokenizer for Claude (the cl100k_base mapping
        diverges from Claude's BPE for >5% of typical text). Cache-budget
        and prompt-fits-in-context calculations need the real number.

        Falls back to tiktoken on a transient failure (connection, timeout, 429, 5xx) so an outage does not block
        calling code, with a WARNING the first time. A permanent refusal (bad key, unknown model, malformed request) is
        RAISED: it used to be swallowed at DEBUG, so a wrong model ID or a revoked key read as a plausible count.
        """
        try:
            messages = [{"role": "user", "content": text}]
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
            if system:
                kwargs["system"] = system
            result = await self.client.messages.count_tokens(**kwargs)
            return int(result.input_tokens)
        except Exception as exc:
            return self._estimate_after_failed_count(text, exc)

    async def get_account_credits(self) -> dict:
        """Always raise ``NotImplementedError``: Anthropic exposes no public API for remaining balance on regular API keys."""
        # Anthropic publishes balance only via the web console — there is no
        # public API endpoint for regular ``sk-ant-api03-...`` keys. The
        # Admin API (``/v1/organizations/cost_report``) requires a separate
        # ``sk-ant-admin-...`` key and reports SPEND, not remaining balance.
        raise NotImplementedError(
            "Anthropic does not expose remaining balance via the public API for "
            "regular keys. Check console.anthropic.com/settings/billing. "
            "(Admin API reports spend, not balance, and needs sk-ant-admin- keys.)"
        )

    async def check_account_limits(self) -> dict:
        """Return rate-limit info from the most recent response headers.

        Anthropic has no standalone introspection endpoint — per-key limits
        are published as ``anthropic-ratelimit-*`` headers on every call.
        After at least one call, this returns the captured snapshot
        (limit / remaining / reset for requests, tokens, input-tokens,
        output-tokens). Before any call, raises NotImplementedError with
        a hint to issue a tiny request first.
        """
        rl = getattr(self, "last_rate_limits", {}) or {}
        if not rl:
            raise NotImplementedError(
                "No Anthropic rate-limit snapshot available yet -- issue at "
                "least one generate() call first; the headers are captured "
                "automatically. Or check console.anthropic.com/settings/limits."
            )
        # Normalize from raw header form into structured dict.
        out: dict[str, Any] = {"raw": dict(rl)}
        for key, value in rl.items():
            # anthropic-ratelimit-tokens-limit -> tokens_limit
            short = key.replace("anthropic-ratelimit-", "").replace("-", "_")
            out[short] = value
        org = getattr(self, "last_organization_id", None)
        if org:
            out["organization_id"] = org
        return out

    def _rates(self, prompt_tokens: int = 0, spec: ClaudeModelSpec | None = None) -> Pricing:
        """The prices of a request whose whole prompt has ``prompt_tokens`` tokens, the cached ones included: of ``spec``, by default this model.

        Cache writes bill 1.25x input (5-minute) or 2x (1-hour); cache reads bill the model's own multiplier: 0.1x on most models, 0.05x on
        Opus and Sonnet from 5.5 on, 0.025x on Fable and Mythos from 5.1 on (https://platform.claude.com/docs/en/about-claude/pricing). A flat 0.10
        overstated a cached Fable 5.1 session's reads fourfold. Haiku 5.5 has dearer rates for a long prompt; the other models bill the full
        1M window at the same ones (pricing page, 2026-12-23).
        """
        spec = self._spec if spec is None else spec
        rate_in, rate_out = spec.input_per_1m, spec.output_per_1m
        reads, writes = rate_in * spec.cache_read_multiplier, rate_in * CACHE_WRITE_5M_MULT
        tier = spec.long_prompt
        if tier is not None and tier.applies(prompt_tokens):
            rate_in, rate_out = rate_in * tier.input_mult, rate_out * tier.output_mult
            reads, writes = reads * tier.cached_input_mult, writes * tier.cache_write_mult
        return Pricing(rate_in, rate_out, reads, writes)

    def _cost_usd(
        self, input_tokens: int, output_tokens: int, cache_write_5m: int, cache_write_1h: int, cache_read: int, *, rates: Pricing | None = None
    ) -> tuple[float, float]:
        """``(input_cost, output_cost)`` in USD at ``rates``, the usual ones of this model by default.

        Anthropic's ``usage.input_tokens`` ALREADY EXCLUDES both cache token counts (total sent = input + cache
        creation + cache read), so they are added, never subtracted.

        Priced through the shared :func:`~pyutilz.llm._pricing.price_call` (5-minute writes are ``Pricing.cache_write``);
        1-hour writes, a split only Anthropic reports, are added at :data:`~pyutilz.llm._pricing.CACHE_WRITE_1H_MULT`.
        """
        rates = self._rates() if rates is None else rates
        # price_call takes reads and writes as parts of the prompt; Anthropic's input_tokens excludes both.
        prompt = input_tokens + cache_write_5m + cache_read
        input_cost, output_cost = price_call(rates, prompt, output_tokens, cache_read=cache_read, cache_write=cache_write_5m)
        return input_cost + cache_write_1h * rates.input * CACHE_WRITE_1H_MULT / 1_000_000, output_cost

    def _message_cost_usd(self, used: dict[str, Any], spec: ClaudeModelSpec | None = None) -> tuple[float, float]:
        """What one message has cost in USD, and how much of that is there only because its prompt is a long one. ``spec``: the model, if it is another one."""
        one_hour = used["cache_creation_1h_input_tokens"]
        counts = (used["input_tokens"], used["output_tokens"], used["cache_creation_input_tokens"] - one_hour, one_hour, used["cache_read_input_tokens"])
        prompt = used["input_tokens"] + used["cache_creation_input_tokens"] + used["cache_read_input_tokens"]
        cost = sum(self._cost_usd(*counts, rates=self._rates(prompt, spec)))
        return cost, cost - sum(self._cost_usd(*counts, rates=self._rates(spec=spec)))

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost in USD (cache-miss pricing), at the rates for a long prompt where the model has them."""
        return sum(price_call(self._rates(input_tokens), input_tokens, output_tokens))

    def get_session_cost(self) -> dict[str, Any]:
        """Return cumulative usage including cache + thinking accounting (see ``_rates`` for the rates).

        ``interrupted_calls``: how many of the ``calls`` broke off in the middle of the answer. The count of their output is estimated from the text that came.
        """
        total_input = getattr(self, "total_input_tokens", 0)
        total_output = getattr(self, "total_output_tokens", 0)
        creation = getattr(self, "total_cache_creation_input_tokens", 0)
        creation_1h = min(getattr(self, "total_cache_creation_1h_input_tokens", 0), creation)
        cache_read = getattr(self, "total_cache_read_input_tokens", 0)
        input_cost, output_cost = self._cost_usd(total_input, total_output, creation - creation_1h, creation_1h, cache_read)
        batch_cost = getattr(self, "total_batch_cost_usd", 0.0)
        surcharge = getattr(self, "_long_context_surcharge_usd", 0.0)
        return {
            "calls": getattr(self, "_call_count", 0),
            "interrupted_calls": self._interrupted_calls,
            "prompt_tokens": total_input,
            "completion_tokens": total_output,
            "thinking_tokens": getattr(self, "total_thinking_tokens", 0),
            "cache_creation_input_tokens": creation,
            "cache_creation_1h_input_tokens": creation_1h,
            "cache_read_input_tokens": cache_read,
            "input_cost_usd": input_cost,
            "output_cost_usd": output_cost,
            "batch_cost_usd": batch_cost,
            "long_context_surcharge_usd": surcharge,
            "long_context_calls": getattr(self, "_long_context_calls", 0),
            # Provider-agnostic spend reporting reads this key; every other provider's
            # get_session_cost returns it, and omitting it raised KeyError on Anthropic alone.
            "total_cost_usd": input_cost + output_cost + batch_cost + surcharge,
        }
