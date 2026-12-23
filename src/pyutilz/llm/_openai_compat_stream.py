"""Streamed calls of OpenAI-compatible providers: reading the event stream, retrying one that did not start, and refusing one that did not end.

Mixed into ``OpenAICompatibleProvider``, which supplies the client, the request body and the accounting.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.llm import _reasoning
from pyutilz.llm._client_errors import raise_provider_error
from pyutilz.llm._openai_compat_http import (
    _accumulate_stream_tool_calls,
    _is_retryable_http_error,
    _json_loads,
    content_text,
    first_choice,
    parse_response_envelope,
    raise_for_finish_reason,
    raise_for_status_with_reason,
)
from pyutilz.llm._progress import note_stream_progress
from pyutilz.llm._retry import ManualAttempts, requested_pause
from pyutilz.llm._stream_attempts import StreamAttemptsMixin
from pyutilz.llm.exceptions import LLMProviderError, LLMStreamInterruptedError
from pyutilz.text.secrets_scrub import log_excerpt

logger = logging.getLogger("pyutilz.llm.openai_compat")

#: The line ends of an event stream. ``str.splitlines``, which httpx uses in ``aiter_lines``, also cuts at U+2028, U+2029 and U+0085. JSON allows these
#: inside a string, so a chunk with one of them fell into two useless halves and its text was missing from the answer. A CR at the very end waits for the
#: next piece, which may begin with the LF that belongs to it.
_LINE_END = re.compile(r"\r\n|\n|\r(?=[\s\S])")


class EventStream:
    """Cuts the text of a ``text/event-stream`` body into its JSON chunks, and remembers how the stream went."""

    def __init__(self) -> None:
        #: The closing ``[DONE]`` was read.
        self.done = False
        #: Chunks that were handed out.
        self.chunks = 0
        #: The first data line that is no JSON object: a piece of the answer is missing.
        self.broken: str | None = None
        self._tail = ""
        self._foreign: list[str] = []

    def feed(self, text: str) -> list[dict[str, Any]]:
        """The chunks that ``text``, the next piece of the body, completes. End the body with ``feed("\\n")``."""
        lines = _LINE_END.split(self._tail + text)
        self._tail = lines.pop()
        found = []
        for raw_line in lines:
            if self.done:
                break
            line = raw_line.lstrip("\ufeff")  # the body may begin with a byte order mark
            if line.startswith("data:"):
                chunk = self._chunk(line[5:].strip())
                if chunk is not None:
                    found.append(chunk)
            elif self.chunks == 0 and line and not line.startswith((":", "event:", "id:", "retry:")):
                self._foreign.append(line)
        return found

    @property
    def foreign_text(self) -> str:
        """What came instead of an event stream: the lines before any chunk that belong to no event."""
        return "\n".join(self._foreign)

    def _chunk(self, data: str) -> dict[str, Any] | None:
        """The object of one data line, or None for ``[DONE]``, an empty line, and one that is no JSON object."""
        if data == "[DONE]":
            self.done = True
        if not data or self.done:
            return None
        try:
            chunk = _json_loads(data)
        except ValueError:  # best-effort: the stream is read to its end, usage included, and refused then
            chunk = None
        if isinstance(chunk, dict):
            self.chunks += 1
            return chunk
        if self.broken is None:
            self.broken = log_excerpt(data)
        return None


async def _chunks(resp: Any, events: EventStream) -> AsyncGenerator[dict[str, Any], None]:
    """The chunks of a streamed reply up to its ``[DONE]``; ``events`` knows afterwards how it ended."""
    async for piece in resp.aiter_text():
        for chunk in events.feed(piece):
            yield chunk
        if events.done:
            return
    for chunk in events.feed("\n"):  # the last line may have come without a line end
        yield chunk


class StreamingMixin(StreamAttemptsMixin):
    """``generate_stream`` and its parts; see the module docstring."""

    if TYPE_CHECKING:  # supplied by OpenAICompatibleProvider and its other mixins
        model_name: str
        _provider_name: str
        _client: Any
        semaphore: Any
        _last_finish_reason: Any
        _last_post_reasoning_tokens: Any
        last_tool_calls: Any
        last_citations: Any
        _reasoning_fragments: Any

        def _reset_per_call_state(self) -> None:
            """Forget what the last call left. (typing stub)"""
        async def _async_prepare(self) -> None:
            """Fetch what the limits of the model need. (typing stub)"""
        def _build_stream_body(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            """The request body of a streamed call. (typing stub)"""
        def _request_timeout(self, body: dict[str, Any]) -> Any:
            """Seconds that a request may take. (typing stub)"""
        def _capture_rate_limit_headers(self, headers: Any) -> None:
            """Keep the rate-limit headers of a reply. (typing stub)"""
        def _handle_special_status(self, resp: Any) -> None:
            """Raise for a status that means something of its own to a provider. (typing stub)"""
        def _track_provider_specific_response(self, data: dict[str, Any]) -> None:
            """Keep the metadata of a reply. (typing stub)"""
        def _raise_for_error_in_body(self, payload: dict[str, Any], request: Any, partial: list[str] | None = None) -> None:
            """Raise the error that a body carries. (typing stub)"""
        def _raise_for_refusal(self, refusal: Any, text: str) -> None:
            """Raise when the model has declined. (typing stub)"""
        def _unwrap_completion(self, data: dict[str, Any], resp: Any) -> str | None:
            """The text of a whole completion. (typing stub)"""
        def _record_usage(self, usage: dict[str, Any]) -> None:
            """Add token counts to the totals. (typing stub)"""
        def _note_call_without_usage(self, *, answered: bool = True) -> None:
            """Count a call without token counts. (typing stub)"""

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int = 0,
        json_mode: bool = False,
        thinking: bool | str | int | None = None,
        json_schema: dict[str, Any] | None = None,
        images: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the model's answer as it is written (server-sent events).

        ``tools`` / ``tool_choice`` / ``extra_body``: as on ``generate``. With ``n`` above 1 only the first answer is streamed.

        Yields each piece of the answer as a string; the caller concatenates. The token counts are recorded when the stream has ended, however it ended.

        A stream that ends normally gave the whole answer. Otherwise it ends with an error, after the pieces that did arrive:
        ``LLMStreamInterruptedError`` when it broke off, ``LLMTruncationError`` at ``max_tokens``, ``LLMSafetyBlockError`` when the content filter cut it,
        ``LLMRefusalError`` when the model declined, and ``LLMProviderError`` when it held no text and no tool call.

        Retry semantics: a tenacity ``@retry`` decorator is a NO-OP on an async-generator function (tenacity dispatches on ``iscoroutinefunction``, which is
        False for async generators), so the loop below does it, under the same policy as ``generate``. Only a stream that has not begun to answer is opened
        again. Once the FIRST chunk carrying a choice (a reasoning delta included: generating is billed) has arrived, a failure reaches the caller:
        restarting a partially consumed stream would duplicate already-emitted tokens.
        """
        self._reset_per_call_state()

        # Awaited unconditionally: BOTH the auto-budget (``max_output_tokens``) and the context clamp
        # (``context_window``) are sync properties that may hit the network on a catalogue miss.
        await self._async_prepare()
        body = self._build_stream_body(
            prompt, system, temperature, max_tokens, json_mode, thinking, json_schema, images, tools=tools, tool_choice=tool_choice, extra_body=extra_body
        )
        attempts = ManualAttempts()
        body_repaired = False
        while True:
            attempts.attempt_number += 1
            # Any chunk of this attempt that carried a choice (a reasoning delta included) means the upstream was generating,
            # and generating is billed: such a stream is never re-opened. A stream dropped mid-reasoning used to be retried up
            # to MAX_RETRY_ATTEMPTS times, each attempt paid for and none recorded (glossum refsuite audit O-P0-4).
            attempt_state: dict[str, Any] = {"generation_id": None, "response_started": False, "generated_chunks": 0}
            box: dict[str, Any] = {"latest_usage": None, "streamed_text": []}
            try:
                stream = self._stream_attempt(body, attempt_state, box)
                try:
                    async for content in stream:
                        yield content
                finally:
                    await stream.aclose()
                self._record_attempt_usage(attempt_state, box, answered=True)
                self._raise_unless_complete(body, box)
                return
            # Exception, plus the two non-Exception ways an attempt ends early: a cancellation (the caller's timeout or watchdog) and the
            # generator being closed by a consumer that stops reading. KeyboardInterrupt and SystemExit are deliberately not caught.
            except (Exception, asyncio.CancelledError, GeneratorExit) as exc:
                # What a failed attempt has used is billed like that of a good one.
                self._record_attempt_usage(attempt_state, box, answered=False)
                self._note_aborted_stream_attempt(attempts.attempt_number, attempt_state, exc)
                if not isinstance(exc, Exception):
                    raise  # abandoned by the caller, who may have been billed for it; never retried
                repaired = None if body_repaired else await self._repaired_unstarted_body(exc, body, attempt_state)
                if repaired is None and not await self._waited_for_next_attempt(exc, attempt_state, attempts):
                    raise_provider_error(exc)
                if repaired is not None:
                    # One repair re-issue, mirroring _post_and_unwrap's: an endpoint that refuses ``reasoning: {enabled: false}`` used to fail 100% of
                    # STREAMING calls made with thinking=False (a 400/404 is non-retryable) while the identical non-streaming call succeeded after one
                    # repaired re-issue (2026-09-03 audit F14).
                    body, body_repaired = repaired, True

    async def _repaired_unstarted_body(self, exc: Exception, body: dict[str, Any], attempt_state: dict[str, Any]) -> dict[str, Any] | None:
        """The body to open the stream with again when the upstream refused a parameter of it; None when it did not, or has already begun to answer."""
        if attempt_state["generated_chunks"]:
            return None
        repaired = await self._repaired_stream_body(exc, body)
        if repaired is not None:
            logger.warning(
                "%s/%s rejected a streaming request parameter - re-opening the stream once with it adjusted.",
                self._provider_name, self.model_name,
            )
        return repaired

    async def _waited_for_next_attempt(self, exc: Exception, attempt_state: dict[str, Any], attempts: ManualAttempts) -> bool:
        """Sleep and return True when the stream may be opened again after ``exc``; False when the call has to end with it."""
        if attempt_state["generated_chunks"] or not _is_retryable_http_error(exc):
            return False
        wait_s = self._stream_retry_backoff(exc, attempts.attempt_number)
        if attempts.give_up_after(exc, wait_s):
            return False
        logger.warning(
            "Streaming attempt %d failed (%s: %s), retrying in %.0fs...",
            attempts.attempt_number, type(exc).__name__, str(exc)[:200], wait_s,
        )
        await asyncio.sleep(wait_s)
        return True

    @staticmethod
    def _stream_retry_backoff(exc: BaseException, attempt: int) -> float:
        """Seconds to wait before re-opening a failed stream: exponential backoff with jitter, floored by any Retry-After."""
        # Mirror _retry.RETRY_WAIT: exponential 5->10->20->...->300s
        # (multiplier=2, min=5, max=300) plus random jitter [0,5).
        doubled = 2.0 * 2 ** min(attempt - 1, 10)  # an endless call must not get as far as numbers that no float can hold
        backoff = min(300.0, max(5.0, doubled)) + random.uniform(0, 5)  # nosec B311 - retry-jitter timing only, not security/cryptographic use
        # Honour a server-supplied Retry-After, taking the larger of (server hint, exponential floor) so we
        # never retry sooner than the server asked and re-trigger the rate limit.
        server_hint = requested_pause(exc)
        return float(max(backoff, server_hint) if server_hint is not None else backoff)

    async def _stream_attempt(self, body: dict[str, Any], attempt_state: dict[str, Any], box: dict[str, Any]) -> AsyncGenerator[str, None]:
        """Open one streaming request and yield its content deltas; usage, streamed text and how the stream ended are left in ``box``."""
        async with self.semaphore:
            # The derived timeout, as on the buffered path: without it the stream inherits the
            # client's 240 s and dies mid-thought (glm-5.3-flash thinks 393 s before its first
            # content byte, 2026-09-13). See `_timeout_for` -- written for this same model.
            async with self._client.stream(
                "POST", "/chat/completions", json=body, timeout=self._request_timeout(body),
            ) as resp:
                await self._raise_for_refused_stream(resp)
                attempt_state["response_started"] = True
                events = EventStream()
                tool_call_fragments: dict[int, dict[str, Any]] = {}
                chunks = _chunks(resp, events)
                try:
                    async for chunk in chunks:
                        content = self._fold_stream_chunk(chunk, resp, attempt_state, box, tool_call_fragments)
                        if content:
                            yield content
                finally:
                    await chunks.aclose()
                # Truncation / tool-call / citation state, previously never written on the streaming path at all: _reset_per_call_state() zeroed
                # them at the top and nothing here filled them in, so a stream cut off by max_tokens returned normally with _last_finish_reason None
                # and the documented "double max_tokens and re-issue" contract never engaged, while a tool-call-only reply reported
                # last_tool_calls == [] as fact (2026-09-03 audit F11).
                # Response-level metadata (id, model, provider) usually rides on the FIRST
                # chunk; some upstreams send it on the last. BOTH are consulted now --
                # passing only the last chunk (typically the usage-only trailer, whose
                # choices are empty) left last_generation_id None after every streamed
                # call, so the fetch_generation_stats() reconciliation OpenRouter's own
                # docstring recommends for streams raised ValueError (audit F36).
                self._finish_stream_metadata(box.get("first_chunk"), box.get("last_chunk"), tool_call_fragments)
                box["broken_chunk"] = events.broken
                box["closed"] = events.done
                if events.chunks == 0 and events.broken is None and not events.done:
                    whole = self._answer_that_was_not_streamed(events.foreign_text, resp, attempt_state, box)
                    if whole:
                        box["streamed_text"].append(whole)
                        yield whole

    async def _raise_for_refused_stream(self, resp: Any) -> None:
        """Raise the error of a reply that opens no stream."""
        self._capture_rate_limit_headers(resp.headers)
        aread = getattr(resp, "aread", None)
        if resp.status_code >= 300 and aread is not None:
            # An error body is small; reading it lets `_handle_special_status` classify the error by
            # its body (OpenAI's exhausted-credit 429) exactly as on the buffered path.
            await aread()
        self._handle_special_status(resp)
        raise_for_status_with_reason(resp, self._provider_name)

    def _fold_stream_chunk(
        self, chunk: dict[str, Any], resp: Any, attempt_state: dict[str, Any], box: dict[str, Any], tool_call_fragments: dict[int, dict[str, Any]]
    ) -> str | None:
        """Take what one chunk adds to the attempt, and return its piece of the answer, if any."""
        usage = chunk.get("usage")
        if usage and isinstance(usage, dict):
            # The usage block tends to arrive on a chunk with empty choices AFTER the last content delta, and some upstreams send a growing one with
            # every chunk: the last one counts. Read before the error check, because a failed stream is billed as well.
            box["latest_usage"] = usage
        first = "first_chunk" not in box
        if first:
            box["first_chunk"] = chunk
            # Now, not only after the loop: a stream dying mid-answer never gets there, and without its id its cost reads 0.
            self._track_provider_specific_response(chunk)
        # `_apply_stream_chunk` returns None for a chunk without choices, so an error chunk used to be
        # skipped: the stream ended empty or cut short with no exception.
        self._raise_for_error_in_body(chunk, resp.request, box["streamed_text"])
        box["last_chunk"] = chunk
        self._note_stream_chunk(attempt_state, chunk, first=first)
        content = self._apply_stream_chunk(chunk, tool_call_fragments)
        if content:
            box["streamed_text"].append(content)
        refusal = ((first_choice(chunk.get("choices")) or {}).get("delta") or {}).get("refusal")
        if isinstance(refusal, str):
            box["refusal"] = box.get("refusal", "") + refusal
        return content

    def _apply_stream_chunk(self, chunk: dict[str, Any], tool_call_fragments: dict[int, dict[str, Any]]) -> str | None:
        """Fold one SSE chunk's choice into per-call metadata, returning its content delta if any.

        Finish reason, citations and tool-call fragments are recorded here; the caller keeps the
        usage block and the first/last-chunk bookkeeping, which are read off the envelope rather
        than the choice.
        """
        choice = first_choice(chunk.get("choices"))
        if choice is None:
            return None
        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self._last_finish_reason = finish_reason
        chunk_citations = chunk.get("citations")
        if chunk_citations:
            self.last_citations = list(chunk_citations)
        delta = choice.get("delta") or {}
        _accumulate_stream_tool_calls(tool_call_fragments, delta.get("tool_calls"))
        # Not yielded: `generate_stream` streams the ANSWER; this is read from `last_reasoning_text`.
        reasoning_piece = _reasoning.from_payload(delta)
        self._reasoning_fragments = _reasoning.collect(self._reasoning_fragments, reasoning_piece)
        content = content_text(delta.get("content")) or None
        # The fragments above are invisible to a watchdog task (see `_progress`); this counter is not.
        note_stream_progress(reasoning_piece, content)
        return content

    def _finish_stream_metadata(
        self, first_chunk: dict[str, Any] | None, last_chunk: dict[str, Any] | None, tool_call_fragments: dict[int, dict[str, Any]]
    ) -> None:
        """Record response metadata from the first and last chunks, and the assembled tool calls, once a stream ends."""
        for meta_chunk in (first_chunk, last_chunk):
            if meta_chunk is not None:
                self._track_provider_specific_response(meta_chunk)
        if tool_call_fragments:
            self.last_tool_calls = [tool_call_fragments[i] for i in sorted(tool_call_fragments)]

    def _answer_that_was_not_streamed(self, text: str, resp: Any, attempt_state: dict[str, Any], box: dict[str, Any]) -> str | None:
        """The answer of a server that ignored ``stream: true`` and sent an ordinary completion. It is paid for like any other.

        Raises ``LLMUnparseableResponseError`` for anything else, a page of HTML or an empty body, so that the stream is opened again.
        """
        plain = httpx.Response(resp.status_code, text=text, request=resp.request)
        data = parse_response_envelope(plain, self._provider_name)
        self._track_provider_specific_response(data)
        usage = data.get("usage")
        box["latest_usage"] = usage if isinstance(usage, dict) else None
        self._note_stream_chunk(attempt_state, data, first=True)
        answer = self._unwrap_completion(data, plain)
        box["closed"] = True
        note_stream_progress(None, answer)
        return answer

    def _record_attempt_usage(self, attempt_state: dict[str, Any], box: dict[str, Any], *, answered: bool) -> None:
        """Add what one attempt has used to the totals, once.

        Recording per chunk double-counted spend and call count on upstreams that emit cumulative usage on more than the final chunk.
        """
        usage = box.get("latest_usage")
        if box.get("counted") or not (usage or answered or attempt_state["generated_chunks"]):
            return  # counted before, or nothing was generated
        box["counted"] = True
        attempt_state["usage_recorded"] = bool(usage)
        if usage:
            self._track_streaming_usage(usage)
        else:
            self._note_call_without_usage(answered=answered)

    def _track_streaming_usage(self, usage: dict[str, Any]) -> None:
        """Mirror of the non-streaming usage path, for streaming responses.

        Called when an SSE chunk's ``usage`` field is non-empty (OpenAI-
        compat upstreams send it on the final chunk when
        ``stream_options.include_usage=true``). Delegates to
        ``_record_usage`` so both paths stay in sync.
        """
        self._record_usage(usage)

    def _raise_for_stream_finish(self, text: str) -> None:
        """Raise when the finish reason says that ``text`` is not the whole answer (see ``raise_for_finish_reason``)."""
        raise_for_finish_reason(self._provider_name, self._last_finish_reason, text, streamed=True)

    def _raise_unless_complete(self, body: dict[str, Any], box: dict[str, Any]) -> None:
        """Raise when a stream that closed normally did not hold a whole answer."""
        text = "".join(box["streamed_text"])
        self._raise_for_refusal(box.get("refusal"), text)
        self._raise_for_stream_finish(text)
        broken = box.get("broken_chunk")
        if broken is not None:
            raise LLMStreamInterruptedError(
                f"{self._provider_name} sent a chunk that is no JSON object, so a piece of the answer is missing: {broken}", partial_text=text
            )
        if not box.get("closed") and not self._last_finish_reason:
            raise LLMStreamInterruptedError(
                f"{self._provider_name} closed the stream in the middle of the answer: there was no finish reason and no [DONE]", partial_text=text
            )
        if text or self.last_tool_calls:
            return
        raise LLMProviderError(
            f"{self._provider_name}/{self.model_name} returned an empty completion "
            f"(finish_reason={self._last_finish_reason!r}, reasoning_tokens={self._last_post_reasoning_tokens}, "
            f"response_format={'sent' if 'response_format' in body else 'not sent'})"
        )
