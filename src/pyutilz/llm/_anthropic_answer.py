"""What the Messages API sends back: the message that the events of a stream make up, its tokens, its text, and which failures may pass.

All of it is read as plain dicts. The classes of the SDK know what there was when that release was made: in 0.41 the helper that puts a stream together fails on
thinking, and up to 0.84 it leaves out what the last event says about a refusal and about the thinking tokens.
"""

from __future__ import annotations

from typing import Any

from pyutilz.llm._client_errors import is_transport_error, is_unsendable, section
from pyutilz.llm._openai_compat_http import parse_response_envelope, reason_excerpt, status_is_transient
from pyutilz.llm._progress import note_stream_progress
from pyutilz.llm.exceptions import (
    JSONParsingError,
    LLMProviderError,
    LLMRefusalError,
    LLMStreamInterruptedError,
    LLMTruncationError,
    LLMUnparseableResponseError,
)

__all__ = [
    "StreamedMessage",
    "answer_text",
    "is_streamed",
    "may_pass",
    "message_in_one_piece",
    "message_texts",
    "never_goes_out",
    "plain",
    "tokens_used",
]

#: Errors that pass, by their type. It is all that tells about an error in the middle of a stream, whose reply has begun with a status of 200.
_PASSING_ERRORS = frozenset({"rate_limit_error", "api_error", "timeout_error", "overloaded_error"})
#: What the account may spend is spent, for the month or by its contract. The status is that of a rate limit, but no pause within a call helps.
_NOTHING_LEFT_TO_SPEND = frozenset({"enforced_spend_limit_reached", "contract_spend_limit_reached"})


def plain(value: Any) -> Any:
    """What the API has sent, out of an object of the SDK: dicts and lists, with the fields that were there and no others.

    ``to_dict`` of the SDK is meant for that. In 0.41 it fails, depending on the release of pydantic, as soon as there is a block of a kind that this SDK does
    not know (``'MockValSer' object cannot be converted to 'SchemaSerializer'``), and thinking is one of those.
    """
    if isinstance(value, list):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {name: plain(item) for name, item in value.items()}
    sent = getattr(value, "model_fields_set", None)
    if sent is None:
        return value
    # Not dict(value), which lacks the fields that the SDK does not know when pydantic is 2.0.
    known = {name: item for name, item in vars(value).items() if name in sent}
    return plain({**known, **(value.model_extra or {})})


class StreamedMessage:
    """Puts a message together from the events of its stream: the text and the thinking of its blocks, and what the first and the last event say about it."""

    def __init__(self) -> None:
        self._about: dict[str, Any] = {}
        self._pieces: dict[tuple[Any, str], list[str]] = {}

    def add(self, event: Any) -> None:
        """Take in the next event.

        Args:
            event: One event of the stream.

        Raises:
            ValueError: it is no object.
        """
        if not isinstance(event, dict):
            raise ValueError(f"it is no object but {event!r:.100}")
        kind = event.get("type")
        if kind == "message_start":
            self._about = section(event, "message")
        elif kind == "content_block_start":
            self._add_piece(event.get("index"), section(event, "content_block"))
        elif kind == "content_block_delta":
            self._add_piece(event.get("index"), section(event, "delta"))
        elif kind == "message_delta":
            # The counts of the prompt came with the first event. A null here says nothing about them.
            usage = {name: count for name, count in section(event, "usage").items() if count is not None}
            self._about = {**self._about, **section(event, "delta"), "usage": {**section(self._about, "usage"), **usage}}

    def _add_piece(self, index: Any, part: dict[str, Any]) -> None:
        """Add the beginning of the block ``index``, or a piece of it. Whatever has neither text nor thinking, a signature for one, is left out."""
        for kind in ("thinking", "text"):
            piece = part.get(kind)
            if isinstance(piece, str):
                self._pieces.setdefault((index, kind), []).append(piece)
                note_stream_progress(piece if kind == "thinking" else None, piece if kind == "text" else None)

    @property
    def complete(self) -> bool:
        """Whether the model has come to an end. A stream that stops before it says why the model stopped has been cut off."""
        return self._about.get("stop_reason") is not None

    def message(self) -> dict[str, Any]:
        """The message as the API writes it when it is not streamed."""
        return {**self._about, "content": [{"type": kind, kind: "".join(pieces)} for (_index, kind), pieces in self._pieces.items()]}

    def begun(self) -> dict[str, Any] | None:
        """The message as far as it has come, for an answer that broke off; None when not even its first event has arrived.

        The first event counts the prompt. How long the answer is comes with the last one only, so a quarter of the characters that have arrived stands in for
        it: a lower bound, because the text of the thinking is a summary at most.
        """
        if not self._about:
            return None
        message, usage = self.message(), section(self._about, "usage")
        written = sum(len(piece) for pieces in self._pieces.values() for piece in pieces) // 4
        return {**message, "usage": {**usage, "output_tokens": max(_count(usage, "output_tokens"), written)}}


def is_streamed(response: Any) -> bool:
    """Whether ``response`` can be the stream of events that was asked for. Some gateways do not know ``stream`` and send the message in one piece.

    Only what is certainly no stream counts as none, since a gateway may also stream under a content type of its own.
    """
    content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    return not (content_type.endswith("json") or content_type == "text/html" or response.headers.get("content-length") == "0")


async def message_in_one_piece(response: Any) -> dict[str, Any]:
    """The message in a reply that is no stream.

    Args:
        response: The HTTP reply.

    Returns:
        The message as a dictionary.

    Raises:
        anthropic.APIStatusError: the reply has an error in the place of a message, although its status is 200.
        LLMUnparseableResponseError: it is neither, such as the page of a proxy.
    """
    import anthropic

    await response.aread()
    message = parse_response_envelope(response, "Anthropic")
    if message.get("error"):
        raise anthropic.APIStatusError(f"Anthropic returned an error in place of a message: {reason_excerpt(response)}", response=response, body=message)
    if not isinstance(message.get("content"), list):
        raise LLMUnparseableResponseError(f"Anthropic returned JSON that is no message: it has the fields {sorted(message)}", status_code=response.status_code)
    for text in message_texts(message):
        note_stream_progress(None, text)
    return message


def _blocks(message: dict[str, Any], kind: str) -> list[str]:
    """The contents of all blocks of one kind, ``text`` or ``thinking``."""
    content = message.get("content")
    blocks = [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []
    return [block[kind] for block in blocks if block.get("type") == kind and isinstance(block.get(kind), str)]


def message_texts(message: dict[str, Any]) -> list[str]:
    """Every block of text. There are several where the text has citations, or thinking between its parts: the first alone is not the answer."""
    return _blocks(message, "text")


def _count(counts: dict[str, Any], name: str) -> int:
    """A count of tokens, 0 where the API sends none or a null."""
    value = counts.get(name)
    return value if isinstance(value, int) else 0


def tokens_used(message: dict[str, Any]) -> dict[str, Any]:
    """The tokens that ``message`` has cost, by what they were.

    ``output_tokens_details.thinking_tokens`` is the billed count of the thinking (https://platform.claude.com/docs/en/build-with-claude/extended-thinking).
    What can be read of the thinking is a summary at most, so a quarter of its characters stands in only for a reply without that count, and
    ``reasoning_estimated`` then says so.
    """
    usage = section(message, "usage")
    reported = section(usage, "output_tokens_details").get("thinking_tokens")
    estimate = 0 if isinstance(reported, int) else sum(max(1, len(thought) // 4) for thought in _blocks(message, "thinking"))
    return {
        "input_tokens": _count(usage, "input_tokens"),
        "output_tokens": _count(usage, "output_tokens"),
        "reasoning_tokens": reported if isinstance(reported, int) else estimate,
        "reasoning_estimated": estimate > 0,
        "cache_creation_input_tokens": _count(usage, "cache_creation_input_tokens"),
        "cache_creation_1h_input_tokens": _count(section(usage, "cache_creation"), "ephemeral_1h_input_tokens"),
        "cache_read_input_tokens": _count(usage, "cache_read_input_tokens"),
    }


def answer_text(message: dict[str, Any], model: str) -> str:
    """The text of ``message``, or the error that it stands for. What the model did write is kept in the error, since it has been paid for.

    * Cut off by ``max_tokens`` or by a full context window: :class:`LLMTruncationError`. The API says to treat the second like the first
      (https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons).
    * Declined: :class:`LLMRefusalError` with the ``stop_details``.
    * ``schema_enforcement_failed``: :class:`JSONParsingError`. The text does not follow the schema and is to be thrown away; the same request can succeed.
    * No text at all: :class:`LLMProviderError`.
    """
    text, reason = "".join(message_texts(message)), message.get("stop_reason")
    if reason in ("max_tokens", "model_context_window_exceeded"):
        raise LLMTruncationError(f"Anthropic response truncated (stop_reason={reason!r})", finish_reason=reason, partial_text=text)
    if reason == "refusal":
        why = message.get("stop_details")
        details = {"stop_details": why, "model": model}
        raise LLMRefusalError(f"{model} declined to respond (stop_reason='refusal', stop_details={why!r})", raw_text=text if text else None, details=details)
    if reason == "schema_enforcement_failed":
        raise JSONParsingError(f"{model} did not keep to the JSON schema (stop_reason={reason!r})", details={"stop_reason": reason, "model": model})
    if not text:
        raise LLMProviderError(f"Anthropic returned no text (stop_reason={reason!r})")
    return text


def may_pass(exc: BaseException) -> bool:
    """Whether the request that failed with ``exc`` may succeed when it is sent again. The rule for a status is the one of all providers."""
    import anthropic

    if isinstance(exc, LLMStreamInterruptedError):
        return exc.retryable
    if isinstance(exc, anthropic.APIStatusError):
        return _refusal_may_pass(exc.status_code, exc.body)
    if isinstance(exc, anthropic.APIConnectionError):
        return not never_goes_out(exc)
    return isinstance(exc, LLMUnparseableResponseError) or is_transport_error(exc)


def _refusal_may_pass(status: int, body: Any) -> bool:
    """:func:`may_pass` for an error that the server has sent. A gateway may write it in a form of its own, as a plain text for one."""
    error = section(body, "error")
    if str(section(error, "details").get("error_code")) in _NOTHING_LEFT_TO_SPEND:
        return False
    if status != 200:
        return status_is_transient(status)
    kind = error.get("type")
    return kind in _PASSING_ERRORS if isinstance(kind, str) else True


def never_goes_out(exc: BaseException) -> bool:
    """Whether the SDK cannot send the request at all, however often it is tried: for a bad address, or a key that no header can hold.

    From 2.0 on the SDK looks at the key itself, and that error of it has no cause. Every other connection error has the one of the HTTP client as its cause.
    """
    import anthropic

    return isinstance(exc, anthropic.APIConnectionError) and (exc.__cause__ is None or is_unsendable(exc.__cause__))
