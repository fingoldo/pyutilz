"""What the answers of OpenAI-compatible providers mean: statuses, error bodies, envelopes, finish reasons and the pieces of a tool call.

Carved out of ``openai_compat.py`` (which had grown past the repo's 1000-LOC module budget) as a
cohesive block: everything here is module-level, provider-independent and depends on nothing in
``OpenAICompatibleProvider``. The facade re-exports every name, so ``from pyutilz.llm.openai_compat
import parse_response_envelope`` keeps resolving.
"""

from __future__ import annotations

import contextlib
import logging
import re
from typing import Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.core import jsonlib
from pyutilz.core.env_number import finite_float
from pyutilz.llm._client_errors import is_transport_error
from pyutilz.llm._retry import infinite_retry_kwargs, parse_retry_after, wait_honoring_retry_after  # noqa: F401 -- the last two are re-exported
from pyutilz.llm.exceptions import (
    LLMProviderError,
    LLMSafetyBlockError,
    LLMStreamInterruptedError,
    LLMTruncationError,
    LLMUnparseableResponseError,
)
from pyutilz.text.secrets_scrub import log_excerpt

logger = logging.getLogger(__name__)

# Per-chunk streaming parse (runs per token); orjson via the core jsonlib helper.
_json_loads = jsonlib.loads
_JSONDecodeError = jsonlib.JSONDecodeError


#: The statuses below 500 that another attempt can change.
_TRANSIENT_CLIENT_STATUSES = frozenset({
    402,  # out of credit: a balance is often topped up within minutes, so there is a short grace, see ``_retry.BILLING_GRACE_SECONDS``
    408,  # the server gave up waiting for the request
    409,  # a conflict with something that runs at the moment
    425,  # too early
    429,  # rate limit
})
#: The answers from 500 on that stay what they are: the server does not know the method, or the version of HTTP.
_PERMANENT_SERVER_STATUSES = frozenset({501, 505})


def status_is_transient(status: int) -> bool:
    """Whether the same request may succeed later. Only what is known to pass is repeated; every other status ends the call.

    The rule used to name the permanent ones instead (400, 401, 403, 404, 405, 410, 422), and what the list had forgotten was sent again for hours: a 413
    (a prompt with large images), a redirect. Two of the old entries were learned the hard way. OpenRouter answers 404 for a dead or misspelled model even
    while /models/{id}/endpoints still lists endpoints for it (the catalogue can lag), and 405 when the catalogue calls a model alive that its endpoint does
    not serve: observed 2026-05-05 on llama-guard-4-12b, nemotron-3-nano-30b-a3b and olmo-3.1-32b-instruct, 110+ calls each spinning through 50 attempts
    and blocking the concurrency pool for hours.
    """
    return status in _TRANSIENT_CLIENT_STATUSES or (status >= 500 and status not in _PERMANENT_SERVER_STATUSES)


#: String error codes OpenRouter (and upstreams it relays) put in a 200 body or chunk, mapped to the HTTP status that
#: carries the same meaning, so the shared retry policy treats them like their numeric forms.
_STRING_ERROR_CODE_STATUS: dict[str, int] = {
    "server_error": 502,
    "internal_error": 500,
    "internal_server_error": 500,
    "bad_gateway": 502,
    "upstream_error": 502,
    "provider_error": 502,
    "service_unavailable": 503,
    "overloaded": 503,
    "overloaded_error": 503,
    "timeout": 504,
    "gateway_timeout": 504,
    "rate_limit_exceeded": 429,
    "rate_limited": 429,
    "too_many_requests": 429,
}


def error_code_status(raw_code: Any) -> int:
    """The HTTP status an in-body error ``code`` stands for: a status as is, a known transient string mapped, else 0.

    A number outside 100 to 599 is a code of the vendor's own, such as MiniMax's 1004 for a wrong key. Taken for a status it would be "above 500", and
    the call would be repeated for hours.
    """
    text = str(raw_code).strip().lower()  # a bool gives "true" or "false" and None gives "none": no code
    if text.isdigit():
        return int(text) if 100 <= int(text) <= 599 else 0
    return _STRING_ERROR_CODE_STATUS.get(text, 0)


#: Words of an error without a code, and the status that carries the same meaning. Only what a server says about a passing state.
_TRANSIENT_ERROR_WORDS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"rate.?limit|too many requests", re.IGNORECASE), 429),
    (re.compile(r"overloaded|temporarily|try again (?:later|in )|timed? ?out", re.IGNORECASE), 503),  # "shorten it and try again" is no passing state
)


def read_count(value: Any) -> int:
    """A number of tokens, 0 when there is none to read: it must not cost the caller the answers beside it."""
    number = finite_float(value)
    return 0 if number is None else int(number)


def error_object(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The ``error`` of a parsed body in its documented form, a dict with ``message`` and maybe ``code``; None when the body carries none.

    Many gateways send a plain text instead, ``{"error": "overloaded"}``: it becomes the message, and a ``code`` beside it is kept.
    """
    error = payload.get("error")
    if not error:
        return None
    return error if isinstance(error, dict) else {"message": str(error), "code": payload.get("code")}


def error_message(error: dict[str, Any]) -> str:
    """The text of an ``error`` object, with what stands beside it.

    OpenAI names the field that it refuses in ``param``, and often only there. OpenRouter wraps the answer of the upstream: the reason is then in
    ``metadata.raw``.
    """
    message = str(error.get("message") or error)
    param = error.get("param")
    if isinstance(param, str) and param and param not in message:
        message = f"{message} (param: {param})"
    metadata = error.get("metadata")
    raw = metadata.get("raw") if isinstance(metadata, dict) else None
    return f"{message}: {raw}" if isinstance(raw, str) and raw.strip() else message


def error_status(error: dict[str, Any]) -> int:
    """The HTTP status an ``error`` object stands for: by its code, else by its type, else by words that name a passing state; 0 when nothing tells."""
    status = error_code_status(error.get("code"))
    if status == 0:
        status = error_code_status(error.get("type"))
    if status == 0:
        text = str(error.get("message") or "")
        status = next((known for words, known in _TRANSIENT_ERROR_WORDS if words.search(text)), 0)
    return status


def raise_for_error_in_body(payload: dict[str, Any], request: httpx.Request, provider_name: str, partial_text: str = "") -> None:
    """Raise the error a 200 body or stream chunk carries; return when it carries none.

    * An error beside choices (OpenRouter's mid-stream error event), or in the first of them, where OpenRouter puts it beside the part of an answer that was
      not streamed, raises :class:`LLMStreamInterruptedError` carrying ``partial_text``: the upstream had started answering, so this is never an HTTP-level
      retry.
    * An error alone that stands for a status of 400 or above raises ``httpx.HTTPStatusError`` with that status, so the shared policy retries 429/5xx and
      refuses 400/404 at once. String codes such as ``server_error`` map through :func:`error_code_status`; they used to become 0 and a non-retryable
      plain error.
    * Anything else raises ``LLMProviderError`` naming the message.
    """
    error = error_object(payload) or error_object(first_choice(payload.get("choices")) or {})  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended
    if error is None:
        return
    raw_code = error.get("code")
    status = error_status(error)
    message = log_excerpt(error_message(error), _REASON_CHARS)
    if payload.get("choices"):
        raise LLMStreamInterruptedError(
            f"{provider_name} reported an error after it started answering (code={raw_code!r}): {message}",
            code=raw_code,
            partial_text=partial_text,
            retryable=status == 0 or status_is_transient(status),
        )
    if status >= 400:
        raise httpx.HTTPStatusError(
            f"{provider_name} returned error {status if raw_code is None else raw_code} in place of choices: {message}",
            request=request,
            response=httpx.Response(status, request=request, text=message),
        )
    raise LLMProviderError(f"{provider_name} returned no choices; error in body: {message}")


#: How much of the server's explanation goes into an error, and from there into the log.
_REASON_CHARS = 500


def reason_in_body(resp: Any) -> str:
    """Why the server refused a request, in its own words: the message in the body, else the whole body; "" when the body has not been read."""
    text, payload = "", None
    # best-effort: a page of HTML or plain text is shown as it is, and a streamed reply that nobody has read has no text yet
    with contextlib.suppress(ValueError, httpx.StreamError):
        text = str(resp.text)
        payload = resp.json()
    error = error_object(payload) if isinstance(payload, dict) else None
    return text if error is None else error_message(error)


def reason_excerpt(resp: Any) -> str:
    """:func:`reason_in_body` for an error or a log: one line, cut to a few hundred characters, secrets masked. For a redirect it is the goal of that."""
    location = resp.headers.get("location") if 300 <= resp.status_code < 400 else None
    if location:  # the page that comes with a redirect says no more than "Moved Permanently"
        return log_excerpt(f"a redirect to {location}, which is not followed", _REASON_CHARS)
    return log_excerpt(reason_in_body(resp), _REASON_CHARS)


def refused_request_error(resp: Any, provider_name: str) -> LLMProviderError:
    """The error for a request that the server will refuse every time (see :func:`status_is_transient`)."""
    return LLMProviderError(f"{provider_name} API error {resp.status_code}: {reason_excerpt(resp)}", details={"status_code": resp.status_code})


def raise_for_status_with_reason(resp: Any, provider_name: str) -> None:
    """``resp.raise_for_status()`` with the server's explanation in the error.

    httpx names only the status and the address. The log of every retry and the error that ends the call show this text, and without the reason nobody could
    see that a call which was repeated for two hours had no credit left.
    """
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        reason = reason_excerpt(exc.response)
        if reason:
            exc.args = (f"{provider_name} API error {exc.response.status_code}: {reason}",)
        raise


#: Finish reasons of an answer that broke off on the side of the provider: OpenRouter's "error", and two that DeepSeek documents.
_INTERRUPTED_FINISH_REASONS = frozenset({"error", "insufficient_system_resource", "aborted"})


def raise_for_finish_reason(provider_name: str, reason: Any, text: str, *, streamed: bool = False) -> None:
    """Raise when ``reason`` says that ``text`` is not the whole answer; return when it is one, or when the reason is unknown.

    * Broken off by the provider: :class:`LLMStreamInterruptedError`. It is billed and failed, and a fragment is no answer. A fresh request may succeed.
    * ``length``: :class:`LLMTruncationError`, whose contract is to ask again with a larger ``max_tokens``.
    * ``content_filter``: :class:`LLMSafetyBlockError`, which the other providers raise for the same outcome. Asking again does not help.

    Each error carries ``text``: the caller has paid for it and may want to keep it.
    """
    what = f"{provider_name} {'streamed response' if streamed else 'response'}"
    if reason in _INTERRUPTED_FINISH_REASONS:
        raise LLMStreamInterruptedError(f"{provider_name} {'stream' if streamed else 'response'} ended with finish_reason={reason!r}", partial_text=text)
    if reason == "length":
        raise LLMTruncationError(f"{what} truncated by max_tokens (finish_reason='length')", finish_reason="length", partial_text=text)
    if reason == "content_filter":
        raise LLMSafetyBlockError(f"{what} cut by the content filter (finish_reason='content_filter')", raw_text=text, details={"finish_reason": reason})


def content_text(content: Any) -> str:
    """The text of a message's ``content``: a string as it is, the text parts of the list that some servers send, and "" for anything else."""
    if isinstance(content, list):
        return "".join(part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str))
    return content if isinstance(content, str) else ""


def first_choice(choices: Any) -> dict[str, Any] | None:
    """The choice with index 0 (a missing index counts as 0), or None when there is none.

    With ``n`` above 1 the chunks of a stream belong to several answers, and ``index`` says to which. Reading them all mixed the answers into one text.
    """
    if not isinstance(choices, list):
        return None
    return next((choice for choice in choices if isinstance(choice, dict) and not choice.get("index")), None)


def merge_extra_body(body: dict[str, Any], extra: Any) -> dict[str, Any]:
    """``body`` with ``extra`` merged over it, LAST: its top-level keys win, and a dict value merges one level into a dict
    already present (so ``{"provider": {"zdr": True}}`` adds to the routing block instead of replacing it).

    ``extra`` may be a mapping or a tuple of ``(key, value)`` pairs (the hashable form a factory cache key needs).
    """
    items = extra.items() if hasattr(extra, "items") else extra
    out = dict(body)
    for key, value in items:
        current = out.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            out[key] = {**current, **value}
        else:
            out[key] = value
    return out


def http_retry_policy() -> dict[str, Any]:
    """Tenacity kwargs for transient HTTP errors. Built on first call (see ``lazy_retry``)."""
    from tenacity import retry_if_exception

    return {"retry": retry_if_exception(_is_retryable_http_error), **infinite_retry_kwargs()}


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Whether another attempt may succeed after ``exc``: a transient status (:func:`status_is_transient`), a failed transport, an unusable envelope."""
    if isinstance(exc, httpx.HTTPStatusError):
        return status_is_transient(exc.response.status_code)
    if isinstance(exc, LLMStreamInterruptedError):
        return exc.retryable
    # An empty or non-JSON body on an otherwise-successful response is the same class of transient fault as
    # a transport error, but `resp.json()` reports it as `json.JSONDecodeError` (a `ValueError`), which
    # matches neither branch above - so it used to escape this predicate entirely and fail the call outright.
    if isinstance(exc, LLMUnparseableResponseError):
        return True
    return is_transport_error(exc)


def unparseable_reply(what: str, body: str, status: int = 200) -> LLMUnparseableResponseError:
    """The error for a reply that is not what the API promises: ``what`` it is, and how its ``body`` begins."""
    return LLMUnparseableResponseError(f"{what}; it begins with: {log_excerpt(body, 100)}", status_code=status, body_excerpt=body[:500])


def parse_response_envelope(resp: Any, provider_name: str) -> dict[str, Any]:
    """`resp.json()` as a dict, or `LLMUnparseableResponseError` so the retry decorator can see it.

    Three failure shapes collapse into one raise, because the caller's response to all three is the same
    (re-issue): an empty body, a body that is not JSON at all (an intermediary's HTML gateway page), and
    valid JSON that is not an object (a bare string or list, which every downstream `.get` would crash on).
    The excerpt is capped rather than dropped - a log line saying only "not JSON" cannot distinguish a
    504 page from a truncated envelope, and that distinction is the whole reason to read the log.
    """
    body = resp.text or ""
    if not body.strip():
        raise LLMUnparseableResponseError(
            f"{provider_name} returned an empty body with status {resp.status_code}",
            status_code=resp.status_code,
        )
    try:
        data = resp.json()
    except (ValueError, _JSONDecodeError) as exc:
        raise unparseable_reply(f"{provider_name} returned a non-JSON body with status {resp.status_code}: {exc}", body, resp.status_code) from exc
    if not isinstance(data, dict):
        raise LLMUnparseableResponseError(
            f"{provider_name} returned JSON of type {type(data).__name__}, not the expected object",
            status_code=resp.status_code,
            body_excerpt=body[:500],
        )
    return data


def _accumulate_stream_tool_calls(acc: dict, fragments: object) -> None:
    """Merge one SSE delta's ``tool_calls`` fragments into ``acc``, keyed by the OpenAI ``index``.

    Streaming splits a single tool call across many chunks: the first carries ``id``/``type`` and
    the function ``name``, every later one appends a slice of the JSON ``arguments`` string. Only
    the reassembled whole is a usable tool call, which is why the streaming path used to report
    none at all (2026-09-03 audit F11). Malformed fragments are skipped rather than raised on --
    a partial tool call must never turn a successful stream into an exception.
    """
    if not isinstance(fragments, list):
        return
    for fragment in fragments:
        if not isinstance(fragment, dict):
            continue
        index = fragment.get("index", 0)
        if not isinstance(index, int):
            continue
        entry = acc.setdefault(index, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
        if fragment.get("id"):
            entry["id"] = fragment["id"]
        if fragment.get("type"):
            entry["type"] = fragment["type"]
        func = fragment.get("function")
        if isinstance(func, dict):
            if func.get("name"):
                entry["function"]["name"] = func["name"]
            args = func.get("arguments")
            if isinstance(args, str):
                entry["function"]["arguments"] += args
