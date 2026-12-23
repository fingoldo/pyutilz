"""Exceptions for LLM providers."""

from __future__ import annotations

from typing import Any


class LLMProviderError(Exception):
    """Error from LLM provider (Anthropic, Gemini, etc.)."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class JSONParsingError(LLMProviderError, ValueError):
    """Raised when JSON parsing fails.

    Inherits BOTH bases on purpose: ``ValueError`` keeps every pre-existing ``except ValueError``
    call site working, while ``LLMProviderError`` makes the domain root actually catch-all -- a
    caller wrapping an LLM call in ``except LLMProviderError`` used to have malformed model JSON
    escape past the handler as a bare ``ValueError``.
    """


class LLMRefusalError(LLMProviderError):
    """LLM refused to answer (safety / alignment / policy).

    Distinct from a transient error: the LLM *did* respond, and the caller
    should NOT retry — another call will almost certainly refuse again.
    Downstream should translate this to a domain-specific fallback
    (e.g. ``can_do=False`` for job evaluation).
    """

    def __init__(self, message: str, raw_text: str | None = None, details: dict | None = None):
        super().__init__(message, details=details)
        self.raw_text = raw_text


class LLMSafetyBlockError(LLMRefusalError):
    """LLM response suppressed by the provider's safety filter.

    Gemini: ``candidate.finish_reason == SAFETY``. OpenAI: content policy
    rejection. Treated identically to a refusal — do not retry.
    """

    pass


class LLMTruncationError(LLMProviderError, ValueError):
    """LLM stopped because ``max_tokens`` was hit mid-generation.

    Retryable — caller should double ``max_tokens`` (capped) and re-issue.

    Inherits both bases for the same reason as :class:`JSONParsingError`: ``except ValueError``
    call sites keep working AND ``except LLMProviderError`` now covers it.
    """

    def __init__(self, message: str, finish_reason: str | None = None, partial_text: str = ""):
        super().__init__(message)
        self.finish_reason = finish_reason
        # The text the model DID produce before the cutoff. Carried because the caller's whole reason for
        # catching this is to salvage a paid-for call: without it, a truncation, a wrong JSON shape and a
        # refusal are indistinguishable downstream, and the only evidence that could tell them apart was
        # discarded at the raise site. Empty string, never None, so a caller can `or ""` without a guard.
        self.partial_text = partial_text or ""


class LLMUnparseableResponseError(LLMProviderError):
    """The transport succeeded but the body is not the JSON envelope the API promises.

    Distinct from `JSONParsingError`, which is about the MODEL's own output being malformed inside a
    well-formed envelope: that is the model's answer and re-issuing it usually returns the same thing.
    This is the envelope itself missing - an empty body, a truncated one, or an HTML error page from an
    intermediary - which is a transient transport-layer fault the same call will usually survive.

    Retryable, and it has to be raised as its own type to BE retryable: `resp.json()` fails with
    `json.JSONDecodeError`, a `ValueError`, which no HTTP/transport predicate matches, so an empty body
    escaped the retry decorator and surfaced as a hard failure. MEASURED 2026-08-06 against OpenRouter:
    across three runs of one live-LLM test tier a DIFFERENT test failed each time and one run was green,
    which reads as flaky tests rather than as one retryable fault.
    """

    def __init__(self, message: str, status_code: int | None = None, body_excerpt: str = ""):
        super().__init__(message, {"status_code": status_code, "body_excerpt": body_excerpt})
        self.status_code = status_code
        # Kept because "the body was not JSON" is unactionable on its own - an HTML gateway page, an empty
        # string and a truncated envelope need different responses from a human reading the log.
        self.body_excerpt = body_excerpt


class ClaudeCodeCallError(LLMProviderError, RuntimeError):
    """A Claude Code call ended without an answer: the CLI reported an error or exited without a result, its SDK failed, or the attempts ran out.

    Also a ``RuntimeError``, the bare type these failures were raised as, which ``except LLMProviderError`` did not catch. ``details["result_event"]`` holds the
    CLI's ``result`` event when it sent one: a call that failed can have been paid for, and the event carries its cost.
    """


class ClaudeCodeRateLimitError(ClaudeCodeCallError):
    """The subscription's usage limit is reached. Raised instead of waiting for the reset when the provider was built with ``on_rate_limit="raise"``.

    ``reset_in_seconds`` is the wait until the reset the CLI's message names, None when it names none; ``details`` carries it too, for a handler that logs
    the details of every provider error alike.
    """

    def __init__(self, message: str, details: dict | None = None, reset_in_seconds: int | None = None):
        super().__init__(message, {**(details or {}), "reset_in_seconds": reset_in_seconds})
        self.reset_in_seconds = reset_in_seconds


class ClaudeCodeModelMismatchError(LLMProviderError, RuntimeError):
    """Raised when a Claude Code session answers with another model than the one requested.

    Two known causes: the ``--model`` flag never reached the CLI, and the CLI's own fallback after a safety refusal. In both the text is another model's
    answer, so it is not returned under the requested model's name. A ``RuntimeError`` for the same reason as :class:`ClaudeCodeToolUseError`: not retried.
    """


class ClaudeCodeToolUseError(LLMProviderError, RuntimeError):
    """Raised when a Claude Code session emits a tool-use block despite tools being disabled.

    Also a ``RuntimeError`` (deliberately NOT an ``OSError``/``ConnectionError``) so the provider's
    transient-failure retry arm does not swallow it: an escaped tool call is a security event to
    surface to the caller, never something to retry.

    Rooted at ``LLMProviderError`` -- and therefore living here rather than in
    ``claude_code_provider`` -- because it used to subclass ``RuntimeError`` alone: the domain's
    documented catch-all ``except LLMProviderError`` did not catch it, so the one error the design
    most wants surfaced was the one that escaped the handler callers are told to write.
    """


class LLMStreamInterruptedError(LLMProviderError):
    """The upstream failed AFTER it had started answering: a mid-stream error event, or ``finish_reason == "error"``.

    OpenRouter reports such a failure as a 200 SSE chunk ``{"error": {"code": "server_error", ...}, "choices": [{..,
    "finish_reason": "error"}]}`` and then closes the stream. ``partial_text`` is what had been generated (and billed)
    before it; it is NOT an answer. ``retryable`` says whether the upstream's code names a transient fault: the buffered
    path re-issues on it, the streaming path never re-opens a stream that has already generated.
    """

    def __init__(self, message: str, *, code: Any = None, partial_text: str = "", retryable: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.partial_text = partial_text
        self.retryable = retryable
