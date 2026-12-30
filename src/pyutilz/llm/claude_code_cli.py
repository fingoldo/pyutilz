"""The Claude Code CLI backend: find the binary, spawn it, and read its stream-json output.

Carved out of ``claude_code_provider`` on 2026-09-07, when that module crossed the 1000-LOC
budget and ``_generate_cli`` crossed the C901 ceiling in the same change. Everything here is
about running one subprocess and turning its event stream into an answer plus its usage; the
provider keeps the policy (retries, cost accounting, the LLMProvider contract).

The names are re-exported from ``claude_code_provider`` for existing importers.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import importlib
import logging
import os
import queue
import signal
import shutil
import subprocess  # nosec B404 - only used to spawn the trusted `claude` CLI (resolved via shutil.which / fixed install paths, never a user-supplied path), always with shell=False
import sys
import threading
import re
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


from pyutilz.core import jsonlib
from pyutilz.llm._claude_code_files import cached_system_prompt_file, system_prompt_argv_to_file, write_system_prompt_file  # noqa: F401 -- re-export
from pyutilz.llm.exceptions import ClaudeCodeCallError, ClaudeCodeToolUseError, LLMProviderError, LLMTruncationError


def _find_claude_executable() -> str:
    """Path of the ``claude`` executable: from PATH, else from the places its installers use.

    One lying in the CURRENT directory is refused. ``shutil.which`` looks there first on Windows, so a ``claude.cmd`` in whatever folder the caller works in (a
    cloned repository, unpacked downloads) would be started with the caller's environment and prompt.
    """
    found = shutil.which("claude")
    if found and os.path.dirname(found) not in ("", os.curdir):
        return found
    for path in (*(_claude_in_path_folders() if found else ()), *_install_locations()):
        if os.path.isfile(path):
            return str(path)

    raise FileNotFoundError("Claude CLI not found. Install with: npm install -g @anthropic-ai/claude-code")


def _claude_in_path_folders() -> Iterator[str]:
    """The names the shell would try for ``claude`` in the absolute folders of PATH, in their order."""
    endings = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(os.pathsep) if sys.platform == "win32" else [""]
    for folder in os.environ.get("PATH", os.defpath).split(os.pathsep):
        if os.path.isabs(folder):
            yield from (os.path.join(folder, "claude" + ending) for ending in endings)


def _install_locations() -> "tuple[str, ...]":
    """Where the npm and the native installers put the CLI, for a process whose PATH does not name the folder."""
    home = os.path.expanduser("~")
    platform = sys.platform  # read into a name, so that mypy checks both branches on every platform
    if platform != "win32":
        folders = (os.path.join(home, ".local", "bin"), os.path.join(home, ".npm-global", "bin"), os.path.join(home, "node_modules", ".bin"), os.path.join(home, ".yarn", "bin"))
        return tuple(os.path.join(folder, "claude") for folder in (*folders, "/usr/local/bin"))
    npm_prefix = os.environ.get("APPDATA", "")
    return (
        os.path.join(npm_prefix, "npm", "claude.cmd"),
        os.path.join(npm_prefix, "npm", "claude"),
        os.path.join(home, "AppData", "Roaming", "npm", "claude.cmd"),
        os.path.join(home, ".local", "bin", "claude.exe"),
    )


# Windows and POSIX error codes that say "this call will fail identically every time": the binary
# or a path is missing, an argument is malformed, the command line is too long. Retrying any of
# these buys nothing and costs the full backoff schedule.
#
# 2026-09-07: the retry arm below caught OSError wholesale. A 48378-character system prompt in argv
# raised WinError 206 ("the filename or extension is too long") on every attempt; it was retried
# thirteen times with growing backoff and burned 2457 seconds before the caller gave up. WinError
# 206 is fixed (the system prompt goes in a file now), the predicate is the general case: a missing
# `claude` binary would have run the schedule to its 50-attempt end, roughly four hours of sleeping.
_PERMANENT_WINERRORS = frozenset({
    2,    # ERROR_FILE_NOT_FOUND -- no claude binary
    3,    # ERROR_PATH_NOT_FOUND
    5,    # ERROR_ACCESS_DENIED
    8,    # ERROR_NOT_ENOUGH_MEMORY on spawn
    87,   # ERROR_INVALID_PARAMETER -- a malformed argument
    206,  # ERROR_FILENAME_EXCED_RANGE -- the command line is over 32767 characters
    267,  # ERROR_DIRECTORY -- a bad cwd
})
_PERMANENT_ERRNOS = frozenset({
    errno.ENOENT,
    errno.EACCES,
    errno.EPERM,
    errno.E2BIG,
    errno.ENAMETOOLONG,
    errno.EINVAL,
    errno.ENOEXEC,
    errno.EISDIR,
    errno.ENOTDIR,
})

# A CLI hang is transient in kind, but self.timeout is measured in tens of minutes: fifty of them
# is more than a day of wall clock spent on a run nobody is watching. Three is enough to ride out a
# genuine stall and short enough to fail while the failure still means something.
MAX_TIMEOUT_RETRIES = 3


def _is_transient_subprocess_error(exc: BaseException) -> bool:
    """Is ``exc`` worth retrying, or will the next attempt fail exactly as this one did?

    ``ConnectionError`` and ``TimeoutError`` are ``OSError`` subclasses, so the retry arm's tuple
    was in effect ``(OSError, subprocess.TimeoutExpired)`` -- everything a spawn can raise.
    """
    if isinstance(exc, subprocess.TimeoutExpired):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True  # a genuine network blip, whatever its errno
    if isinstance(exc, OSError):
        winerror = getattr(exc, "winerror", None)
        if winerror is not None:
            return winerror not in _PERMANENT_WINERRORS
        if exc.errno is not None:
            return exc.errno not in _PERMANENT_ERRNOS
        # FileNotFoundError from _find_claude_executable carries neither: it is constructed with a
        # message alone, and a missing binary never becomes present by waiting.
        return not isinstance(exc, FileNotFoundError)
    return False


def _count_thinking_blocks(event: dict) -> int:
    """How many thinking blocks this ``assistant`` event carries.

    The COUNT, not the text. Without ``--thinking-display`` the CLI returns a thinking block whose ``thinking`` field is an empty
    string plus an opaque ``signature``, so the reasoning itself is withheld on that path. Measured 2026-09-14 against opus. With
    ``--thinking-display summarized`` (CLI 2.1.296, measured 2026-11-12 against claude-sonnet-5-5) the same block carries a summary of the
    reasoning, which :func:`thinking_text_of` reads. Counting them is still worth doing -- it distinguishes "the model did
    not reason" from "the model reasoned and the tool did not hand it over", which is otherwise
    indistinguishable from the caller's side and cost one session an afternoon of wrong conclusions.
    """
    content = (event.get("message") or {}).get("content") or []
    if not isinstance(content, list):
        return 0
    return sum(1 for b in content if isinstance(b, dict) and b.get("type") == "thinking")


#: The hidden ``--thinking-display`` choices of CLI 2.1.296 (``full`` is rejected: "Allowed choices are summarized, omitted, highlights").
THINKING_DISPLAYS = ("summarized", "omitted", "highlights")

#: What the provider asks for by default: the reasoning SUMMARY, the only form the CLI hands over (not the raw tokens).
DEFAULT_THINKING_DISPLAY = "summarized"


def thinking_text_of(event: dict) -> str:
    """The text of the thinking blocks of one ``assistant`` event, blocks joined by a blank line; empty when the CLI withheld it."""
    content = (event.get("message") or {}).get("content") or []
    if not isinstance(content, list):
        return ""
    texts = [b["thinking"] for b in content if isinstance(b, dict) and b.get("type") == "thinking" and isinstance(b.get("thinking"), str) and b["thinking"]]
    return "\n\n".join(texts)


def thinking_delta_of(event: dict) -> str:
    """The text of one ``thinking_delta`` partial-message event (only sent with ``--include-partial-messages``), else empty."""
    if event.get("type") != "stream_event":
        return ""
    delta = (event.get("event") or {}).get("delta") or {}
    text = delta.get("thinking") if isinstance(delta, dict) and delta.get("type") == "thinking_delta" else ""
    return text if isinstance(text, str) else ""


def keep_result_fields(message: Any, data: Any) -> None:
    """Put the ``stop_reason`` and ``modelUsage`` of a raw ``result`` event on the SDK's ``ResultMessage``, which drops both."""
    if isinstance(data, dict):
        message.stop_reason = data.get("stop_reason")
        message.model_usage = data.get("modelUsage")


def sdk_failure(exc: Exception) -> ClaudeCodeCallError:
    """A failure of the SDK, which re-raises most of its own errors as a bare ``Exception``, as this domain's error; what the CLI wrote to stderr is kept in the text."""
    stderr = str(getattr(exc, "stderr", None) or "")  # audit-exempt: default_via_or -- no stderr and an empty one read the same
    text = f"Claude Code SDK failed: {exc}"
    return ClaudeCodeCallError(text if stderr in text else f"{text}\n{stderr}")


def flag_rejected(stderr: str | None, flag: str = "--thinking-display") -> bool:
    """Whether the CLI's stderr says it does not know ``flag`` (an older CLI): the one case where the call is repeated without it."""
    text = (stderr or "").lower()
    return flag in text and ("unknown option" in text or "unrecognized" in text)


def sdk_thinking_text(blocks: Any) -> str:
    """The text of the ``ThinkingBlock`` s of one SDK ``AssistantMessage``, blocks joined by a blank line; empty when the CLI withheld it.

    The SDK's ``ThinkingBlock`` carries its text in ``thinking`` (it has no ``text``), so the generic ``.text`` branch never saw it.
    """
    texts = [t for b in blocks or [] if type(b).__name__ == "ThinkingBlock" and isinstance(t := getattr(b, "thinking", None), str) and t]
    return "\n\n".join(texts)


async def call_with_thinking_display(owner: Any, display: Optional[str], call: Any) -> str:
    """``await call(display)``; an older CLI that rejects ``--thinking-display`` is remembered on ``owner`` for the process and the call repeated with ``None``.

    The SDK reports the rejection as an exception whose message or ``stderr`` carries the CLI's "unknown option" text; anything else is raised as it is.
    """
    try:
        return str(await call(display))
    except Exception as exc:
        if not (display and flag_rejected(f"{exc} {getattr(exc, 'stderr', '')}")):
            raise
        owner._thinking_display_unsupported = True
        logger.warning("The Claude CLI rejected --thinking-display; calling without it from now on (its reasoning will not be captured)")
        return str(await call(None))


class ThinkingFlagRejectedError(LLMProviderError):
    """The installed CLI does not know ``--thinking-display``; the call is repeated without it.

    Rooted in ``LLMProviderError`` like every other exception of this domain (test_architecture_audit_20260903).
    """


def _raise_on_cli_tool_use(event: dict) -> None:
    """Raise :class:`ClaudeCodeToolUseError` if a CLI ``assistant`` event carries a tool-use block.

    The CLI counterpart of the SDK path's ToolUseBlock tripwire: both backends run with permissions
    bypassed, so a tool-use block means the sandbox they rely on (``--tools ""`` +
    ``--strict-mcp-config``) is not holding -- most plausibly prompt injection in caller-supplied
    text. It raised loudly on the SDK path and passed completely unnoticed here, the caller
    receiving a normal-looking result with nothing recording that a tool ran."""
    message = event.get("message") or {}
    content = message.get("content") or []
    if not isinstance(content, list):
        return
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            raise ClaudeCodeToolUseError(f"Claude Code returned a tool-use block ({block.get('name', '?')!r}); this provider is text-generation-only")


def _result_outcome(event: dict) -> "tuple[str | None, str | None]":
    """``(result_text, error_text)`` for a ``result`` event: the answer on success, else the error text."""
    subtype = event.get("subtype", "")
    if event.get("is_error"):
        # `is_error` is the CLI's own verdict and outranks `subtype`: an API error surfaced as result text
        # (a rate-limit notice, an overloaded upstream) used to be returned as the model's answer whenever
        # the subtype still read "success". Raised as the error text, so the provider's rate-limit matcher sees it.
        message = event.get("result") if event.get("result") else event.get("error")
        return None, (str(message) if message else f"the CLI reported an error (subtype={subtype!r})")
    if subtype == "success":
        # An empty success is not an answer. The SDK path raises "produced no result"
        # for exactly this shape, and returning "" here handed the caller a blank
        # string that then failed JSON parsing with a far less informative message.
        text_out = event.get("result", "")
        if isinstance(text_out, str) and text_out.strip():
            return text_out, None
        return None, f"the CLI reported success with an empty result (subtype={subtype!r})"
    fallback = event.get("result")
    if not fallback:
        fallback = event.get("error")
    if not fallback:
        fallback = subtype
    return None, fallback


class OneAnswer:
    """The text of the first answer of a call, and the error when the CLI starts a second one.

    A print-mode call without tools is one question and one answer. When the answer hits the output ceiling, the CLI writes a user message of its own ("Output token limit hit. Resume
    directly"), may replace the prompt with a summary of it, and reports only the text of the last turn as the ``result``: everything written before the cut was lost without a word.
    So the call ends at the cut with ``LLMTruncationError``, and ``partial_text`` holds what was written; whether and how to go on is the caller's decision.
    """

    def __init__(self) -> None:
        self._parts: "list[str]" = []
        self.prompt_usage: "dict[str, Any]" = {}
        self._answered = False

    def answered(self, text: str) -> None:
        """An assistant message arrived, ``text`` being its answer text (empty for reasoning alone)."""
        self._answered = True
        self._parts.append(text)

    def asked_again(self) -> None:
        """The CLI spoke to the model again by itself."""
        if self._answered:
            raise self.cut()

    def compacted(self) -> None:
        """The CLI replaced the conversation with a summary, so the model no longer sees the prompt it was given."""
        self.asked_again()
        raise ClaudeCodeCallError("Claude Code replaced the prompt with a summary of it before any answer: the prompt does not fit the context window")

    def cut(self) -> LLMTruncationError:
        """The error of an answer that hit the output ceiling."""
        text = "".join(self._parts)
        return LLMTruncationError(f"Claude Code hit its output ceiling after {len(text)} characters of the answer", finish_reason="length", partial_text=text)

    def observe_sdk(self, message: Any, text: "str | None") -> None:
        """Take one message of the SDK's stream; ``text`` is the answer text of an assistant message."""
        kind = type(message).__name__
        if kind == "AssistantMessage":
            self.answered(text or "")
        elif kind == "UserMessage":
            self.asked_again()
        elif kind == "SystemMessage" and getattr(message, "subtype", "") == "compact_boundary":
            self.compacted()

    def observe(self, event: dict) -> None:
        """Take one event of the CLI's ``stream-json`` output."""
        kind = event.get("type")
        if kind == "assistant":
            message = event.get("message") or {}
            # ``output_tokens`` of these events is the count at the start of the answer, not its size.
            self.prompt_usage = {key: count for key, count in (message.get("usage") or {}).items() if key != "output_tokens"}
            content = message.get("content")
            blocks = content if isinstance(content, list) else []
            self.answered("".join(str(block.get("text") or "") for block in blocks if isinstance(block, dict) and block.get("type") == "text"))
        elif kind == "user":
            self.asked_again()
        elif kind == "system" and event.get("subtype") == "compact_boundary":
            self.compacted()
        elif kind == "result" and event.get("stop_reason") == "max_tokens" and self._answered:
            raise self.cut()


class _ThinkingCapture:
    """The reasoning text of one stream: the final ``assistant`` thinking blocks, with the partial-message deltas as the fallback."""

    def __init__(self) -> None:
        self._blocks: list[str] = []
        self._deltas: list[str] = []
        #: The model id of the last ``assistant`` event: the one that wrote the answer, also after the CLI's own fallback.
        self.model: str | None = None

    def observe(self, event: dict) -> None:
        """Take what this event carries: an ``assistant`` event its thinking blocks, any other its thinking delta."""
        if event.get("type") == "assistant":
            self.model = (event.get("message") or {}).get("model") or self.model
            block = thinking_text_of(event)
            if block:
                self._blocks.append(block)
        else:
            self._deltas.append(thinking_delta_of(event))

    def text(self) -> str:
        """The blocks (final text, one blank line between turns) when any carried text, else the concatenated deltas, else empty."""
        if self._blocks:
            return "\n\n".join(self._blocks)
        return "".join(self._deltas)


def _observe_stream_event(event: dict) -> int:
    """Handle one non-result stream event; returns the thinking-block count it carries (0 for all but ``assistant``)."""
    etype = event.get("type")
    if etype == "assistant":
        _raise_on_cli_tool_use(event)
        return _count_thinking_blocks(event)
    if etype == "rate_limit_event":
        logger.debug("Claude CLI rate_limit_event (continuing)")
    elif etype == "system" and event.get("subtype") == "init":
        logger.debug("Claude CLI initialized")
    return 0


def _event_of(line: str) -> "dict | None":
    """The event one line of the stream holds; None for an empty line and for one that is no event."""
    if not line:
        return None
    try:
        event = jsonlib.loads(line)
    except jsonlib.JSONDecodeError:
        # Dropped, but not in silence: a CLI that changed its stream format would otherwise
        # surface only as "produced no result", with the actual cause invisible. Debug
        # rather than warning because a partial line at the tail of a killed stream is
        # normal and would otherwise be noise on every cancelled call.
        logger.debug("Ignoring a stream line that is not JSON (%d chars): %.120s", len(line), line)
        return None
    if not isinstance(event, dict):
        logger.debug("Ignoring a stream line that is not an event (%d chars): %.120s", len(line), line)
        return None
    return event


def _consume_cli_stream(
    line_q: "queue.Queue[str | None]",
    timeout: float,
    cancel_evt: "threading.Event | None" = None,
) -> "tuple[str | None, str | None, bool, dict | None]":
    """Read stream-json events off ``line_q`` until a ``result`` event, the reader's EOF sentinel, or ``timeout``.

    Returns ``(result_text, error_text, timed_out, result_event)``: exactly one of the first two is
    set unless the deadline expired first, in which case ``timed_out`` is True and both are None.

    ``result_event`` is the raw ``result`` event dict. The CLI puts real ``usage`` (input, output
    and BOTH cache-token counts) and a real ``total_cost_usd`` on it even on a subscription plan,
    and this function used to read only its ``result`` field and drop the rest -- so every CLI-path
    call fell through to the tiktoken estimate in ``generate()``, reported zero cache tokens and
    added nothing to ``total_cost_usd``. The SDK path has always captured this; the CLI path is the
    one actually in use. Split out of
    ``ClaudeCodeProvider._generate_cli`` -- this event dispatch is the whole of that function's
    branching, and inlining it kept the enclosing coroutine at the top of the C901 budget where any
    further edit (this one included) pushed it over.
    """
    result_text: "str | None" = None
    error_text: "str | None" = None
    result_event: "dict | None" = None
    # Counted, and READ when the CLI was asked for ``--thinking-display`` (see _count_thinking_blocks): the text of the final thinking
    # blocks, with the concatenated partial-message deltas as the fallback for a stream that ended before its ``assistant`` event.
    thinking_blocks = 0
    capture, answer = _ThinkingCapture(), OneAnswer()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cancel_evt is not None and cancel_evt.is_set():
            return None, None, False, None
        try:
            raw = line_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if raw is None:
            break
        event = _event_of(raw.strip())
        if event is None:
            continue
        try:
            answer.observe(event)
        except LLMTruncationError as exc:
            # A cut seen in the stream ends the call before its ``result`` event, so only the prompt's figures are known. A cut that the ``result`` event itself
            # reports comes with the whole bill, and the caller gets it.
            figures = event if event.get("type") == "result" else {"usage": answer.prompt_usage, "stop_reason": "max_tokens"}
            exc.details = {"result_event": {**figures, "thinking_blocks": thinking_blocks, "thinking_text": capture.text(), "served_model": capture.model}}
            raise
        if event.get("type") == "result":
            result_event = event
            result_text, error_text = _result_outcome(event)
            break
        thinking_blocks += _observe_stream_event(event)
        capture.observe(event)
    else:
        return None, None, True, None
    if isinstance(result_event, dict):
        # Carried on the result event rather than as a fifth return value, so every existing caller
        # of this four-tuple keeps working; `_CliResultMessage` exposes it to the provider.
        result_event["thinking_blocks"] = thinking_blocks
        result_event["thinking_text"] = capture.text()
        result_event["served_model"] = capture.model
    return result_text, error_text, False, result_event


def usage_int(usage: Any, name: str) -> int:
    """One integer usage field off a usage MAPPING (the CLI's JSON, and ``claude_code_sdk``'s ``ResultMessage.usage``,
    typed ``dict[str, Any] | None``) or an attribute object; 0 when absent or not a number.

    The SDK path read its usage with ``getattr(usage, "input_tokens", 0)``, which on a dict is always 0: whenever the
    SDK was installed, every token and cache count it recorded was zero.
    """
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def usage_thinking_tokens(usage: Any) -> int | None:
    """``usage.output_tokens_details.thinking_tokens``, the billed reasoning count, or None when not reported."""
    details = usage.get("output_tokens_details") if isinstance(usage, dict) else getattr(usage, "output_tokens_details", None)
    if details is None:
        return None
    value = details.get("thinking_tokens") if isinstance(details, dict) else getattr(details, "thinking_tokens", None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class _CliResultMessage:
    """The CLI's ``result`` event in the shape ``generate()`` already reads off the SDK's
    ``ResultMessage``: a ``.usage`` object with the four token counts and a ``.total_cost_usd``.

    One consumer, two producers -- the alternative was a second usage-extraction branch in
    ``generate()`` reading the same four fields out of a dict.
    """

    __slots__ = (
        "cost_reported", "duration_ms", "model_usage", "num_turns", "served_model", "session_id", "stop_reason", "thinking_text", "total_cost_usd", "usage",
    )

    def __init__(self, event: dict) -> None:
        raw = event.get("usage") or {}
        self.usage = SimpleNamespace(
            input_tokens=usage_int(raw, "input_tokens"),
            output_tokens=usage_int(raw, "output_tokens"),
            cache_creation_input_tokens=usage_int(raw, "cache_creation_input_tokens"),
            cache_read_input_tokens=usage_int(raw, "cache_read_input_tokens"),
            output_tokens_details=raw.get("output_tokens_details"),
        )
        self.total_cost_usd = float(event.get("total_cost_usd", 0.0) or 0.0)
        self.cost_reported = event.get("total_cost_usd") is not None
        self.stop_reason = event.get("stop_reason")
        self.model_usage = event.get("modelUsage")
        self.session_id = event.get("session_id")
        self.num_turns = event.get("num_turns")
        self.duration_ms = event.get("duration_ms")
        self.served_model = event.get("served_model")
        text = event.get("thinking_text")
        self.thinking_text: str | None = text if isinstance(text, str) and text else None


async def within_deadline(awaitable: Any, timeout: float, what: str) -> Any:
    """``await awaitable`` in THIS task, raising ``subprocess.TimeoutExpired`` after ``timeout`` seconds.

    ``asyncio.wait_for`` runs it in a task of its own, whose copy of the context would keep the per-call metadata set in it from the caller.
    """
    task = asyncio.current_task()
    assert task is not None  # a coroutine always runs inside a task here
    expired: list[bool] = []

    def _expire() -> None:
        """Mark the deadline as passed and interrupt the wait."""
        expired.append(True)
        task.cancel()

    handle = asyncio.get_running_loop().call_later(timeout, _expire)
    try:
        return await awaitable
    except asyncio.CancelledError:
        if not expired:
            raise
        uncancel = getattr(task, "uncancel", None)  # 3.11+
        if uncancel is not None:
            uncancel()
        raise subprocess.TimeoutExpired(what, timeout) from None
    finally:
        handle.cancel()


#: Characters of the CLI's stderr kept for the message of a failure.
_STDERR_KEPT = 2000


async def _drain_stderr(stream: Any, tail: "list[str]") -> None:
    """Read ``stream`` to its end, keeping the last ``_STDERR_KEPT`` characters in ``tail``."""
    try:
        async for chunk in stream:
            tail[:] = ["".join([*tail, chunk])[-_STDERR_KEPT:]]
    except Exception as exc:  # best-effort: the text only enriches an error that is raised anyway
        logger.debug("Could not read the CLI's stderr: %s", exc)


def start_stderr_drain(transport: Any) -> None:
    """Drain the stderr of the SDK transport from the start, so that the child never blocks writing to it."""
    transport._stderr_tail = []
    stream = getattr(transport, "_stderr_stream", None)
    transport._stderr_task = None if stream is None else asyncio.get_running_loop().create_task(_drain_stderr(stream, transport._stderr_tail))


async def sdk_stderr_text(transport: Any) -> str:
    """What the SDK transport's child wrote to stderr (its end), after it has exited."""
    task = getattr(transport, "_stderr_task", None)
    if task is not None:
        await asyncio.wait([task], timeout=5)
    else:
        transport._stderr_tail = []
        stream = getattr(transport, "_stderr_stream", None)
        if stream is not None:
            await _drain_stderr(stream, transport._stderr_tail)
    return "".join(getattr(transport, "_stderr_tail", [])).strip()


def stop_stderr_drain(transport: Any) -> None:
    """Cancel a drain that is still reading."""
    task = getattr(transport, "_stderr_task", None)
    if task is not None and not task.done():
        task.cancel()


def _taskkill() -> str:
    """``taskkill`` of the system folder: given a bare name, Windows would start one planted in the current directory."""
    return os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "taskkill.exe")


def _kill_process_tree(proc: "subprocess.Popen") -> None:
    """End ``proc`` and everything it spawned.

    ``proc.kill()`` alone is TerminateProcess (Windows) or SIGKILL (POSIX) on a single PID. The
    CLI is a node process that may have children of its own, and a surviving grandchild keeps the
    inherited stdout/stderr handles open -- so the reader threads never reach EOF and the call
    leaks a thread and a pipe per abandonment.

    Never raises: this runs on the unwind path, where the caller has a result (or an exception)
    that matters more than the manner of the kill.
    """
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(  # nosec B603 B607 - fixed argv, no shell; the PID is our own child's
                [_taskkill(), "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("taskkill of the CLI process tree %s failed: %s", proc.pid, exc)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, AttributeError):
            pass
    # Belt and braces, and the only step on a platform where neither branch worked.
    try:
        proc.kill()
    except OSError:
        pass


def cli_argv(claude_path: str, model: str, effort: str | None, thinking_display: str | None) -> list[str]:
    """The argv of one ``claude --print`` call up to, and excluding, the system-prompt file. The prompt goes to stdin, which the CLI reads when no prompt argument is given.

    A ``-`` argument is NOT "read stdin" to this CLI: it is a prompt of its own. Every call made with one began with a line holding a dash, and when stdin arrived empty the
    model answered the dash; without it the CLI exits with "Input must be provided" and no model is called (CLI 2.1.286).

    Every flag keeps the reason it was chosen, below. Carved out of ``ClaudeCodeProvider._generate_cli`` (2026-11-12) when adding
    ``--thinking-display`` would have pushed that module past its 1000-line budget.
    """
    return [
        claude_path,
        "--print",
        # --verbose is REQUIRED alongside --print --output-format stream-json.
        "--verbose",
        # 2026-09-07: --include-partial-messages was here. Probed with and without on CLI
        # 2.1.263: it adds seven stream_event lines and a second system event per short
        # call and changes the answer not at all. _consume_cli_stream handles result,
        # assistant, rate_limit_event and system-init, and ignores stream_event entirely,
        # so every one of those lines was parsed and thrown away.
        '--model', model,
        '--output-format', 'stream-json',
        # 2026-09-07: was --dangerously-skip-permissions, which auto-approves whatever
        # reaches a permission check -- on a call whose entire input is untrusted text and
        # which wants no tools at all. --restricted is its opposite: the built-in tools
        # that run commands or code and WebFetch are removed unless --tools names them
        # (it names nothing), file tools are confined to the working directories, and
        # bypassPermissions is refused outright. --permission-prompts none denies any
        # prompt immediately rather than waiting on an answer a --print subprocess has no
        # way to give. Probed against CLI 2.1.263 with this exact flag set: is_error
        # false, num_turns 1, answer returned.
        '--restricted',
        '--permission-prompts', 'none',
        '--no-session-persistence',
        # Use ONLY MCP servers given via --mcp-config (none are), so the invoking user's
        # global/project MCP servers are not loaded. `--tools ""` scopes the BUILT-IN tool
        # set only, and with --dangerously-skip-permissions any loaded MCP tool would be
        # auto-approved -- reachable from untrusted text passed in as the prompt.
        "--strict-mcp-config",
        *(["--effort", effort] if effort else []),
        *(["--thinking-display", thinking_display] if thinking_display else []),
        # LAST but for the system-prompt file: --tools is variadic, so it eats following
        # arguments until the next flag. It parses correctly today with flags after it,
        # but nothing pins that, and a variadic that swallowed the next flag would fail
        # OPEN -- the tool restriction would silently not apply.
        "--tools", "",
    ]


def run_cli(cmd: "list[str]", prompt: str, sub_env: dict, child_cwd: str, timeout: float, proc_holder: "list", cancel_evt: "threading.Event") -> "tuple[int, str, str, dict | None]":
    """Spawn the ``claude`` CLI as a subprocess, stream its stdout via a background reader thread, and parse the stream-json events until a ``result`` event, timeout, or EOF; returns ``(returncode, result_text, stderr_text, result_event)``."""
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        shell=False,  # nosec B603 - cmd is a fixed argv list: the executable is resolved via shutil.which / known install paths (never attacker-controlled), remaining args are literal flags plus the model name and a file path (prompt content goes through stdin, not argv, and nothing is shell-interpreted)
        env=sub_env,
        cwd=child_cwd,
        # Without errors=, one stray byte from a CLI writing in the console codepage
        # raises UnicodeDecodeError inside the daemon reader thread, where nothing
        # catches it; the call then fails as "produced no result", naming neither the
        # decode nor the byte.
        errors="replace",
        # POSIX only: give the child its own process group so the whole tree can be signalled.
        # Windows has no equivalent here -- taskkill /T walks the tree by PID instead.
        start_new_session=(sys.platform != "win32"),
    ) as proc:
        proc_holder.append(proc)
        return _stream_one_call(proc, prompt, timeout, cancel_evt)


def _write_prompt(proc: "subprocess.Popen", prompt: str) -> None:
    """Write the prompt to the child's stdin and close it; a child that already exited is tolerated."""
    assert proc.stdin is not None  # guaranteed by stdin=subprocess.PIPE above
    try:
        try:
            proc.stdin.write(prompt)
        finally:
            # Close on every path: a write that raises something other than BrokenPipeError must not leave the child waiting on stdin.
            proc.stdin.close()
    except OSError as exc:
        # The child exited before reading its prompt; its exit status and stderr carry the real failure. Windows reports that as EINVAL, not EPIPE.
        if not isinstance(exc, BrokenPipeError) and exc.errno != errno.EINVAL:
            raise


def _start_prompt_writer(proc: "subprocess.Popen", prompt: str) -> "tuple[list[BaseException], threading.Thread]":
    """Write the prompt from a thread: a child that does not read its stdin blocks the write, and only the call's deadline, by killing it, ends that."""
    failures: "list[BaseException]" = []

    def _writer() -> None:
        """Write and close stdin, keeping any failure for the caller."""
        try:
            _write_prompt(proc, prompt)
        except Exception as exc:  # handed to the calling thread, which raises it
            failures.append(exc)

    writer = threading.Thread(target=_writer, daemon=True)
    writer.start()
    return failures, writer


def _start_stdout_reader(proc: "subprocess.Popen") -> "tuple[queue.Queue[str | None], threading.Thread]":
    """Start the daemon thread that feeds ``proc.stdout`` lines into a queue, ending with a ``None`` sentinel."""
    line_q: queue.Queue[str | None] = queue.Queue()

    def _reader():
        """Drain ``proc.stdout`` line-by-line into ``line_q``, pushing ``None`` as a sentinel once the pipe closes."""
        assert proc.stdout is not None  # guaranteed by stdout=subprocess.PIPE above
        try:
            for line in proc.stdout:
                line_q.put(line)
        finally:
            line_q.put(None)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()
    return line_q, reader_thread


def _start_stderr_reader(proc: "subprocess.Popen") -> "tuple[list[str], threading.Thread]":
    """Start the daemon thread draining ``proc.stderr`` so the child never blocks on it; returns the collected chunks."""
    # stderr used to be read only after the run, with a single blocking read(500) and
    # no timeout. Nothing consumed it meanwhile, so a CLI that wrote more than one
    # pipe buffer's worth of warnings blocked on its own stderr write and hung until
    # the timeout -- which then looked transient and was retried. Draining it in
    # parallel also means the message is intact when a failure needs explaining.
    stderr_chunks: "list[str]" = []

    def _stderr_reader():
        """Drain ``proc.stderr`` so the child never blocks writing to it."""
        try:
            if proc.stderr is not None:
                for line in proc.stderr:
                    stderr_chunks.append(line)
        except (ValueError, OSError):  # pragma: no cover  # swallow-ok: the stderr pipe closed under the drain thread; what it read is kept
            pass

    stderr_thread = threading.Thread(target=_stderr_reader, daemon=True)
    stderr_thread.start()
    return stderr_chunks, stderr_thread


def _reap_process(proc: "subprocess.Popen", reader_thread: "threading.Thread", stderr_thread: "threading.Thread") -> None:
    """Kill the child's process tree, wait for it, and join both pipe readers (stdout is fully drained before stderr is read)."""
    _kill_process_tree(proc)
    # Reap the process WITHOUT reading the pipes (the reader
    # owns stdout). wait() avoids the communicate() double-drain.
    try:
        proc.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        pass
    # Join the reader so stdout is fully drained/closed before
    # we read stderr below -- prevents a half-open-pipe race.
    reader_thread.join(timeout=5)
    stderr_thread.join(timeout=5)
    if not (reader_thread.is_alive() or stderr_thread.is_alive()):
        return
    # Something the CLI started still holds a pipe. On POSIX the group outlives its leader and can be ended; the pipe of a reader that is still blocked
    # is left to it, because closing it here (``Popen.__exit__``) would wait for that reader.
    if sys.platform != "win32":
        with contextlib.suppress(OSError, AttributeError):
            os.killpg(proc.pid, signal.SIGKILL)
    if reader_thread.is_alive():
        proc.stdout = None
    if stderr_thread.is_alive():
        proc.stderr = None


def _stream_one_call(
    proc: "subprocess.Popen",
    prompt: str,
    timeout: float,
    cancel_evt: "threading.Event",
) -> "tuple[int, str, str, dict | None]":
    """Write the prompt, drain both pipes in parallel, and turn the event stream into a result.

    Split from ``run_cli`` so the spawn can be a ``with`` block whose body is one call: the
    stream handling is long enough that leaving it under the context manager would put the
    function straight back over the C901 ceiling the carve just brought it under.
    """
    line_q, reader_thread = _start_stdout_reader(proc)
    stderr_chunks, stderr_thread = _start_stderr_reader(proc)
    write_failures, writer_thread = _start_prompt_writer(proc, prompt)

    # The _reader thread is the SOLE consumer of stdout. Do NOT
    # call proc.communicate() here -- it would race the reader on
    # the same pipe (ValueError: I/O operation on closed file, or
    # partial reads). For reaping we kill + wait; stderr is read
    # directly (the reader never touches it).
    try:
        result_text, error_text, timed_out, result_event = _consume_cli_stream(line_q, timeout, cancel_evt)
    finally:
        _reap_process(proc, reader_thread, stderr_thread)
        writer_thread.join(timeout=5)

    if write_failures:
        raise write_failures[0]

    stderr_data = "".join(stderr_chunks)[-2000:]

    if cancel_evt.is_set():
        raise asyncio.CancelledError

    if timed_out:
        raise subprocess.TimeoutExpired(proc.args, timeout)

    if error_text is not None:
        raise ClaudeCodeCallError(f"Claude CLI error: {error_text}", {"result_event": result_event})
    if result_text is None:
        raise ClaudeCodeCallError(f"Claude CLI produced no result. stderr: {stderr_data}")

    # A parsed ``result`` success event is the authoritative
    # success signal for the stream-json protocol, so we report
    # returncode 0 here regardless of the OS exit code (the CLI
    # may exit non-zero on cleanup even after a good result). All
    # genuine failures already raised above; the downstream
    # ``if returncode != 0`` guard is intentionally kept as
    # belt-and-braces for any future non-success return path.
    return 0, result_text, stderr_data, result_event


# Rate-limit parsing, moved here from claude_code_provider (2026-09-26) when that module reached its
# 1000-line budget; re-exported from there for existing importers.
_RATE_LIMIT_PATTERN = re.compile(
    r"(?:hit your (?:[\w-]+ )?limit|(?:hour|session|weekly) limit reached|rate.?limit|quota exceeded|usage limit)",
    re.IGNORECASE,
)
_RESET_TIME_PATTERN = re.compile(
    r"resets?\s+(?:(?P<month>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(?P<day>\d{1,2}),?\s+)?"
    r"(?P<hour>\d{1,2})\s*(?::(?P<min>\d{2}))?\s*(?P<ampm>am|pm)?\b",
    re.IGNORECASE,
)
_TIMEZONE_PATTERN = re.compile(r"\(([A-Za-z][A-Za-z0-9_+\-]*(?:/[A-Za-z0-9_+\-]+)*)\)")
#: How long after a named reset time a message about it still means "that limit has just been lifted".
_JUST_PASSED = timedelta(hours=1)
#: A dated reset further back than this means the date of next year.
_NEXT_YEAR_AFTER = timedelta(days=60)


def _parse_reset_wait_seconds(error_text: str) -> int | None:
    """Parse reset time from rate limit error and return seconds to wait."""
    m = _RESET_TIME_PATTERN.search(error_text)
    if not m:
        return None

    hour = _hour_24(int(m.group("hour")), m.group("ampm"))
    minute = int(m.group("min")) if m.group("min") else 0

    tz = _reset_timezone(error_text)
    now = datetime.now(tz) if tz else datetime.now()  # noqa: DTZ005 -- error text has no explicit timezone; falls back to local wall-clock, consistent with reset_time being derived from the same `now` a few lines below

    month_str = m.group("month")
    day_str = m.group("day")
    if month_str and day_str:
        reset_time = _absolute_reset_time(now, hour, minute, month_str, day_str)
        if reset_time is None:
            return None
    else:
        if hour > 23 or minute > 59:
            return None
        reset_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if reset_time <= now - _JUST_PASSED:
            reset_time += timedelta(days=1)

    # A reset that has only just passed is already done: wait the margin, not until the same time tomorrow or next year.
    wait = max((reset_time - now).total_seconds(), 0.0) + 60
    return int(wait)


def _hour_24(hour: int, ampm: Optional[str]) -> int:
    """Convert a 12-hour clock reading to 24-hour form; unchanged when ``ampm`` is absent."""
    if ampm:
        ampm = ampm.lower()
        if ampm == "pm" and hour != 12:
            return hour + 12
        if ampm == "am" and hour == 12:
            return 0
    return hour


def _zoneinfo_module() -> Any:
    """The zoneinfo module: the stdlib one on 3.9+, the ``backports.zoneinfo`` package on 3.8."""
    return importlib.import_module("zoneinfo" if sys.version_info >= (3, 9) else "backports.zoneinfo")


def _reset_timezone(error_text: str) -> Any:
    """The zone named in parentheses in the error text, or None when there is none that can be loaded."""
    names = _TIMEZONE_PATTERN.findall(error_text)
    for name in names:
        if name.upper() in ("UTC", "GMT"):
            return timezone.utc  # needs no time zone database
        try:
            return _zoneinfo_module().ZoneInfo(name)
        except (ImportError, KeyError, ValueError, OSError):
            logger.debug("Could not load timezone %s", name)
    if names:
        logger.warning("None of %s in the rate-limit message is a known time zone; reading its reset time as local time", names)
    return None


def _absolute_reset_time(now: datetime, hour: int, minute: int, month_str: str, day_str: str) -> Optional[datetime]:
    """The next occurrence of an explicit ``Mon D`` reset date, or None for an impossible date."""
    _MONTHS = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    month = _MONTHS[month_str.lower()]
    day = int(day_str)
    try:
        reset_time = now.replace(
            month=month, day=day, hour=hour, minute=minute, second=0, microsecond=0,
        )
        if reset_time <= now - _NEXT_YEAR_AFTER:
            reset_time = reset_time.replace(year=now.year + 1)
    except ValueError:
        # An impossible date ("resets Feb 30", or Feb 29 rolled into a non-leap year) must not
        # turn a recoverable rate-limit pause into a hard failure of generate(); fall through
        # to the caller's default wait instead.
        logger.warning("Could not interpret rate-limit reset date %r-%r; using the default wait", month_str, day_str)
        return None
    return reset_time


def _is_rate_limit_error(error: BaseException) -> bool:
    """Check if an exception is a rate limit error."""
    msg = str(error)
    if _RATE_LIMIT_PATTERN.search(msg):
        return True
    stderr = getattr(error, "stderr", "")
    if stderr and _RATE_LIMIT_PATTERN.search(str(stderr)):
        return True
    return False
