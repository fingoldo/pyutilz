"""An answer that hits the output ceiling is an error that carries the text, never the tail that the Claude CLI writes next."""

from __future__ import annotations

import json
import queue
from typing import Any

import pytest

from pyutilz.llm import claude_code_provider as ccp
from pyutilz.llm.claude_code_cli import _consume_cli_stream
from pyutilz.llm.exceptions import ClaudeCodeCallError, LLMTruncationError

RESUME = {"type": "user", "message": {"content": [{"type": "text", "text": "Output token limit hit. Resume directly"}]}}
COMPACTED = {"type": "system", "subtype": "compact_boundary"}


def _said(text: str, thinking: str = "") -> dict:
    blocks = [{"type": "thinking", "thinking": thinking}] if thinking else []
    return {
        "type": "assistant",
        "message": {"model": "claude-sonnet-5-6", "usage": {"input_tokens": 2, "output_tokens": 8}, "content": [*blocks, {"type": "text", "text": text}]},
    }


def _result(text: str, **more: Any) -> dict:
    return {"type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn", **more}


def _stream(*events: dict) -> queue.Queue:
    lines: queue.Queue = queue.Queue()
    for event in events:
        lines.put(json.dumps(event))
    lines.put(None)
    return lines


def test_the_cli_stream_ends_at_the_cut_with_everything_written_before_it() -> None:
    with pytest.raises(LLMTruncationError) as cut:
        _consume_cli_stream(_stream(_said("first ", "weighing"), _said("half"), RESUME, COMPACTED, _said(" tail"), _result(" tail")), 5.0)
    assert cut.value.partial_text == "first half" and cut.value.finish_reason == "length"
    kept = cut.value.details["result_event"]
    assert kept["stop_reason"] == "max_tokens" and kept["thinking_text"] == "weighing" and kept["served_model"] == "claude-sonnet-5-6"
    assert kept["usage"] == {"input_tokens": 2}, "8 is the count at the start of the answer, not its size"


def test_a_result_that_stopped_at_the_ceiling_is_cut_too() -> None:
    with pytest.raises(LLMTruncationError) as cut:
        _consume_cli_stream(_stream(_said("half"), _result("half", stop_reason="max_tokens")), 5.0)
    assert cut.value.partial_text == "half"


def test_an_answer_to_a_summary_of_the_prompt_is_refused() -> None:
    with pytest.raises(ClaudeCodeCallError, match="does not fit"):
        _consume_cli_stream(_stream(COMPACTED, _said("answer"), _result("answer")), 5.0)


def test_one_answer_comes_back_whole() -> None:
    text, error, timed_out, _event = _consume_cli_stream(_stream(_said("all of it", "weighing"), _result("all of it")), 5.0)
    assert (text, error, timed_out) == ("all of it", None, False)


@pytest.mark.asyncio
async def test_a_cut_cli_call_keeps_its_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(*_args: Any) -> None:
        _consume_cli_stream(_stream(_said("half", "weighing"), RESUME), 5.0)

    monkeypatch.setattr(ccp, "run_cli", run)
    monkeypatch.setattr(ccp, "_find_claude_executable", lambda: "claude")
    provider = ccp.ClaudeCodeProvider(model="claude-sonnet-5-6")
    with pytest.raises(LLMTruncationError) as cut:
        await provider._generate_cli("hi")
    assert cut.value.partial_text == "half" and provider._last_result_message.thinking_text == "weighing"


class AssistantMessage:
    """Named as the SDK's class, which the provider tells by its name."""

    model = "claude-sonnet-5-6"

    def __init__(self, text: str) -> None:
        self.text = text


class UserMessage:
    """What the CLI says to the model by itself."""


class ResultMessage:
    is_error = False
    subtype = "success"
    usage = None

    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.result, self.stop_reason = text, stop_reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "after",
    [
        pytest.param([UserMessage(), AssistantMessage(" tail"), ResultMessage(" tail")], id="the_cli_asked_again"),
        pytest.param([ResultMessage("first half", "max_tokens")], id="stopped_at_the_ceiling"),
    ],
)
async def test_the_sdk_stream_ends_at_the_cut_too(monkeypatch: pytest.MonkeyPatch, after: list) -> None:
    monkeypatch.setattr(ccp, "ResultMessage", ResultMessage, raising=False)
    provider = ccp.ClaudeCodeProvider(model="claude-sonnet-5-6")
    monkeypatch.setattr(provider, "_assistant_message_text", lambda msg: msg.text)

    async def messages() -> Any:
        for message in [AssistantMessage("first "), AssistantMessage("half"), *after]:
            yield message

    with pytest.raises(LLMTruncationError) as cut:
        await provider._read_sdk_stream("hi", messages())
    assert cut.value.partial_text == "first half"
