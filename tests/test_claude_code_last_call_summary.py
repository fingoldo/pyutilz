"""``last_call_summary`` of the Claude Code provider: who answered, what the call used and cost, how it ended. A figure the CLI did not report is None, not 0."""

from __future__ import annotations

import asyncio
import io
import subprocess
from types import SimpleNamespace

import pytest

from pyutilz.core import jsonlib
from pyutilz.dev.attempt_archive import metadata_from_provider
from pyutilz.llm import claude_code_provider as ccp
from pyutilz.llm._claude_code_accounting import cost_by_model
from pyutilz.llm.exceptions import ClaudeCodeCallError, LLMTruncationError

_ANSWERED = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": "pong",
    "stop_reason": "max_tokens",
    "session_id": "s-1",
    "num_turns": 1,
    "total_cost_usd": 0.05,
    "usage": {
        "input_tokens": 12,
        "cache_creation_input_tokens": 300,
        "cache_read_input_tokens": 4000,
        "output_tokens": 70,
        "output_tokens_details": {"thinking_tokens": 40},
    },
    "modelUsage": {"claude-sonnet-5-5": {"costUSD": 0.04}, "claude-haiku-4-5-20251001": {"costUSD": 0.01}},
}


def _assistant(model: str) -> dict:
    return {"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": "pong"}]}}


class _FinishedProc:
    """A CLI process that has written its whole transcript and exited; as much of ``Popen`` as ``run_cli`` uses."""

    returncode = 0

    def __init__(self, events: "list[dict]") -> None:
        self.stdin = SimpleNamespace(write=lambda _text: None, close=lambda: None)
        self.stdout = io.StringIO("".join(jsonlib.dumps(event) + "\n" for event in events))
        self.stderr = io.StringIO("")
        self.args = ["claude"]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):  # unused-ok: keeps the signature of Popen.wait
        return self.returncode

    def kill(self):
        """Already finished."""


def _after_one_call(monkeypatch, events: "list[dict]", read=lambda provider: provider.last_call_summary()):
    """``(answer or the error raised, read(provider))`` of one CLI call that prints ``events``; read in the call's own task, where its per-call state lives."""
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: _FinishedProc(events))
    provider = ccp.ClaudeCodeProvider(model="claude-sonnet-5-5", backend="cli")
    provider._claude_path = "claude"

    async def go():
        try:
            outcome: object = await provider.generate("ping")
        except (ClaudeCodeCallError, LLMTruncationError) as error:
            outcome = error
        return outcome, read(provider)

    return asyncio.run(go())


def test_a_call_names_the_model_the_whole_prompt_the_ending_and_the_cost_of_each_model(monkeypatch):
    answer, summary = _after_one_call(monkeypatch, [_assistant("claude-sonnet-5-5"), _ANSWERED])
    assert isinstance(answer, LLMTruncationError) and answer.partial_text == "pong", "an answer cut at the ceiling is an error that carries its text"
    assert summary == {
        "requested_model": "claude-sonnet-5-5",
        "upstream_model": "claude-sonnet-5-5",
        "session_id": "s-1",
        "finish_reason": "length",
        "native_finish_reason": "max_tokens",
        "cost_usd": 0.05,
        "cost_is_notional": True,
        "cost_by_model_usd": {"claude-sonnet-5-5": 0.04, "claude-haiku-4-5-20251001": 0.01},
        "input_tokens": 4312,
        "output_tokens": 70,
        "reasoning_tokens": 40,
        "cache_hit_tokens": 4000,
        "cache_write_tokens": 300,
    }


@pytest.mark.parametrize(("native", "common"), [("end_turn", "stop"), ("stop_sequence", "stop"), ("refusal", "refusal"), (None, None)])
def test_the_ending_is_named_as_on_the_other_providers(monkeypatch, native, common):
    summary = _after_one_call(monkeypatch, [_assistant("claude-sonnet-5-5"), {**_ANSWERED, "stop_reason": native}])[1]
    assert (summary["finish_reason"], summary["native_finish_reason"]) == (common, native)


def test_a_failed_call_keeps_the_cost_the_cli_reported_for_it(monkeypatch):
    failed = {**_ANSWERED, "is_error": True, "result": "API Error: 529 overloaded", "stop_reason": None, "total_cost_usd": 0.02}
    error, summary = _after_one_call(monkeypatch, [_assistant("<synthetic>"), failed])
    assert isinstance(error, ClaudeCodeCallError) and "529" in str(error)
    assert (summary["cost_usd"], summary["input_tokens"], summary["upstream_model"]) == (0.02, 4312, "<synthetic>")


def test_a_call_that_ended_without_a_result_has_no_figures_and_its_archive_row_no_zero_cost(monkeypatch):
    error, (summary, row) = _after_one_call(monkeypatch, [], lambda provider: (provider.last_call_summary(), metadata_from_provider(provider)))
    assert isinstance(error, ClaudeCodeCallError)
    figures = ("cost_usd", "input_tokens", "output_tokens", "reasoning_tokens", "cache_hit_tokens", "cache_write_tokens", "upstream_model", "finish_reason")
    assert {name: summary[name] for name in figures} == dict.fromkeys(figures)
    assert row["cost_usd"] is None, "an unknown cost filed as 0.0 says the call was free"


def test_an_archive_row_carries_the_reported_cost_the_whole_prompt_and_the_ending(monkeypatch):
    row = _after_one_call(monkeypatch, [_assistant("claude-sonnet-5-5"), _ANSWERED], metadata_from_provider)[1]
    assert (row["cost_usd"], row["prompt_tokens"], row["finish_reason"], row["model"]) == (0.05, 4312, "length", "claude-sonnet-5-5")


def test_the_sdk_message_keeps_the_ending_and_the_cost_of_each_model():
    parser = pytest.importorskip("claude_code_sdk._internal.message_parser")
    message = parser.parse_message({**_ANSWERED, "duration_ms": 5, "duration_api_ms": 4})
    assert message.stop_reason == "max_tokens" and message.model_usage == _ANSWERED["modelUsage"]
    provider = ccp.ClaudeCodeProvider(model="claude-sonnet-5-5")
    provider._last_result_message = message
    summary = provider.last_call_summary()
    assert (summary["finish_reason"], summary["input_tokens"], summary["cost_usd"]) == ("length", 4312, 0.05)


@pytest.mark.parametrize("usage", [None, [], {"claude-sonnet-5-5": None}, {"claude-sonnet-5-5": {"costUSD": None}}, {"claude-sonnet-5-5": {"costUSD": True}}])
def test_a_model_without_a_cost_is_left_out(usage):
    assert cost_by_model(usage) == {}
