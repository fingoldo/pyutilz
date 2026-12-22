"""An answer written by another model than the one requested is an error, not an answer."""

from __future__ import annotations

import asyncio
import json
import queue

import pytest

from pyutilz.llm import claude_code_provider as ccp
from pyutilz.llm._claude_code_guards import _assert_model_served
from pyutilz.llm.claude_code_cli import _CliResultMessage, _consume_cli_stream
from pyutilz.llm.exceptions import ClaudeCodeModelMismatchError


@pytest.mark.parametrize(
    ("requested", "served"),
    [
        ("claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001"),
        ("claude-opus-5-5[1m]", "claude-opus-5-5"),
        ("claude-sonnet-5-5", "us.anthropic.claude-sonnet-5-5-20260901-v1:0"),
        ("sonnet", "claude-sonnet-5-6"),
        ("default", "claude-opus-5-5"),
        ("claude-sonnet-5-5", "<synthetic>"),
        ("claude-sonnet-5-5", None),
    ],
)
def test_the_requested_model_and_messages_without_one_pass(requested, served):
    _assert_model_served(requested, served)


@pytest.mark.parametrize(
    ("requested", "served"),
    [("claude-sonnet-5-5", "claude-opus-5-5"), ("claude-opus-5-5", "claude-opus-5"), ("claude-opus-5", "claude-opus-5-5"), ("haiku", "claude-opus-5-5")],
)
def test_another_model_is_refused_with_both_names(requested, served):
    with pytest.raises(ClaudeCodeModelMismatchError) as caught:
        _assert_model_served(requested, served)
    assert requested in str(caught.value) and served in str(caught.value)
    assert not ccp._is_rate_limit_error(caught.value), "a mismatch must not be waited out as a rate limit"


class AssistantMessage:
    """Same class name as the SDK's message."""

    def __init__(self, model, text):
        self.model = model
        self.content = [ccp.TextBlock(text=text)]


@pytest.mark.skipif(not ccp._HAS_SDK, reason="needs claude-code-sdk")
def test_the_sdk_path_raises_once_and_returns_no_text(monkeypatch):
    calls = []

    async def _query(prompt=None, options=None, **_kw):
        calls.append(options.model)
        yield AssistantMessage("claude-sonnet-5-5", "")
        yield AssistantMessage("claude-opus-5", "I can't help with that.")

    monkeypatch.setattr(ccp, "cc_query", _query)
    with pytest.raises(ClaudeCodeModelMismatchError):
        asyncio.run(ccp.ClaudeCodeProvider(model="claude-sonnet-5-5").generate("q"))
    assert calls == ["claude-sonnet-5-5"]


def test_the_cli_path_reports_the_model_that_wrote_the_answer():
    lines: "queue.Queue[str | None]" = queue.Queue()
    for model in ("claude-sonnet-5-5", "claude-opus-5"):
        lines.put(json.dumps({"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": "x"}]}}))
    lines.put(json.dumps({"type": "result", "subtype": "success", "result": "x"}))
    event = _consume_cli_stream(lines, timeout=5)[3]
    assert event is not None and _CliResultMessage(event).served_model == "claude-opus-5"
