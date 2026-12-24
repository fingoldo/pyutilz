"""``thinking=<a number of tokens>`` on every provider: the number itself where the API has a budget, the nearest level where it has levels only.

The number used to turn into the default level without a word: 50,000 tokens and 1,500 tokens were both "medium".
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from pyutilz.dev.logginglib import reset_log_throttles
from pyutilz.llm._thinking import THINKING_BUDGETS, claude_code_effort, claude_code_thinking_tokens, gemini_thinking_config

pytest.importorskip("httpx")
pytest.importorskip("tenacity")

from tests.llm_server_support import Server, VirtualTime, answer, ask, make_provider, run

_ON, _OFF = {"type": "enabled"}, {"type": "disabled"}
_ADAPTIVE = {"type": "adaptive"}


@pytest.fixture(autouse=True)
def _each_warning_is_new() -> Any:
    """The warnings come once in a process."""
    reset_log_throttles()
    yield
    reset_log_throttles()


#: What the request says about thinking: provider -> the value of ``thinking=`` -> the fields.
_FIELDS: dict[str, dict[Any, dict[str, Any]]] = {
    "OpenAI": {
        1_500: {"reasoning_effort": "minimal"},
        5_000: {"reasoning_effort": "medium"},
        50_000: {"reasoning_effort": "high"},
        1: {"reasoning_effort": "minimal"},
        0: {"reasoning_effort": "minimal"},
        " High ": {"reasoning_effort": "high"},
    },
    "DeepSeek": {
        1_500: {"thinking": _ON, "reasoning_effort": "low"},
        10_000: {"thinking": _ON, "reasoning_effort": "high"},
        50_000: {"thinking": _ON, "reasoning_effort": "max"},
        1: {"thinking": _ON, "reasoning_effort": "low"},
        0: {"thinking": _OFF},
        " High ": {"thinking": _ON, "reasoning_effort": "high"},
    },
    "xAI": {
        1_500: {"reasoning_effort": "low"},
        5_000: {"reasoning_effort": "medium"},
        50_000: {"reasoning_effort": "xhigh"},
        1: {"reasoning_effort": "low"},
        0: {"reasoning_effort": "none"},
        " High ": {"reasoning_effort": "high"},
    },
    "OpenRouter": {
        1_500: {"reasoning": {"max_tokens": 1_500}},
        50_000: {"reasoning": {"max_tokens": 50_000}},
        1: {"reasoning": {"max_tokens": 1}},
        0: {"reasoning": {"enabled": False}},
        " High ": {"reasoning": {"effort": "high"}},
    },
}


@pytest.mark.parametrize(
    ("name", "thinking"), [(name, thinking) for name, cases in _FIELDS.items() for thinking in cases], ids=lambda value: str(value).strip()
)
def test_what_the_request_says(monkeypatch: pytest.MonkeyPatch, name: str, thinking: Any) -> None:
    VirtualTime(monkeypatch)
    server = Server(answer({"content": "ok"}))

    assert run(ask(server.serve(make_provider(monkeypatch, name)), False, thinking=thinking)) == "ok"

    (body,) = server.bodies
    assert {key: value for key, value in body.items() if key in ("thinking", "reasoning", "reasoning_effort")} == _FIELDS[name][thinking]


@pytest.mark.parametrize("number", [np.int64(1_500), np.uint16(1_500)], ids=["int64", "uint16"])
@pytest.mark.parametrize("name", list(_FIELDS))
def test_a_whole_number_of_numpy_is_a_number_too(monkeypatch: pytest.MonkeyPatch, name: str, number: Any) -> None:
    """It is no `int`, so it counted as an unknown level: thinking was off, or the request could not be written as JSON."""
    VirtualTime(monkeypatch)
    server = Server(answer({"content": "ok"}))

    assert run(ask(server.serve(make_provider(monkeypatch, name)), False, thinking=number)) == "ok"

    (body,) = server.bodies
    assert {key: value for key, value in body.items() if key in ("thinking", "reasoning", "reasoning_effort")} == _FIELDS[name][1_500]


@pytest.mark.parametrize("name", list(_FIELDS))
def test_a_level_in_place_of_the_number_is_said_once(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str) -> None:
    VirtualTime(monkeypatch)
    provider = Server(answer({"content": "ok"})).serve(make_provider(monkeypatch, name))

    async def two_calls() -> None:
        for _ in range(2):
            await ask(provider, False, thinking=1_500)

    with caplog.at_level(logging.WARNING, logger="pyutilz.llm"):
        run(two_calls())

    said = [record.getMessage() for record in caplog.records if "level of thinking" in record.getMessage()]
    nearest = "minimal" if name == "OpenAI" else "low"
    expected = f"{provider.model_name} takes a level of thinking, not a number of tokens; 1500 tokens count as '{nearest}'."
    assert said == ([] if name == "OpenRouter" else [expected])


@pytest.mark.parametrize("thinking", [True, False, 0, "low", "off", None])
def test_no_warning_without_a_number_of_tokens(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, thinking: Any) -> None:
    VirtualTime(monkeypatch)
    provider = Server(answer({"content": "ok"})).serve(make_provider(monkeypatch, "OpenAI"))

    with caplog.at_level(logging.WARNING, logger="pyutilz.llm"):
        assert run(ask(provider, False, thinking=thinking)) == "ok"

    assert not [record for record in caplog.records if "level of thinking" in record.getMessage()]


@pytest.mark.parametrize(
    ("model", "thinking", "max_tokens", "expected"),
    [
        # Adaptive models: an effort, one of those that the model has. Opus 4.6 has no ``xhigh``.
        ("claude-opus-5-5", 1_500, 64_000, {"thinking": _ADAPTIVE, "output_config": {"effort": "low"}}),
        ("claude-opus-5-5", 16_000, 64_000, {"thinking": _ADAPTIVE, "output_config": {"effort": "xhigh"}}),
        ("claude-opus-4-6", 16_000, 64_000, {"thinking": _ADAPTIVE, "output_config": {"effort": "high"}}),
        ("claude-opus-4-6", 50_000, 64_000, {"thinking": _ADAPTIVE, "output_config": {"effort": "max"}}),
        ("claude-opus-5-5", 1, 64_000, {"thinking": _ADAPTIVE, "output_config": {"effort": "low"}}),
        ("claude-opus-5-5", True, 64_000, {"thinking": _ADAPTIVE}),
        ("claude-opus-5-5", 0, 64_000, {}),
        # Models with a budget: the number, at least 1,024 and with as much left for the answer.
        ("claude-opus-4-5", 16_000, 64_000, {"thinking": {"type": "enabled", "budget_tokens": 16_000}}),
        ("claude-haiku-4-5", 500, 64_000, {"thinking": {"type": "enabled", "budget_tokens": 1_024}}),
        ("claude-haiku-4-5", 16_000, 8_192, {"thinking": {"type": "enabled", "budget_tokens": 7_168}}),
        ("claude-haiku-4-5", True, 64_000, {"thinking": {"type": "enabled", "budget_tokens": 4_096}}),
        ("claude-haiku-4-5", " High ", 64_000, {"thinking": {"type": "enabled", "budget_tokens": 8_192}}),
    ],
)
def test_anthropic(model: str, thinking: Any, max_tokens: int, expected: dict[str, Any]) -> None:
    from pyutilz.llm.anthropic_provider import anthropic_thinking_request

    assert anthropic_thinking_request(thinking, max_tokens, model=model) == expected


@pytest.mark.parametrize(
    ("thinking", "effort", "tokens"),
    [
        (1_500, "low", 1_500),
        (500, "low", 1_024),
        (16_000, "xhigh", 16_000),
        (50_000, "max", 50_000),
        (True, None, 4_096),
        (0, None, 0),
        (" High ", "high", 8_192),
    ],
)
def test_claude_code_gets_both(thinking: Any, effort: str | None, tokens: int) -> None:
    """The command line takes an effort, for the models that think adaptively, and its environment a number, for the others."""
    spellings = [thinking, np.int64(thinking)] if type(thinking) is int else [thinking]
    assert spellings
    for same in spellings:
        assert claude_code_effort(same) == effort
        assert claude_code_thinking_tokens(same) == tokens


@pytest.mark.parametrize(
    ("model", "thinking", "expected"),
    [
        # 2.5: a budget within the range of the model. One outside is refused with a 400.
        ("gemini-2.5-flash", 5_000, 5_000),
        ("gemini-2.5-flash", 50_000, 24_576),
        ("gemini-2.5-flash", "max", 24_576),
        ("gemini-2.5-flash", 0, 0),
        ("gemini-2.5-flash-lite", 100, 512),
        ("models/gemini-2.5-flash-lite", 100, 512),
        ("gemini-2.5-pro", 100, 128),
        ("gemini-2.5-pro", 50_000, 32_768),
        ("models/gemini-2.5-pro", 0, None),
        # 3: one of the levels that the model has. A word becomes the next level above it, a number the nearest one.
        ("gemini-3-flash-preview", 1_100, "minimal"),
        ("gemini-3-flash-preview", 50_000, "high"),
        ("gemini-3-flash-preview", "off", "minimal"),
        ("gemini-3.8-flash", 1_100, "low"),
        ("gemini-3.8-flash", "minimal", "low"),
        ("gemini-3.1-pro-preview", "medium", "medium"),
        ("gemma-4-31b-it", "low", "high"),
        ("gemma-4-31b-it", 4_000, "minimal"),
        ("gemma-4-31b-it", 5_000, "high"),
        ("models/gemini-3.1-pro-preview", "minimal", "low"),
        ("gemini-3.1-pro-preview", 0, "low"),
    ],
)
def test_gemini(model: str, thinking: Any, expected: Any) -> None:
    key = "thinking_budget" if "gemini-2" in model else "thinking_level"

    assert gemini_thinking_config(thinking, model) == (None if expected is None else {key: expected})


def test_every_named_level_is_a_number_as_well() -> None:
    """The words and the numbers meet: the budget of a level counts as this level."""
    from pyutilz.llm._thinking import thinking_level

    levels = tuple(THINKING_BUDGETS)
    assert [thinking_level(THINKING_BUDGETS[name], "model", levels) for name in levels] == [(True, name) for name in levels]
