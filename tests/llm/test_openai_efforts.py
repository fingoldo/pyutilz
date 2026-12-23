"""How the reasoning of OpenAI's models is steered: what goes out, and what the provider learns when the API refuses an effort."""

from __future__ import annotations

from typing import Any

import pytest

from pyutilz.llm._openai_compat_http import error_message
from pyutilz.llm._thinking import levels_named_in, nearest_level
from pyutilz.llm.openai_provider import OpenAIProvider
from tests.llm_server_support import Server, VirtualTime, answer, ask, delta, reply, run, streamed

_TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}


def _provider(model: str) -> Any:
    return OpenAIProvider(api_key="test-key", model=model)  # pragma: allowlist secret


def _ok(stream: bool) -> Any:
    """An ordinary answer."""
    return streamed(delta(content="ok"), delta("stop")) if stream else answer({"content": "ok"})


def _refusal(message: str, param: str | None = "reasoning_effort") -> Any:
    """The 400 of the API over one field of the request."""
    return reply(400, {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": "unsupported_value"}})


def _named(refused: str, supported: str) -> str:
    """How OpenAI words the refusal of an effort."""
    return f"Unsupported value: 'reasoning_effort' does not support '{refused}' with this model. Supported values are: {supported}."


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """Lets the pauses before the next attempt pass at once."""
    return VirtualTime(monkeypatch)


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
class TestARefusedEffort:
    """The table can be out of date. A refusal names the efforts that the model takes, and they count from then on."""

    @pytest.mark.parametrize(
        ("thinking", "named", "sent"),
        [
            ("xhigh", _named("xhigh", "'none', 'low', 'medium', and 'high'"), ["xhigh", "high", "high"]),
            # "Off" at the lowest effort there is. Without the field the model would reason at its default, which is ``medium``.
            (False, _named("none", "'low', 'medium', and 'high'"), ["none", "low", "low"]),
        ],
    )
    def test_the_nearest_of_the_named_ones_is_sent_and_remembered(self, stream, thinking, named, sent):
        server = Server(_refusal(named), _ok(stream))
        provider = server.serve(_provider("gpt-5.5"))

        async def two_calls() -> list[str]:
            return [await ask(provider, stream, thinking=thinking) for _ in range(2)]

        assert run(two_calls()) == ["ok", "ok"]
        assert [body["reasoning_effort"] for body in server.bodies] == sent

    @pytest.mark.parametrize(
        ("message", "param"), [("Unsupported parameter: 'reasoning_effort' is not supported with this model.", None), ("Invalid value.", "reasoning_effort")]
    )
    def test_a_refusal_that_names_none_leaves_the_field_out(self, stream, message, param):
        """OpenAI often names the field in ``param`` only."""
        server = Server(_refusal(message, param), _ok(stream))
        assert run(ask(server.serve(_provider("gpt-5.5")), stream, thinking="high")) == "ok"
        assert [body.get("reasoning_effort") for body in server.bodies] == ["high", None]


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
class TestWhatGoesOut:
    def test_tools_go_to_luna_without_reasoning(self, stream):
        """Its default effort is ``medium``, with which chat/completions refuses the tools: every such call failed unless it said ``thinking=False``."""
        server = Server(_ok(stream))
        assert run(ask(server.serve(_provider("gpt-6-luna")), stream, tools=[_TOOL], temperature=0.2)) == "ok"
        (body,) = server.bodies
        assert (body["tools"], body["reasoning_effort"], body["temperature"]) == ([_TOOL], "none", 0.2)

    @pytest.mark.parametrize(("thinking", "effort", "temperature"), [(False, "none", 0.2), (None, None, None), ("low", "low", None)])
    def test_a_temperature_goes_out_only_without_reasoning(self, stream, thinking, effort, temperature):
        server = Server(_ok(stream))
        assert run(ask(server.serve(_provider("gpt-6-luna")), stream, thinking=thinking, temperature=0.2)) == "ok"
        (body,) = server.bodies
        assert (body.get("reasoning_effort"), body.get("temperature")) == (effort, temperature)


@pytest.mark.parametrize(
    ("effort", "levels", "nearest"),
    [
        ("low", ("low", "medium", "high"), "low"),
        ("minimal", ("low", "medium", "high"), "low"),
        ("max", ("low", "medium", "high"), "high"),
        ("none", ("medium", "high"), "medium"),
        ("medium", ("minimal", "high"), "high"),
        ("high", ("medium", "low"), "medium"),
        ("deepest", ("low", "high"), None),
        ("high", (), None),
    ],
)
def test_the_nearest_level_is_the_same_one_or_the_next_above_or_the_highest(effort, levels, nearest):
    assert nearest_level(effort, levels) == nearest


@pytest.mark.parametrize(
    ("refusal", "levels"),
    [
        (_named("minimal", "'none', 'low', 'medium', and 'high'"), ("none", "low", "medium", "high")),
        ("Supported values are 'high', 'xhigh' and 'low'. Try another model for 'max'.", ("low", "high", "xhigh")),
        ("reasoning_effort 'max' is not supported", ()),
        ("Supported values are: 'json' and 'text'.", ()),
        ("", ()),
    ],
)
def test_the_levels_that_a_refusal_names(refusal, levels):
    assert levels_named_in(refusal) == levels


@pytest.mark.parametrize(
    ("error", "text"),
    [
        ({"message": "Invalid value.", "param": "reasoning_effort"}, "Invalid value. (param: reasoning_effort)"),
        ({"message": "Unsupported value: 'temperature'", "param": "temperature"}, "Unsupported value: 'temperature'"),
        ({"message": "No.", "param": None}, "No."),
        ({"message": "No.", "param": ["temperature"]}, "No."),
    ],
)
def test_the_field_that_an_error_is_about_is_in_its_text(error, text):
    assert error_message(error) == text
