"""What ``AnthropicProvider`` sends to each model, and what it learns when a model refuses it."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import numpy as np
import pytest

from pyutilz.llm import _anthropic_request, _claude_models
from pyutilz.llm._claude_models import claude_model_spec
from pyutilz.llm.exceptions import LLMProviderError
from tests.anthropic_server_support import MessagesServer, Reply, fails, says, told
from tests.llm_server_support import run
from tests.token_encoding_support import count_bytes

pytest.importorskip("anthropic")

_DISABLED, _BETWEEN_TOOLS, _ADAPTIVE = {"type": "disabled"}, {"type": "between_tools"}, {"type": "adaptive"}

#: What turns the thinking of a model off, and the temperature that it gets out of 0.2 while it does not think.
UNTHINKING = {
    **dict.fromkeys(["claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5", "claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6"], (None, None)),
    **dict.fromkeys(["claude-opus-5", "claude-sonnet-5", "claude-haiku-5-5"], (_DISABLED, None)),
    "claude-sonnet-5-5": (_BETWEEN_TOOLS, None),
    **dict.fromkeys(["claude-opus-4-8", "claude-opus-4-7"], (None, None)),
    **dict.fromkeys(["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5", "claude-opus-4-5-20251101", "claude-sonnet-4-20250514"], (None, 0.2)),
}


@pytest.fixture(autouse=True)
def three_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A defect that lets a call fail again and again shows after seconds. The policy would go on for two hours."""
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)


@pytest.fixture
def unlisted(monkeypatch: pytest.MonkeyPatch) -> str:
    """The name of a model that neither the table nor OpenRouter has."""
    monkeypatch.setattr(_claude_models, "_openrouter_claude_spec", lambda _name: None)
    return "claude-nova-9"


def sent(monkeypatch: pytest.MonkeyPatch, model: str, prompt: str = "q", *, init: Any = None, **arguments: Any) -> dict[str, Any]:
    """The body of the request for one call."""
    with MessagesServer() as server:
        run(server.provider(monkeypatch, model, **(init or {})).generate(prompt, **arguments))
        assert len(server.bodies) == 1
        return server.bodies[0]


class TestThinkingAndTemperature:
    @pytest.mark.parametrize(("model", "off", "temperature"), [(model, *expected) for model, expected in UNTHINKING.items()])
    def test_a_call_without_thinking(self, monkeypatch, model, off, temperature):
        body = sent(monkeypatch, model, temperature=0.2)
        assert (body.get("thinking"), body.get("temperature"), body.get("output_config")) == (off, temperature, None)

    def test_unasked_a_model_that_takes_one_gets_a_temperature_of_0_7(self, monkeypatch):
        body = sent(monkeypatch, "claude-haiku-4-5")
        assert (body["temperature"], "thinking" in body) == (0.7, False)

    @pytest.mark.parametrize("model", UNTHINKING)
    def test_the_choice_can_be_left_to_the_model(self, monkeypatch, model):
        body = sent(monkeypatch, model, temperature=None, thinking=None)
        assert set(body) == {"model", "max_tokens", "messages", "stream"}

    @pytest.mark.parametrize("model", UNTHINKING)
    def test_nothing_that_thinks_gets_a_temperature(self, monkeypatch, model):
        """The API refuses one, even on a model that takes it otherwise."""
        body = sent(monkeypatch, model, temperature=0.2, thinking="high", max_tokens=20_000)
        spec = claude_model_spec(model)
        assert "temperature" not in body
        assert body["thinking"] == (_ADAPTIVE if spec.adaptive_thinking else {"type": "enabled", "budget_tokens": 8192})
        assert body.get("output_config") == ({"effort": "high"} if spec.supports_effort else None)

    @pytest.mark.parametrize(
        ("model", "thinking", "said"),
        [
            ("claude-opus-5-6", False, "thinking=False has no effect"),
            ("claude-sonnet-5", False, "takes no temperature; 0.2 is not sent"),
            ("claude-sonnet-4-6", "low", "takes no temperature while it thinks; 0.2 is not sent"),
        ],
    )
    def test_what_is_not_sent_is_said_once(self, monkeypatch, caplog, model, thinking, said):
        async def twice(provider: Any) -> None:
            for _ in range(2):
                await provider.generate("q", temperature=0.2, thinking=thinking)

        with caplog.at_level(logging.INFO, logger="pyutilz.llm.anthropic_provider"), MessagesServer() as server:
            run(twice(server.provider(monkeypatch, model)))
        assert len([record for record in caplog.records if said in record.getMessage()]) == 1

    def test_a_temperature_that_is_not_sent_is_one_line_for_a_model(self, monkeypatch, caplog):
        """Whatever number it is, and whether the model thinks or not: a program that varies them would fill its log."""

        async def several(provider: Any) -> None:
            for temperature, thinking in [(0.2, "low"), (0.3, False), (np.float32(0.4), None)]:
                await provider.generate("q", temperature=temperature, thinking=thinking)

        with caplog.at_level(logging.INFO, logger="pyutilz.llm.anthropic_provider"), MessagesServer() as server:
            run(several(server.provider(monkeypatch, "claude-sonnet-5")))
        assert len([text for text in caplog.messages if "takes no temperature" in text]) == 1

    def test_the_numbers_of_numpy_are_sent_as_numbers(self, monkeypatch):
        body = sent(monkeypatch, "claude-haiku-4-5", temperature=np.float32(0.25), max_tokens=np.int64(500))
        assert (body["temperature"], body["max_tokens"]) == (0.25, 500)
        body = sent(monkeypatch, "claude-haiku-4-5", thinking=np.int64(2000), max_tokens=np.int64(5000))
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 2000}

    @pytest.mark.parametrize(
        ("model", "off", "outcome"),
        [
            ("claude-sonnet-5", _DISABLED, "leaving extended thinking off"),
            ("claude-sonnet-5-5", _BETWEEN_TOOLS, "leaving extended thinking off"),
            ("claude-opus-5-6", None, "nothing is sent, so it thinks as it does by default"),
            ("claude-sonnet-4-6", None, "leaving extended thinking off"),
            ("claude-haiku-4-5", None, "leaving extended thinking off"),
        ],
    )
    def test_a_word_that_names_no_effort_turns_thinking_off_where_that_is_possible(self, monkeypatch, caplog, model, off, outcome):
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm.anthropic_provider"):
            body = sent(monkeypatch, model, thinking="hihg")
        assert (body.get("thinking"), "output_config" in body) == (off, False)
        (text,) = caplog.messages
        assert text.startswith(f"Unknown thinking effort 'hihg' for {model}; {outcome}. Known: ")

    def test_a_model_that_nobody_lists_is_taken_for_a_new_one_and_the_log_says_so(self, monkeypatch, caplog, unlisted):
        """That is an assumption, unlike the same line about a model of the table, so it is a warning."""
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm.anthropic_provider"):
            body = sent(monkeypatch, unlisted, temperature=0.2, thinking=False)
        assert set(body) == {"model", "max_tokens", "messages", "stream"}
        assert [record.getMessage() for record in caplog.records if record.name == "pyutilz.llm.anthropic_provider"] == [
            f"{unlisted} is not in the Claude model table and is assumed to think always, like the newest models; thinking=False has no effect on it",
            f"{unlisted} is not in the Claude model table and is assumed to take no temperature, like the newest models; 0.2 is not sent",
        ]

    def test_the_default_temperature_of_the_api_is_left_out_without_a_word(self, monkeypatch, caplog):
        with caplog.at_level(logging.INFO, logger="pyutilz.llm.anthropic_provider"):
            assert "temperature" not in sent(monkeypatch, "claude-sonnet-5", temperature=1)
        assert not caplog.records


class TestTheVersionOfTheApi:
    """The version that a new SDK asks for refuses a ``temperature`` on every model."""

    def _version(self, monkeypatch: pytest.MonkeyPatch, model: str, temperature: Any) -> str:
        with MessagesServer() as server:
            run(server.provider(monkeypatch, model).generate("q", temperature=temperature))
            return server.asked[0].headers["anthropic-version"]

    def test_a_temperature_goes_out_with_the_one_that_takes_it(self, monkeypatch):
        assert self._version(monkeypatch, "claude-haiku-4-5", 0.2) == "2023-06-01"

    def test_every_other_request_has_the_one_of_the_sdk(self, monkeypatch):
        seen = {self._version(monkeypatch, model, temperature) for model, temperature in [("claude-haiku-4-5", None), ("claude-sonnet-5", 0.2)]}
        with MessagesServer() as server:
            own = server.provider(monkeypatch).client.default_headers["anthropic-version"]
        assert seen == {own}


#: Sentences with which the API refuses adaptive thinking, or the effort that belongs to it.
REFUSED_ADAPTIVE = [
    "adaptive thinking is not supported on this model",
    "This model does not support the effort parameter.",
    "output_config.effort: Extra inputs are not permitted",
]
_ALWAYS_THINKS = 'Use "thinking.type.adaptive" and to minimize thinking, set "output_config.effort" to "low".'
#: Refusals that say nothing about the kind of thinking that the request asks for: the model, what is asked of it, and the text of the API.
REFUSED_FOR_SOMETHING_ELSE = [
    ("claude-haiku-4-5", {"temperature": 0.2}, "prompt is too long"),
    ("claude-haiku-4-5", {"temperature": 0.2}, "temperature: must be at most 1"),
    ("claude-haiku-4-5", {"thinking": "high"}, '"thinking.type.adaptive" is not supported for this model.'),
    ("claude-sonnet-5", {"thinking": False}, f'"thinking.type.disabled" is not supported for this model. {_ALWAYS_THINKS}'),
    ("claude-sonnet-5-5", {"thinking": False}, f'"thinking.type.between_tools" is not supported for this model. {_ALWAYS_THINKS}'),
    ("claude-opus-5", {"thinking": "high"}, f'"thinking.type.disabled" is not supported for this model. {_ALWAYS_THINKS}'),
    (
        "claude-opus-5",
        {"thinking": "high"},
        (
            '"thinking.type.disabled" is not supported for this model. Thinking defaults to adaptive mode when not specified; '
            'use "thinking.type.enabled" with "budget_tokens" for extended thinking.'
        ),
    ),
    (
        "claude-opus-5",
        {"thinking": "xhigh"},
        "output_config.effort 'xhigh' is not supported when thinking is disabled on this model. Use effort 'high' or below, or enable thinking.",
    ),
]

REFUSED_TEMPERATURE = ["`temperature` is deprecated for this model.", "temperature is not supported with this model", "temperature: Extra inputs are not permitted"]


class TestWhatARefusalTeaches:
    """The table of models can be wrong about one, or not know it. What the API then says holds for the rest of the process."""

    @pytest.mark.parametrize("text", REFUSED_TEMPERATURE)
    def test_a_refused_temperature_is_left_out_from_then_on(self, monkeypatch, text):
        def answer(body: dict[str, Any]) -> Reply:
            return (fails(400, "invalid_request_error", text) if "temperature" in body else says("ok"))(body)

        async def twice(provider: Any) -> list[str]:
            return [await provider.generate("q", temperature=0.2) for _ in range(2)]

        with MessagesServer(answer) as server:
            assert run(twice(server.provider(monkeypatch, "claude-haiku-4-5"))) == ["ok", "ok"]
            assert ["temperature" in body for body in server.bodies] == [True, False, False]

    @pytest.mark.parametrize(
        ("model", "refused", "accepted"),
        [("claude-haiku-4-5", "enabled", "adaptive"), ("claude-opus-5-5", "adaptive", "enabled")],
    )
    def test_calls_that_are_refused_together_are_all_repaired(self, monkeypatch, model, refused, accepted):
        """The first one to come back learns the mode. The others were sent before that, so for them it is no second refusal."""
        together = threading.Barrier(4)

        def answer(body: dict[str, Any]) -> Reply:
            if body["thinking"]["type"] == refused:
                together.wait(20)
                return fails(400, "invalid_request_error", f'"thinking.type.{refused}" is not supported for this model.')(body)
            return says("ok")(body)

        async def four(provider: Any) -> list[Any]:
            return await asyncio.gather(*(told(provider, thinking="high", max_tokens=20_000) for _ in range(4)))

        with MessagesServer(answer) as server:
            provider = server.provider(monkeypatch, model)
            assert [outcome for outcome, _about in run(four(provider))] == ["ok"] * 4
            assert run(provider.generate("q", thinking="high", max_tokens=20_000)) == "ok"
            assert [body["thinking"]["type"] for body in server.bodies] == [refused] * 4 + [accepted] * 5

    @pytest.mark.parametrize("text", REFUSED_ADAPTIVE)
    def test_a_model_that_takes_a_budget_alone_gets_no_effort_either(self, monkeypatch, unlisted, text):
        """The next request would be refused for that, and the model could not be used at all."""

        def answer(body: dict[str, Any]) -> Reply:
            return (says("ok") if body["thinking"]["type"] == "enabled" else fails(400, "invalid_request_error", text))(body)

        with MessagesServer(answer) as server:
            provider = server.provider(monkeypatch, unlisted)
            assert run(provider.generate("q", thinking="low", max_tokens=20_000)) == "ok"
            assert [body["thinking"] for body in server.bodies] == [_ADAPTIVE, {"type": "enabled", "budget_tokens": 2048}]
            assert ["output_config" in body for body in server.bodies] == [True, False]

    @pytest.mark.parametrize(("model", "arguments", "text"), REFUSED_FOR_SOMETHING_ELSE)
    def test_any_other_refusal_is_the_answer(self, monkeypatch, model, arguments, text):
        with MessagesServer(fails(400, "invalid_request_error", text)) as server:
            outcome, _about = run(told(server.provider(monkeypatch, model), max_tokens=60_000, **arguments))
            assert isinstance(outcome, LLMProviderError) and text in str(outcome)
            assert len(server.bodies) == 1
        assert not _anthropic_request._LEARNED_THINKING_MODE and not _anthropic_request._MODELS_REJECTING_TEMPERATURE


class TestTheRestOfTheRequest:
    SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}

    @pytest.mark.parametrize(("arguments", "thinking"), [({}, _DISABLED), ({"thinking": False}, _DISABLED), ({"thinking": None}, None), ({"thinking": "low"}, _ADAPTIVE)])
    def test_generate_json_asks_for_what_generate_asks_for(self, monkeypatch, arguments, thinking):
        """Unasked it left the choice to the model, which then thinks, and that is billed."""
        with MessagesServer(says("{}")) as server:
            run(server.provider(monkeypatch).generate_json("q", **arguments))
            run(server.provider(monkeypatch).generate("q", **arguments))
            first, second = server.bodies
        assert first.get("thinking") == second.get("thinking") == thinking

    @pytest.mark.parametrize("wrapped", [False, True])
    def test_a_schema_goes_next_to_the_effort(self, monkeypatch, wrapped):
        schema = {"name": "x", "strict": True, "schema": self.SCHEMA} if wrapped else self.SCHEMA
        body = sent(monkeypatch, "claude-opus-5-6", thinking="low", json_schema=schema)
        assert body["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": self.SCHEMA}}

    def test_a_schema_that_the_model_cannot_keep_to_is_not_sent_and_that_is_said_once(self, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm.anthropic_provider"):
            bodies = [sent(monkeypatch, "claude-sonnet-4-20250514", json_schema=self.SCHEMA) for _ in range(2)]
        assert ["output_config" in body for body in bodies] == [False, False]
        assert len([record for record in caplog.records if "json_schema is not sent" in record.getMessage()]) == 1

    @pytest.mark.parametrize(("lifetime", "control"), [("5m", {"type": "ephemeral"}), ("1h", {"type": "ephemeral", "ttl": "1h"})])
    def test_the_system_prompt_is_kept_by_the_api(self, monkeypatch, lifetime, control):
        body = sent(monkeypatch, "claude-sonnet-5", system="be brief", init={"cache_ttl": lifetime})
        assert body["system"] == [{"type": "text", "text": "be brief", "cache_control": control}]
        assert body["messages"] == [{"role": "user", "content": "q"}]

    def test_an_answer_may_be_as_long_as_the_model_can_make_it(self, monkeypatch):
        assert [sent(monkeypatch, model)["max_tokens"] for model in ("claude-sonnet-5", "claude-haiku-4-5")] == [128_000, 64_000]

    def test_and_as_long_as_the_prompt_leaves_room_for(self, monkeypatch):
        count_bytes(monkeypatch)
        prompt = "x" * 120_000
        assert sent(monkeypatch, "claude-haiku-4-5", prompt)["max_tokens"] == 44_000, "of 200,000: the prompt can be three tenths longer than it was counted"
        assert sent(monkeypatch, "claude-haiku-4-5", prompt, max_tokens=500)["max_tokens"] == 500
