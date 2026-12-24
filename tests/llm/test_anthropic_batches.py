"""Message batches of ``AnthropicProvider``: an item is what a single call would send, and nothing that goes wrong on the way loses the answers."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import numpy as np
import pytest

from pyutilz.llm._client_errors import status_of
from pyutilz.llm.anthropic_provider import AnthropicProvider
from pyutilz.llm.exceptions import LLMProviderError
from tests.anthropic_server_support import KEY, MessagesServer, Reply, after, cannot_send, fails, message, thinking, writes
from tests.llm_server_support import VirtualTime, run, without_proxies
from tests.token_encoding_support import count_bytes

anthropic = pytest.importorskip("anthropic")

LOGGER = "pyutilz.llm.anthropic_provider"
TWO = [{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y"}]


@pytest.fixture(autouse=True)
def three_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A defect that lets a call fail again and again shows after seconds. The policy would go on for two hours."""
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """Lets the pauses between two questions pass at once."""
    return VirtualTime(monkeypatch)


def refused(text: str, kind: str = "invalid_request_error") -> dict[str, Any]:
    """The result of a request that the API did not take."""
    return {"type": "errored", "error": {"type": "error", "error": {"type": kind, "message": text}, "request_id": "req_1"}}


def lost(_body: dict[str, Any]) -> Reply:
    """A connection that ends in the middle of the reply."""
    return Reply(200, [b'{"id": "msgba'], whole=False)


def half(_body: dict[str, Any]) -> Reply:
    """The same text with a regular end: a proxy has cut the reply off."""
    return Reply(200, [b'{"id": "msgba'])


def page(_body: dict[str, Any]) -> Reply:
    """What a proxy with a sign-in page answers, whatever it is asked."""
    return Reply(200, [b"<html>Sign in</html>"], "text/html")


def warnings_in(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The texts of the warnings of the provider."""
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def fails_with(error: type[BaseException], coroutine: Any) -> Any:
    """The error of the kind ``error`` with which ``coroutine`` ends."""
    with pytest.raises(error) as caught:
        run(coroutine)
    return caught.value


class TestTheRequests:
    @pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-sonnet-5-5", "claude-opus-5-6", "claude-sonnet-4-6", "claude-haiku-4-5"])
    @pytest.mark.parametrize(
        "request_",
        [
            {},
            {"temperature": 0.2, "system": "be brief"},
            {"temperature": None, "max_tokens": 0},
            {"thinking": "high", "max_tokens": 20_000, "temperature": 0.2},
            {"thinking": None, "json_schema": {"type": "object"}, "images": ["https://example.com/a.png"]},
            {"prompt": "x" * 150_000},
        ],
        ids=["defaults", "temperature", "nothing set", "thinking", "schema and image", "a long prompt"],
    )
    def test_an_item_is_what_the_single_call_sends(self, monkeypatch, model, request_):
        count_bytes(monkeypatch)
        question = {"prompt": "q", **request_}

        async def both(provider: Any) -> None:
            await provider.generate(**question)
            await provider.generate_message_batch([{"id": "a", **question}])

        with MessagesServer() as server:
            run(both(server.provider(monkeypatch, model, cache_ttl="1h")))
            (single,), ((item,),) = server.bodies, server.batches
            assert single.pop("stream") is True
            assert item == {"custom_id": "a", "params": single}
            versions = [asked.headers["anthropic-version"] for asked in server.asked[:2]]
            assert versions[0] == versions[1]

    def test_unknown_keys_are_named_once(self, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            out = run(server.provider(monkeypatch).generate_message_batch([{"prompt": "x", "json_mode": True}, {"prompt": "y", "max_token": 5}]))
            sent = [set(item["params"]) for item in server.batches[0]]
        assert sent[0] == sent[1] and "json_mode" not in sent[0]
        assert [one["result"] for one in out] == ["ok", "ok"]
        assert [record.getMessage() for record in caplog.records] == [
            "generate_message_batch: request key(s) ['json_mode', 'max_token'] are not used by Anthropic and are ignored"
        ]

    def test_one_that_cannot_be_made_does_not_stop_the_others(self, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            out = run(server.provider(monkeypatch).generate_message_batch([{"id": "a"}, {"id": "b", "prompt": "y"}, {"id": "c"}]))
            assert [item["custom_id"] for item in server.batches[0]] == ["b"]
        assert out == [{"id": "a", "error": "not sent: the request has no 'prompt'"}, out[1], {"id": "c", "error": "not sent: the request has no 'prompt'"}]
        assert out[1]["result"] == "ok"
        assert caplog.messages == ["generate_message_batch: 2 request(s) cannot be sent, 'a' for one: the request has no 'prompt'"]

    @pytest.mark.parametrize("odd", [{"prompt": "price \ud83d"}, {"system": "\ud83d"}, {"temperature": float("nan")}], ids=["half an emoji", "in the system prompt", "NaN"])
    def test_one_that_cannot_be_written_as_json_does_not_stop_the_others(self, monkeypatch, caplog, odd):
        """Among thousands of rows of scraped text there is always one."""
        rows = [{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y", **odd}, {"id": "c", "prompt": "z"}]
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            provider = server.provider(monkeypatch, "claude-haiku-4-5")
            out = run(provider.generate_message_batch(rows))
            assert [[item["custom_id"] for item in batch] for batch in server.batches] == [["a", "c"]]
            assert run(provider.generate_message_batch(rows[1:2])) == [out[1]], "and of this one alone no batch is made"
            assert len(server.batches) == 1
        assert [one.get("result") for one in out] == ["ok", None, "ok"]
        assert out[1]["error"].startswith("not sent: ")
        assert warnings_in(caplog)[0] == f"generate_message_batch: 1 request(s) cannot be sent, 'b' for one: {out[1]['error'][len('not sent: '):]}"

    def test_the_numbers_of_a_data_frame_are_numbers(self, monkeypatch):
        rows = [
            {"prompt": "x", "max_tokens": np.int64(500), "temperature": np.float32(0.25)},
            {"prompt": "y", "max_tokens": np.int32(5000), "thinking": np.int64(2000)},
        ]
        with MessagesServer() as server:
            out = run(server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(rows))
            first, second = (item["params"] for item in server.batches[0])
        assert [one["result"] for one in out] == ["ok", "ok"]
        assert (first["max_tokens"], first["temperature"]) == (500, 0.25)
        assert (second["max_tokens"], second["thinking"]) == (5000, {"type": "enabled", "budget_tokens": 2000})

    @pytest.mark.parametrize("requests", [[], [{"id": "a"}]], ids=["none", "none that can be made"])
    def test_no_batch_is_made_of_nothing(self, monkeypatch, requests):
        with MessagesServer() as server:
            out = run(server.provider(monkeypatch).generate_message_batch(requests))
            assert (len(out), server.asked) == (len(requests), [])

    @pytest.mark.parametrize("as_iterator", [lambda rows: (row for row in rows), lambda rows: map(dict, rows)], ids=["generator", "map"])
    def test_requests_that_can_be_read_once_are_enough(self, monkeypatch, as_iterator):
        with MessagesServer() as server:
            assert [one["id"] for one in run(server.provider(monkeypatch).generate_message_batch(as_iterator(TWO)))] == ["a", "b"]

    def test_every_id_comes_back_as_it_was_given(self, monkeypatch):
        """The API takes texts alone, and the caller looks for the keys of its own table."""
        rows: list[dict[str, Any]] = [{"id": 17, "prompt": "q"}, {"id": "17b", "prompt": "q"}, {"prompt": "q"}, {"id": None, "prompt": "q"}, {"id": 18}]
        with MessagesServer() as server:
            out = run(server.provider(monkeypatch).generate_message_batch(rows))
            assert [item["custom_id"] for item in server.batches[0]] == ["17", "17b", "2", "3"]
        assert [one["id"] for one in out] == [17, "17b", "2", "3", 18]

    def test_a_request_without_an_id_gets_one_that_is_free(self, monkeypatch):
        with MessagesServer() as server:
            out = run(server.provider(monkeypatch).generate_message_batch([{"id": 1, "prompt": "x"}, {"prompt": "y"}]))
            assert [item["custom_id"] for item in server.batches[0]] == ["1", "2"]
        assert [(one["id"], one["result"]) for one in out] == [(1, "ok"), ("2", "ok")]

    def test_two_with_one_id_are_refused_before_anything_is_sent(self, monkeypatch):
        with MessagesServer() as server:
            assert "unique" in str(fails_with(ValueError, server.provider(monkeypatch).generate_message_batch([{"id": 1, "prompt": "x"}, {"id": "1", "prompt": "y"}])))
            assert server.asked == []


class TestTheAnswers:
    def test_they_come_in_the_order_of_the_requests_at_half_the_price(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda params: {
                "type": "succeeded",
                "message": message(params["messages"][0]["content"].upper(), usage={"input_tokens": 1_000_000, "output_tokens": 100_000}),
            }
            provider = server.provider(monkeypatch)
            out = run(provider.generate_message_batch(TWO))
        assert [(one["id"], one["result"], one["finish_reason"]) for one in out] == [("a", "X", "end_turn"), ("b", "Y", "end_turn")]
        assert out[0]["usage"]["output_tokens"] == 100_000
        assert provider.total_batch_cost_usd == pytest.approx(2 * (2.0 + 1.0) / 2), "Sonnet 5 costs $2 and $10 per million tokens"
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["batch_cost_usd"], cost["total_cost_usd"]) == (0, provider.total_batch_cost_usd, provider.total_batch_cost_usd)

    def test_a_long_prompt_has_its_own_price_in_a_batch_too(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda _params: {"type": "succeeded", "message": message("ok", usage={"input_tokens": 200_000, "output_tokens": 0})}
            provider = server.provider(monkeypatch, "claude-haiku-5-5")
            run(provider.generate_message_batch(TWO[:1]))
        assert provider.total_batch_cost_usd == pytest.approx(200_000 * 0.50 / 1e6 / 2)

    @pytest.mark.parametrize(
        ("collects", "answered", "cost"),
        [
            ("claude-sonnet-5", "claude-opus-5-6", 4 + 20),
            ("claude-sonnet-5", "claude-opus-5-6-20261105", 4 + 20),
            ("claude-sonnet-5", "house-alias", 2 + 10),
            ("eu.anthropic.claude-sonnet-5", "claude-sonnet-5", 1.1 * (2 + 10)),
        ],
        ids=["another model", "with a date", "a name of a gateway", "a name with a region"],
    )
    def test_the_price_is_that_of_the_model_that_answered(self, monkeypatch, collects, answered, cost):
        """The batch may be one that another process has made, for another model than that of this provider."""
        million = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
        with MessagesServer() as server:
            server.outcome = lambda _params: {"type": "succeeded", "message": message("ok", usage=million, model=answered)}
            run(server.provider(monkeypatch, "claude-opus-5-6").generate_message_batch(TWO[:1]))
            provider = server.provider(monkeypatch, collects)
            assert [one["result"] for one in run(provider.collect_message_batch("msgbatch_1"))] == ["ok"]
        assert provider.total_batch_cost_usd == pytest.approx(cost / 2)

    def test_a_refusal_names_the_model_that_answered(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda _params: {"type": "succeeded", "message": message("no", stop_reason="refusal")}
            run(server.provider(monkeypatch, "claude-opus-5-6").generate_message_batch(TWO[:1]))
            (one,) = run(server.provider(monkeypatch).collect_message_batch("msgbatch_1"))
        assert "claude-opus-5-6" in one["error"] and "claude-sonnet-5" not in one["error"]

    def test_the_count_can_be_begun_anew(self, monkeypatch):
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            run(provider.generate_message_batch(TWO))
            cost = provider.total_batch_cost_usd
            provider.total_batch_cost_usd = 0.0
            assert (cost > 0, provider.total_batch_cost_usd, provider.get_session_cost()["total_cost_usd"]) == (True, 0, 0)
            provider.total_batch_cost_usd = 1.5
            run(provider.collect_message_batch("msgbatch_1"))
        assert provider.total_batch_cost_usd == pytest.approx(1.5 + cost)

    def test_the_usage_is_that_of_the_api(self, monkeypatch):
        with MessagesServer() as server:
            (one,) = run(server.provider(monkeypatch).generate_message_batch(TWO[:1]))
        assert (one["usage"]["input_tokens"], one["usage"]["output_tokens"], "reasoning_estimated" in one["usage"]) == (10, 5, False)

    @pytest.mark.parametrize(
        ("line", "error"),
        [
            (b'{"custom_id": "a", "result": {"type": "succeeded"}}', "no text"),
            (b'{"custom_id": "a", "result": "succeeded"}', "None"),
            (b'{"custom_id": "zz", "result": {"type": "errored", "error": {"error": {"type": "invalid_request_error", "message": "`temperature` is deprecated"}}}}', "no result returned"),
            (b'["a"]', "no result returned"),
        ],
        ids=["no message", "a text for a result", "an unknown request", "no object"],
    )
    def test_a_line_that_the_api_does_not_document_is_no_answer(self, monkeypatch, line, error):
        with MessagesServer() as server:
            server.instead["/results"] = [lambda _body: Reply(200, [line + b"\n"], "application/x-jsonl")]
            (one,) = run(server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO[:1]))
            assert len(server.batches) == 1
        assert one["id"] == "a" and error in one["error"]

    @pytest.mark.parametrize(
        ("result", "error", "partial"),
        [
            (message("half a sen", stop_reason="max_tokens"), "truncated", "half a sen"),
            (message("I cannot", stop_reason="refusal", stop_details={"category": "cyber"}), "cyber", "I cannot"),
            (message('{"a": ', stop_reason="schema_enforcement_failed"), "schema", '{"a": '),
            (message(thinking()), "no text", ""),
            (message(), "no text", ""),
        ],
        ids=["cut off", "declined", "not the schema", "thinking alone", "empty"],
    )
    def test_a_message_that_is_no_answer_is_an_error_with_its_price(self, monkeypatch, result, error, partial):
        with MessagesServer() as server:
            server.outcome = lambda _params: {"type": "succeeded", "message": result}
            provider = server.provider(monkeypatch)
            (one,) = run(provider.generate_message_batch(TWO[:1]))
        assert error in one["error"] and "result" not in one
        assert (one["partial_text"], one["usage"]["output_tokens"], one["finish_reason"]) == (partial, 5, result["stop_reason"])
        assert provider.total_batch_cost_usd > 0

    @pytest.mark.parametrize(
        ("result", "error"),
        [
            (refused("messages: too many"), "errored: invalid_request_error: messages: too many"),
            (refused("Internal server error", "api_error"), "errored: api_error: Internal server error"),
            ({"type": "expired"}, "expired"),
            ({"type": "canceled"}, "canceled"),
        ],
    )
    def test_a_request_without_a_message_says_why_and_is_free(self, monkeypatch, result, error):
        with MessagesServer() as server:
            server.outcome = lambda _params: result
            provider = server.provider(monkeypatch)
            assert run(provider.generate_message_batch(TWO[:1])) == [{"id": "a", "error": error}]
            assert len(server.batches) == 1
        assert provider.total_batch_cost_usd == 0


class TestWhatTheModelRefuses:
    """A batch is only checked while it is processed, so the refusals come as results, one for each request."""

    TEXT = "`temperature` is deprecated for this model."

    def test_the_refused_requests_are_sent_again_as_the_model_takes_them(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda params: refused(self.TEXT) if "temperature" in params else {"type": "succeeded", "message": message(params["messages"][0]["content"])}
            provider = server.provider(monkeypatch, "claude-haiku-4-5")
            requests = [{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y", "temperature": None}, {"id": "c", "prompt": "z"}]
            assert [one["result"] for one in run(provider.generate_message_batch(requests))] == ["x", "y", "z"]
            assert [[item["custom_id"] for item in batch] for batch in server.batches] == [["a", "b", "c"], ["a", "c"]]
            assert not any("temperature" in item["params"] for item in server.batches[1])

            run(provider.generate_message_batch(requests))
            assert len(server.batches) == 3, "learned once, not paid for with a day of waiting every time"

    @pytest.mark.parametrize(
        ("model", "modes", "text"),
        [
            ("claude-haiku-4-5", ["enabled", "adaptive"], '"thinking.type.enabled" is not supported for this model.'),
            ("claude-opus-5-5", ["adaptive", "enabled"], "adaptive thinking is not supported on this model"),
        ],
        ids=["enabled", "adaptive"],
    )
    def test_the_other_thinking_mode(self, monkeypatch, model, modes, text):
        def outcome(params: dict[str, Any]) -> dict[str, Any]:
            return refused(text) if params["thinking"]["type"] == modes[0] else {"type": "succeeded", "message": message("ok")}

        with MessagesServer() as server:
            server.outcome = outcome
            provider = server.provider(monkeypatch, model)
            assert run(provider.generate_message_batch([{"id": "a", "prompt": "x", "thinking": "high"}]))[0]["result"] == "ok"
            assert [batch[0]["params"]["thinking"]["type"] for batch in server.batches] == modes

    def test_an_outage_that_names_the_temperature_is_no_refusal(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda _params: refused(self.TEXT, "api_error")
            (one,) = run(server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO[:1]))
            assert (len(server.batches), self.TEXT in one["error"]) == (1, True)

    def test_what_the_others_have_answered_is_there_when_the_second_batch_is_refused(self, monkeypatch, caplog, clock):
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            server.outcome = lambda params: refused(self.TEXT) if "temperature" in params else {"type": "succeeded", "message": message("ok")}
            server.instead["/batches"] = [server.as_usual("/v1/messages/batches"), fails(400, "invalid_request_error", "no more today")]
            provider = server.provider(monkeypatch, "claude-haiku-4-5")
            first, second = run(provider.generate_message_batch([{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y", "temperature": None}]))
        assert (self.TEXT in first["error"], second["result"]) == (True, "ok")
        (warning,) = warnings_in(caplog)
        assert warning.startswith("The requests that were refused in msgbatch_1 could not be sent again (") and "no more today" in warning

    def test_no_second_batch_is_begun_when_the_time_is_up(self, monkeypatch, caplog, clock):
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            server.outcome, server.polls = lambda _params: refused(self.TEXT), 3
            out = run(server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO, poll_interval=30, timeout=60))
            assert len(server.batches) == 1
        assert clock.pauses == [30.0, 30.0]
        assert all(self.TEXT in one["error"] for one in out) and len(out) == 2
        assert warnings_in(caplog) == ["There is no time left to send 2 refused request(s) of msgbatch_1 again"]

    def test_there_is_one_time_for_both_batches(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.outcome, server.polls = lambda _params: refused(self.TEXT), 3
            error = fails_with(TimeoutError, server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO, poll_interval=30, timeout=90))
        assert clock.pauses == [30.0, 30.0, 30.0]
        assert "msgbatch_2 has not ended in time" in str(error), "and where the answers of the first one are, which are paid for:"
        assert str(error).endswith(" msgbatch_1 has ended, and collect_message_batch('msgbatch_1') gets its answers.")
        assert error.details == {"batch_ids": ["msgbatch_1", "msgbatch_2"]}

    def test_a_refusal_that_stays_is_not_repeated_for_ever(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda _params: refused(self.TEXT)
            (one,) = run(server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO[:1]))
            assert self.TEXT in one["error"]
            assert len(server.batches) == 2


class TestAFailureOnTheWay:
    @pytest.mark.parametrize(
        "failure",
        [
            fails(529, "overloaded_error"),
            fails(500, "api_error"),
            fails(429, "rate_limit_error"),
            lost,
            half,
            page,
            writes(502, {"error": "Bad gateway"}),
            writes(200, {"status": "ok"}),
            fails(529, "overloaded_error", headers={"x-should-retry": "false"}),
        ],
        ids=[
            "overloaded",
            "internal",
            "rate limit",
            "a lost connection",
            "half of the JSON",
            "a page",
            "an error of a gateway",
            "JSON of another kind",
            "do not ask again",
        ],
    )
    def test_a_question_without_an_answer_is_asked_again(self, monkeypatch, caplog, clock, failure):
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            server.instead["/msgbatch_1"] = [failure, failure]
            out = run(server.provider(monkeypatch).generate_message_batch(TWO, poll_interval=5))
            assert len(server.batches) == 1
        assert [one["result"] for one in out] == ["ok", "ok"]
        assert clock.pauses == [5.0, 5.0]
        assert len([record for record in caplog.records if "msgbatch_1" in record.getMessage()]) == 1, "one warning for a run of failures"

    def test_every_run_of_failures_has_its_warning(self, monkeypatch, caplog, clock):
        down = fails(529, "overloaded_error")
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            server.instead["/msgbatch_1"] = [down, down, server.in_state("in_progress"), down]
            run(server.provider(monkeypatch).generate_message_batch(TWO))
        assert [text.partition(" failed")[0] for text in warnings_in(caplog)] == ["A question for the message batch msgbatch_1"] * 2

    def test_after_a_failure_there_is_a_pause_in_any_case(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.instead["/msgbatch_1"] = [fails(529, "overloaded_error"), fails(529, "overloaded_error", headers={"retry-after": "2"})]
            run(server.provider(monkeypatch).generate_message_batch(TWO, poll_interval=0))
        assert clock.pauses == [5.0, 2.0]

    def test_a_longer_pause_that_the_api_asks_for_is_kept(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.instead["/msgbatch_1"] = [fails(429, "rate_limit_error", headers={"retry-after": "90"}), fails(429, "rate_limit_error", headers={"retry-after": "2"})]
            run(server.provider(monkeypatch).generate_message_batch(TWO, poll_interval=30))
        assert clock.pauses == [90.0, 30.0]

    @pytest.mark.parametrize("status", [401, 404])
    def test_a_question_that_is_refused_ends_the_wait_with_the_id(self, monkeypatch, clock, status):
        with MessagesServer() as server:
            server.instead["/msgbatch_1"] = [fails(status, "some_error", "no such thing")]
            provider = server.provider(monkeypatch)
            error = fails_with(LLMProviderError, provider.generate_message_batch(TWO))
            assert "msgbatch_1" in str(error) and "no such thing" in str(error)
            assert ("It goes on" in str(error)) is (status == 401), "one that the API does not know goes nowhere"
            assert error.details == {"batch_ids": ["msgbatch_1"], "status_code": status}
            assert isinstance(error, anthropic.AuthenticationError if status == 401 else anthropic.NotFoundError)
            assert [one["result"] for one in run(provider.collect_message_batch("msgbatch_1"))] == ["ok", "ok"]

    @pytest.mark.parametrize(
        "failure",
        [fails(529, "overloaded_error"), lambda _body: Reply(200, [b'{"custom_id": "a", "resu'], whole=False), page],
        ids=["refused", "cut", "a page"],
    )
    def test_results_that_break_off_are_read_again(self, monkeypatch, clock, failure):
        with MessagesServer() as server:
            server.instead["/results"] = [failure]
            provider = server.provider(monkeypatch)
            assert [one["result"] for one in run(provider.generate_message_batch(TWO))] == ["ok", "ok"]
        assert provider.total_batch_cost_usd == pytest.approx(2 * (10 * 2 + 5 * 10) / 1e6 / 2)

    def test_a_page_in_the_place_of_the_address_of_the_results(self, monkeypatch, clock):
        """The SDK asks for the state of the batch once more before it reads the results."""
        with MessagesServer() as server:
            server.instead["/msgbatch_1"] = [server.in_state("ended"), page]
            assert [one["result"] for one in run(server.provider(monkeypatch).generate_message_batch(TWO))] == ["ok", "ok"]
        assert clock.pauses == [5.0]

    def test_results_that_cannot_be_read_are_given_up_in_time(self, monkeypatch, clock):
        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 50)
        with MessagesServer() as server:
            server.instead["/results"] = [fails(529, "overloaded_error")] * 40
            provider = server.provider(monkeypatch)
            for reading in (provider.generate_message_batch(TWO, timeout=60), provider.collect_message_batch("msgbatch_1", timeout=60)):
                clock.pauses.clear()
                error = fails_with(LLMProviderError, reading)
                assert 2 <= len(clock.pauses) and sum(clock.pauses) <= 60
                assert "has ended, but reading its results failed" in str(error) and str(error).endswith("collect_message_batch('msgbatch_1') reads them again.")
                assert (error.details["batch_ids"], status_of(error)) == (["msgbatch_1"], 529)
            server.instead.clear()
            assert len(run(provider.collect_message_batch("msgbatch_1", timeout=0))) == 2, "what is there is read also when there is no time to wait"

    def test_results_that_are_gone(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.instead["/msgbatch_1"] = [server.in_state("ended", results_url=None, archived_at="2026-12-30T00:00:00Z")]
            error = fails_with(LLMProviderError, server.provider(monkeypatch).collect_message_batch("msgbatch_1"))
        assert str(error) == "The message batch msgbatch_1 has ended, but its results are gone: the API keeps them for 29 days."
        assert error.details == {"batch_ids": ["msgbatch_1"]}

    @pytest.mark.parametrize("nothing", ["", None])
    def test_an_id_that_is_missing_is_not_asked_for(self, monkeypatch, nothing):
        with MessagesServer() as server:
            assert "is empty" in str(fails_with(ValueError, server.provider(monkeypatch).collect_message_batch(nothing)))
            assert server.asked == []

    def test_the_time_of_the_caller_is_kept_to(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.polls = 5
            provider = server.provider(monkeypatch)
            error = fails_with(TimeoutError, provider.generate_message_batch(TWO, poll_interval=30, timeout=70))
            assert isinstance(error, LLMProviderError)
            assert "msgbatch_1" in str(error) and error.details == {"batch_ids": ["msgbatch_1"]}
            assert clock.pauses == [30.0, 30.0, 10.0], "the last question comes when the time is up"
            assert [one["id"] for one in run(provider.collect_message_batch("msgbatch_1", poll_interval=30))] == ["b", "a"]
        assert provider.total_batch_cost_usd > 0

    def test_a_time_in_which_no_question_was_answered(self, monkeypatch, clock):
        """Nobody knows then whether the batch has ended."""
        with MessagesServer() as server:
            server.instead["/msgbatch_1"] = [fails(529, "overloaded_error", "not now")] * 40
            error = fails_with(TimeoutError, server.provider(monkeypatch).generate_message_batch(TWO, timeout=60))
        assert str(error).startswith("No question for the message batch msgbatch_1 was answered in time, the last one for ")
        assert "not now" in str(error) and str(error).endswith("It goes on, and collect_message_batch('msgbatch_1') gets its answers.")
        assert isinstance(error, LLMProviderError) and isinstance(error.__cause__, anthropic.APIStatusError)

    @pytest.mark.parametrize(
        ("ending", "where"),
        [("/batches", "client.messages.batches.list() shows whether there is one"), ("/msgbatch_1", "collect_message_batch('msgbatch_1') gets its answers")],
        ids=["while the batch is made", "while it is awaited"],
    )
    def test_a_call_that_is_cancelled_says_where_its_answers_are(self, monkeypatch, caplog, ending, where):
        """The batch is paid for, and whoever cancels a task gets no error with the id in it."""
        asked = threading.Event()

        def slowly(body: dict[str, Any]) -> Reply:
            asked.set()
            return server.as_usual(f"/v1/messages{ending if ending == '/batches' else '/batches' + ending}")(body)._replace(delay=1.0)

        async def give_up(provider: Any) -> None:
            call = asyncio.ensure_future(provider.generate_message_batch(TWO))
            while not asked.is_set() and not call.done():
                await asyncio.sleep(0.01)  # wallclock-ok: polls for a flag that another thread sets, under a bound
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call

        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            server.instead[ending] = [slowly]
            run(give_up(server.provider(monkeypatch)))
        (warning,) = warnings_in(caplog)
        assert where in warning

    def test_without_a_time_a_batch_gets_as_long_as_it_can_take(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.polls = 10**6
            fails_with(TimeoutError, server.provider(monkeypatch).generate_message_batch(TWO, poll_interval=3600))
        assert 24 * 3600 < sum(clock.pauses) < 48 * 3600

    def test_the_id_is_in_the_log_before_anything_can_go_wrong(self, monkeypatch, caplog):
        with caplog.at_level(logging.INFO, logger=LOGGER), MessagesServer() as server:
            server.instead["/msgbatch_1"] = [fails(404, "not_found_error")]
            fails_with(LLMProviderError, server.provider(monkeypatch).generate_message_batch(TWO))
        assert "Message batch msgbatch_1 with 2 request(s) for claude-sonnet-5 was made" in caplog.messages

    def test_a_batch_is_paid_for_once_however_often_it_is_read(self, monkeypatch):
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            run(provider.generate_message_batch(TWO))
            before = provider.total_batch_cost_usd
            for _ in range(2):
                assert len(run(provider.collect_message_batch("msgbatch_1"))) == 2
        assert provider.total_batch_cost_usd == before > 0


class TestMakingABatch:
    """The same requests in two batches are paid for twice, so a batch is asked for again only when the API has not taken it."""

    @pytest.mark.parametrize(
        "failure",
        [fails(529, "overloaded_error"), fails(503, "api_error"), fails(429, "rate_limit_error"), writes(503, {"error": "Bad gateway"})],
        ids=["529", "503", "429", "an error of a gateway"],
    )
    def test_one_that_was_turned_away_is_asked_for_again(self, monkeypatch, clock, failure):
        with MessagesServer() as server:
            server.instead["/batches"] = [failure]
            assert len(run(server.provider(monkeypatch).generate_message_batch(TWO))) == 2
            assert (len(server.batches), len(clock.pauses)) == (1, 1)

    def test_nobody_goes_on_asking_when_the_time_is_up(self, monkeypatch, clock):
        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 50)
        with MessagesServer() as server:
            server.instead["/batches"] = [fails(529, "overloaded_error")] * 40
            error = fails_with(LLMProviderError, server.provider(monkeypatch).generate_message_batch(TWO, timeout=60))
            assert server.batches == []
        assert 2 <= len(clock.pauses) and sum(clock.pauses) <= 60
        assert status_of(error) == 529 and "may have" not in str(error)

    @pytest.mark.parametrize(
        ("failure", "error_class"),
        [
            (fails(500, "api_error"), "InternalServerError"),
            (fails(502, "api_error"), "InternalServerError"),
            (fails(504, "timeout_error"), "InternalServerError"),
            (lost, "APIConnectionError"),
        ],
        ids=["500", "502", "504", "a lost connection"],
    )
    def test_one_that_may_exist_is_not(self, monkeypatch, clock, failure, error_class):
        with MessagesServer() as server:
            server.instead["/batches"] = [failure]
            error = fails_with(LLMProviderError, server.provider(monkeypatch).generate_message_batch(TWO))
            assert len(server.asked) == 1
        assert "may have taken it" in str(error) and error.details["batch_ids"] == []
        assert isinstance(error, getattr(anthropic, error_class))

    @pytest.mark.parametrize(
        ("reply", "beginning"),
        [(page, "<html>Sign in"), (half, '{"id": "msgba'), (writes(200, {"status": "ok"}), "{'status': 'ok'}"), (lambda _body: Reply(200, [], headers={"content-length": "0"}), "")],
        ids=["a page", "half of the JSON", "JSON of another kind", "nothing"],
    )
    def test_a_reply_that_is_no_batch_is_shown(self, monkeypatch, clock, reply, beginning):
        with MessagesServer() as server:
            server.instead["/batches"] = [reply]
            error = fails_with(LLMProviderError, server.provider(monkeypatch).generate_message_batch(TWO))
            assert len(server.asked) == 1
        assert "may have taken it" in str(error) and beginning in str(error)
        assert error.details["batch_ids"] == []

    @pytest.mark.parametrize(
        ("name", "attempts"),
        [("ConnectError", 3), ("ConnectTimeout", 3), ("PoolTimeout", 3), ("ProxyError", 3), ("ReadTimeout", 1), ("ReadError", 1), ("RemoteProtocolError", 1)],
    )
    def test_what_became_of_the_connection_decides(self, monkeypatch, clock, name, attempts):
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            tried = cannot_send(provider, name)
            error = fails_with(LLMProviderError, provider.generate_message_batch(TWO))
        assert (len(tried), "may have taken it" in str(error)) == (attempts, attempts == 1)

    @pytest.mark.parametrize("address", ["127.0.0.1:9/v1", "htp://127.0.0.1:9"])
    def test_an_address_that_is_none_ends_the_call_at_once(self, monkeypatch, clock, address):
        without_proxies(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
        error = fails_with(LLMProviderError, AnthropicProvider(api_key=KEY).generate_message_batch(TWO))
        assert "may have" not in str(error) and error.details["batch_ids"] == []
        assert clock.pauses == []

    @pytest.mark.parametrize("method", ["generate_message_batch", "collect_message_batch"])
    def test_a_key_that_no_header_can_hold_does_too(self, monkeypatch, clock, method):
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            provider.client = anthropic.AsyncAnthropic(api_key="first-half\nsecond-half", base_url=server.url, max_retries=0)  # pragma: allowlist secret
            error = fails_with(LLMProviderError, getattr(provider, method)({"generate_message_batch": TWO, "collect_message_batch": "msgbatch_1"}[method]))
            assert server.asked == []
        assert "may have" not in str(error) and "second-half" not in str(error)
        assert clock.pauses == []

    @pytest.mark.parametrize("status", [400, 401, 413])
    def test_a_refusal_is_the_error_of_the_api(self, monkeypatch, clock, status):
        with MessagesServer() as server:
            server.instead["/batches"] = [fails(status, "some_error", "not like this")]
            error = fails_with(LLMProviderError, server.provider(monkeypatch).generate_message_batch(TWO))
            assert len(server.asked) == 1
        assert isinstance(error, anthropic.APIStatusError)
        assert "not like this" in str(error) and "may have" not in str(error)

    def test_a_request_that_never_left_is_sent_again(self, monkeypatch, clock):
        """Two attempts are enough: Windows takes two seconds to refuse a connection."""
        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 2)
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
        error = fails_with(LLMProviderError, provider.generate_message_batch(TWO))
        assert "may have" not in str(error)
        assert len(clock.pauses) == 1

    @pytest.mark.parametrize("failure", [fails(500, "api_error"), lost, page], ids=["500", "a lost connection", "a page"])
    def test_the_error_of_the_second_batch_names_both(self, monkeypatch, clock, failure):
        with MessagesServer() as server:
            server.outcome = lambda _params: refused("`temperature` is deprecated for this model.")
            server.instead["/batches"] = [server.as_usual("/v1/messages/batches"), failure]
            error = fails_with(LLMProviderError, server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO))
        assert "may have taken it" in str(error)
        assert str(error).endswith(" msgbatch_1 has ended, and collect_message_batch('msgbatch_1') gets its answers.")
        assert error.details["batch_ids"] == ["msgbatch_1"]

    def test_it_may_take_its_time(self, monkeypatch):
        """Thousands of requests are read before the API answers, and an answer that was not awaited leaves a batch that nobody knows of."""
        monkeypatch.setattr(AnthropicProvider, "_request_timeout_seconds", 0.3)  # before there is a provider, whose client gets it
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            server.instead["/batches"] = [after(1.0, server.as_usual("/v1/messages/batches"))]
            assert len(run(provider.generate_message_batch(TWO))) == 2
            assert len(server.batches) == 1
