"""Message batches of ``AnthropicProvider``: an item is what a single call would send, and nothing that goes wrong on the way loses the answers."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from pyutilz.llm.exceptions import LLMProviderError
from tests.anthropic_server_support import MessagesServer, Reply, after, fails, message, thinking
from tests.llm_server_support import VirtualTime, run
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
        assert [(one["id"], one["error"][:10], "prompt" in one["error"]) for one in out if "error" in one] == [("a", "not sent: ", True), ("c", "not sent: ", True)]
        assert out[1]["result"] == "ok"
        (record,) = caplog.records
        assert record.getMessage().startswith("generate_message_batch: 2 request(s) cannot be sent, 'a' for one: ")

    @pytest.mark.parametrize("requests", [[], [{"id": "a"}]], ids=["none", "none that can be made"])
    def test_no_batch_is_made_of_nothing(self, monkeypatch, requests):
        with MessagesServer() as server:
            out = run(server.provider(monkeypatch).generate_message_batch(requests))
            assert (len(out), server.asked) == (len(requests), [])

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

    def test_the_other_thinking_mode(self, monkeypatch):
        def outcome(params: dict[str, Any]) -> dict[str, Any]:
            if params["thinking"]["type"] == "enabled":
                return refused('"thinking.type.enabled" is not supported for this model.')
            return {"type": "succeeded", "message": message("ok")}

        with MessagesServer() as server:
            server.outcome = outcome
            provider = server.provider(monkeypatch, "claude-haiku-4-5")
            assert run(provider.generate_message_batch([{"id": "a", "prompt": "x", "thinking": "high"}]))[0]["result"] == "ok"
            assert [batch[0]["params"]["thinking"]["type"] for batch in server.batches] == ["enabled", "adaptive"]

    def test_a_refusal_that_stays_is_not_repeated_for_ever(self, monkeypatch):
        with MessagesServer() as server:
            server.outcome = lambda _params: refused(self.TEXT)
            (one,) = run(server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO[:1]))
            assert self.TEXT in one["error"]
            assert len(server.batches) == 2


class TestAFailureOnTheWay:
    @pytest.mark.parametrize(
        "failure",
        [fails(529, "overloaded_error"), fails(500, "api_error"), fails(429, "rate_limit_error"), lost],
        ids=["overloaded", "internal", "rate limit", "a lost connection"],
    )
    def test_a_question_without_an_answer_is_asked_again(self, monkeypatch, caplog, clock, failure):
        with caplog.at_level(logging.WARNING, logger=LOGGER), MessagesServer() as server:
            server.instead["/msgbatch_1"] = [failure, failure]
            out = run(server.provider(monkeypatch).generate_message_batch(TWO, poll_interval=5))
            assert len(server.batches) == 1
        assert [one["result"] for one in out] == ["ok", "ok"]
        assert clock.pauses == [5.0, 5.0]
        assert len([record for record in caplog.records if "msgbatch_1" in record.getMessage()]) == 1, "one warning for a run of failures"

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
            assert error.details == {"batch_ids": ["msgbatch_1"], "status_code": status}
            assert [one["result"] for one in run(provider.collect_message_batch("msgbatch_1"))] == ["ok", "ok"]

    @pytest.mark.parametrize("failure", [fails(529, "overloaded_error"), lambda _body: Reply(200, [b'{"custom_id": "a", "resu'], whole=False)], ids=["refused", "cut"])
    def test_results_that_break_off_are_read_again(self, monkeypatch, clock, failure):
        with MessagesServer() as server:
            server.instead["/results"] = [failure]
            provider = server.provider(monkeypatch)
            assert [one["result"] for one in run(provider.generate_message_batch(TWO))] == ["ok", "ok"]
        assert provider.total_batch_cost_usd == pytest.approx(2 * (10 * 2 + 5 * 10) / 1e6 / 2)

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

    @pytest.mark.parametrize("failure", [fails(529, "overloaded_error"), fails(503, "api_error"), fails(429, "rate_limit_error")], ids=["529", "503", "429"])
    def test_one_that_was_turned_away_is_asked_for_again(self, monkeypatch, clock, failure):
        with MessagesServer() as server:
            server.instead["/batches"] = [failure]
            assert len(run(server.provider(monkeypatch).generate_message_batch(TWO))) == 2
            assert (len(server.batches), len(clock.pauses)) == (1, 1)

    @pytest.mark.parametrize(
        "failure",
        [fails(500, "api_error"), fails(502, "api_error"), fails(504, "timeout_error"), lost],
        ids=["500", "502", "504", "a lost connection"],
    )
    def test_one_that_may_exist_is_not(self, monkeypatch, clock, failure):
        with MessagesServer() as server:
            server.instead["/batches"] = [failure]
            error = fails_with(LLMProviderError, server.provider(monkeypatch).generate_message_batch(TWO))
            assert len(server.asked) == 1
        assert "may have taken it" in str(error) and error.details["batch_ids"] == []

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

    def test_the_error_of_the_second_batch_names_the_first(self, monkeypatch, clock):
        with MessagesServer() as server:
            server.outcome = lambda _params: refused("`temperature` is deprecated for this model.")
            server.instead["/batches"] = [server.as_usual("/v1/messages/batches"), fails(400, "invalid_request_error")]
            error = fails_with(LLMProviderError, server.provider(monkeypatch, "claude-haiku-4-5").generate_message_batch(TWO))
        assert error.details["batch_ids"] == ["msgbatch_1"]

    def test_it_may_take_its_time(self, monkeypatch):
        """Thousands of requests are read before the API answers, and an answer that was not awaited leaves a batch that nobody knows of."""
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            monkeypatch.setattr(type(provider), "_request_timeout_seconds", 0.3)
            server.instead["/batches"] = [after(1.0, server.as_usual("/v1/messages/batches"))]
            assert len(run(provider.generate_message_batch(TWO))) == 2
            assert len(server.batches) == 1
