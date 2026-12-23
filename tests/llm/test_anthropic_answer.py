"""What ``AnthropicProvider`` makes of the replies of the Messages API: the answer and its tokens, or an error, or another request."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from pyutilz.llm._progress import track_stream_progress
from pyutilz.llm.exceptions import JSONParsingError, LLMProviderError, LLMRefusalError, LLMStreamInterruptedError, LLMTruncationError
from tests.anthropic_server_support import MessagesServer, Reply, after, breaks_off, fails, message, says, stream_of, thinking, told
from tests.llm_server_support import VirtualTime, run

anthropic = pytest.importorskip("anthropic")


@pytest.fixture(autouse=True)
def three_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A defect that lets a call fail again and again shows after seconds. The policy would go on for two hours."""
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """Lets the pauses before a second attempt pass at once."""
    return VirtualTime(monkeypatch)


class TestAnAnswer:
    def test_its_text_is_that_of_every_block_and_its_tokens_are_told(self, monkeypatch):
        usage = {
            "input_tokens": 7,
            "cache_creation_input_tokens": 500,
            "cache_creation": {"ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 300},
            "cache_read_input_tokens": 40,
            "output_tokens": 900,
            "output_tokens_details": {"thinking_tokens": 850},
        }
        with MessagesServer(says(thinking(), "first half, ", thinking("hm"), "second half", usage=usage)) as server:
            provider = server.provider(monkeypatch)
            text, about = run(told(provider))
        assert text == "first half, second half"
        assert about["usage"] == {"input_tokens": 7, "output_tokens": 900, "reasoning_tokens": 850, "cache_creation_input_tokens": 500, "cache_read_input_tokens": 40}
        assert (about["thinking_tokens"], about["thinking_tokens_estimated"], about["finish_reason"]) == (850, False, "end_turn")
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["prompt_tokens"], cost["completion_tokens"], cost["thinking_tokens"]) == (1, 7, 900, 850)
        assert (cost["cache_creation_input_tokens"], cost["cache_creation_1h_input_tokens"], cost["cache_read_input_tokens"]) == (500, 300, 40)

    @pytest.mark.parametrize(("thoughts", "tokens"), [(["x" * 400], 100), ([""], 1), ([], 0)], ids=["a summary", "nothing to read", "none"])
    def test_the_thinking_is_estimated_where_the_api_does_not_count_it(self, monkeypatch, thoughts, tokens):
        """The setting that the caller asked for once stood in the place of the count."""
        with MessagesServer(says(*map(thinking, thoughts), "ok")) as server:
            _text, about = run(told(server.provider(monkeypatch), thinking="high", max_tokens=20_000))
        assert (about["thinking_tokens"], about["thinking_tokens_estimated"]) == (tokens, tokens > 0)
        assert about["usage"]["reasoning_tokens"] == tokens and type(about["usage"]["reasoning_tokens"]) is int

    def test_a_block_of_a_kind_that_nobody_knows_yet_is_passed_over(self, monkeypatch):
        with MessagesServer(says({"type": "gesture", "gesture": "a nod"}, "ok")) as server:
            text, about = run(told(server.provider(monkeypatch)))
        assert (text, about["usage"]["output_tokens"]) == ("ok", 5)

    def test_a_call_that_fails_does_not_show_what_the_one_before_it_used(self, monkeypatch):
        async def twice(provider: Any) -> list[dict[str, Any]]:
            return [(await told(provider))[1] for _ in range(2)]

        used = {"input_tokens": 7, "cache_read_input_tokens": 8000, "output_tokens": 3}
        with MessagesServer(says("ok", usage=used), fails(400, "invalid_request_error")) as server:
            first, second = run(twice(server.provider(monkeypatch)))
        assert (first["usage"]["cache_read_input_tokens"], first["finish_reason"]) == (8000, "end_turn")
        assert (set(second["usage"].values()), second["finish_reason"], second["cache_read_input_tokens"]) == ({0}, None, 0)

    def test_the_limits_of_the_account_come_with_the_headers(self, monkeypatch):
        headers = {"anthropic-ratelimit-requests-limit": "50", "anthropic-organization-id": "org-1"}

        async def ask(provider: Any) -> Any:
            await provider.generate("q")
            return await provider.check_account_limits()

        with MessagesServer(says("ok", headers=headers)) as server:
            limits = run(ask(server.provider(monkeypatch)))
        assert (limits["requests_limit"], limits["organization_id"]) == ("50", "org-1")

    def test_progress_is_counted_while_it_arrives(self, monkeypatch):
        with MessagesServer(says(thinking("let me see"), "the answer")) as server, track_stream_progress() as progress:
            run(server.provider(monkeypatch).generate("q"))
        assert (progress.reasoning_chars, progress.answer_tail) == (len("let me see"), "the answer")

    def test_it_may_take_longer_than_a_request_for_a_count(self, monkeypatch):
        """A timeout of the whole answer would cut every long one off, and each of the three attempts may be billed."""
        with MessagesServer(after(1.0, says("a long answer"))) as server:
            provider = server.provider(monkeypatch)
            monkeypatch.setattr(type(provider), "_request_timeout_seconds", 0.3)
            assert run(provider.generate("q", max_tokens=1000)) == "a long answer"
            assert len(server.bodies) == 1

    def test_silence_ends_it_after_ten_minutes(self, monkeypatch):
        seen: list[dict[str, float]] = []

        async def ask(provider: Any) -> None:
            async def note(request: Any) -> None:
                seen.append(request.extensions["timeout"])

            provider.client._client.event_hooks = {"request": [note], "response": []}
            await provider.generate("q")

        with MessagesServer() as server:
            run(ask(server.provider(monkeypatch)))
        assert (seen[0]["read"], seen[0]["connect"]) == (600.0, 10.0)


ENDINGS = {
    "cut off": (says("half a sen", stop_reason="max_tokens"), LLMTruncationError, "max_tokens"),
    "the window is full": (says("half a sen", stop_reason="model_context_window_exceeded"), LLMTruncationError, "model_context_window_exceeded"),
    "declined": (says("I cannot", stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"}), LLMRefusalError, "cyber"),
    "not the schema": (says('{"a": ', stop_reason="schema_enforcement_failed"), JSONParsingError, "schema"),
    "thinking alone": (says(thinking()), LLMProviderError, "no text"),
    "an empty text": (says(""), LLMProviderError, "no text"),
}


@pytest.mark.parametrize(("reply", "error", "words"), list(ENDINGS.values()), ids=list(ENDINGS))
def test_a_message_that_is_no_answer_is_an_error_and_has_its_price(monkeypatch, clock, reply, error, words):
    with MessagesServer(reply) as server:
        provider = server.provider(monkeypatch)
        outcome, about = run(told(provider))
        assert isinstance(outcome, error), repr(outcome)
        assert words in str(outcome)
        assert len(server.bodies) == 1, "the model has spoken: the same question is not asked again unasked"
    assert about["usage"]["output_tokens"] == 5
    assert provider.get_session_cost()["calls"] == 1


def test_what_was_written_before_the_end_is_kept_in_the_error(monkeypatch):
    details = {"type": "refusal", "category": "cyber"}
    replies = [says("half a sen", stop_reason="max_tokens"), says("I cannot", stop_reason="refusal", stop_details=details)]

    async def ask(provider: Any) -> list[Any]:
        return [await told(provider) for _ in range(2)]

    with MessagesServer(*replies) as server:
        (truncated, _), (refused, about) = run(ask(server.provider(monkeypatch)))
    assert (truncated.partial_text, truncated.finish_reason) == ("half a sen", "max_tokens")
    assert (refused.raw_text, refused.details["stop_details"], about["stop_details"]) == ("I cannot", details, details)


#: A failure, and whether it may pass. The first six come instead of an answer, the others in the middle of one.
FAILURES = {
    "overloaded": (fails(529, "overloaded_error"), True),
    "internal": (fails(500, "api_error"), True),
    "rate limit": (fails(429, "rate_limit_error"), True),
    "spent for this month": (fails(429, "rate_limit_error", code="enforced_spend_limit_reached"), False),
    "malformed": (fails(400, "invalid_request_error"), False),
    "a wrong key": (fails(401, "authentication_error"), False),
    "overloaded after the beginning": (breaks_off("hello", error="overloaded_error"), True),
    "internal after the beginning": (breaks_off("hello", error="api_error"), True),
    "malformed after the beginning": (breaks_off("hello", error="invalid_request_error"), False),
    "a lost connection": (breaks_off("hello"), True),
    "an end without a reason": (breaks_off("hello", whole=True), True),
    "no event at all": (breaks_off("hello", events=0, whole=True), True),
    "an event that is no JSON": (lambda _body: Reply(200, [b'event: message_start\ndata: {"type": "mess\n\n'], "text/event-stream"), True),
}


@pytest.mark.parametrize(("failure", "passes"), list(FAILURES.values()), ids=list(FAILURES))
def test_a_failure_that_may_pass_is_followed_by_another_attempt(monkeypatch, clock, failure, passes):
    with MessagesServer(failure, says("ok")) as server:
        outcome, _about = run(told(server.provider(monkeypatch)))
        assert len(server.bodies) == (2 if passes else 1)
    if passes:
        assert outcome == "ok"
    else:
        assert isinstance(outcome, LLMProviderError) and isinstance(outcome, anthropic.APIStatusError)


@pytest.mark.parametrize("failure", [name for name, (_failure, passes) in FAILURES.items() if passes])
def test_a_failure_that_does_not_pass_is_an_error_of_the_provider(monkeypatch, clock, failure):
    with MessagesServer(FAILURES[failure][0]) as server:
        outcome, _about = run(told(server.provider(monkeypatch)))
        assert len(server.bodies) == 3
    assert isinstance(outcome, LLMProviderError), repr(outcome)
    if failure.startswith("an end"):
        assert isinstance(outcome, LLMStreamInterruptedError) and outcome.partial_text == "he", "what has arrived is there, but not as an answer"


def test_the_pause_is_the_one_that_the_api_asks_for(monkeypatch, clock):
    with MessagesServer(fails(429, "rate_limit_error", headers={"retry-after": "77"}), says("ok")) as server:
        run(server.provider(monkeypatch).generate("q"))
    assert clock.pauses == [77.0]


def test_many_calls_at_once_keep_their_answers_apart(monkeypatch):
    async def ask(provider: Any) -> list[Any]:
        return await asyncio.gather(*(told(provider, str(number)) for number in range(5)))

    def echo(body: dict[str, Any]) -> Reply:
        number = body["messages"][0]["content"]
        return says(f"answer {number}", usage={"input_tokens": int(number), "output_tokens": 1})(body)

    with MessagesServer(echo) as server:
        outcomes = run(ask(server.provider(monkeypatch)))
    assert [(text, about["usage"]["input_tokens"]) for text, about in outcomes] == [(f"answer {number}", number) for number in range(5)]


class TestThePriceOfALongPrompt:
    """Haiku 5.5 costs $0.10 / $0.50 per million tokens, and five times as much when the whole prompt has more than 100,000."""

    MODEL = "claude-haiku-5-5"

    def _spent(self, monkeypatch: pytest.MonkeyPatch, *usages: dict[str, int]) -> dict[str, Any]:
        async def ask(provider: Any) -> None:
            for _ in usages:
                await provider.generate("q")

        with MessagesServer(*(says("ok", usage=usage) for usage in usages)) as server:
            provider = server.provider(monkeypatch, self.MODEL)
            run(ask(provider))
        cost: dict[str, Any] = provider.get_session_cost()
        return cost

    def test_it_applies_to_the_request_and_not_to_the_sum_of_the_session(self, monkeypatch):
        cost = self._spent(monkeypatch, *[{"input_tokens": 100_000, "output_tokens": 0}] * 2)
        assert cost["total_cost_usd"] == pytest.approx(0.02)
        assert (cost["long_context_calls"], cost["long_context_surcharge_usd"]) == (0, 0)

    def test_the_cached_part_of_the_prompt_counts_and_all_tokens_get_dearer(self, monkeypatch):
        usage = {"input_tokens": 1_000, "cache_creation_input_tokens": 50_000, "cache_read_input_tokens": 50_000, "output_tokens": 2_000}
        cost = self._spent(monkeypatch, usage)
        assert cost["total_cost_usd"] == pytest.approx((1_000 * 0.5 + 50_000 * 0.625 + 50_000 * 0.05 + 2_000 * 2.5) / 1e6)
        assert cost["long_context_calls"] == 1

    @pytest.mark.parametrize(("prompt", "dollars"), [(100_000, 0.01 + 0.0005), (100_001, 5 * (0.0100001 + 0.0005))])
    def test_the_estimate_knows_it(self, monkeypatch, prompt, dollars):
        with MessagesServer() as server:
            assert server.provider(monkeypatch, self.MODEL).estimate_cost(prompt, 1_000) == pytest.approx(dollars)


def test_the_server_of_these_tests_streams_like_the_api():
    """The first event has the counts of the prompt, the last ones the reason and the counts of the answer."""
    events = stream_of(message("ab", stop_reason="refusal", stop_details={"category": "cyber"}))
    assert [event["type"] for event in events] == [
        "message_start", "content_block_start", "ping", "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop",
    ]  # fmt: skip
    assert events[0]["message"]["stop_reason"] is None
    assert events[-2]["delta"]["stop_details"] == {"category": "cyber"}
