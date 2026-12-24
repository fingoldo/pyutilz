"""What ``AnthropicProvider`` makes of the replies of the Messages API: the answer and its tokens, or an error, or another request."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from pyutilz.llm._client_errors import status_of
from pyutilz.llm._progress import track_stream_progress
from pyutilz.llm.anthropic_provider import AnthropicProvider
from pyutilz.llm.exceptions import (
    JSONParsingError,
    LLMProviderError,
    LLMRefusalError,
    LLMStreamInterruptedError,
    LLMTruncationError,
    LLMUnparseableResponseError,
)
from tests.anthropic_server_support import (
    KEY,
    MessagesServer,
    Reply,
    after,
    breaks_off,
    cannot_send,
    fails,
    message,
    says,
    stream_of,
    streams,
    thinking,
    told,
    writes,
)
from tests.llm_server_support import VirtualTime, run, without_proxies

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx")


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

    def test_the_limits_are_those_of_the_last_reply_also_when_it_was_a_refusal(self, monkeypatch):
        """Nobody asks for them more urgently than after a 429."""
        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 1)

        async def ask(provider: Any) -> list[str]:
            seen = []
            for _ in range(2):
                await told(provider)
                seen.append((await provider.check_account_limits())["requests_remaining"])
            return seen

        remaining = "anthropic-ratelimit-requests-remaining"
        with MessagesServer(fails(429, "rate_limit_error", headers={remaining: "0"}), says("ok", headers={remaining: "7"})) as server:
            assert run(ask(server.provider(monkeypatch))) == ["0", "7"]

    def test_the_last_event_does_not_wipe_out_what_the_first_one_counted(self, monkeypatch):
        events = stream_of(message("ok", usage={"input_tokens": 7, "cache_read_input_tokens": 40, "output_tokens": 5}))
        events[-2]["usage"].update(input_tokens=None, cache_read_input_tokens=None)
        with MessagesServer(streams(*events)) as server:
            text, about = run(told(server.provider(monkeypatch)))
        assert (text, about["usage"]["input_tokens"], about["usage"]["cache_read_input_tokens"], about["usage"]["output_tokens"]) == ("ok", 7, 40, 5)

    def test_a_stream_may_come_under_another_content_type(self, monkeypatch):
        with MessagesServer(streams(*stream_of(message("ok")), content_type="text/plain")) as server:
            assert run(server.provider(monkeypatch).generate("q")) == "ok"
            assert len(server.bodies) == 1

    def test_no_more_calls_are_on_their_way_than_allowed(self, monkeypatch):
        under_way: list[int] = []
        most: list[int] = []
        guard = threading.Lock()

        def answer(body: dict[str, Any]) -> Reply:
            with guard:
                under_way.append(1)
                most.append(len(under_way))
            time.sleep(0.05)  # wallclock-ok: keeps requests in flight together, the overlap is what is counted
            with guard:
                under_way.pop()
            return says("ok")(body)

        async def eight(provider: Any) -> None:
            await asyncio.gather(*(provider.generate("q") for _ in range(8)))

        with MessagesServer(answer) as server:
            run(eight(server.provider(monkeypatch, max_concurrent=2)))
        assert len(most) == 8 and max(most) <= 2

    def test_progress_is_counted_while_it_arrives(self, monkeypatch):
        with MessagesServer(says(thinking("let me see"), "the answer")) as server, track_stream_progress() as progress:
            run(server.provider(monkeypatch).generate("q"))
        assert (progress.reasoning_chars, progress.answer_tail) == (len("let me see"), "the answer")

    def test_it_may_take_longer_than_a_request_for_a_count(self, monkeypatch):
        """A timeout of the whole answer would cut every long one off, and each of the three attempts may be billed."""
        monkeypatch.setattr(AnthropicProvider, "_request_timeout_seconds", 0.3)  # before there is a provider, whose client gets it
        with MessagesServer(after(1.0, says("a long answer"))) as server:
            assert run(server.provider(monkeypatch).generate("q", max_tokens=1000)) == "a long answer"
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


#: A failure, and whether it may pass. The first seven come instead of an answer, the others in the middle of one.
FAILURES = {
    "overloaded": (fails(529, "overloaded_error"), True),
    "internal": (fails(500, "api_error"), True),
    "rate limit": (fails(429, "rate_limit_error"), True),
    "spent for this month": (fails(429, "rate_limit_error", code="enforced_spend_limit_reached"), False),
    "spent by contract": (fails(429, "rate_limit_error", code="contract_spend_limit_reached"), False),
    "malformed": (fails(400, "invalid_request_error"), False),
    "a wrong key": (fails(401, "authentication_error"), False),
    "overloaded after the beginning": (breaks_off("hello", error="overloaded_error"), True),
    "internal after the beginning": (breaks_off("hello", error="api_error"), True),
    "rate limit after the beginning": (breaks_off("hello", error="rate_limit_error"), True),
    "too late after the beginning": (breaks_off("hello", error="timeout_error"), True),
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


#: Errors as a gateway or a proxy in front of the API may write them.
FOREIGN_ERRORS = {
    "a text": {"error": "Bad gateway"},
    "a list": {"error": ["Bad gateway"]},
    "nothing": {"error": None},
    "no error at all": {"message": "Bad gateway"},
    "details as a text": {"type": "error", "error": {"type": "api_error", "message": "no", "details": "busy"}},
    "details as a list": {"type": "error", "error": {"type": "api_error", "message": "no", "details": [{"error_code": "busy"}]}},
}


class TestAnErrorOfAGateway:
    @pytest.mark.parametrize("body", list(FOREIGN_ERRORS.values()), ids=list(FOREIGN_ERRORS))
    def test_its_status_decides(self, monkeypatch, clock, body):
        async def twice(provider: Any) -> list[Any]:
            return [(await told(provider))[0] for _ in range(2)]

        with MessagesServer(writes(503, body), says("ok"), writes(401, body)) as server:
            first, second = run(twice(server.provider(monkeypatch)))
            assert len(server.bodies) == 3
        assert first == "ok"
        assert isinstance(second, LLMProviderError) and isinstance(second, anthropic.AuthenticationError)

    @pytest.mark.parametrize("error", ["busy", ["busy"], {"message": "busy"}, None], ids=["a text", "a list", "no type", "nothing"])
    def test_in_the_middle_of_a_stream_it_may_pass(self, monkeypatch, clock, error):
        with MessagesServer(streams({"type": "error", "error": error}), says("ok")) as server:
            assert run(told(server.provider(monkeypatch)))[0] == "ok"
            assert len(server.bodies) == 2


def garbled_after(events: list[dict[str, Any]]) -> Any:
    """A stream of ``events`` and then one that is no JSON."""

    def reply(body: dict[str, Any]) -> Reply:
        begun = streams(*events)(body)
        return begun._replace(pieces=[*begun.pieces, b'event: message_stop\ndata: {"type": "mess\n\n'])

    return reply


#: What can go wrong once the model has said why it stopped, which is what the last event but one does.
TOO_LATE_TO_MATTER = {
    "lost before the last event": breaks_off("hello there", events=7),
    "lost after the last event": breaks_off("hello there", events=8),
    "an error in the place of the last event": breaks_off("hello there", events=7, error="overloaded_error"),
    "an error after the last event": breaks_off("hello there", events=8, error="invalid_request_error"),
    "a last event that is no JSON": garbled_after(stream_of(message("hello there"))[:7]),
}


class TestAnAnswerThatIsThere:
    """It has been paid for, and the connection has nothing to add. The same question would buy another one."""

    @pytest.mark.parametrize("reply", list(TOO_LATE_TO_MATTER.values()), ids=list(TOO_LATE_TO_MATTER))
    def test_it_is_not_bought_again(self, monkeypatch, clock, reply):
        with MessagesServer(reply, says("another answer")) as server:
            provider = server.provider(monkeypatch)
            outcome, about = run(told(provider))
            assert len(server.bodies) == 1
        assert (outcome, about["finish_reason"], about["usage"]["output_tokens"]) == ("hello there", "end_turn", 5)
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["interrupted_calls"], cost["completion_tokens"]) == (1, 0, 5)

    def test_nobody_waits_for_the_end_of_a_connection_that_is_held_open(self, monkeypatch):
        """Only the limit for a silence would end that wait, after ten minutes."""
        with MessagesServer(streams(*stream_of(message("hello there")), held=True)) as server:
            assert run(server.provider(monkeypatch).generate("q")) == "hello there"
            assert server.hung_up.get(timeout=30), "the client has closed it, and not the server, which gives up after ten seconds"
            assert len(server.bodies) == 1


class TestAnAnswerThatBreaksOff:
    """What the API has read and written until then is paid for, whatever becomes of the call."""

    def test_it_is_a_call_in_the_costs_of_the_session(self, monkeypatch, clock):
        with MessagesServer(breaks_off("hello"), says("ok")) as server:
            provider = server.provider(monkeypatch)
            assert run(provider.generate("q")) == "ok"
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["interrupted_calls"], cost["prompt_tokens"], cost["completion_tokens"]) == (2, 1, 20, 1 + 5)
        assert cost["total_cost_usd"] == pytest.approx((20 * 2 + 6 * 10) / 1e6)

    def test_the_length_of_what_was_written_is_estimated(self, monkeypatch):
        """The API counts it with the last event only."""
        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 1)
        with MessagesServer(breaks_off(thinking("t" * 400), "x" * 800, events=10)) as server:
            provider = server.provider(monkeypatch)
            outcome, about = run(told(provider))
        assert outcome.partial_text == "x" * 400, "the first half of the text"
        assert (about["usage"]["output_tokens"], about["thinking_tokens"], about["thinking_tokens_estimated"]) == ((400 + 400) // 4, 100, True)
        assert provider.get_session_cost()["completion_tokens"] == 200

    @pytest.mark.parametrize("failure", [name for name in FAILURES if name.endswith("after the beginning") or name in ("a lost connection", "an end without a reason")])
    def test_the_error_has_its_text_and_the_session_its_cost(self, monkeypatch, clock, failure):
        with MessagesServer(FAILURES[failure][0]) as server:
            provider = server.provider(monkeypatch)
            outcome, about = run(told(provider))
            attempts = len(server.bodies)
        assert (outcome.partial_text, about["usage"]["input_tokens"]) == ("he", 10)
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["interrupted_calls"], cost["prompt_tokens"]) == (attempts, attempts, 10 * attempts)

    @pytest.mark.parametrize("failure", ["overloaded", "malformed", "no event at all", "an event that is no JSON"])
    def test_before_the_first_event_there_is_nothing_to_count(self, monkeypatch, clock, failure):
        with MessagesServer(FAILURES[failure][0]) as server:
            provider = server.provider(monkeypatch)
            run(told(provider))
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["interrupted_calls"], cost["total_cost_usd"]) == (0, 0, 0)

    def test_so_is_one_that_nobody_waits_for_any_more(self, monkeypatch):
        async def give_up(provider: Any) -> None:
            with track_stream_progress() as progress:
                call = asyncio.ensure_future(provider.generate("q"))
                while not progress.answer_tail and not call.done():
                    await asyncio.sleep(0.01)  # wallclock-ok: polls for a flag that another thread sets, under a bound
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call

        with MessagesServer(streams(*stream_of(message("hello"))[:4], held=True)) as server:
            provider = server.provider(monkeypatch)
            run(give_up(provider))
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["interrupted_calls"], cost["prompt_tokens"]) == (1, 1, 10)


class TestAReplyInOnePiece:
    """A gateway may not know ``stream``, and a proxy may answer in the place of the API."""

    def test_a_message_is_the_answer(self, monkeypatch, clock):
        with MessagesServer(writes(200, message(thinking(), "the whole ", "answer"))) as server, track_stream_progress() as progress:
            provider = server.provider(monkeypatch)
            outcome, about = run(told(provider))
            assert len(server.bodies) == 1
        assert (outcome, about["finish_reason"], about["usage"]["output_tokens"]) == ("the whole answer", "end_turn", 5)
        assert (provider.get_session_cost()["calls"], progress.answer_tail) == (1, "the whole answer")

    @pytest.mark.parametrize(
        ("reply", "words"),
        [
            (lambda _body: Reply(200, [b"<html>Sign in</html>"], "text/html; charset=utf-8"), "<html>Sign in"),
            (lambda _body: Reply(200, [], headers={"content-length": "0"}), "an empty body"),
            (writes(200, {"status": "ok"}), "JSON that is no message: it has the fields ['status']"),
            (writes(200, ["ok"]), "JSON of type list"),
        ],
        ids=["a page", "nothing", "another object", "a list"],
    )
    def test_anything_else_is_no_answer(self, monkeypatch, clock, reply, words):
        with MessagesServer(reply) as server:
            outcome, _about = run(told(server.provider(monkeypatch)))
            assert len(server.bodies) == 3, "the next attempt may reach the API"
        assert isinstance(outcome, LLMUnparseableResponseError) and words in str(outcome)

    @pytest.mark.parametrize(("kind", "attempts"), [("overloaded_error", 3), ("invalid_request_error", 1)])
    def test_an_error_stays_one_under_the_status_200(self, monkeypatch, clock, kind, attempts):
        with MessagesServer(fails(200, kind, "not now")) as server:
            outcome, _about = run(told(server.provider(monkeypatch)))
            assert len(server.bodies) == attempts
        assert isinstance(outcome, LLMProviderError) and isinstance(outcome, anthropic.APIStatusError)
        assert "an error in place of a message" in str(outcome) and "not now" in str(outcome)


@pytest.mark.parametrize("status", [302, 307, 308])
def test_a_redirect_is_named_and_not_followed(monkeypatch, clock, status):
    """The other server would get the prompt, and from the older releases of the SDK the key as well."""
    with MessagesServer() as other:

        def sends_on(_body: dict[str, Any]) -> Reply:
            return Reply(status, [], headers={"location": f"{other.url}/v1/messages"})

        with MessagesServer(sends_on) as server:
            outcome, _about = run(told(server.provider(monkeypatch)))
            assert (len(server.asked), len(other.asked)) == (1, 0)
    assert isinstance(outcome, LLMProviderError) and status_of(outcome) == status
    assert f"(a redirect to {other.url}/v1/messages, which is not followed)" in str(outcome)


@pytest.mark.parametrize("wish", ["false", "true"])
@pytest.mark.parametrize("status", [429, 529])
def test_a_server_that_asks_not_to_be_asked_again_is_not(monkeypatch, clock, status, wish):
    with MessagesServer(fails(status, "some_error", headers={"x-should-retry": wish}), says("ok")) as server:
        outcome, _about = run(told(server.provider(monkeypatch)))
        assert len(server.bodies) == (1 if wish == "false" else 2)
    assert isinstance(outcome, LLMProviderError) if wish == "false" else outcome == "ok"


@pytest.mark.parametrize(("name", "attempts"), [("ConnectTimeout", 6), ("PoolTimeout", 6), ("WriteTimeout", 6), ("ConnectError", 6), ("ReadTimeout", 3)])
def test_only_an_api_that_stays_silent_is_given_up_early(monkeypatch, clock, name, attempts):
    """The SDK has one error for all of its timeouts. Before the API has the request, nothing can have been billed, and the next attempt may get through."""
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 6)
    with MessagesServer() as server:
        provider = server.provider(monkeypatch)
        tried = cannot_send(provider, name)
        outcome, _about = run(told(provider))
    assert isinstance(outcome, LLMProviderError) and isinstance(outcome, anthropic.APIConnectionError)
    assert len(tried) == attempts


class TestARequestThatCannotGoOut:
    """It would fail in the same way for two hours."""

    @pytest.mark.parametrize("address", ["127.0.0.1:9/v1", "htp://127.0.0.1:9"])
    def test_for_its_address(self, monkeypatch, clock, address):
        without_proxies(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
        outcome, _about = run(told(AnthropicProvider(api_key=KEY)))
        assert isinstance(outcome, LLMProviderError) and isinstance(outcome, anthropic.APIConnectionError)
        assert clock.pauses == []

    def test_for_its_key(self, monkeypatch, clock):
        """The provider refuses such a key itself, but a caller can assign a client of the SDK."""
        with MessagesServer() as server:
            provider = server.provider(monkeypatch)
            provider.client = anthropic.AsyncAnthropic(api_key="first-half\nsecond-half", base_url=server.url, max_retries=0)  # pragma: allowlist secret
            outcome, _about = run(told(provider))
            assert server.asked == []
        assert isinstance(outcome, LLMProviderError) and isinstance(outcome, anthropic.APIConnectionError)
        assert clock.pauses == [] and "second-half" not in str(outcome)

    def test_for_a_key_that_the_sdk_itself_refuses(self, monkeypatch, clock):
        """From 2.0 on it looks at the headers before the HTTP client does. That error has no cause, which no other connection error lacks."""
        asked = []

        async def refuse(**_fields: Any) -> None:
            asked.append(1)
            raise anthropic.APIConnectionError(message="a line break in the header", request=httpx.Request("POST", "http://127.0.0.1:9/v1/messages"))

        provider = AnthropicProvider(api_key=KEY)
        provider.client = SimpleNamespace(messages=SimpleNamespace(create=refuse))
        outcome, _about = run(told(provider))
        assert isinstance(outcome, LLMProviderError) and isinstance(outcome, anthropic.APIConnectionError)
        assert asked == [1] and clock.pauses == []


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
