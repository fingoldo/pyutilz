"""What the decisions client makes of answers that are no good, of errors, and of attempts that may be on the bill all the same."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from pyutilz.llm.exceptions import LLMProviderError
from pyutilz.llm.openrouter_decisions import (
    ChoiceQuestion,
    DecisionResult,
    NoulQuestion,
    OpenRouterDecisionsClient,
    OpenRouterDecisionsError,
    Question,
    ScoreQuestion,
    parse_response,
)

httpx = pytest.importorskip("httpx")

SURE = NoulQuestion("Is it?", "yes", "no")
TEAM = ChoiceQuestion("Which team?", {"technical": "bugs", "billing": "charges"})
ANGER = ScoreQuestion("How upset?", ["calm", "annoyed", "furious"])
GOOD: dict[str, Any] = {
    "id": "gen-1",
    "model": "m",
    "answers": {"q": {"type": "noul", "noul": 0.9}},
    "usage": {"input_tokens": 3, "output_tokens": 1, "cost": 0.25},
}


class Server:
    """Gives the next of ``replies`` to each request, and the last one again and again. An error among them is raised."""

    def __init__(self, *replies: Any) -> None:
        self._replies = list(replies)
        self.asked: list[Any] = []

    def __call__(self, request: Any) -> Any:
        self.asked.append(request)
        current = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(current, BaseException):
            raise current
        status, body, headers = current if isinstance(current, tuple) else (200, current, {})
        return httpx.Response(status, headers=headers, **({"text": body} if isinstance(body, str) else {"json": body}))

    async def later(self, request: Any) -> Any:
        """The same for the async client."""
        return self(request)


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The pauses between the attempts, which nobody waits for."""
    found: list[float] = []

    async def pause(seconds: float) -> None:
        found.append(seconds)

    monkeypatch.setattr("time.sleep", found.append)
    monkeypatch.setattr("asyncio.sleep", pause)
    return found


def _client(server: Any, **options: Any) -> OpenRouterDecisionsClient:
    options.setdefault("retry_wait", lambda _state: 0.0)
    return OpenRouterDecisionsClient("key", transport=httpx.MockTransport(server), async_transport=httpx.MockTransport(server.later), **options)


def _asks(client: OpenRouterDecisionsClient, way: str, question: Question = SURE) -> DecisionResult:
    if way == "decide":
        return client.decide("state", {"q": question})
    return asyncio.run(client.adecide("state", {"q": question}))


WAYS = pytest.mark.parametrize("way", ["decide", "adecide"])


@WAYS
def test_the_documented_address_is_asked(way):
    """The one that this client began with, ``/api/alpha/decisions``, is to be left (https://openrouter.ai/docs/guides/features/decisions, 2026-12-24)."""
    server = Server(GOOD)
    assert _asks(_client(server), way).answers["q"].value is True
    assert str(server.asked[0].url) == "https://openrouter.ai/api/v1/decisions"


class TestAnAnswerThatDoesNotFitItsQuestion:
    @pytest.mark.parametrize(
        ("question", "answer", "why"),
        [
            (TEAM, {"type": "choice", "choice": "sales"}, "no such option: 'sales'"),
            (TEAM, {"type": "noul", "noul": 0.9}, "it is of type noul, and the question of type choice"),
            (SURE, {"type": "choice", "choice": "technical"}, "it is of type choice, and the question of type noul"),
            (ANGER, {"type": "score", "score": 3.0, "probabilities": {"3": 1.0}}, "no such level: 3 of 3"),
            (ANGER, {"type": "score", "score": -1.0}, "no such level: -1 of 3"),
            (ANGER, {"type": "score", "score": 7}, "no such level: 7 of 3"),
        ],
        ids=["label", "noul for choice", "choice for noul", "level by probability", "negative level", "level by mean"],
    )
    def test_counts_as_missing(self, caplog, question, answer, why):
        """It was given to the caller, who looked it up in a table of the labels that had been offered."""
        result = parse_response({"answers": {"q": answer}}, {"q": question})
        assert (result.missing, result.answers) == (["q"], {})
        assert f"the answer to 'q' does not fit the question and counts as missing: {why}" in caplog.text

    def test_because_the_provider_declined_is_missing_too(self, caplog):
        result = parse_response({"answers": {"q": {"type": "refusal"}}}, {"q": TEAM})
        assert result.missing == ["q"]
        assert "the provider declined question 'q'" in caplog.text

    @pytest.mark.parametrize("answers", [None, [], "x", {}, {"q": None}, {"q": "billing"}, {"q": []}, {"q": {}}], ids=repr)
    def test_because_there_is_none_is_missing_without_a_warning(self, caplog, answers):
        assert parse_response({"answers": answers}, {"q": TEAM}).missing == ["q"]
        assert caplog.records == []

    def test_does_not_touch_the_others(self):
        answers = {"team": {"type": "choice", "choice": "sales"}, "sure": {"type": "noul", "noul": 0.2}}
        result = parse_response({"answers": answers}, {"team": TEAM, "sure": SURE})
        assert (result.missing, result.answers["sure"].value) == (["team"], False)


@pytest.mark.parametrize(("mean", "level"), [(1.4, 1), (1.6, 2), (0.5, 0), (1.5, 2), (0.0, 0), (2.0, 2)])
def test_a_score_without_probabilities_is_its_mean_rounded(mean, level):
    """The most probable level, which the value is otherwise, is not known then."""
    answer = parse_response({"answers": {"q": {"type": "score", "score": mean}}}, {"q": ANGER}).answers["q"]
    assert (answer.value, answer.expected_score, answer.probabilities) == (level, mean, {})


def test_a_noul_answer_keeps_the_confidence_that_comes_with_it():
    answer = parse_response({"answers": {"q": {"type": "noul", "noul": 0.9, "confidence": 0.7}}}, {"q": SURE}).answers["q"]
    assert (answer.value, answer.confidence) == (True, 0.7)


@pytest.mark.parametrize("usage", [None, [], {}, {"input_tokens": "many", "output_tokens": None, "cost": "n/a"}, {"cost": "nan"}], ids=repr)
def test_a_usage_that_cannot_be_read_does_not_cost_the_answer(usage):
    client = _client(Server({**GOOD, "usage": usage}))
    result = client.decide("state", {"q": SURE})
    assert (result.answers["q"].value, result.cost_usd, result.input_tokens, result.output_tokens) == (True, None, 0, 0)
    assert (client.calls, client.unreported_cost_calls, client.total_cost_usd) == (1, 1, 0.0)


class TestAnAttemptWhoseAnswerIsLost:
    """It may be on the bill, which says nothing about it, and neither did the client."""

    @WAYS
    @pytest.mark.parametrize(
        ("lost", "counted"),
        [
            (httpx.ReadTimeout("slow"), 1),
            (httpx.WriteTimeout("slow"), 1),
            (httpx.ReadError("cut"), 1),
            (httpx.RemoteProtocolError("cut"), 1),
            ((200, "<html>Maintenance</html>", {}), 1),
            ((200, "", {}), 1),
            (httpx.ConnectError("refused"), 0),
            (httpx.PoolTimeout("busy"), 0),
            ((503, "away", {}), 0),
            ((429, "slow down", {}), 0),
        ],
        ids=["ReadTimeout", "WriteTimeout", "ReadError", "cut off", "a page", "nothing", "ConnectError", "PoolTimeout", "503", "429"],
    )
    def test_is_counted_and_made_again(self, pauses, way, lost, counted):
        server = Server(lost, GOOD)
        client = _client(server)
        assert _asks(client, way).answers["q"].value is True
        assert (len(server.asked), client.calls, client.total_cost_usd) == (2, 1, 0.25)
        assert client.possibly_billed_attempts == counted

    def test_because_the_caller_gave_up_is_counted(self):
        """The server does not hear of a cancelled task."""
        arrived: list[asyncio.Event] = []

        async def never(_request: Any) -> Any:
            arrived[0].set()
            await asyncio.Event().wait()  # never set: the call ends only by being stopped

        client = OpenRouterDecisionsClient("key", async_transport=httpx.MockTransport(never))

        async def gives_up() -> None:
            arrived.append(asyncio.Event())  # made here: before Python 3.10 it belongs to the loop that runs when it is made
            call = asyncio.ensure_future(client.adecide("state", {"q": SURE}))
            await arrived[0].wait()
            call.cancel()
            await call

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(gives_up())
        assert (client.possibly_billed_attempts, client.calls) == (1, 0)


class TestAnError:
    @WAYS
    @pytest.mark.parametrize(
        ("reply", "requests"),
        [
            ((429, "", {}), 3),
            ((425, "", {}), 3),
            ((520, "", {}), 3),
            ({"error": {"code": "rate_limit_exceeded", "message": "slow down"}}, 3),
            ({"error": {"code": 503, "message": "away"}}, 3),
            ({"error": {"code": "invalid_request", "message": "no"}}, 1),
            ({"error": {"code": 400, "message": "no"}}, 1),
            ((400, "", {}), 1),
            ((402, {"error": {"message": "no credits"}}, {}), 1),
            ((409, "", {}), 1),
            ((501, "", {}), 1),
        ],
        ids=["429", "425", "520", "words that pass", "code that passes", "words that stay", "code that stays", "400", "402", "409", "501"],
    )
    def test_is_asked_again_when_it_may_pass(self, pauses, way, reply, requests):
        server = Server(reply)
        with pytest.raises(OpenRouterDecisionsError):
            _asks(_client(server, max_attempts=3), way)
        assert len(server.asked) == requests

    @pytest.mark.parametrize(("asked_for", "pause"), [("7", 7.0), ("86400", 120.0), ("inf", 0.0), ("nan", 0.0), ("-5", 0.0)])
    def test_makes_no_pause_longer_than_two_minutes(self, pauses, asked_for, pause):
        """A client with a timeout of fifteen seconds slept for a day because of one header."""
        _client(Server((429, "", {"retry-after": asked_for}), GOOD)).decide("state", {"q": SURE})
        assert pauses == [pause]

    @WAYS
    def test_is_what_a_redirect_is(self, way):
        """Its page was read as an answer without answers. Nobody follows it: the key and the state would go along."""
        server = Server((302, {"answers": {}}, {"location": "https://login.example/"}))
        with pytest.raises(OpenRouterDecisionsError, match=r"a redirect to https://login\.example/, which is not followed") as caught:
            _asks(_client(server), way)
        assert (caught.value.status_code, len(server.asked)) == (302, 1)

    @WAYS
    def test_of_the_connection_is_one_of_the_provider(self, pauses, way):
        """``except LLMProviderError``, the documented catch-all, let it through."""
        with pytest.raises(LLMProviderError, match="no route") as caught:
            _asks(_client(Server(httpx.ConnectError("no route")), max_attempts=2), way)
        assert isinstance(caught.value, httpx.ConnectError)

    def test_that_stays_unreadable_says_what_came(self, pauses):
        with pytest.raises(OpenRouterDecisionsError, match="non-object response: <html>Maintenance") as caught:
            _client(Server((200, "<html>Maintenance</html>", {})), max_attempts=2).decide("state", {"q": SURE})
        assert caught.value.unreadable and caught.value.retryable
