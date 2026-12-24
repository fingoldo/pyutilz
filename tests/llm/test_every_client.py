"""The rules that every client of a vendor keeps: what is asked for again, what is not, how long that lasts, and what becomes of an answer that is no good."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm import openrouter_speech
from pyutilz.llm.exceptions import LLMProviderError, LLMRefusalError, LLMTruncationError, LLMUnparseableResponseError
from tests.anthropic_server_support import breaks_off, says
from tests.llm_clients_support import ATTEMPTS, WAYS, prepared
from tests.llm_server_support import USAGE, Answer, Reply, ScriptedServer, VirtualTime, delta, events

pytest.importorskip("httpx")

#: The same request gets the same answer again.
PERMANENT = (302, 308, 400, 401, 403, 404, 405, 406, 410, 413, 414, 415, 422, 431, 451, 501, 505)
#: The next one may get another.
TRANSIENT = (408, 409, 425, 429, 500, 502, 503, 504, 520, 529)
#: The account is empty. Most clients give somebody a few minutes to add credits.
NO_CREDIT = 402

_ONCE = (1, 0)
_AT_ONCE = "a decision is wanted within seconds; a conflict there means an Idempotency-Key that was used before"
_PAID_TWICE = "the vendor may have made the batch, and a second one with the same requests is paid for too"
#: Where a status that mostly passes ends the call all the same, and why.
ENDS_THE_CALL: dict[str, tuple[set[int], str]] = {
    "DeepSeek, buffered": ({NO_CREDIT}, "a job that nobody watches would hang until somebody tops the account up"),
    "DeepSeek, streamed": ({NO_CREDIT}, "the same"),
    "decisions": ({NO_CREDIT, 409}, _AT_ONCE),
    "decisions, async": ({NO_CREDIT, 409}, _AT_ONCE),
    "speech": ({NO_CREDIT, 409}, "a run over many texts ends with an empty account"),
    "Claude, a new batch": ({500, 502, 504, 520}, _PAID_TWICE),
    "OpenRouter, a new batch": ({NO_CREDIT, *TRANSIENT}, f"{_PAID_TWICE}; the state file lets the next run find it"),
    "OpenRouter, waiting for a batch": ({NO_CREDIT}, "the batch has ended, and costs more than the balance"),
}
#: Where a status that mostly stays is asked for again: the numbers of requests and pauses, and why.
ONE_MORE: dict[tuple[str, int], tuple[tuple[int, int], str]] = {
    ("OpenRouter, waiting for a batch", 404): ((2, 1), "a server may not know the new batch yet"),
}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    return prepared(monkeypatch)


def _refuses(status: int, **headers: str) -> Answer:
    """An error in a form that every vendor uses parts of."""
    error = {"type": "some_error", "code": status, "status": "SOME", "message": f"reason {status}"}
    return lambda _body: Reply(status, [jsonlib.dumps_bytes({"type": "error", "error": error})], headers=headers)


@pytest.mark.parametrize("name", WAYS)
def test_only_a_failure_that_passes_is_asked_for_again(monkeypatch, clock, name):
    """And there is no pause after the last attempt. What differs is declared above, with the reason."""
    expected = {**dict.fromkeys(PERMANENT, _ONCE), **dict.fromkeys((*TRANSIENT, NO_CREDIT), (ATTEMPTS, ATTEMPTS - 1))}
    expected.update(dict.fromkeys(ENDS_THE_CALL.get(name, (set(), ""))[0], _ONCE))
    expected.update({status: counts for (way, status), (counts, _why) in ONE_MORE.items() if way == name})
    seen, unexplained = {}, {}
    with ScriptedServer(_refuses(500)) as server:
        call = WAYS[name].opens(monkeypatch, server.url, clock)
        for status in expected:
            server.begin_anew(_refuses(status, **({"location": "https://elsewhere.example/"} if status < 400 else {})))
            clock.pauses.clear()
            with pytest.raises(LLMProviderError) as caught:
                call()
            seen[status] = (len(server.asked), len(clock.pauses))
            if str(status) not in str(caught.value) or ("https://elsewhere.example/" if status < 400 else f"reason {status}") not in str(caught.value):
                unexplained[status] = str(caught.value)
    assert seen == expected
    assert unexplained == {}, "the error names the status and the reason, or where a redirect leads"


@pytest.mark.parametrize("name", [name for name in WAYS if 503 not in ENDS_THE_CALL.get(name, (set(), ""))[0]])
def test_a_failure_that_has_passed_costs_one_more_request(monkeypatch, clock, name):
    with ScriptedServer(_refuses(500)) as server:
        call = WAYS[name].opens(monkeypatch, server.url, clock)
        good = WAYS[name].good(server.url)
        server.begin_anew(*good)
        whole = call()
        requests, pauses = len(server.asked), len(clock.pauses)
        clock.pauses.clear()
        openrouter_speech.reset_speech_catalogue_cache()  # the speech client keeps the catalogue that the first call fetched
        server.begin_anew(_refuses(503), *WAYS[name].good(server.url))
        after_a_failure = call()
        assert (requests, len(server.asked)) == (len(good), len(good) + 1)
        assert (pauses, len(clock.pauses)) == (0, 1)
    assert type(after_a_failure) is type(whole)
    if isinstance(whole, (str, list, dict)):
        assert after_a_failure == whole


@pytest.mark.parametrize("name", WAYS)
def test_nobody_sleeps_for_a_day(monkeypatch, clock, name):
    """A ``Retry-After`` is a request, and a call has an end that its caller was told: two hours in the shared policy."""
    with ScriptedServer(_refuses(429, **{"retry-after": "86400"})) as server:
        call = WAYS[name].opens(monkeypatch, server.url, clock)
        with pytest.raises(LLMProviderError):
            call()
        assert 1 <= len(server.asked) <= ATTEMPTS
    assert sum(clock.pauses) <= 7200


class Ending(NamedTuple):
    """What a call that ended this way becomes, and the replies that say so in the forms of the vendors: a chat, a stream of it, a search, Claude and Gemini."""

    error: type[LLMProviderError]
    #: The attribute of the error with the text that had been written, and that text.
    partial: tuple[str, str] | None
    chat: Answer
    stream: Answer
    search: Answer
    claude: Answer
    gemini: Answer


def _chat(finish_reason: str | None, **message: Any) -> Answer:
    choice = {"index": 0, "message": message, "finish_reason": finish_reason}
    return lambda _body: Reply(200, [jsonlib.dumps_bytes({"id": "gen-1", "choices": [choice], "usage": USAGE})])


def _stream(*chunks: Any, done: bool = True) -> Answer:
    return lambda _body: Reply(200, [events(*chunks, done=done).encode()], "text/event-stream")


def _search(status: str, text: str = "", kind: str = "output_text", **fields: Any) -> Answer:
    part = {"type": kind, "text" if kind == "output_text" else "refusal": text}
    output = [{"type": "message", "content": [part]}] if text else []
    return lambda _body: Reply(200, [jsonlib.dumps_bytes({"status": status, "output": output, "usage": {"input_tokens": 1, "output_tokens": 1}, **fields})])


def _gemini(finish_reason: str, text: str = "", **fields: Any) -> Answer:
    candidate = {"index": 0, "finishReason": finish_reason, **({"content": {"role": "model", "parts": [{"text": text}]}} if text else {})}
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}
    return lambda _body: Reply(200, [jsonlib.dumps_bytes({"candidates": [candidate], "usageMetadata": usage, **fields})])


def _a_page(_body: dict[str, Any]) -> Reply:
    return Reply(200, [b"<html>Sign in</html>"], "text/html")


def _half(_body: dict[str, Any]) -> Reply:
    return Reply(200, [b'{"id": "gen-1", "choi'])


def _nothing(_body: dict[str, Any]) -> Reply:
    return Reply(200, [], headers={"content-length": "0"})


HALF = "half a sen"
ENDINGS: dict[str, Ending] = {
    "at the limit of tokens": Ending(
        LLMTruncationError,
        ("partial_text", HALF),
        _chat("length", content=HALF),
        _stream(delta(content=HALF), delta("length")),
        _search("incomplete", HALF, incomplete_details={"reason": "max_output_tokens"}),
        says(HALF, stop_reason="max_tokens"),
        _gemini("MAX_TOKENS", HALF),
    ),
    "by a filter": Ending(
        LLMRefusalError,
        ("raw_text", HALF),
        _chat("content_filter", content=HALF),
        _stream(delta(content=HALF), delta("content_filter")),
        _search("incomplete", HALF, incomplete_details={"reason": "content_filter"}),
        says(HALF, stop_reason="refusal"),
        _gemini("SAFETY", HALF),
    ),
    "with a refusal": Ending(
        LLMRefusalError,
        None,
        _chat("stop", content=None, refusal="I cannot help with that"),
        _stream(delta(refusal="I cannot help with that"), delta("stop")),
        _search("completed", "I cannot help with that", kind="refusal"),
        says(stop_reason="refusal"),
        lambda _body: Reply(200, [jsonlib.dumps_bytes({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 10}})]),
    ),
    "without a word": Ending(
        LLMProviderError,
        None,
        _chat("stop", content=""),
        _stream(delta("stop")),
        _search("completed"),
        says(),
        _gemini("STOP"),
    ),
    "in the middle": Ending(
        LLMProviderError,
        None,
        _chat("error", content=HALF),
        _stream(delta(content=HALF), done=False),
        _search("failed", HALF, error={"code": "server_error", "message": "upstream lost"}),
        breaks_off(HALF, "and more"),
        _half,
    ),
    "as a page": Ending(LLMProviderError, None, *([_a_page] * 5)),
    "as half of the JSON": Ending(LLMProviderError, None, *([_half] * 5)),
    "as nothing at all": Ending(LLMProviderError, None, *([_nothing] * 5)),
}
#: Who answers in which form. A batch and the clients that give no text have forms of their own.
FORMS: dict[str, Callable[[Ending], Answer]] = {
    **{name: (lambda ending: ending.chat) for name in WAYS if name.endswith(", buffered")},
    **{name: (lambda ending: ending.stream) for name in WAYS if name.endswith(", streamed")},
    "xAI, live search": lambda ending: ending.search,
    "Claude": lambda ending: ending.claude,
    "Gemini": lambda ending: ending.gemini,
}


@pytest.mark.parametrize("ending", ENDINGS.values(), ids=list(ENDINGS))
@pytest.mark.parametrize("name", FORMS)
def test_an_answer_that_ended_badly_is_the_same_error_everywhere(monkeypatch, clock, name, ending):  # audit-exempt: nondiscriminating_test -- the outcomes differ by parameter
    """It never comes back as an answer. Who catches the class of the error need not know the vendor."""
    with ScriptedServer(FORMS[name](ending)) as server:
        call = WAYS[name].opens(monkeypatch, server.url, clock)
        with pytest.raises(ending.error) as caught:
            call()
    if ending.partial is not None:
        attribute, text = ending.partial
        assert getattr(caught.value, attribute) == text


@pytest.mark.parametrize("reply", [_a_page, _half, _nothing], ids=["a page", "half of the JSON", "nothing"])
@pytest.mark.parametrize("name", [name for name in FORMS if not name.endswith(", streamed") and name != "Claude"])
def test_a_reply_that_is_no_json_is_asked_for_again(monkeypatch, clock, name, reply):
    """It comes from something between us and the vendor, which has mostly gone by the next attempt."""
    with ScriptedServer(reply) as server:
        call = WAYS[name].opens(monkeypatch, server.url, clock)
        with pytest.raises(LLMUnparseableResponseError):
            call()
        assert len(server.asked) == ATTEMPTS


def test_every_exception_from_the_rule_names_a_way_that_exists():
    assert set(ENDS_THE_CALL) <= set(WAYS)
    assert {name for name, _status in ONE_MORE} <= set(WAYS)
    assert set(FORMS) == {name for name in WAYS if "batch" not in name and "decisions" not in name and name != "speech"}
