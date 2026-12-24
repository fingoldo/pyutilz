"""One table of server answers for every provider with the shared client, buffered and streamed: the same answer means the same in all of them."""

from __future__ import annotations

from typing import Any

import pytest

from pyutilz.llm.exceptions import LLMProviderError, LLMRefusalError, LLMSafetyBlockError, LLMStreamInterruptedError, LLMTruncationError
from tests.llm_server_support import COMPATIBLE_PROVIDERS, Server, VirtualTime, answer, ask, delta, make_provider, reply, run, streamed

httpx = pytest.importorskip("httpx")


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """No test here waits for real, not even when a call that must not be repeated is repeated."""
    return VirtualTime(monkeypatch)

USAGE_CHUNK = {"id": "gen-1", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
CALL = {"index": 0, "id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"a": "par'}}
SEPARATORS = "due: 1500\u2028EUR,\u2029payable\u0085now"

#: name -> (message, finish reason, the text, or the class of the error with the text that it still has)
ANSWERS: dict[str, tuple[dict[str, Any], str | None, Any]] = {
    "text": ({"content": "The whole answer."}, "stop", "The whole answer."),
    "unicode line separators": ({"content": SEPARATORS}, "stop", SEPARATORS),
    "text in parts": ({"content": [{"type": "text", "text": "in "}, {"type": "text", "text": "parts"}]}, "stop", "in parts"),
    "tool call": ({"content": None, "tool_calls": [CALL]}, "tool_calls", ""),
    "cut at max_tokens": ({"content": "The first ha"}, "length", (LLMTruncationError, "The first ha")),
    "cut inside a tool call": ({"content": None, "tool_calls": [CALL]}, "length", (LLMTruncationError, "")),
    "cut by the content filter": ({"content": "The comp"}, "content_filter", (LLMSafetyBlockError, "The comp")),
    "refusal in its own field": ({"content": None, "refusal": "I cannot help."}, "stop", (LLMRefusalError, "I cannot help.")),
    "broken off by the provider": ({"content": "The comp"}, "error", (LLMStreamInterruptedError, "The comp")),
    "server ran out of resources": ({"content": "The comp"}, "insufficient_system_resource", (LLMStreamInterruptedError, "The comp")),
    "nothing at all": ({"content": None}, "stop", (LLMProviderError, "")),
}


def _text_of(error: BaseException) -> str:
    """The part of the answer that an error carries: a refusal or a block calls it ``raw_text``, the others ``partial_text``."""
    return str(getattr(error, "raw_text", None) or getattr(error, "partial_text", None) or "")


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("name", list(ANSWERS))
@pytest.mark.parametrize("vendor", COMPATIBLE_PROVIDERS)
def test_an_answer_means_the_same_everywhere(monkeypatch, vendor, name, stream):
    message, finish_reason, expected = ANSWERS[name]
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 1)
    server = Server(streamed(delta(**message), delta(finish_reason), USAGE_CHUNK) if stream else answer(message, finish_reason))
    provider = server.serve(make_provider(monkeypatch, vendor))
    if isinstance(expected, str):
        assert run(ask(provider, stream)) == expected
    else:
        error_class, kept = expected
        with pytest.raises(LLMProviderError) as caught:
            run(ask(provider, stream))
        assert type(caught.value) is error_class
        assert _text_of(caught.value) == kept
    # A bad answer is paid for like a good one, and each only once.
    assert (provider.total_prompt_tokens, provider.total_completion_tokens, provider.get_session_cost()["calls"]) == (10, 5, 1)
    assert len(server.bodies) == 1


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_a_refused_schema_call_is_not_asked_again(monkeypatch, stream):
    message = {"content": None, "refusal": "I cannot help with that."}
    server = Server(streamed(delta(refusal="I cannot help "), delta("stop", refusal="with that.")) if stream else answer(message))
    provider = server.serve(make_provider(monkeypatch, "OpenAI"))
    with pytest.raises(LLMRefusalError, match="I cannot help with that") as caught:
        run(ask(provider, stream, json_schema={"name": "x", "schema": {"type": "object"}}))
    assert caught.value.raw_text == "I cannot help with that."
    assert len(server.bodies) == 1


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_with_several_answers_the_first_one_counts(monkeypatch, stream):
    if stream:
        first = [delta(content="The answer "), delta("stop", content="is yes.")]
        second = [delta(index=1, content="Sorry, "), delta(index=1, content="no."), delta("length", index=1)]
        server = Server(streamed(second[0], first[0], second[1], first[1], second[2]))
    else:
        choices = [
            {"index": 1, "message": {"content": "Sorry, no."}, "finish_reason": "length"},
            {"index": 0, "message": {"content": "The answer is yes."}, "finish_reason": "stop"},
        ]
        server = Server(reply(body={"choices": choices}))
    assert run(ask(server.serve(make_provider(monkeypatch, "OpenAI")), stream, extra_body={"n": 2})) == "The answer is yes."
    assert server.bodies[0]["n"] == 2


#: name -> (body of a reply with status 200, the status that it stands for, words of the server that must reach the caller)
ERRORS_IN_A_GOOD_REPLY: dict[str, tuple[dict[str, Any], int, str]] = {
    "code": ({"error": {"code": 429, "message": "slow down"}}, 429, "slow down"),
    "name of a code": ({"error": {"code": "server_error", "message": "upstream lost"}}, 502, "upstream lost"),
    "type": ({"error": {"type": "overloaded_error", "message": "busy"}}, 503, "busy"),
    "plain text": ({"error": "rate limited upstream, retry later"}, 429, "rate limited upstream"),
    "code beside a text": ({"error": "nobody is home", "code": 503}, 503, "nobody is home"),
    "answer of the upstream": ({"error": {"code": 502, "message": "Provider returned error", "metadata": {"raw": "out of memory"}}}, 502, "out of memory"),
    "own code of the vendor": ({"error": {"code": 1004, "message": "login fail"}}, 0, "login fail"),
    "permanent": ({"error": {"code": 400, "message": "shorten the prompt and try again"}}, 400, "shorten the prompt"),
    "text without a hint": ({"error": "no such thing"}, 0, "no such thing"),
}


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("name", list(ERRORS_IN_A_GOOD_REPLY))
def test_an_error_in_a_reply_with_status_200(monkeypatch, clock, name, stream):
    body, status, words = ERRORS_IN_A_GOOD_REPLY[name]
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
    server = Server(streamed(body) if stream else reply(body=body))
    with pytest.raises(LLMProviderError, match=words) as caught:
        run(ask(server.serve(make_provider(monkeypatch, "DeepSeek")), stream))
    passes = status in (429, 502, 503)
    assert len(server.bodies) == (3 if passes else 1)
    assert clock.pauses == ([5.0, 5.0] if passes else [])
    assert isinstance(caught.value, httpx.HTTPStatusError) is (status >= 400)
    if status:
        assert caught.value.response.status_code == status


def test_an_error_after_the_answer_began_keeps_what_had_arrived(monkeypatch):
    broken_off = {"id": "gen-1", "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}], "error": {"code": 502, "message": "lost"}}
    server = Server(streamed(delta(content="Half an "), broken_off))
    with pytest.raises(LLMStreamInterruptedError, match="lost") as caught:
        run(ask(server.serve(make_provider(monkeypatch, "OpenRouter")), True))
    assert caught.value.partial_text == "Half an "
    assert len(server.bodies) == 1, "an answer that has begun is never asked for again"


@pytest.mark.parametrize(("code", "passes"), [(400, False), (502, True)])
def test_an_error_inside_the_choice_says_why_the_answer_broke_off(monkeypatch, code, passes):
    """OpenRouter puts it there, beside the part of an answer that was not streamed. All that was read of it was the finish reason ``error``."""
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 1)
    error = {"code": code, "message": "the upstream has crashed", "metadata": {"error_type": "provider_error"}}
    choice = {"index": 0, "message": {"content": "The comp"}, "finish_reason": "error", "error": error}
    provider = Server(reply(body={"id": "gen-1", "choices": [choice], "usage": USAGE_CHUNK["usage"]})).serve(make_provider(monkeypatch, "OpenRouter"))
    with pytest.raises(LLMStreamInterruptedError, match="the upstream has crashed") as caught:
        run(ask(provider, False))
    assert (caught.value.partial_text, caught.value.code, caught.value.retryable) == ("The comp", code, passes)
    assert provider.total_completion_tokens == 5, "what was written is paid for"


#: Every status with its number of requests out of three. 402 has a test of its own.
PERMANENT = (302, 308, 400, 401, 403, 404, 405, 406, 410, 413, 414, 415, 422, 431, 451, 501, 505)
TRANSIENT = (408, 409, 425, 429, 500, 502, 503, 504, 520, 529)


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("vendor", COMPATIBLE_PROVIDERS)
def test_only_a_passing_failure_is_sent_again(monkeypatch, clock, vendor, stream):
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
    provider = make_provider(monkeypatch, vendor)
    seen = {}
    for status in (*PERMANENT, *TRANSIENT):
        clock.pauses.clear()
        server = Server(reply(status, {"error": {"message": f"reason {status}"}}))
        with pytest.raises(LLMProviderError, match=f"{status}.*reason {status}"):
            run(ask(server.serve(provider), stream))
        seen[status] = (len(server.bodies), list(clock.pauses))
    assert seen == {**{status: (1, []) for status in PERMANENT}, **{status: (3, [5.0, 5.0]) for status in TRANSIENT}}


def test_a_redirect_is_named(monkeypatch):
    server = Server(reply(302, text="", headers={"location": "https://login.example/"}))
    with pytest.raises(LLMProviderError, match=r"API error 302: a redirect to https://login\.example/"):
        run(ask(server.serve(make_provider(monkeypatch, "OpenAI")), False))


def test_a_refusal_with_a_plain_text_error_is_an_error_of_the_provider(monkeypatch):
    server = Server(reply(400, {"error": "bad request text"}))
    with pytest.raises(LLMProviderError, match="DeepSeek API error 400: bad request text") as caught:
        run(ask(server.serve(make_provider(monkeypatch, "DeepSeek")), False))
    assert caught.value.details == {"status_code": 400}


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_a_failing_call_ends_before_its_deadline(monkeypatch, clock, stream):
    began = clock.now
    monkeypatch.setattr("pyutilz.llm._retry.MAX_CALL_SECONDS", 600.0)
    server = Server(reply(503, {"error": {"message": "busy"}}))
    with pytest.raises(httpx.HTTPStatusError, match="busy"):
        run(ask(server.serve(make_provider(monkeypatch, "DeepSeek")), stream))
    assert clock.pauses == [5.0, 5.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
    assert clock.now - began < 600.0


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize(
    "header, pauses", [("40", [40.0, 40.0]), ("2", [5.0, 5.0]), ("86400", []), ("inf", [5.0, 5.0]), ("nan", [5.0, 5.0]), ("-3", [5.0, 5.0])]
)
def test_the_pause_that_a_server_asks_for_is_kept_inside_the_deadline(monkeypatch, clock, header, pauses, stream):
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
    server = Server(reply(429, {"error": {"message": "quota"}}, headers={"retry-after": header}))
    with pytest.raises(httpx.HTTPStatusError, match="quota"):
        run(ask(server.serve(make_provider(monkeypatch, "DeepSeek")), stream))
    assert clock.pauses == pauses


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize(("wish", "calls"), [("false", 1), ("False", 1), ("true", 3), ("maybe", 3)])
def test_a_server_that_asks_not_to_be_asked_again_is_not(monkeypatch, caplog, stream, wish, calls):
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
    server = Server(reply(503, {"error": {"message": "busy"}}, headers={"x-should-retry": wish}))
    with caplog.at_level("INFO", logger="pyutilz.llm._retry"), pytest.raises(httpx.HTTPStatusError, match="busy"):
        run(ask(server.serve(make_provider(monkeypatch, "OpenAI")), stream))
    assert len(server.bodies) == calls
    assert ("the server asks not to (x-should-retry: false)" in caplog.text) is (calls == 1)


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize(
    ("error", "words", "calls"),
    [
        ("UnsupportedProtocol", "Request URL is missing an 'http://' or 'https://' protocol.", 1),
        ("LocalProtocolError", "Illegal header value b'x'", 1),
        ("ConnectError", "refused", 3),
    ],
)
def test_a_request_that_can_never_go_out_is_not_tried_again(monkeypatch, stream, error, words, calls):
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
    server = Server(getattr(httpx, error)(words))
    with pytest.raises(LLMProviderError) as caught:
        run(ask(server.serve(make_provider(monkeypatch, "OpenAI")), stream))
    assert isinstance(caught.value, getattr(httpx, error))
    assert len(server.bodies) == calls


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_an_empty_account_has_a_grace_period(monkeypatch, clock, stream):
    began = clock.now
    server = Server(reply(402, {"error": {"message": "no credit"}}))
    with pytest.raises(httpx.HTTPStatusError, match="no credit"):
        run(ask(server.serve(make_provider(monkeypatch, "OpenRouter")), stream))
    assert 300.0 <= clock.now - began < 600.0


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_deepseek_waits_for_a_top_up_as_long_as_it_takes_when_asked_to(monkeypatch, clock, stream):
    began = clock.now
    empty = reply(402, {"error": {"message": "Insufficient Balance"}})
    good = streamed(delta("stop", content="paid")) if stream else answer({"content": "paid"})
    server = Server(*[empty] * 60, good)
    provider = server.serve(make_provider(monkeypatch, "DeepSeek", wait_on_insufficient_balance=True))
    assert run(ask(provider, stream)) == "paid"
    assert len(server.bodies) == 61
    assert clock.now - began > 7200.0

    server = Server(empty)
    with pytest.raises(LLMProviderError, match="insufficient balance"):
        run(ask(server.serve(make_provider(monkeypatch, "DeepSeek")), stream))
    assert len(server.bodies) == 1


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_three_read_timeouts_in_a_row_end_the_call(monkeypatch, stream):
    server = Server(httpx.ReadTimeout("silent route"))
    with pytest.raises(LLMProviderError, match="silent route") as caught:
        run(ask(server.serve(make_provider(monkeypatch, "OpenAI")), stream))
    assert isinstance(caught.value, httpx.ReadTimeout)
    assert len(server.bodies) == 3


def test_the_reason_of_the_server_is_in_every_warning_about_a_retry(monkeypatch, caplog):
    secret = "sk-abcdefghijklmnopqrstuvwxyz123456"  # pragma: allowlist secret
    server = Server(reply(503, {"error": {"message": f"maintenance until noon, key {secret}"}}), answer({"content": "ok"}))
    with caplog.at_level("WARNING"):
        assert run(ask(server.serve(make_provider(monkeypatch, "DeepSeek")), False)) == "ok"
    assert "DeepSeek API error 503: maintenance until noon" in caplog.text
    assert secret not in caplog.text


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_a_page_of_html_in_place_of_an_answer_is_asked_again(monkeypatch, stream):
    good = streamed(delta("stop", content="now")) if stream else answer({"content": "now"})
    server = Server(reply(text="<html>one moment</html>"), reply(text=""), good)
    assert run(ask(server.serve(make_provider(monkeypatch, "xAI")), stream)) == "now"
    assert len(server.bodies) == 3


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_an_answer_without_token_counts_is_counted_as_a_call_and_reported_once(monkeypatch, caplog, stream):
    from pyutilz.dev import logginglib

    logginglib.reset_log_throttles()
    good = streamed(delta("stop", content="ok")) if stream else answer({"content": "ok"}, usage=None)
    provider = Server(good).serve(make_provider(monkeypatch, "DeepSeek"))
    with caplog.at_level("WARNING", logger="pyutilz.llm.openai_compat"):
        assert [run(ask(provider, stream)), run(ask(provider, stream))] == ["ok", "ok"]
    cost = provider.get_session_cost()
    assert (cost["calls"], cost["calls_without_usage"], cost["prompt_tokens"]) == (2, 2, 0)
    assert caplog.text.count("answered without token counts") == 1


@pytest.mark.parametrize("cut", [False, True], ids=["empty", "empty and cut"])
def test_the_strict_schema_does_not_count_as_applied_after_the_answer_was_asked_for_without_it(monkeypatch, cut):
    empty = answer({"content": None}, "length" if cut else "stop")
    server = Server(empty, answer({"content": '{"color": "ultraviolet"}'}))
    provider = server.serve(make_provider(monkeypatch, "OpenAI"))
    schema = {"name": "x", "strict": True, "schema": {"type": "object"}}

    async def call() -> tuple[str, bool, bool]:
        text = await provider.generate("q", json_schema=schema)
        return text, provider.last_json_schema_applied, provider.last_json_mode_fallback

    assert run(call()) == ('{"color": "ultraviolet"}', False, True)
    assert ["response_format" in body for body in server.bodies] == [True, False]


def test_a_schema_that_a_model_cannot_hold_to_becomes_plain_json(monkeypatch, caplog):
    server = Server(answer({"content": "{}"}))
    provider = server.serve(make_provider(monkeypatch, "DeepSeek"))
    monkeypatch.setattr(type(provider), "supports_json_schema", lambda self: False)
    monkeypatch.setattr(type(provider), "supports_json_mode", lambda self: True)
    with caplog.at_level("WARNING"):
        run(ask(provider, False, json_schema={"name": "x", "schema": {"type": "object"}}))
    assert server.bodies[0]["response_format"] == {"type": "json_object"}
    monkeypatch.setattr(type(provider), "supports_json_mode", lambda self: False)
    run(ask(provider, False, json_schema={"name": "x", "schema": {"type": "object"}}))
    assert "response_format" not in server.bodies[1]


def test_without_httpx_the_error_names_the_extra(monkeypatch):
    monkeypatch.setattr("pyutilz.llm.openai_compat.httpx", None)
    with pytest.raises(ImportError, match=r'DeepSeek needs httpx: pip install "pyutilz\[llm\]"'):
        make_provider(monkeypatch, "DeepSeek")


def test_the_tables_know_every_provider_with_the_shared_client():
    import importlib

    from pyutilz.llm import factory
    from pyutilz.llm.openai_compat import OpenAICompatibleProvider

    places = [(path, name) for path, name, _key in factory._PROVIDER_MODULES.values() if path != "pyutilz.llm.claude_code_provider"]
    classes = [getattr(importlib.import_module(path), name) for path, name in places]
    shared = {cls._provider_name for cls in classes if issubclass(cls, OpenAICompatibleProvider)}
    assert shared == set(COMPATIBLE_PROVIDERS)
