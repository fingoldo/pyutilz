"""How a streamed answer is cut out of the bytes that arrive, and which streams are no whole answer."""

from __future__ import annotations

from typing import Any

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm._openai_compat_stream import EventStream
from pyutilz.llm.exceptions import LLMProviderError, LLMStreamInterruptedError, LLMUnparseableResponseError
from tests.llm_server_support import USAGE, Server, VirtualTime, answer, ask, delta, events, make_provider, reply, run, streamed

httpx = pytest.importorskip("httpx")


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """No test here waits for real, not even when a call that must not be repeated is repeated."""
    return VirtualTime(monkeypatch)

TEXT = 'Amount due: 1500\u2028EUR,\u2029payable\u0085now, "ten\nlines" \U0001f600.'


def _fed(pieces: list[str]) -> tuple[list[dict[str, Any]], EventStream]:
    stream = EventStream()
    found = [chunk for piece in [*pieces, "\n"] for chunk in stream.feed(piece)]
    return found, stream


class TestEventStream:
    @pytest.mark.parametrize("end", ["\n", "\r\n", "\r", "\n\n", "\r\n\r\n"], ids=["LF", "CRLF", "CR", "LF twice", "CRLF twice"])
    @pytest.mark.parametrize("size", [1, 2, 7, 10_000])
    def test_the_chunks_do_not_depend_on_how_the_body_is_cut(self, end, size):
        chunks = [{"n": 1, "text": TEXT}, {"n": 2, "text": "\u2028"}, {"n": 3}]
        body = events(*chunks, end=end)
        found, stream = _fed([body[i : i + size] for i in range(0, len(body), size)])
        assert found == chunks
        assert (stream.done, stream.chunks, stream.broken, stream.foreign_text) == (True, 3, None, "")

    def test_the_last_line_may_lack_its_end(self):
        found, stream = _fed(['data: {"n": 1}\n', 'data: {"n"', ": 2}"])
        assert found == [{"n": 1}, {"n": 2}]
        assert stream.done is False

    def test_nothing_after_the_closing_mark_is_read(self):
        found, stream = _fed(['data: {"n": 1}\ndata: [DONE]\ndata: {"n": 2}\n', 'data: {"n": 3}\n'])
        assert found == [{"n": 1}]
        assert stream.done is True

    def test_a_byte_order_mark_does_not_hide_the_first_chunk(self):
        assert _fed(['\ufeffdata: {"n": 1}\n'])[0] == [{"n": 1}]

    def test_comments_and_other_fields_are_no_foreign_text(self):
        found, stream = _fed([': OPENROUTER PROCESSING\n\nevent: message\nid: 7\nretry: 10\ndata: {"n": 1}\n\nevent: ping\ndata:\n\n'])
        assert found == [{"n": 1}]
        assert (stream.foreign_text, stream.broken) == ("", None)

    @pytest.mark.parametrize("line", ['{"text": "cut of', '["a list"]', '"a text"', "7"])
    def test_a_data_line_that_is_no_object_is_remembered(self, line):
        found, stream = _fed([f'data: {{"n": 1}}\ndata: {line}\ndata: {{"n": 2}}\n'])
        assert found == [{"n": 1}, {"n": 2}]
        assert stream.broken == line

    def test_what_came_in_place_of_a_stream_is_kept(self):
        found, stream = _fed(["<html>\n<body>one ", "moment</body>\n"])
        assert found == []
        assert stream.foreign_text == "<html>\n<body>one moment</body>"


def _serve(monkeypatch: pytest.MonkeyPatch, *replies: Any, vendor: str = "DeepSeek") -> tuple[Any, Server]:
    server = Server(*replies)
    return server.serve(make_provider(monkeypatch, vendor)), server


@pytest.mark.parametrize("ascii_only", [False, True], ids=["raw characters", "escaped characters"])
def test_the_text_of_the_answer_survives_the_way_through_the_client(monkeypatch, ascii_only):
    """Raw bytes: a fake with ready-made lines would hide it. httpx cuts lines at U+2028 as well, and half of a data line is no JSON."""
    import json

    data = b"".join(b"data: " + json.dumps(delta(content=part), ensure_ascii=ascii_only).encode("utf-8") + b"\n\n" for part in ("Look: ", TEXT))
    data += b"data: " + jsonlib.dumps_bytes(delta("stop")) + b"\n\ndata: [DONE]\n\n"
    provider, _server = _serve(monkeypatch, reply(pieces=[data[i : i + 11] for i in range(0, len(data), 11)]))
    assert run(ask(provider, True)) == "Look: " + TEXT


class TestStreamsThatAreNoWholeAnswer:
    def test_a_stream_that_closes_in_the_middle_is_an_error(self, monkeypatch):
        provider, server = _serve(monkeypatch, streamed(delta(content="half of the"), done=False))
        with pytest.raises(LLMStreamInterruptedError, match="closed the stream in the middle") as caught:
            run(ask(provider, True))
        assert caught.value.partial_text == "half of the"
        assert len(server.bodies) == 1

    @pytest.mark.parametrize("chunk, done", [(delta("stop", content="all"), False), (delta(content="all"), True)], ids=["finish reason only", "[DONE] only"])
    def test_one_of_the_two_marks_of_the_end_is_enough(self, monkeypatch, chunk, done):
        provider, _server = _serve(monkeypatch, streamed(chunk, done=done))
        assert run(ask(provider, True)) == "all"

    def test_a_chunk_that_is_no_json_is_an_error_at_the_end(self, monkeypatch):
        provider, _server = _serve(monkeypatch, streamed(delta(content="a "), '{"choices": [{"delta": {"content": "NOT ', delta("stop", content="safe")))
        got: list[str] = []

        async def read() -> None:
            async for piece in provider.generate_stream("q"):
                got.append(piece)

        with pytest.raises(LLMStreamInterruptedError, match=r"a piece of the answer is missing.*NOT") as caught:
            run(read())
        assert got == ["a ", "safe"], "what did arrive is handed out"
        assert caught.value.partial_text == "a safe"

    def test_a_stream_without_any_text_is_an_error(self, monkeypatch):
        provider, _server = _serve(monkeypatch, streamed(delta("stop")))
        with pytest.raises(LLMProviderError, match="returned an empty completion"):
            run(ask(provider, True))

    def test_a_server_that_does_not_stream_is_understood(self, monkeypatch):
        """The answer is paid for: it is handed out in one piece, and counted once."""
        provider, server = _serve(monkeypatch, answer({"content": "the whole\nanswer"}))
        assert run(ask(provider, True)) == "the whole\nanswer"
        assert (provider.total_prompt_tokens, provider.total_completion_tokens) == (USAGE["prompt_tokens"], USAGE["completion_tokens"])
        assert len(server.bodies) == 1

    def test_a_page_of_html_ends_the_call_with_its_beginning(self, monkeypatch):
        monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 2)
        provider, server = _serve(monkeypatch, reply(text="<html>\n<title>Sign in</title>"))
        with pytest.raises(LLMUnparseableResponseError, match="Sign in"):
            run(ask(provider, True))
        assert len(server.bodies) == 2


class TestWhatAFailedStreamHasCost:
    @pytest.mark.parametrize("where", ["with the error", "before the error"])
    def test_its_tokens_are_in_the_totals(self, monkeypatch, where):
        usage = {"prompt_tokens": 1000, "completion_tokens": 7}
        error = {"error": {"code": 400, "message": "lost"}}
        chunks = [{**error, "usage": usage}] if where == "with the error" else [{"choices": [], "usage": usage}, error]
        provider, _server = _serve(monkeypatch, streamed(delta(content="a"), *chunks))
        records = []

        async def call() -> None:
            try:
                await ask(provider, True)
            finally:
                records.extend(provider.last_aborted_stream_attempts)

        with pytest.raises(LLMProviderError, match="lost"):
            run(call())
        assert (provider.total_prompt_tokens, provider.total_completion_tokens) == (1000, 7)
        assert [(record["generated_chunks"], record["usage_recorded"]) for record in records] == [(1, True)]

    def test_a_growing_count_is_taken_once(self, monkeypatch):
        """Some servers send the count so far with every chunk."""
        chunks = [{**delta(content="a"), "usage": {"prompt_tokens": 10, "completion_tokens": n}} for n in (1, 2, 3)]
        provider, _server = _serve(monkeypatch, streamed(*chunks, delta("stop")))
        assert run(ask(provider, True)) == "aaa"
        cost = provider.get_session_cost()
        assert (cost["calls"], cost["prompt_tokens"], cost["completion_tokens"], cost["calls_without_usage"]) == (1, 10, 3, 0)

    def test_an_attempt_that_never_began_costs_nothing(self, monkeypatch):
        provider, _server = _serve(monkeypatch, reply(503, {"error": "busy"}), streamed(delta("stop", content="ok"), {"choices": [], "usage": USAGE}))
        assert run(ask(provider, True)) == "ok"
        assert (provider.get_session_cost()["calls"], provider.total_prompt_tokens) == (1, 10)


def test_a_consumer_that_stops_reading_closes_the_connection(monkeypatch):
    closed = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            for n in range(100):
                yield events(delta(content=str(n)), done=False).encode()

        async def aclose(self) -> None:
            closed.append(True)

    provider, _server = _serve(monkeypatch, lambda: httpx.Response(200, stream=Body()))

    async def first() -> str:
        stream = provider.generate_stream("q")
        piece = await stream.__anext__()
        await stream.aclose()
        return str(piece)

    assert run(first()) == "0"
    assert closed == [True]
