"""How the speech client sends a request, and what it says about attempts that may be on the bill although they brought no audio."""

from __future__ import annotations

from typing import Any, Iterator

import pytest

from pyutilz.llm import openrouter_speech as osp
from pyutilz.llm.openrouter_speech import OpenRouterSpeech, SpeechError, SpeechRequest

httpx = pytest.importorskip("httpx")

KEY = "test-key"  # pragma: allowlist secret
MODEL = "elevenlabs/eleven-flash-v2.5"
PRICE = 0.00002  # USD per character
AUDIO = b"ID3" + b"\x01" * 100
MPEG = {"content-type": "audio/mpeg"}
GOOD = (200, AUDIO, MPEG)
WORD = "привет"
COST = len(WORD) * PRICE


@pytest.fixture(autouse=True)
def _fresh_catalogue() -> Iterator[None]:
    osp.reset_speech_catalogue_cache()
    yield
    osp.reset_speech_catalogue_cache()


class Vendor:
    """Lists one model with a price, and gives the next of ``replies`` to each request for speech: status, body and headers, or an error that it raises."""

    def __init__(self, *replies: Any) -> None:
        self._replies = list(replies)
        self.asked: list[Any] = []

    def __call__(self, request: Any) -> Any:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL, "pricing": {"prompt": str(PRICE)}}]})
        self.asked.append(request)
        current = self._replies.pop(0)
        if isinstance(current, BaseException):
            raise current
        status, body, headers = current
        return httpx.Response(status, content=body, headers=headers)

    def client(self, **options: Any) -> OpenRouterSpeech:
        """The speech client that talks to this vendor through an HTTP client of the caller's."""
        options.setdefault("sleep", lambda _seconds: None)
        return OpenRouterSpeech(KEY, client=httpx.Client(transport=httpx.MockTransport(self)), **options)


def _breaks_off() -> Iterator[bytes]:
    """A body whose connection is lost in the middle."""
    yield AUDIO[:20]
    raise httpx.RemoteProtocolError("peer closed connection without sending complete message body (incomplete chunked read)")


def _request() -> SpeechRequest:
    return SpeechRequest(text=WORD, model=MODEL, voice="matilda")


def test_the_key_goes_with_a_client_of_the_caller_too():
    vendor = Vendor(GOOD, GOOD)
    client = vendor.client()
    assert [client.synthesize(_request()).audio, client.synthesize(_request()).audio] == [AUDIO, AUDIO]
    assert [request.headers["authorization"] for request in vendor.asked] == [f"Bearer {KEY}"] * 2


def test_the_client_of_the_caller_keeps_its_own_headers():
    vendor = Vendor(GOOD)
    theirs = httpx.Client(transport=httpx.MockTransport(vendor), headers={"X-Title": "My App", "Authorization": "Bearer of-another-service"})
    OpenRouterSpeech(KEY, client=theirs).synthesize(_request())
    assert vendor.asked[0].headers["x-title"] == "My App"
    assert vendor.asked[0].headers["authorization"] == f"Bearer {KEY}"
    assert theirs.headers["authorization"] == "Bearer of-another-service"
    assert not theirs.is_closed


@pytest.mark.parametrize(
    ("lost", "attempts"),
    [
        (httpx.ReadTimeout("no answer"), 1),
        (httpx.WriteTimeout("the upload stopped"), 1),
        (httpx.ReadError("reset"), 1),
        ((200, _breaks_off, MPEG), 1),
        ((200, b"", MPEG), 1),
        ((200, b'{"error": {"message": "upstream failed"}}', {"content-type": "application/json"}), 1),
        (httpx.ConnectError("refused"), 0),
        (httpx.ConnectTimeout("nobody there"), 0),
        (httpx.PoolTimeout("no free connection"), 0),
        ((429, b"slow down", {}), 0),
        ((500, b"oops", {}), 0),
        ((524, b"a timeout behind the gateway", {}), 0),
    ],
    ids=[
        "read timeout", "write timeout", "read error", "cut in the middle", "empty", "an error with status 200",
        "refused", "connect timeout", "no free connection", "429", "500", "524",
    ],
)  # fmt: skip
def test_an_attempt_whose_answer_was_lost_may_be_on_the_bill(lost, attempts):
    """The vendor charges for the characters that it has read out, whether or not anybody got to hear them. An error that it tells of is free."""
    reply = (lost[0], lost[1]() if callable(lost[1]) else lost[1], lost[2]) if isinstance(lost, tuple) else lost
    vendor = Vendor(reply, GOOD)
    client = vendor.client()
    result = client.synthesize(_request())
    seen = client.accounting.snapshot()
    assert len(vendor.asked) == 2
    assert result.cost_usd == pytest.approx(COST), "the result has the price of one synthesis"
    assert (seen["cost_usd"], seen["chars"]) == (pytest.approx(COST), len(WORD))
    assert (seen["possibly_billed_attempts"], seen["possibly_billed_chars"]) == (attempts, attempts * len(WORD))
    assert seen["possibly_billed_cost_usd"] == pytest.approx(attempts * COST)


def test_an_answer_that_is_too_large_may_be_on_the_bill_too():
    vendor = Vendor(GOOD)
    client = vendor.client(max_audio_bytes=50)
    with pytest.raises(SpeechError, match="larger than 50 bytes"):
        client.synthesize(_request())
    assert client.accounting.snapshot()["possibly_billed_attempts"] == 1


def test_every_lost_attempt_of_a_call_is_counted():
    vendor = Vendor((200, b"<html>busy</html>", {"content-type": "text/html"}), (200, _breaks_off(), MPEG), (503, b"away", {}), GOOD)
    client = vendor.client()
    client.synthesize(_request())
    seen = client.accounting.snapshot()
    assert (seen["possibly_billed_attempts"], seen["possibly_billed_chars"]) == (2, 2 * len(WORD))
    assert seen["possibly_billed_cost_usd"] == pytest.approx(2 * COST)
    assert seen["errors_by_kind"] == {"bad_body": 1, "transport": 1, "http_5xx": 1}


@pytest.mark.parametrize(
    "error",
    [httpx.UnsupportedProtocol("Request URL is missing an 'http://' or 'https://' protocol."), httpx.LocalProtocolError("Illegal header value b'key\\n'")],
    ids=["address", "header"],
)
def test_a_request_that_cannot_be_sent_is_not_tried_again(error):
    vendor = Vendor(error, GOOD)
    client = vendor.client(sleep=pytest.fail)
    with pytest.raises(SpeechError, match=type(error).__name__) as caught:
        client.synthesize(_request())
    assert not caught.value.retryable
    assert len(vendor.asked) == 1
    assert client.accounting.snapshot()["possibly_billed_attempts"] == 0


@pytest.mark.parametrize("status", [302, 308])
def test_a_redirect_names_its_goal_and_is_not_followed(status):
    vendor = Vendor((status, b"<html>Moved</html>", {"location": "https://elsewhere.example/speech"}))
    client = vendor.client(sleep=pytest.fail)
    with pytest.raises(SpeechError, match=r"a redirect to https://elsewhere\.example/speech, which is not followed") as caught:
        client.synthesize(_request())
    assert (caught.value.status, caught.value.retryable, caught.value.kind) == (status, False, "http_3xx")
    assert len(vendor.asked) == 1, "the text and the key stay here"


@pytest.mark.parametrize("status", [501, 505])
def test_what_the_server_cannot_do_is_not_asked_for_again(status):
    vendor = Vendor((status, b"no", {}))
    with pytest.raises(SpeechError, match=f"HTTP {status}"):
        vendor.client(sleep=pytest.fail).synthesize(_request())
    assert len(vendor.asked) == 1
