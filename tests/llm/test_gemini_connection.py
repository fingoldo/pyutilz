"""How ``GeminiProvider`` gets to the API: through an HTTP client of its own, whatever else is installed, and what it does when a call fails."""

from __future__ import annotations

import ssl
from typing import Any

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm._client_errors import status_of
from pyutilz.llm.exceptions import LLMProviderError
from tests.llm_server_support import Answer, Reply, ScriptedServer, VirtualTime, gemini_provider, run


def says_ok(_body: dict[str, Any]) -> Reply:
    """An ordinary answer."""
    candidate = {"index": 0, "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}
    return Reply(200, [jsonlib.dumps_bytes({"candidates": [candidate], "usageMetadata": usage})])


def refuses(status: int, name: str) -> Answer:
    """An error of the API."""
    return lambda _body: Reply(status, [jsonlib.dumps_bytes({"error": {"code": status, "message": "not now", "status": name}})])


def closes(_body: dict[str, Any]) -> Reply:
    """A connection that ends before the reply."""
    return Reply(0, [])


def breaks_off(_body: dict[str, Any]) -> Reply:
    """A connection that ends in the middle of the reply."""
    return Reply(200, [b'{"candidates": ['], whole=False)


#: What passes, and the errors that are left of it when it does not.
FAILURES = {
    "closes": (closes, {"RemoteProtocolError", "ReadError"}),
    "breaks off": (breaks_off, {"RemoteProtocolError"}),
    "unavailable": (refuses(503, "UNAVAILABLE"), {"ServerError"}),
    "rate limit": (refuses(429, "RESOURCE_EXHAUSTED"), {"ClientError"}),
}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """Lets the pauses before the next attempt pass at once."""
    return VirtualTime(monkeypatch)


@pytest.mark.parametrize("failure", [failure for failure, _errors in FAILURES.values()], ids=list(FAILURES))
def test_the_call_is_repeated(monkeypatch, failure):
    with ScriptedServer(failure, says_ok) as server:
        assert run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100)) == "ok"
        assert len(server.asked) == 2


@pytest.mark.parametrize(("failure", "errors"), list(FAILURES.values()), ids=list(FAILURES))
def test_a_failure_that_stays_is_an_error_of_the_provider(monkeypatch, failure, errors):
    """And only the provider repeats a call: the SDK does it too when it talks through aiohttp."""
    monkeypatch.setattr("pyutilz.llm._retry.MAX_RETRY_ATTEMPTS", 3)
    with ScriptedServer(failure) as server:
        with pytest.raises(LLMProviderError) as caught:
            run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100))
        assert len(server.asked) == 3
    assert type(caught.value).__name__ in errors


@pytest.mark.parametrize(("status", "name"), [(400, "INVALID_ARGUMENT"), (403, "PERMISSION_DENIED"), (404, "NOT_FOUND")])
def test_a_refusal_is_not_repeated(monkeypatch, status, name):
    with ScriptedServer(refuses(status, name)) as server:
        with pytest.raises(LLMProviderError, match=name) as caught:
            run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100))
        assert len(server.asked) == 1
    assert (type(caught.value).__name__, status_of(caught.value)) == ("ClientError", status)


def test_the_key_does_not_follow_a_redirect(monkeypatch):
    with ScriptedServer(says_ok) as other:

        def sends_on(_body: dict[str, Any]) -> Reply:
            return Reply(307, [], headers={"location": f"{other.url}/elsewhere"})

        with ScriptedServer(sends_on) as server:
            with pytest.raises(LLMProviderError) as caught:
                run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100))
            assert "x-goog-api-key" in server.asked[0].headers
        assert (len(server.asked), len(other.asked)) == (1, 0)
    assert status_of(caught.value) == 307


def test_the_sdk_reads_no_certificates_of_its_own(monkeypatch):
    """That is most of the time that making a client takes, and every event loop makes one."""
    provider = gemini_provider(monkeypatch, "http://llm.example")
    reads = []
    real = ssl.SSLContext.load_verify_locations

    def counting(self: ssl.SSLContext, *args: Any, **kwargs: Any) -> None:
        reads.append(args or kwargs)
        real(self, *args, **kwargs)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", counting)
    assert provider._new_client() is not provider.client
    assert reads == []
