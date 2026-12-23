"""How ``GeminiProvider`` gets to the API: through an HTTP client of its own, whatever else is installed, and what it does when a call fails."""

from __future__ import annotations

import os
import ssl
from typing import Any

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm._client_errors import status_of
from pyutilz.llm._openai_compat_http import status_is_transient
from pyutilz.llm.exceptions import LLMProviderError, LLMSafetyBlockError
from tests.llm_server_support import Answer, Reply, ScriptedServer, VirtualTime, gemini_provider, run, without_proxies


def says_ok(_body: dict[str, Any]) -> Reply:
    """An ordinary answer."""
    candidate = {"index": 0, "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}
    return Reply(200, [jsonlib.dumps_bytes({"candidates": [candidate], "usageMetadata": usage})])


def refuses(status: int, name: str, *details: dict[str, Any], message: str = "not now") -> Answer:
    """An error of the API."""
    error = {"code": status, "message": message, "status": name, **({"details": list(details)} if details else {})}
    return lambda _body: Reply(status, [jsonlib.dumps_bytes({"error": error})])


def wait_for(delay: str) -> dict[str, Any]:
    """The part of an error in which Google says when the next request may come."""
    return {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}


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
    "aborted": (refuses(409, "ABORTED"), {"ClientError"}),
    "too slow": (refuses(408, "CANCELLED"), {"ClientError"}),
    "a page": (lambda _body: Reply(200, [b"<html>Sign in</html>"], "text/html"), {"LLMUnparseableResponseError"}),
    "half of the JSON": (lambda _body: Reply(200, [b'{"candidates": [']), {"LLMUnparseableResponseError"}),
    "an empty body": (lambda _body: Reply(200, [], headers={"content-length": "0"}), {"LLMUnparseableResponseError"}),
    "an empty object": (lambda _body: Reply(200, [b"{}"]), {"LLMUnparseableResponseError"}),
}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    """Lets the pauses before the next attempt pass at once. No request goes through a proxy of the machine."""
    without_proxies(monkeypatch)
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


@pytest.mark.parametrize(
    ("delays", "pauses"),
    [
        (["13s", "7.5s"], [13.0, 7.5]),
        (["0.5s", "soon"], [5.0, 5.0]),
        (["-3s", ""], [5.0, 5.0]),
    ],
    ids=["longer than the own pause", "shorter, and no number", "no time at all"],
)
def test_the_pause_that_google_asks_for_in_the_body_is_kept(monkeypatch, clock, delays, pauses):
    """There is no Retry-After beside it."""
    others = {"@type": "type.googleapis.com/google.rpc.Help", "links": []}
    with ScriptedServer(*(refuses(429, "RESOURCE_EXHAUSTED", others, wait_for(delay)) for delay in delays), says_ok) as server:
        assert run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100)) == "ok"
    assert clock.pauses == pauses


def test_a_pause_that_is_longer_than_a_call_may_take_ends_the_call(monkeypatch, clock):
    """It is what comes when the quota of the day is used up."""
    with ScriptedServer(refuses(429, "RESOURCE_EXHAUSTED", wait_for("18000s"))) as server:
        with pytest.raises(LLMProviderError, match="RESOURCE_EXHAUSTED"):
            run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100))
        assert (len(server.asked), clock.pauses) == (1, [])


def test_a_status_means_what_it_means_for_every_other_provider():
    """Only 429 and every 5xx used to be sent again, 501 among them."""
    errors = pytest.importorskip("google.genai").errors
    from pyutilz.llm.gemini_provider import _is_retryable_genai_error

    def error(status: int, message: str = "no") -> Exception:
        kind = errors.ServerError if status >= 500 else errors.ClientError
        made: Exception = kind(status, {"error": {"code": status, "message": message, "status": "X"}})
        return made

    assert {status: _is_retryable_genai_error(error(status)) for status in range(400, 600)} == {status: status_is_transient(status) for status in range(400, 600)}
    assert not _is_retryable_genai_error(error(429, "Quota exceeded for metric: x, limit: 0, model: y")), "a model that the plan does not have"


def test_a_prompt_that_is_blocked_is_not_an_empty_reply(monkeypatch):
    def blocks(_body: dict[str, Any]) -> Reply:
        return Reply(200, [jsonlib.dumps_bytes({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 10}})])

    with ScriptedServer(blocks) as server:
        with pytest.raises(LLMSafetyBlockError, match="SAFETY"):
            run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100))
        assert len(server.asked) == 1


@pytest.mark.parametrize(("vertex", "version"), [(False, "v1beta"), (True, "v1beta1")], ids=["Developer API", "Vertex"])
def test_the_version_of_the_api(monkeypatch, vertex, version):
    """The Developer API has no cached contents in v1, which the SDK asks for by itself from 3.0 on. Vertex has versions of its own."""
    for name in [name for name in os.environ if name.startswith("GOOGLE_")]:
        monkeypatch.delenv(name)
    with ScriptedServer(says_ok) as server:
        if vertex:
            monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
            monkeypatch.setenv("GOOGLE_VERTEX_BASE_URL", server.url)
        assert run(gemini_provider(monkeypatch, server.url).generate("q", max_tokens=100)) == "ok"
        (asked,) = server.asked
    assert asked.path.startswith(f"/{version}/") and asked.path.endswith(":generateContent")


def test_a_client_that_the_caller_has_assigned_can_be_closed(monkeypatch):
    """One that the provider makes also has an HTTP client from here, which the SDK does not close."""
    provider = gemini_provider(monkeypatch, "http://llm.example")
    own = provider.client.given_http_client
    run(provider._close())
    assert own.is_closed

    from google import genai

    closed: list[str] = []
    provider.client = genai.Client(api_key="test-key")  # pragma: allowlist secret
    monkeypatch.setattr(provider.client, "close", lambda: closed.append("sync"))
    run(provider._close())
    assert closed == ["sync"]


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
    assert f"(a redirect to {other.url}/elsewhere, which is not followed)" in str(caught.value)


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
