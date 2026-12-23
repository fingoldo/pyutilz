"""An error that leaves a provider is an LLMProviderError and still the error that the HTTP client or the SDK of the vendor raised."""

from __future__ import annotations

import asyncio
import pickle
import sys
import types
from typing import Any, Callable

import pytest

from pyutilz.llm._client_errors import as_provider_error, is_transport_error, raise_provider_error
from pyutilz.llm.exceptions import LLMProviderError, LLMTruncationError

httpx = pytest.importorskip("httpx")

REQUEST = httpx.Request("POST", "https://llm.example/v1/messages")


def _anthropic_overloaded() -> Exception:
    anthropic = pytest.importorskip("anthropic")
    error: Exception = anthropic.InternalServerError("overloaded", response=httpx.Response(529, request=REQUEST), body={"type": "error"})
    return error


def _anthropic_connection() -> Exception:
    error: Exception = pytest.importorskip("anthropic").APIConnectionError(request=REQUEST)
    return error


def _google_unavailable() -> Exception:
    errors = pytest.importorskip("google.genai").errors
    error: Exception = errors.ServerError(503, {"error": {"code": 503, "message": "try later", "status": "UNAVAILABLE"}})
    return error


def _with_an_object_in_details() -> Exception:
    """The newer releases of the SDK of Anthropic keep an object of their own there, or None."""
    error = _anthropic_overloaded()
    error.__dict__.update(details=types.SimpleNamespace(error_code="busy"), message=None)
    return error


#: name -> (builds the error, the status of the reply behind it)
CLIENT_ERRORS: dict[str, tuple[Callable[[], Exception], int | None]] = {
    "httpx status": (lambda: httpx.HTTPStatusError("X API error 503: busy", request=REQUEST, response=httpx.Response(503, request=REQUEST, text="busy")), 503),
    "httpx read timeout": (lambda: httpx.ReadTimeout("slow", request=REQUEST), None),
    "httpx connect": (lambda: httpx.ConnectError("refused"), None),
    "refused by the system": (lambda: ConnectionRefusedError(10061, "refused"), None),
    "timeout": (lambda: TimeoutError("late"), None),
    "timeout of asyncio": (lambda: asyncio.TimeoutError(), None),
    "anthropic status": (_anthropic_overloaded, 529),
    "anthropic status with details": (_with_an_object_in_details, 529),
    "anthropic connection": (_anthropic_connection, None),
    "google status": (_google_unavailable, 503),
}


@pytest.mark.parametrize("name", list(CLIENT_ERRORS))
def test_a_client_error_is_both(name):
    build, status = CLIENT_ERRORS[name]
    original = build()
    error: Any = as_provider_error(original)
    assert isinstance(error, LLMProviderError)
    assert isinstance(error, type(original))
    assert (type(error).__name__, str(error)) == (type(original).__name__, str(original))
    assert error.original is original
    shared = {key: value for key, value in original.__dict__.items() if key not in ("details", "message")}
    assert {key: error.__dict__[key] for key in shared} == shared
    assert getattr(error, "errno", None) == getattr(original, "errno", None)
    assert isinstance(error.message, str) and error.message in str(original)
    assert error.details.get("status_code") == status
    assert set(error.details) <= {"status_code", "error"}, "Google has the body of the reply there"


@pytest.mark.parametrize("name", list(CLIENT_ERRORS))
def test_the_error_gets_through_a_process_pool(name):
    error: Any = as_provider_error(CLIENT_ERRORS[name][0]())
    error.details["batch_ids"] = ["b1"]
    back = pickle.loads(pickle.dumps(error))  # nosec B301 - made here
    assert type(back) is type(error)
    assert (str(back), back.args, back.details) == (str(error), error.args, error.details)


@pytest.mark.parametrize(
    "error", [ValueError("x"), KeyError("k"), LLMProviderError("y"), LLMTruncationError("cut", partial_text="a")], ids=lambda e: type(e).__name__
)
def test_other_errors_stay_what_they_are(error):
    assert as_provider_error(error) is error


def test_the_error_keeps_its_cause_and_the_place_where_it_was_raised():
    def connect() -> None:
        try:
            raise OSError("no route")
        except OSError as low:
            raise httpx.ConnectError("refused", request=REQUEST) from low

    def call() -> None:
        try:
            connect()
        except httpx.HTTPError as exc:
            raise_provider_error(exc)

    with pytest.raises(LLMProviderError, match="refused") as caught:
        call()
    assert isinstance(caught.value.__cause__, OSError)
    assert "connect" in [entry.name for entry in caught.traceback]


@pytest.mark.parametrize(
    ("client", "name", "passes"),
    [
        ("httpx", "ConnectError", True),
        ("httpx", "ReadTimeout", True),
        ("httpx", "RemoteProtocolError", True),
        ("httpx", "UnsupportedProtocol", False),
        ("httpx", "InvalidURL", False),
        ("httpx2", "ConnectError", True),
        ("httpx2", "RemoteProtocolError", True),
        ("httpx2", "UnsupportedProtocol", False),
    ],
)
def test_a_connection_that_failed_is_known_whichever_client_had_it(client, name, passes):
    error = getattr(pytest.importorskip(client), name)("no")
    assert is_transport_error(error) is passes
    assert isinstance(as_provider_error(error), LLMProviderError)


def test_a_client_that_is_being_imported_is_no_obstacle(monkeypatch):
    """Another thread may be at it. The error at hand comes from a client that is there already."""
    monkeypatch.setitem(sys.modules, "httpx2", types.ModuleType("httpx2"))
    assert is_transport_error(httpx.ConnectError("refused"))
    assert not is_transport_error(ValueError("x"))


def test_the_class_is_made_once():
    first, second = (type(as_provider_error(httpx.ReadTimeout(text))) for text in ("a", "b"))
    assert first is second
