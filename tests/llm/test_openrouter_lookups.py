"""The lookups around a paid run (prices, balance, who served a request) promise never to raise, whatever the environment says about proxies and certificates."""

from __future__ import annotations

import logging
from typing import Any, Callable

import pytest

httpx = pytest.importorskip("httpx")

from pyutilz.llm import openrouter_speech as speech
from pyutilz.llm.generation_metadata import fetch_generation_metadata

KEY = "test-key"  # pragma: allowlist secret

_LOOKUPS: dict[str, Callable[..., Any]] = {
    "speech catalogue": lambda client=None: speech._fetch_speech_catalogue(client),
    "credits": lambda client=None: speech.fetch_credits(KEY, client),
    "generation provider": lambda client=None: speech.fetch_generation_provider("gen-1", KEY, client),
    "generation metadata": lambda client=None: fetch_generation_metadata("gen-1", KEY, client),
}
#: Settings with which httpx cannot make a client at all.
_ENVIRONMENTS = {
    "unknown proxy scheme": ("HTTPS_PROXY", "foo://proxy.example:1"),
    "no such certificate file": ("SSL_CERT_FILE", "no-such-folder/no-such-file.pem"),
}


@pytest.fixture(params=list(_LOOKUPS))
def lookup(request: pytest.FixtureRequest) -> Callable[..., Any]:
    return _LOOKUPS[request.param]


@pytest.mark.parametrize(("variable", "value"), list(_ENVIRONMENTS.values()), ids=list(_ENVIRONMENTS))
def test_no_client_can_be_made(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, lookup: Callable[..., Any], variable: str, value: str) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises((ValueError, OSError)):
        httpx.Client()

    with caplog.at_level(logging.WARNING, logger="pyutilz.llm"):
        assert lookup() is None

    assert len(caplog.records) == 1
    assert KEY not in caplog.text


def test_a_client_of_its_own_is_closed_and_a_borrowed_one_is_not(monkeypatch: pytest.MonkeyPatch, lookup: Callable[..., Any]) -> None:
    made: list[Any] = []
    real = httpx.Client

    def client(**options: Any) -> Any:
        options.pop("verify", None)
        made.append(real(transport=httpx.MockTransport(lambda _request: httpx.Response(500)), **options))
        return made[-1]

    borrowed = client()
    monkeypatch.setattr(httpx, "Client", client)

    assert lookup(borrowed) is None
    assert not borrowed.is_closed
    assert lookup() is None
    assert [one.is_closed for one in made] == [False, True]
