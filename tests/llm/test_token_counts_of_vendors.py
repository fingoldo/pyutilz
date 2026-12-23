"""Token counts that the vendor makes: an outage is bridged by an estimate with one warning, a refusal is raised. The same for every provider that asks."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from pyutilz.dev.logginglib import reset_log_throttles
from pyutilz.llm import token_counter
from pyutilz.llm.exceptions import LLMProviderError

KEY = "test-key"  # pragma: allowlist secret


def _anthropic(count: AsyncMock) -> Any:
    pytest.importorskip("anthropic")
    from pyutilz.llm.anthropic_provider import AnthropicProvider

    provider = AnthropicProvider(api_key=KEY)
    provider.client = SimpleNamespace(messages=SimpleNamespace(count_tokens=count))
    return provider


def _anthropic_error(status: int) -> Exception:
    anthropic, httpx = pytest.importorskip("anthropic"), pytest.importorskip("httpx")
    response = httpx.Response(status, request=httpx.Request("POST", "https://llm.example/v1/messages/count_tokens"))
    return anthropic.APIStatusError(f"status {status}", response=response, body=None)


def _gemini(count: AsyncMock) -> Any:
    pytest.importorskip("google.genai")
    from pyutilz.llm.gemini_provider import GeminiProvider

    provider = GeminiProvider(api_key=KEY)
    provider.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(count_tokens=count)))
    return provider


def _gemini_error(status: int) -> Exception:
    errors = pytest.importorskip("google.genai.errors")
    kind = errors.APIError if status < 400 else errors.ClientError if status < 500 else errors.ServerError
    error: Exception = kind(status, {"error": {"message": f"status {status}"}})
    return error


#: provider name -> how to build it around a mocked count, and the error of its SDK for a status
VENDORS = {"Anthropic": (_anthropic, _anthropic_error), "Gemini": (_gemini, _gemini_error)}


@pytest.fixture(autouse=True)
def _estimates_and_warnings(monkeypatch):
    """Estimates are a quarter of the length, and no warning of another test counts here."""
    monkeypatch.setattr(token_counter, "tiktoken", None)
    reset_log_throttles()
    yield
    reset_log_throttles()


@pytest.mark.parametrize("status", [302, 307, 400, 401, 403, 404, 413, 422, 501])
@pytest.mark.parametrize("vendor", list(VENDORS))
def test_a_refusal_is_raised_as_an_error_of_the_package(vendor, status, caplog):
    """A revoked key, an unknown model or an address that has moved used to read as a plausible count on every call, at DEBUG."""
    build, error = VENDORS[vendor]
    refusal = error(status)
    with pytest.raises(type(refusal)) as caught:
        asyncio.run(build(AsyncMock(side_effect=refusal)).count_tokens("a" * 40))
    assert isinstance(caught.value, LLMProviderError)
    assert caplog.text == ""


@pytest.mark.parametrize("failure", [408, 409, 429, 500, 503, 529, ConnectionError("no route"), TimeoutError("too slow")], ids=str)
@pytest.mark.parametrize("vendor", list(VENDORS))
def test_an_outage_is_bridged_by_an_estimate_with_one_warning(vendor, failure, caplog):
    build, error = VENDORS[vendor]
    provider = build(AsyncMock(side_effect=error(failure) if isinstance(failure, int) else failure))
    with caplog.at_level(logging.WARNING):
        assert [asyncio.run(provider.count_tokens("a" * 40)) for _ in range(3)] == [10, 10, 10]
    (warning,) = [record.getMessage() for record in caplog.records]
    assert warning.startswith(f"{vendor} count_tokens API failed (") and warning.endswith("falling back to the tiktoken approximation.")


def test_every_vendor_has_a_warning_of_its_own(caplog):
    with caplog.at_level(logging.WARNING):
        for build, _error in VENDORS.values():
            asyncio.run(build(AsyncMock(side_effect=ConnectionError("no route"))).count_tokens("text"))
    assert [record.getMessage().partition(" ")[0] for record in caplog.records] == list(VENDORS)
