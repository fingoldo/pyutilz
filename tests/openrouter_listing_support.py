"""A server on the loopback address in the place of openrouter.ai, for the tests of what is read from its listings."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pyutilz.core import jsonlib
from tests.llm_server_support import Answer, Asked, Reply, ScriptedServer, without_proxies


def lists(*models: str | dict[str, Any], delay: float = 0.0) -> Answer:
    """The reply of ``/models`` that has these models. Of those that are only named the first costs $1 / $2 per million tokens, the second $2 / $4, and so on."""
    rows = [
        model if isinstance(model, dict) else {"id": model, "pricing": {"prompt": f"0.00000{number}", "completion": f"0.00000{2 * number}"}}
        for number, model in enumerate(models, start=1)
    ]
    return lambda _body: Reply(200, [jsonlib.dumps_bytes({"data": rows})], delay=delay)


def is_away(_body: dict[str, Any]) -> Reply:
    """The reply of a server that is overloaded."""
    return Reply(503, [b"away"])


def is_a_page(_body: dict[str, Any]) -> Reply:
    """The reply of whatever stands in front of the server."""
    return Reply(200, [b"<html>Maintenance</html>"], "text/html")


class OpenRouterServer(ScriptedServer):
    """``/models`` gives the next of ``replies``, and ``/models/<id>/endpoints`` what ``endpoints`` has for the model: a list, or a whole :class:`Reply`."""

    def __init__(self, *replies: Answer, endpoints: dict[str, Any] | None = None) -> None:
        super().__init__(*replies)
        self.endpoints = {} if endpoints is None else endpoints

    def answer(self, asked: Asked) -> Reply:
        if not asked.path.endswith("/endpoints"):
            return self.next_reply(asked.body)
        found = self.endpoints.get(asked.path[len("/models/") : -len("/endpoints")])
        if isinstance(found, Reply):
            return found
        return Reply(404, [b"no such model"]) if found is None else Reply(200, [jsonlib.dumps_bytes({"data": {"endpoints": found}})])

    def asked_for(self, path: str) -> int:
        """How many requests there were for ``path``."""
        return [asked.path for asked in self.asked].count(path)


def lists_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenRouter has been asked already, and it knows no model and no endpoint. So nobody asks it, and prices and limits are unknown.

    For the tests that send a call through a provider and are about something else. The fixture ``openrouter_lists_nothing`` does this.
    """
    import pyutilz.llm.openrouter_provider as package
    from pyutilz.llm.openrouter_provider import _endpoint_prices

    monkeypatch.setattr(package, "_MODELS_CATALOGUE", {})
    monkeypatch.setattr(package, "_MODELS_CATALOGUE_FETCHED_AT", math.inf)
    monkeypatch.setattr(_endpoint_prices, "endpoint_prices", lambda _model, *, timeout=10.0: [])


def openrouter(monkeypatch: pytest.MonkeyPatch, *replies: Answer, endpoints: dict[str, Any] | None = None) -> OpenRouterServer:
    """The server that the package takes for openrouter.ai from now on, and of which it knows nothing yet."""
    import pyutilz.llm.openrouter_provider as package
    from pyutilz.llm.openrouter_provider import _endpoint_prices

    server = OpenRouterServer(*replies, endpoints=endpoints)
    without_proxies(monkeypatch)
    monkeypatch.setattr(package, "_MODELS_URL", f"{server.url}/models")
    monkeypatch.setattr(package, "_ENDPOINTS_URL_TEMPLATE", f"{server.url}/models/{{model}}/endpoints")
    monkeypatch.setattr(_endpoint_prices, "_ENDPOINTS_URL", f"{server.url}/models/{{model}}/endpoints")
    monkeypatch.setattr(package, "_MODELS_CATALOGUE", None)
    monkeypatch.setattr(package, "_MODELS_CATALOGUE_FETCHED_AT", math.inf)
    monkeypatch.setattr(package, "_MODELS_CATALOGUE_TTL_SECONDS", 300.0)
    monkeypatch.setattr(package, "_HEALTH_CACHE", {})
    monkeypatch.setattr(_endpoint_prices, "_CACHE", {})
    return server
