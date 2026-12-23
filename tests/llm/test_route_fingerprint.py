"""``route_fingerprint()`` is the key of response caches and benchmark ledgers: two providers that can answer differently must not share one.

xAI with live search had the key of xAI without it, and Gemini had one key for all stored documents, so a cache gave the answer about contract A to a
question about contract B.
"""

from __future__ import annotations

import copy
import importlib
import inspect
from typing import Any

import pytest

pytest.importorskip("httpx")
pytest.importorskip("tenacity")

from pyutilz.llm.base import LLMProvider
from pyutilz.llm.factory import _PROVIDER_MODULES
from tests.llm_server_support import Server, answer, ask, make_provider, run

KEY = "test-key"  # pragma: allowlist secret


def _provider_class(module: str, name: str) -> Any:
    return getattr(importlib.import_module(module), name)


_CLASSES = {name: (module, name) for module, name, _key_attr in _PROVIDER_MODULES.values()}


@pytest.fixture
def provider_class(request: pytest.FixtureRequest) -> Any:
    if request.param == "GeminiProvider":
        pytest.importorskip("google.genai")
    if request.param == "AnthropicProvider":
        pytest.importorskip("anthropic")
    return _provider_class(*_CLASSES[request.param])


@pytest.mark.parametrize("provider_class", sorted(_CLASSES), indirect=True)
def test_every_constructor_keyword_is_in_the_key_or_left_out_for_a_reason(provider_class: Any) -> None:
    """A new keyword fails here until somebody decides. Keywords that several providers have are explained in the base class."""
    keywords = set(inspect.signature(provider_class.__init__).parameters) - {"self", "model"}
    in_the_key, left_out = set(provider_class._ROUTE_KEYWORDS) - {"model"}, set(provider_class._ROUTE_EXCLUDED)

    assert keywords - in_the_key - left_out == set(), "not classified"
    assert in_the_key & left_out == set(), "in both tables"
    assert (in_the_key | left_out - set(LLMProvider._ROUTE_EXCLUDED)) - keywords == set(), "no such keyword"
    assert [name for name, reason in provider_class._ROUTE_EXCLUDED.items() if not reason.strip()] == []


#: Every keyword in the key of a provider with one model per name, and a value other than the default.
_OPTIONS: list[tuple[str, str, Any]] = [
    ("XAIProvider", "live_search", "on"),
    ("GeminiProvider", "cached_content", "cachedContents/contract-A"),
    ("GeminiProvider", "candidate_count", 3),
]


def test_the_options_below_are_all_there_are() -> None:
    declared = {(name, keyword) for name, where in _CLASSES.items() if name != "OpenRouterProvider" for keyword in _provider_class(*where)._ROUTE_KEYWORDS}

    assert declared == {(name, keyword) for name, keyword, _value in _OPTIONS}


@pytest.mark.parametrize(("provider_class", "keyword", "value"), _OPTIONS, indirect=["provider_class"])
def test_an_option_changes_the_key_and_its_default_does_not(provider_class: Any, keyword: str, value: Any) -> None:
    plain = provider_class(api_key=KEY)
    default = inspect.signature(provider_class.__init__).parameters[keyword].default

    assert provider_class(api_key=KEY, **{keyword: value}).route_fingerprint() != plain.route_fingerprint()
    assert provider_class(api_key=KEY, **{keyword: default}).route_fingerprint() == plain.route_fingerprint()
    # A plain provider keeps the key that it has in existing caches.
    assert plain._route_payload() == {"provider": provider_class.__name__, "model": plain._pricing_model_id()}


@pytest.mark.parametrize("provider_class", ["GeminiProvider"], indirect=True)
def test_two_stored_documents_have_two_keys(provider_class: Any) -> None:
    keys = {provider_class(api_key=KEY, cached_content=f"cachedContents/contract-{name}").route_fingerprint() for name in "AB"}

    assert len(keys) == 2


def test_the_spellings_of_live_search_have_one_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def key(value: Any) -> str:
        return str(make_provider(monkeypatch, "xAI", live_search=value).route_fingerprint())

    assert key(True) == key("on") == key("auto")
    assert key(False) == key("off") == key("")


def _append(value: Any) -> None:
    value.append("other")


#: Constructor options that hold a list or a dict, and what the caller does with it afterwards.
_SHARED: dict[str, tuple[str, Any, Any]] = {
    "a value of the body": ("extra_body", {"seed": 1}, lambda value: value.update(seed=2)),
    "a list inside the body": ("extra_body", {"stop": ["a"]}, lambda value: _append(value["stop"])),
    "a dict inside the body": ("extra_body", {"provider": {"zdr": False}}, lambda value: value["provider"].update(zdr=True)),
    "the prices": ("provider_max_price", {"prompt": 1}, lambda value: value.update(prompt=2)),
    "the order": ("provider_order", ["one"], _append),
    "the only provider": ("provider_only", ["one"], _append),
    "the fallbacks": ("models_fallback", ["vendor/model-2"], _append),
    "the transforms": ("transforms", ["middle-out"], _append),
}


@pytest.mark.parametrize(("keyword", "value", "change"), list(_SHARED.values()), ids=list(_SHARED))
def test_what_the_caller_changes_later_changes_neither_the_key_nor_the_request(monkeypatch: pytest.MonkeyPatch, keyword: str, value: Any, change: Any) -> None:
    value = copy.deepcopy(value)
    server = Server(answer({"content": "ok"}))
    first = server.serve(make_provider(monkeypatch, "OpenRouter", **{keyword: value}))

    async def ask_twice() -> tuple[str, str]:
        await ask(first, False)
        before = first.route_fingerprint()
        change(value)
        await ask(first, False)
        return before, first.route_fingerprint()

    before, after = run(ask_twice())

    assert before == after
    assert server.bodies[0] == server.bodies[1]
    # The next provider of the loop gets the changed value, so it has a key of its own.
    assert make_provider(monkeypatch, "OpenRouter", **{keyword: value}).route_fingerprint() != before


def test_a_request_does_not_change_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Server(answer({"content": "ok"})).serve(make_provider(monkeypatch, "OpenRouter", extra_body={"provider": {"zdr": True}}, provider_order=["one"]))
    before = provider.route_fingerprint()

    assert run(ask(provider, False, extra_body={"provider": {"sort": "price"}}, thinking=True)) == "ok"

    assert provider.route_fingerprint() == before
