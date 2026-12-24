"""How the prices of a model's endpoints are kept: who asks OpenRouter for them, how often, and what there is while it does not answer."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path
from typing import Any, Callable

import pytest

from pyutilz.llm.openrouter_provider import _endpoint_prices
from pyutilz.llm.openrouter_provider._endpoint_prices import claimed_quantization, endpoint_price, endpoint_prices
from tests.llm_server_support import Reply, VirtualTime, make_provider, run
from tests.openrouter_listing_support import OpenRouterServer, is_away, openrouter

MODEL = "vendor/a"
HOUR = 3600.0


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    return VirtualTime(monkeypatch)


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[..., OpenRouterServer]:
    """Puts a server with the given endpoints in the place of openrouter.ai."""
    return partial(openrouter, monkeypatch, is_away)


def _endpoint(tag: str, prompt: Any = "0.000001", completion: Any = "0.000002", quantization: str = "fp8") -> dict[str, Any]:
    return {"provider_name": tag.split("/", 1)[0], "tag": tag, "pricing": {"prompt": prompt, "completion": completion}, "quantization": quantization}


def _tags(model: str = MODEL) -> list[str]:
    return [price.tag for price in endpoint_prices(model)]


class TestWhileNobodyAnswers:
    def test_one_request_is_made_per_pause(self, serve, clock, caplog):
        """The provider asks before every call. Each of them waited for the timeout and wrote a traceback into the log."""
        with serve(endpoints={MODEL: Reply(503, [b"away"])}) as server:
            assert [_tags() for _ in range(50)] == [[]] * 50
            assert len(server.asked) == 1
            clock.now += 5
            assert [_tags() for _ in range(50)] == [[]] * 50
            assert len(server.asked) == 2
        warnings = [record.getMessage() for record in caplog.records]
        assert len(warnings) == 2 and all(f"The endpoint prices of {MODEL} could not be fetched" in text and "None are known" in text for text in warnings)
        assert not any(record.exc_info for record in caplog.records)

    def test_another_model_is_asked_for(self, serve, clock):
        """A router such as ``openrouter/auto`` has no list, which says nothing about the others."""
        with serve(endpoints={MODEL: [_endpoint("a")]}):
            assert _tags("vendor/unknown") == []
            assert _tags() == ["a"]

    def test_the_prices_from_before_stay_in_use(self, serve, clock, caplog):
        with serve(endpoints={MODEL: [_endpoint("a", quantization="fp4")]}) as server:
            assert _tags() == ["a"]
            clock.now += HOUR
            server.endpoints[MODEL] = Reply(503, [b"away"])
            assert [_tags() for _ in range(50)] == [["a"]] * 50
            assert len(server.asked) == 2
            assert "The ones from before stay in use" in caplog.text
            assert claimed_quantization(MODEL, tag="a") == "fp4", "a call has to say what served it, during an outage too"
            clock.now += 5
            server.endpoints[MODEL] = [_endpoint("b")]
            assert _tags() == ["b"]

    def test_a_call_of_the_provider_does_not_wait_for_each_of_them(self, serve, clock, monkeypatch):
        """Three calls while the list cannot be read: one request for it."""
        with serve(endpoints={"vendor/model-1": Reply(503, [b"away"])}) as server:
            provider = make_provider(monkeypatch, "OpenRouter")
            _endpoint_prices._CACHE.clear()

            async def three_calls() -> None:
                for _ in range(3):
                    await provider._async_prepare()

            run(three_calls())
            assert len(server.asked) == 1


class TestTheCache:
    def test_has_an_answer_for_an_hour(self, serve, clock):
        with serve(endpoints={MODEL: [_endpoint("a")]}) as server:
            _tags()
            clock.now += HOUR - 1
            _tags()
            assert len(server.asked) == 1
            clock.now += 1
            _tags()
            assert len(server.asked) == 2

    def test_is_filled_once_for_eight_threads(self, serve):
        """Each of them sent the request."""
        body = b'{"data": {"endpoints": [{"tag": "a", "pricing": {"prompt": "0", "completion": "0"}}]}}'
        together, found = threading.Barrier(8), []

        def want() -> None:
            together.wait(10)
            found.append(_tags())

        with serve(endpoints={MODEL: Reply(200, [body], delay=0.2)}) as server:
            threads = [threading.Thread(target=want) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(20)
            assert len(server.asked) == 1
        assert found == [["a"]] * 8

    def test_does_not_grow_without_end(self, serve, monkeypatch):
        """The model that was fetched first goes first."""
        monkeypatch.setattr(_endpoint_prices, "_CACHE_MAX_SIZE", 3)
        models = [f"vendor/{number}" for number in range(5)]
        with serve(endpoints={model: [_endpoint("a")] for model in models}) as server:
            for model in models:
                assert _tags(model) == ["a"]
            assert list(_endpoint_prices._CACHE) == models[2:]
            assert _tags("vendor/4") == ["a"] and len(server.asked) == 5

    def test_a_renewed_list_is_the_newest(self, serve, clock, monkeypatch):
        """Otherwise the model that is asked for all the time was the first one to go."""
        monkeypatch.setattr(_endpoint_prices, "_CACHE_MAX_SIZE", 2)
        with serve(endpoints={model: [_endpoint("a")] for model in ("vendor/a", "vendor/b", "vendor/c")}):
            assert _tags("vendor/a") == _tags("vendor/b") == ["a"]
            clock.now += HOUR
            assert _tags("vendor/a") == _tags("vendor/c") == ["a"]
        assert list(_endpoint_prices._CACHE) == ["vendor/a", "vendor/c"]

    def test_is_not_the_list_that_the_caller_gets(self, serve):
        """Who took the cheap endpoints out of the list took them from every other caller for the rest of the hour."""
        with serve(endpoints={MODEL: [_endpoint("a/fp4"), _endpoint("b")]}):
            endpoint_prices(MODEL).clear()
            found = endpoint_price(MODEL, "a/fp4")
        assert found is not None and found.input_per_1m == pytest.approx(1.0)


@pytest.mark.parametrize("price", ["-1", "nan", "inf", "", None, "free"], ids=repr)
def test_an_endpoint_without_a_price_is_left_out(serve, price):
    """``-1`` was a price of minus a million dollars, and the cheapest of all."""
    with serve(endpoints={MODEL: [_endpoint("a", price), _endpoint("b", completion=price), _endpoint("c")]}):
        assert _tags() == ["c"]


def test_the_package_can_be_imported_without_httpx():
    """It comes with the extra ``llm``. This module was the only one that could not do without."""
    code = """
import logging, sys
sys.modules["httpx"] = None
logging.basicConfig(stream=sys.stdout, format="%(message)s")
from pyutilz.llm.openrouter_provider import endpoint_prices, list_openrouter_models
print(endpoint_prices("vendor/a"), list_openrouter_models(return_only_healthy=False))
"""
    source = str(Path(__file__).resolve().parents[2] / "src")
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([source, os.environ.get("PYTHONPATH", "")]), "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=environment, timeout=100, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == "[] []"
    assert done.stdout.count("httpx is not installed, it comes with the optional extra 'llm'") == 2
