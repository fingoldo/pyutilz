"""What ``list_openrouter_models`` returns: which models, in which order, and whose the rows are. The server is a real one on the loopback address."""

from __future__ import annotations

import contextlib
import logging
import threading
from functools import partial
from typing import Any, Callable

import pytest

from pyutilz.llm.openrouter_provider import OpenRouterProvider, _health, list_openrouter_models
from pyutilz.llm.openrouter_provider._catalogue import _per_token_cost_pair_or_none
from pyutilz.llm.openrouter_provider._health import reaches_uptime
from tests.llm_server_support import Reply, make_provider, run
from tests.openrouter_listing_support import OpenRouterServer, is_away, lists, openrouter

httpx = pytest.importorskip("httpx")

KEY = "test-key"  # pragma: allowlist secret


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[..., OpenRouterServer]:
    """Puts a server with the given replies in the place of openrouter.ai."""
    return partial(openrouter, monkeypatch)


def _model(name: str, prompt: Any = "0.000001", completion: Any = "0.000002", **fields: Any) -> dict[str, Any]:
    return {"id": name, "pricing": {"prompt": prompt, "completion": completion}, **fields}


def _route(**uptimes: Any) -> dict[str, Any]:
    """One route of a model with its uptimes, by the name of the window: ``m30``, ``d1`` or ``m5``."""
    names = {"m30": "uptime_last_30m", "d1": "uptime_last_1d", "m5": "uptime_last_5m"}
    return {"provider_name": "A", **{name: uptimes.get(short) for short, name in names.items()}}


def _ids(**options: Any) -> list[str]:
    return [row["id"] for row in list_openrouter_models(**options)]


def _healthy_ids(**options: Any) -> list[str]:
    return _ids(api_key=KEY, **options)


class TestTheRowsBelongToTheCaller:
    """They were the entries that every price and limit of the process is read from."""

    def test_a_changed_price_stays_with_the_caller(self, serve):
        with serve(lists(_model("vendor/a", "0.000003", "0.000015"))):
            for row in list_openrouter_models(return_only_healthy=False):
                row.update(row.pop("pricing"))  # flat, as for a table
            assert _per_token_cost_pair_or_none("vendor/a") == pytest.approx((3.0, 15.0))
            assert _ids(return_only_healthy=False, max_input_per_1m=0.5) == []

    def test_so_does_a_changed_health(self, serve):
        with serve(lists("vendor/a"), endpoints={"vendor/a": [_route(m30=99.0)]}) as server:
            first = list_openrouter_models(api_key=KEY)[0]
            first["health"]["endpoints"].clear()
            first["health"]["best_uptime_30m"] = 0.0
            first["pricing"]["prompt"] = "9"
            again = list_openrouter_models(api_key=KEY)[0]
            assert server.asked_for("/models/vendor/a/endpoints") == 1, "the second list has to come from the cache"
        assert (len(again["health"]["endpoints"]), again["health"]["best_uptime_30m"], again["pricing"]["prompt"]) == (1, 0.99, "0.000001")


class TestALimitForThePrice:
    MODELS = (_model("vendor/cheap", "0.0000001", "0.0000002"), _model("vendor/dear", "0.00001", "0.00002"), _model("openrouter/auto", "-1", "-1"), {"id": "vendor/unpriced"})

    def test_lets_no_model_through_whose_price_is_unknown(self, serve):
        """``openrouter/auto`` has the price -1 in the listing, which made it the cheapest of all, and one without a price was free."""
        with serve(lists(*self.MODELS)):
            assert _ids(return_only_healthy=False, max_input_per_1m=1.0) == ["vendor/cheap"]
            assert _ids(return_only_healthy=False, max_output_per_1m=1.0) == ["vendor/cheap"]
            assert _ids(return_only_healthy=False, max_input_per_1m=10**9) == ["vendor/cheap", "vendor/dear"]

    def test_that_is_not_given_leaves_them_in(self, serve):
        with serve(lists(*self.MODELS)):
            assert len(_ids(return_only_healthy=False)) == 4

    def test_does_not_refuse_what_is_free(self, serve):
        with serve(lists(_model("vendor/a:free", "0", "0"))):
            assert _ids(return_only_healthy=False, max_input_per_1m=0, max_output_per_1m=0) == ["vendor/a:free"]


class TestTheOrder:
    MODELS = (
        _model("z/unpriced", "-1", "-1"),
        _model("m/dear", "0.000009", "0.000001", context_length=8_000),
        _model("a/unpriced", None, None),
        _model("b/cheap", "0.000001", "0.000009", context_length=200_000),
    )

    @pytest.mark.parametrize(
        ("metric", "order"),
        [
            ("input_price", ["b/cheap", "m/dear", "a/unpriced", "z/unpriced"]),
            ("output_price", ["m/dear", "b/cheap", "a/unpriced", "z/unpriced"]),
            ("context", ["b/cheap", "m/dear", "a/unpriced", "z/unpriced"]),
            ("name", ["a/unpriced", "b/cheap", "m/dear", "z/unpriced"]),
            # Without the health of the models nothing is known of these, so they come in the order of their names.
            ("uptime", ["a/unpriced", "b/cheap", "m/dear", "z/unpriced"]),
            ("latency", ["a/unpriced", "b/cheap", "m/dear", "z/unpriced"]),
            ("throughput", ["a/unpriced", "b/cheap", "m/dear", "z/unpriced"]),
        ],
    )
    def test_puts_what_is_not_known_last(self, serve, metric, order):
        with serve(lists(*self.MODELS)):
            assert _ids(return_only_healthy=False, sort_by=metric) == order

    def test_is_that_of_the_catalogue_without_a_metric(self, serve):
        with serve(lists(*self.MODELS)):
            assert _ids(return_only_healthy=False) == ["z/unpriced", "m/dear", "a/unpriced", "b/cheap"]

    @pytest.mark.parametrize(
        ("metric", "order"),
        [("uptime", ["v/steady", "v/quick", "v/quiet"]), ("latency", ["v/quick", "v/steady", "v/quiet"]), ("throughput", ["v/quick", "v/steady", "v/quiet"])],
    )
    def test_by_the_health_of_the_models(self, serve, metric, order):
        routes = {
            "v/quiet": [_route(m5=40.0)],
            "v/quick": [{**_route(m30=97.0), "latency_last_30m": {"p50": 90}, "throughput_last_30m": {"p50": 80}}],
            "v/steady": [{**_route(m30=99.9), "latency_last_30m": {"p50": 900}, "throughput_last_30m": {"p50": 8}}],
        }
        with serve(lists(*routes), endpoints=routes):
            assert _healthy_ids(sort_by=metric, min_uptime=0.1) == order

    @pytest.mark.parametrize(("option", "extra"), [("sort_by", {}), ("group_sort_by", {"group_by_provider": 1})])
    def test_by_something_that_is_no_metric_is_refused_before_any_request(self, serve, option, extra):
        """``sort_by="price"`` gave the models in the order of their names, so the first of them was taken for the cheapest."""
        with serve(lists("vendor/a")) as server:
            with pytest.raises(ValueError, match=rf"{option}='price' is no metric, the ones to choose from are input_price, output_price, context, name, uptime"):
                list_openrouter_models(**{option: "price"}, **extra)
            assert server.asked == []

    @pytest.mark.parametrize(("descending", "kept"), [(True, ["b/dear", "a/one"]), (False, ["b/cheap", "a/one"])])
    def test_within_a_provider_an_unknown_price_is_the_last_choice(self, serve, descending, kept):
        models = (_model("b/router", "-1", "-1"), _model("b/dear", "1", "0.00009"), _model("b/cheap", "1", "0.00001"), _model("a/one", None, None))
        with serve(lists(*models)):
            assert _ids(return_only_healthy=False, group_by_provider=1, group_sort_desc=descending) == kept


class TestTheUptime:
    def test_is_a_percentage_however_small(self, serve):
        """0.8 is a route that is as good as dead, and was taken for one with 80 %, because no value of the answer was above 1."""
        with serve(lists("vendor/dead", "vendor/one"), endpoints={"vendor/dead": [_route(m30=0.8, d1=0.9)], "vendor/one": [_route(m30=1.0)]}):
            assert _healthy_ids(min_uptime=0.5) == []
            assert [row["health"]["best_uptime_30m"] for row in list_openrouter_models(api_key=KEY, min_uptime=0.001)] == [0.008, 0.01]

    @pytest.mark.parametrize(
        ("routes", "uptime"),
        [
            ([_route(m30=97.0, d1=50.0, m5=10.0)], 0.97),
            ([_route(m30=None, d1=99.0, m5=10.0)], 0.99),
            ([_route(m30=None, d1=None, m5=96.0)], 0.96),
            ([_route(m30=None, d1=20.0), _route(m30=None, d1=98.0)], 0.98),
            ([_route(m30=None, d1=99.0), _route(m30=96.0, d1=20.0)], 0.96),
        ],
        ids=["30 minutes", "a day", "5 minutes", "the best of two", "one route has it"],
    )
    def test_is_that_of_the_last_day_while_there_is_none_for_30_minutes(self, serve, routes, uptime):
        """OpenRouter has none for a time with little traffic. A healthy model that few people use was dropped without a word."""
        with serve(lists("vendor/a"), endpoints={"vendor/a": routes}):
            assert _healthy_ids(min_uptime=uptime) == ["vendor/a"]
            assert _healthy_ids(min_uptime=uptime + 0.001) == []

    def test_that_nobody_measured_is_said_in_the_log(self, serve, caplog):
        caplog.set_level(logging.INFO)
        routes = {"vendor/a": [_route(m30=99.0)], "vendor/b": [_route()], "vendor/c": [_route()]}
        with serve(lists(*routes), endpoints=routes):
            assert _healthy_ids() == ["vendor/a"]
            assert caplog.text.count("OpenRouter has measured no uptime for 2 of 3 models, e.g. vendor/b. They are left out; min_uptime=0 keeps them.") == 1
            caplog.clear()
            assert _healthy_ids(min_uptime=0) == ["vendor/a", "vendor/b", "vendor/c"]
        assert "measured no uptime" not in caplog.text

    def test_does_not_matter_when_nobody_serves_the_model(self, serve, caplog):
        caplog.set_level(logging.INFO)
        with serve(lists("vendor/a"), endpoints={"vendor/a": []}):
            assert _healthy_ids(min_uptime=0) == []
        assert "measured no uptime" not in caplog.text

    @pytest.mark.parametrize(
        ("health", "answer"),
        [({"endpoints": []}, False), ({"endpoints": [{}]}, None), ({"best_uptime_30m": 0.5}, True), ({"best_uptime_30m": 0.49}, False), ({}, None)],
        ids=repr,
    )
    def test_is_reached_missed_or_unknown(self, health, answer):
        assert reaches_uptime(health, 0.5) is answer


class TestOneModelThatFails:
    @pytest.mark.parametrize(
        "broken",
        [
            Reply(500, [b"broken"]),
            Reply(200, [b"<html>"], "text/html"),
            Reply(200, [b'{"data": "x"}']),
            Reply(200, [b'{"data": {"endpoints": [null]}}']),
            Reply(200, [b'{"data": {"endpoints": [{"latency_last_30m": 5}]}}']),
        ],
        ids=["status", "page", "text", "null", "number"],
    )
    def test_does_not_take_the_others_with_it(self, serve, caplog, broken):
        """An answer in an unknown shape ended the whole list with an AttributeError."""
        with serve(lists("vendor/a", "vendor/b"), endpoints={"vendor/a": broken, "vendor/b": [_route(m30=99.0)]}):
            assert _healthy_ids() == ["vendor/b"]
        assert "Health check failed for 1/2 models, e.g. vendor/a" in caplog.text


def test_ctrl_c_does_not_wait_for_the_requests_that_have_not_begun(serve, monkeypatch):
    """It waited for all of them: with 80 models and 4 threads for the other 76, which are minutes when the server is slow."""
    asked, together = [], threading.Barrier(4)

    def fetch(model: str, *_arguments: Any, **kwargs) -> list[dict[str, Any]]:
        asked.append(model)
        if len(asked) <= 4:
            together.wait(10)
        threading.Event().wait(0.05)
        return []

    def interrupted(_endpoints: Any) -> dict[str, Any]:
        raise KeyboardInterrupt

    monkeypatch.setattr(_health, "_fetch_endpoints_for_model", fetch)
    monkeypatch.setattr(_health, "_summarize_endpoints", interrupted)
    with serve(lists(*(_model(f"vendor/{number}") for number in range(80)))), pytest.raises(KeyboardInterrupt):
        list_openrouter_models(api_key=KEY, max_workers=4)
    assert 4 <= len(asked) < 20


class TestTheProviderAsksForTheModelItself:
    """``:online`` and the like are ways to call a model. The listing knows it without them."""

    @pytest.fixture
    def provider(self, serve, monkeypatch):
        """Makes a provider of ``vendor/model-1:online`` at a server that has one route with the given uptimes. Its ``server`` keeps what is asked for."""

        def make(**uptimes: float) -> Any:
            server = serve(is_away, endpoints={"vendor/model-1": [_route(**uptimes)]})
            running.enter_context(server)
            monkeypatch.setattr(OpenRouterProvider, "_base_url", server.url)
            made = make_provider(monkeypatch, "OpenRouter")
            made.model_name = "vendor/model-1:online"
            made.server = server
            return made

        with contextlib.ExitStack() as running:
            yield make

    def test_about_its_health(self, provider):
        asked = provider(m30=99.5)

        async def look() -> tuple[bool, str]:
            return await asked.is_model_healthy(), (await asked.check_model_health("vendor/model-1:nitro"))["model"]

        assert run(look()) == (True, "vendor/model-1:nitro")
        assert [request.path for request in asked.server.asked] == ["/models/vendor/model-1/endpoints"] * 2

    def test_about_its_parameters(self, provider):
        asked = provider(m30=99.5)
        with pytest.raises(httpx.HTTPStatusError, match="503"):
            run(asked.fetch_model_parameters())
        assert [request.path for request in asked.server.asked] == ["/parameters/vendor/model-1"]

    @pytest.mark.parametrize(("min_uptime", "healthy"), [(0.99, False), (0, True)])
    def test_and_an_uptime_that_nobody_measured_is_no_health(self, provider, min_uptime, healthy):
        assert run(provider().is_model_healthy(min_uptime=min_uptime)) is healthy
