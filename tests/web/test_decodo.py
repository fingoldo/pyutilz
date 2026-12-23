"""Behaviour of the Decodo helpers in ``pyutilz.web.proxy.decodo``: bad numbers coerce to a default instead of raising,
GB and MB are formatted by magnitude, and a traffic response (a bare list or a payload) is totalled per row with missing
fields read as zero. A quota that the answer does not state stays unknown. Requests go to prepared replies; no connection is opened."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from urllib.parse import urlsplit

import pytest

requests = pytest.importorskip("requests")

from pyutilz.web.exceptions import ProxyFetchError
from pyutilz.web.proxy import DecodoProvider, DecodoSubscription, ProxyConfig, decodo
from tests.web_site_support import Reply, serve


def _provider(password: str = "p", user: str = "u") -> DecodoProvider:
    return DecodoProvider(ProxyConfig(user=user, password=password, host="gate.example.com", base_port=10000), api_key="key")  # pragma: allowlist secret


class TestCoercion:
    def test_a_numeric_string_becomes_a_float(self):
        assert decodo._safe_float("2.5") == 2.5

    def test_a_non_numeric_value_becomes_zero(self):
        assert decodo._safe_float("x") == 0.0

    def test_an_integer_string_becomes_an_int(self):
        assert decodo._safe_int("7") == 7

    @pytest.mark.parametrize("value", ["x", None, float("inf"), float("nan")])
    def test_a_non_integer_value_becomes_the_given_default(self, value):
        assert decodo._safe_int(value, 3) == 3


class TestFormatting:
    def test_a_gigabyte_quantity_is_shown_in_gb(self):
        assert decodo._fmt_gb(2.5) == "2.50 GB"

    def test_a_small_quantity_is_shown_in_mb(self):
        assert decodo._fmt_gb(0.5) == "512.0 MB"

    def test_an_overdrawn_quota_keeps_its_unit(self):
        assert decodo._fmt_gb(-3.0) == "-3.00 GB"


class TestAddress:
    @pytest.mark.parametrize("password", ["p/ss", "p#ss", "p@ss", "p:ss", "50%off", "pass word", "\u043f\u0430\u0440\u043e\u043b\u044c"])
    def test_any_password_reaches_the_gateway_as_it_is(self, password):
        url = _provider(password, user="user/name").proxy_url(5)
        assert (urlsplit(url).hostname, urlsplit(url).port) == ("gate.example.com", 10005)
        assert requests.utils.get_auth_from_url(url) == ("user/name", password)

    def test_an_ordinary_account_is_left_as_it_is(self):
        """The location is chosen with a suffix of the user name, so nothing in it may change."""
        assert _provider(user="user-acc-country-us-city-new_york").proxy_url(0) == "http://user-acc-country-us-city-new_york:p@gate.example.com:10000"

    def test_the_password_is_not_in_the_text_of_a_config(self):
        config = _provider("s3cret-word").config
        assert "s3cret-word" not in repr(config)
        assert config.password == "s3cret-word"  # pragma: allowlist secret


class TestQuota:
    @pytest.mark.parametrize("limit", [{}, {"traffic_limit": None}, {"traffic_limit": "n/a"}, {"traffic_limit": float("inf")}])
    def test_a_quota_that_is_not_stated_is_unknown_and_not_used_up(self, limit, caplog):
        with caplog.at_level(logging.WARNING, logger=decodo.__name__):
            sub = DecodoSubscription.from_api({"service_type": "mobile", "traffic_per_period": "3", **limit})
        assert (sub.traffic_limit_gb, sub.traffic_used_gb, sub.remaining_gb, sub.usage_pct) == (None, 3.0, None, None)
        assert "traffic_limit" in caplog.text and "traffic_per_period" not in caplog.text and "mobile" in caplog.text
        text = sub.summary()
        assert "Limit: unknown  Used: 3.00 GB  Remaining: unknown" in text
        assert "%" not in text

    def test_a_used_amount_that_is_not_stated_is_unknown(self):
        sub = DecodoSubscription.from_api({"traffic_limit": 50})
        assert (sub.traffic_limit_gb, sub.traffic_used_gb, sub.remaining_gb, sub.usage_pct) == (50.0, None, None, None)

    def test_a_stated_quota_is_shown_with_its_bar_and_without_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger=decodo.__name__):
            text = DecodoSubscription.from_api({"traffic_limit": 50, "traffic_per_period": 25}).summary()
        assert text.endswith(f"[{'#' * 15}{'-' * 15}] 50.0%")
        assert not caplog.records

    def test_an_overdrawn_quota_fills_the_bar_and_no_more(self):
        text = DecodoSubscription.from_api({"traffic_limit": 50, "traffic_per_period": 75}).summary()
        assert "Remaining: -25.00 GB" in text
        assert text.endswith(f"[{'#' * 30}] 150.0%")


class TestRequests:
    def test_a_refused_key_is_named_in_the_error(self, monkeypatch):
        site = serve(monkeypatch, [Reply(401, b"no")])
        with pytest.raises(ProxyFetchError, match=r"/v2/subscriptions: HTTPError: 401 .*; /v2/sub-users: HTTPError: 401 ") as raised:
            _provider().get_subscriptions()
        assert isinstance(raised.value.__cause__, requests.HTTPError)
        assert site.urls == [f"{decodo.API_BASE}/v2/subscriptions", f"{decodo.API_BASE}/v2/sub-users"]

    @pytest.mark.parametrize(
        "group_by, start",
        [("hour", "2026-03-04 23:15:10"), ("target", "2026-03-04 23:15:10"), ("month", "2026-03-04 23:15:10"), ("day", "2026-03-04 00:00:00")],
    )
    def test_the_last_day_is_a_day_long_except_for_rows_that_are_days(self, monkeypatch, group_by, start):
        class _Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 3, 5, 23, 15, 10, tzinfo=tz)

        asked = []
        monkeypatch.setattr(decodo, "datetime", _Clock)
        serve(monkeypatch, [lambda request: asked.append(json.loads(request.body)) or Reply(200, b"[]")])
        _provider().get_traffic(days=1, group_by=group_by)
        assert [(body["startDate"], body["endDate"]) for body in asked] == [(start, "2026-03-05 23:15:10")]


class TestTrafficReport:
    def test_rows_are_totalled(self):
        report = decodo._parse_traffic_response(
            [{"grouping_key": "a", "requests": 2, "totals": 1.5}, {"grouping_key": "b", "requests": 3, "totals": 0.5}],
            "x",
        )
        assert report.total_requests == 5
        assert report.total_bytes == 2.0
        assert [row.group_key for row in report.rows] == ["a", "b"]

    def test_a_payload_wrapper_is_unwrapped(self):
        report = decodo._parse_traffic_response({"data": [{"grouping_key": "a", "requests": 1, "totals": 1.0}]}, "x")
        assert report.total_requests == 1

    def test_a_missing_field_is_read_as_zero(self):
        report = decodo._parse_traffic_response([{"grouping_key": "a"}], "x")
        assert report.total_requests == 0
        assert report.total_bytes == 0.0

    def test_a_non_list_payload_has_no_rows(self):
        assert decodo._extract_traffic_rows({"data": "nope"}) == []
