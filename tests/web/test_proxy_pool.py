"""Behaviour of ``pyutilz.web.web.proxy_pool``: a fixed port is used as given and a range picks a port inside it, a proxy
used within its interval is on cooldown while one used long ago is not, a wait that outlives its budget raises, and only the
Smartproxy DC gateway on its single fixed port is reported as a rotating proxy. No network."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote, urlsplit

import pytest

import pyutilz.web.web as web
from pyutilz.web.exceptions import NoFreeProxyError
from pyutilz.web.web import proxy_pool
from tests.web_site_support import Pauses


class TestPortPick:
    def test_a_fixed_port_is_used_as_given(self):
        assert proxy_pool._pick_port(8080, 20000, 30000) == 8080

    def test_a_range_gives_every_port_from_the_first_to_the_last(self):
        assert {proxy_pool._pick_port(None, 20001, 20003) for _ in range(200)} == {20001, 20002, 20003}

    @pytest.mark.parametrize("avoided", [20001, 20002, 20003])
    def test_the_port_to_avoid_is_left_out(self, avoided):
        assert {proxy_pool._pick_port(None, 20001, 20003, avoided) for _ in range(200)} == {20001, 20002, 20003} - {avoided}

    @pytest.mark.parametrize("first, last, avoided", [(20001, 20001, 20001), (20001, 20002, 30000)], ids=["it is the only one", "it is not in the range"])
    def test_a_port_that_cannot_be_avoided_changes_nothing(self, first, last, avoided):
        assert {proxy_pool._pick_port(None, first, last, avoided) for _ in range(200)} == set(range(first, last + 1))


class TestCredentialsInTheAddress:
    @pytest.mark.parametrize("password", ["plain", "a/b#c?d", "p@ss:w%rd", "50%25", "пароль и пробел"])
    def test_they_come_out_of_it_as_they_went_in(self, password):
        """An unencoded ``/`` or ``#`` ends the host part, and the error about the port then shows the rest of the password."""
        for url in web.make_proxies_dict("user@corp", password, "gate.example", 20001, "http").values():
            parts = urlsplit(url)
            assert (parts.hostname, parts.port) == ("gate.example", 20001)
            assert (unquote(parts.username), unquote(parts.password)) == ("user@corp", password)

    def test_without_them_the_address_is_the_gateway_alone(self):
        assert web.make_proxies_dict(None, None, "gate.example", 20001, "http")["https"] == "http://gate.example:20001"


class _Clock:
    """Time that passes only while the code under test sleeps."""

    def __init__(self, monkeypatch):
        self.time, self.pauses = datetime(2026, 1, 1, tzinfo=timezone.utc), Pauses()
        monkeypatch.setattr(proxy_pool, "datetime", self)
        monkeypatch.setattr(web, "sleep", self.sleep)

    def now(self, _tz=None):
        return self.time

    def sleep(self, seconds):
        self.pauses(seconds)
        self.time += timedelta(seconds=seconds)


class TestDraw:
    """:func:`get_new_smartproxy` for a pool in which some ports rest."""

    @staticmethod
    def _draw(resting, first=20001, last=20002, **options):
        failed = {}
        for port in resting:
            web.set_proxy_last_use_time(failed, web.make_proxies_dict("u", "p", "h", port, "http"))
        return urlsplit(web.get_new_smartproxy("u", "p", "h", first, last, failed_dict=failed, **options)["http"]).port

    def test_a_port_that_rests_is_not_drawn(self, monkeypatch):
        clock = _Clock(monkeypatch)
        assert {self._draw([20001], delay=0) for _ in range(30)} == {20002}
        assert set(clock.pauses) <= {0}

    def test_the_port_to_avoid_is_better_than_a_wait(self, monkeypatch):
        clock = _Clock(monkeypatch)
        assert self._draw([20002], avoid_port=20001) == 20001
        assert clock.pauses == []

    @pytest.mark.parametrize("limit", [0, 3, 12])
    def test_the_wait_ends_at_the_limit_and_not_one_pause_later(self, monkeypatch, limit):
        clock = _Clock(monkeypatch)
        with pytest.raises(NoFreeProxyError, match=f"within {limit}s"):
            self._draw([20001, 20002], max_wait_seconds=limit, delay=5)
        assert sum(clock.pauses) == limit

    def test_a_port_that_comes_free_within_the_limit_is_taken(self, monkeypatch):
        clock = _Clock(monkeypatch)
        assert self._draw([20001], last=20001, min_failed_idle_interval_minutes=1, max_wait_seconds=300, delay=5) == 20001
        assert sum(clock.pauses) == 60

    def test_the_beginning_of_a_wait_is_a_warning_and_the_rest_is_information(self, monkeypatch, caplog):
        _Clock(monkeypatch)
        with caplog.at_level(logging.INFO), pytest.raises(NoFreeProxyError):
            self._draw([20001, 20002], max_wait_seconds=15, delay=5)
        levels = [record.levelno for record in caplog.records if "Could not get an untouched proxy" in record.getMessage()]
        assert levels[0] == logging.WARNING and set(levels[1:]) == {logging.INFO}

    def test_the_error_is_a_timeout_error(self):
        """That is what it was before it got a name of its own."""
        assert issubclass(NoFreeProxyError, TimeoutError)


def test_a_request_without_a_proxy_is_not_recorded():
    used = {}
    web.set_proxy_last_use_time(used, None)
    assert used == {}


class TestCooldown:
    def test_a_proxy_used_recently_is_on_cooldown(self):
        now = datetime(2026, 1, 1, 12, 0)
        last_used = {"p": now - timedelta(minutes=1)}
        assert proxy_pool._is_on_cooldown("p", now, ((last_used, 5.0),), False, "h", 1) is True

    def test_a_proxy_used_long_ago_is_free(self):
        now = datetime(2026, 1, 1, 12, 0)
        last_used = {"p": now - timedelta(minutes=30)}
        assert proxy_pool._is_on_cooldown("p", now, ((last_used, 5.0),), False, "h", 1) is False

    def test_a_proxy_absent_from_every_policy_is_free(self):
        now = datetime(2026, 1, 1, 12, 0)
        assert proxy_pool._is_on_cooldown("p", now, ((None, 5.0), ({}, 5.0)), False, "h", 1) is False


class TestWaitBudget:
    def test_the_first_call_starts_the_clock(self):
        started = proxy_pool._wait_budget_step(None, 60.0, 20000, 30000, 5.0)
        assert isinstance(started, datetime)

    def test_no_budget_means_no_clock(self):
        assert proxy_pool._wait_budget_step(None, None, 20000, 30000, 5.0) is None

    def test_an_exhausted_budget_raises(self):
        long_ago = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=1)
        with pytest.raises(TimeoutError, match="no eligible proxy"):
            proxy_pool._wait_budget_step(long_ago, 60.0, 20000, 30000, 5.0)


class TestRotatingProxy:
    def test_the_dc_gateway_on_its_fixed_port_is_rotating(self):
        cfg = {"PROXY_HOST": "gate.dc.smartproxy.com", "PROXY_MIN_PORT": 20000, "PROXY_MAX_PORT": 20000}
        assert proxy_pool.is_rotating_proxy(cfg) is True

    def test_a_port_range_on_the_gateway_is_not_reported(self):
        cfg = {"PROXY_HOST": "gate.dc.smartproxy.com", "PROXY_MIN_PORT": 20001, "PROXY_MAX_PORT": 37960}
        assert proxy_pool.is_rotating_proxy(cfg) is None

    def test_another_host_is_not_reported(self):
        assert proxy_pool.is_rotating_proxy({"PROXY_HOST": "example.com"}) is None
