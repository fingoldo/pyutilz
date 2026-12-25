"""``pyutilz.web`` and ``pyutilz.web.web`` show one and the same scraping state: what is set through one of them is read through the other and used."""

from __future__ import annotations

import inspect
from unittest import mock

import pytest

pytest.importorskip("requests")

import pyutilz.web as package
import pyutilz.web.web as web
from tests.web_site_support import Reply, fresh_state, serve


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    fresh_state(monkeypatch)


def test_what_the_helpers_change_is_seen_through_the_package(monkeypatch):
    package.set_params(m_delay=7)
    assert package.delay == web.delay == 7
    serve(monkeypatch, [Reply(403)])
    package.get_url("https://a.example/", max_retries=1, blocking_statuses=(403,))
    assert package.was_blocked is True


def test_what_is_set_through_the_package_is_used(monkeypatch):
    timeouts = []
    site = serve(monkeypatch, [Reply()])
    monkeypatch.setattr(web.requests.adapters.HTTPAdapter, "send", lambda adapter, request, **options: timeouts.append(options["timeout"]) or site.send(adapter, request))
    package.timeout = 60
    assert web.timeout == 60
    package.get_url("https://a.example/")
    assert timeouts == [60]


def test_a_patch_reaches_the_helpers_and_is_taken_back():
    with mock.patch("pyutilz.web.timeout", 5):
        assert (package.timeout, web.timeout) == (5, 5)
    assert (package.timeout, web.timeout) == (10, 10)


def test_a_patched_function_stays_a_matter_of_the_package():
    """Other modules reach ``get_external_ip`` through the package, and tests replace it there."""
    with mock.patch.object(package, "get_external_ip", lambda *a, **kw: "203.0.113.7"):
        assert package.get_external_ip() == "203.0.113.7"
        assert web.get_external_ip is not package.get_external_ip


def test_every_name_that_holds_state_is_passed_on():
    """A new one that is missing from the list would be a copy again, which nobody updates."""
    state = {name for name in web.__all__ if not callable(getattr(web, name)) and not inspect.ismodule(getattr(web, name))} - {"logger"}
    assert state == set(web._STATE_NAMES)
    assert not state & set(vars(package))
    assert state <= set(dir(package))


def test_the_cached_client_is_there_without_an_import_of_its_own(monkeypatch):
    monkeypatch.delitem(vars(package), "cached_client", raising=False)
    assert package.cached_client.CachedHttpClient.__module__ == "pyutilz.web.cached_client"
