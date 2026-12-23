"""Behaviour of ``pyutilz.web.proxy.session``: the curl session context manager is importable and yields without a network
call when curl_cffi is absent, and the requests session sends everything through the provider's proxy, whatever the environment says.
Requests go to prepared replies; no connection is opened."""

from __future__ import annotations

import importlib.util

import pytest

from pyutilz.web.proxy import session


def test_the_session_helpers_are_context_managers_or_callables():
    assert callable(session.curl_session)
    assert callable(session.requests_session)


@pytest.mark.skipif(importlib.util.find_spec("curl_cffi") is None, reason="curl_cffi not installed")
def test_a_curl_session_yields_a_session_object():
    class _Provider:
        def proxy_url(self, offset=None):
            return "http://127.0.0.1:1"

        def proxies(self, offset=None):
            return {"http": "http://127.0.0.1:1", "https": "http://127.0.0.1:1"}

        def pick_port(self):
            return 1

        def report_error(self, *args, **kwargs):
            return None

    with session.curl_session(_Provider(), timeout=1.0) as sess:
        assert sess is not None


class TestRequestsSession:
    """The proxies of the environment come before those of a ``requests.Session``, so the provider's has to be named for each request."""

    @pytest.fixture
    def provider(self, monkeypatch):
        pytest.importorskip("requests")
        from pyutilz.web.proxy import DecodoProvider, ProxyConfig

        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, "http://corporate.example:3128")
        monkeypatch.delenv("NO_PROXY", raising=False)
        return DecodoProvider(ProxyConfig(user="u", password="p", host="gate.example.com", base_port=10000))

    @pytest.mark.parametrize("timeout", [5.0, None])
    @pytest.mark.parametrize("scheme", ["http", "https"])
    def test_the_environment_does_not_replace_the_proxy_of_the_provider(self, monkeypatch, provider, scheme, timeout):
        from tests.web_site_support import Reply, redirect, serve

        site = serve(monkeypatch, [redirect(f"{scheme}://two.example/"), Reply()])
        with session.requests_session(provider, port_offset=3, timeout=timeout) as sess:
            assert sess.get(f"{scheme}://one.example/").text == "ok"
        assert site.ports == [10003, 10003]

    def test_a_proxy_named_for_one_call_is_used_for_it(self, monkeypatch, provider):
        from tests.web_site_support import Reply, serve

        site = serve(monkeypatch, [Reply()])
        with session.requests_session(provider, port_offset=3) as sess:
            sess.get("https://one.example/", proxies={"https": "http://other.example:9000"})
            sess.get("https://one.example/", proxies=None)
        assert site.ports == [9000, 10003]

    @pytest.mark.parametrize("timeout, given, used", [(5.0, {}, 5.0), (5.0, {"timeout": 1.0}, 1.0), (None, {}, None)])
    def test_the_timeout_of_the_session_is_the_default_of_a_call(self, monkeypatch, provider, timeout, given, used):
        import requests

        seen = []

        def send(adapter, request, **options):
            seen.append(options["timeout"])
            raise requests.ConnectionError("stop here")

        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
        with session.requests_session(provider, port_offset=3, timeout=timeout) as sess, pytest.raises(requests.ConnectionError):
            sess.get("https://one.example/", **given)
        assert seen == [used]
