"""Behaviour of ``pyutilz.web.web._common``: what ``report_params`` shows of a request, and how much of a body is known to be missing."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import pyutilz.web.web as web
from pyutilz.web.web import _common

SECRET = "s3cretvalue"  # pragma: allowlist secret


def _reported(caplog, url="https://a.example/", proxies=None, params=None, data=None, json=None, headers=None):
    with caplog.at_level(logging.INFO, logger="pyutilz.web.web"):
        web.report_params(url, proxies, params, data, json, headers, 10)
    return caplog.records[-1].getMessage()


class TestReportParams:
    BODIES = {
        "form": {"user": "bob", "password": SECRET},
        "pairs": [("user", "bob"), ("password", SECRET)],
        "nested": {"user": "bob", "login": [{"api_key": SECRET}, {"access_token": SECRET}]},
        "text": f'{{"user": "bob", "password": "{SECRET}"}}',
        "query": f"user=bob&token={SECRET}",
        "bytes": f"user=bob&password={SECRET}".encode(),
    }

    @pytest.mark.parametrize("place", ["params", "data", "json"])
    @pytest.mark.parametrize("body", BODIES.values(), ids=BODIES)
    def test_secrets_are_masked_and_the_rest_is_shown(self, caplog, place, body):
        shown = _reported(caplog, **{place: body})
        assert "bob" in shown and SECRET not in shown

    def test_the_address_and_the_headers_are_masked_too(self, caplog):
        headers = {"X-Auth-Token": SECRET, "Ocp-Apim-Subscription-Key": SECRET, "Cookie": SECRET, "Accept": "text/html"}
        shown = _reported(caplog, url=f"https://a.example/?api_key={SECRET}", headers=headers)
        assert "a.example" in shown and "text/html" in shown and SECRET not in shown

    def test_the_request_itself_is_not_changed(self, caplog):
        body = {"password": SECRET, "login": [{"api_key": SECRET}]}
        _reported(caplog, json=body)
        assert body == {"password": SECRET, "login": [{"api_key": SECRET}]}

    def test_a_long_body_is_cut(self, caplog):
        assert len(_reported(caplog, data="x" * 1_000_000)) < 2000


@pytest.mark.parametrize("left, missing", [(0, 0), (7, 7), (None, 0), ("7", 0)])
def test_only_a_known_rest_of_the_body_counts_as_missing(left, missing):
    assert _common._missing_bytes(SimpleNamespace(raw=SimpleNamespace(length_remaining=left))) == missing


@pytest.mark.parametrize("response", [SimpleNamespace(), SimpleNamespace(raw=None)])
def test_a_response_that_does_not_know_is_taken_as_complete(response):
    assert _common._missing_bytes(response) == 0
