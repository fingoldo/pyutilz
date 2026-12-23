"""Behaviour of ``pyutilz.web.web.ipinfo``: a geolocation result carries the country code and name, while the continent, IP and provider default to empty so
a provider that does not report them still builds a valid result; a provider that fails, in whatever way, is skipped, and its connection is closed."""

from __future__ import annotations

import logging
import ssl
import urllib.error

import pytest

import pyutilz.web.web as web
from pyutilz.web.web import ipinfo


def test_the_required_country_fields_are_set():
    result = ipinfo.IpGeolocation(country_code="DE", country_name="Germany")
    assert (result.country_code, result.country_name) == ("DE", "Germany")


def test_the_optional_fields_default_to_empty():
    result = ipinfo.IpGeolocation(country_code="DE", country_name="Germany")
    assert (result.continent, result.ip, result.provider) == ("", "", "")


class _Answer:
    """What ``urlopen`` returns."""

    def __init__(self, body, status=200):
        self.body, self.status, self.closed = body, status, 0

    def read(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body

    def close(self):
        self.closed += 1


@pytest.fixture
def answers(monkeypatch):
    """Two providers that are asked in this order; the test says what each of them does."""
    prepared = {}

    def urlopen(url, timeout=None):
        answer = prepared[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(web, "IP_PROVIDERS", ["https://one.example/", "https://two.example/"])
    monkeypatch.setattr(ipinfo, "shuffle", lambda _providers: None)
    monkeypatch.setattr(ipinfo, "_direct_urlopen", urlopen)
    prepared["https://two.example/"] = _Answer(b"203.0.113.7\n")
    return prepared


FAILURES = {
    "page of a captive portal": _Answer(b"<html><body>Please log in. Contact: admin</body></html>"),
    "sentence with a dot": _Answer(b"Try again later."),
    "empty": _Answer(b""),
    "stalls while sending": _Answer(TimeoutError("timed out")),
    "not text": _Answer(b"\xff\xfe\x00"),
    "another status": _Answer(b"203.0.113.99", status=403),
    "certificate": urllib.error.URLError(ssl.SSLCertVerificationError("certificate has expired")),
}


class TestExternalIp:
    @pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES)
    def test_the_next_provider_is_asked_and_the_log_names_the_first(self, answers, caplog, failure):
        answers["https://one.example/"] = failure
        with caplog.at_level(logging.DEBUG, logger="pyutilz"):
            assert web.get_external_ip() == "203.0.113.7"
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert "https://one.example/" in record.getMessage()

    @pytest.mark.parametrize("address", ["203.0.113.7", "2001:db8::1"])
    def test_an_address_is_returned_without_the_spaces_around_it(self, answers, address):
        answers["https://one.example/"] = _Answer(f" {address}\r\n".encode())
        assert web.get_external_ip() == address

    def test_none_when_no_provider_knows(self, answers):
        answers["https://one.example/"] = answers["https://two.example/"] = _Answer(b"<html></html>")
        assert web.get_external_ip() is None

    @pytest.mark.parametrize("answer", [_Answer(b"203.0.113.7"), _Answer(TimeoutError()), _Answer(b"x", status=500)], ids=["good", "timeout", "status"])
    def test_the_connection_is_closed(self, answers, answer):
        answers["https://one.example/"] = answer
        web.get_external_ip()
        web.get_ipinfo(use_urllib=True, url="https://one.example/")
        assert answer.closed == 2


class TestIpInfo:
    @pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES)
    def test_every_failure_is_none(self, answers, caplog, failure):
        answers["https://one.example/"] = failure
        with caplog.at_level(logging.WARNING, logger="pyutilz"):
            assert web.get_ipinfo(use_urllib=True, url="https://one.example/") is None
        assert "https://one.example/" in caplog.text
        assert "Traceback" not in caplog.text

    def test_the_answer_is_parsed(self, answers):
        answers["https://one.example/"] = _Answer(b' {"ip": "203.0.113.7"}\n')
        assert web.get_ipinfo(use_urllib=True, url="https://one.example/") == {"ip": "203.0.113.7"}

    def test_a_key_in_the_address_does_not_reach_the_log(self, answers, caplog):
        url = "https://one.example/?token=s3cretvalue"
        answers[url] = urllib.error.URLError(f"cannot open {url}")
        with caplog.at_level(logging.DEBUG, logger="pyutilz"):
            assert web.get_ipinfo(use_urllib=True, url=url) is None
        assert "one.example" in caplog.text and "s3cretvalue" not in caplog.text
