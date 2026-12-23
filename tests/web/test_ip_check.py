"""Behaviour of ``pyutilz.web.proxy.ip_check.parse_ip_response``: a JSON body yields its origin (or ip) field, the first of a
comma-separated list; a bare IP in plain text is returned; and anything that is not an IP, such as an HTML error page or a
JSON body without a usable field, is refused as ``"?"`` so a dead proxy is never reported as a working one. ``verify_proxy_ip`` raises
when the proxy is not in effect, unless it is told to exit or to return False."""

from __future__ import annotations

import logging
import types

import pytest

from pyutilz.web.exceptions import ProxyCheckError, WebError
from pyutilz.web.proxy import ip_check


class TestJsonBodies:
    def test_the_origin_field_is_returned(self):
        assert ip_check.parse_ip_response('{"origin": "1.2.3.4"}') == "1.2.3.4"

    def test_the_first_of_a_comma_separated_origin_is_returned(self):
        assert ip_check.parse_ip_response('{"origin": "1.2.3.4, 5.6.7.8"}') == "1.2.3.4"

    def test_the_ip_field_is_used_when_origin_is_absent(self):
        assert ip_check.parse_ip_response('{"ip": "9.9.9.9"}') == "9.9.9.9"

    @pytest.mark.parametrize("body", ['{"origin": null}', '{"ip": "503"}', '{"ip": "deadbeef"}', '{"origin": "unknown, 1.2.3.4"}', '{"ip": "1.2.3.400"}'])
    def test_a_json_body_without_a_usable_field_is_unknown(self, body):
        assert ip_check.parse_ip_response(body) == "?"


class TestPlainBodies:
    def test_a_bare_ip_with_a_newline_is_returned(self):
        assert ip_check.parse_ip_response("9.10.11.12\n") == "9.10.11.12"

    def test_an_html_error_page_is_unknown_not_the_exit_ip(self):
        assert ip_check.parse_ip_response("<html>503 Service Unavailable</html>") == "?"

    @pytest.mark.parametrize("body", ["", "not an ip", "999.1.1", "503", "deadbeef", "::::", "999.1.1.1"])
    def test_non_ip_text_is_unknown(self, body):
        assert ip_check.parse_ip_response(body) == "?"

    @pytest.mark.parametrize("body", ["203.0.113.7", "2001:db8::1"])
    def test_an_address_of_either_version_is_returned(self, body):
        assert ip_check.parse_ip_response(body) == body


class _Client:
    """An HTTP client that is seen from outside as ``address``."""

    def __init__(self, address: str) -> None:
        self.address = address

    def get(self, _url, **_options):
        return types.SimpleNamespace(status_code=200, text=self.address)


class TestVerification:
    @pytest.mark.parametrize("seen, problem", [("1.1.1.1", "returns real IP 1.1.1.1"), ("503", "unreachable")])
    def test_a_proxy_that_is_not_in_effect_stops_the_caller_with_an_ordinary_error(self, seen, problem):
        """It used to be ``SystemExit``, which passes ``except Exception`` and ends only the thread that raised it."""
        with pytest.raises(ProxyCheckError, match=problem) as raised:
            ip_check.verify_proxy_ip(_Client(seen), real_ip="1.1.1.1")
        assert isinstance(raised.value, (WebError, RuntimeError))

    def test_the_program_ends_when_that_is_asked_for(self):
        with pytest.raises(SystemExit, match=r"returns real IP 1\.1\.1\.1"):
            ip_check.verify_proxy_ip(_Client("1.1.1.1"), real_ip="1.1.1.1", exit_on_fail=True)

    def test_the_answer_is_false_when_that_is_asked_for(self, caplog):
        with caplog.at_level(logging.ERROR, logger=ip_check.__name__):
            assert ip_check.verify_proxy_ip(_Client("1.1.1.1"), real_ip="1.1.1.1", exit_on_fail=False) is False
        assert "returns real IP 1.1.1.1" in caplog.text

    def test_a_working_proxy_is_confirmed_without_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger=ip_check.__name__):
            assert ip_check.verify_proxy_ip(_Client("2.2.2.2"), no_proxy_session=_Client("1.1.1.1")) is True
        assert not caplog.records

    def test_a_proxy_that_cannot_be_compared_is_reported_as_not_verified(self, caplog):
        with caplog.at_level(logging.WARNING, logger=ip_check.__name__):
            assert ip_check.check_ip_matches_real("2.2.2.2", "?", "requests") is True
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert "NOT VERIFIED" in caplog.text and "2.2.2.2" in caplog.text
