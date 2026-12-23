"""``get_url``: which answers end the attempts, what happens after a failed one, how long it waits, and what it writes to the log. The network is a set of
prepared replies, see ``tests/web_site_support.py``."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("requests")

import requests

import pyutilz.web.web as web
from tests.web_site_support import Reply, fresh_state, serve

URL = "https://a.example/orders"
LISTS = [{}, {"blocking_statuses": (403,)}, {"exit_statuses": (404,)}, {"retry_statuses": (500,)}]


@pytest.fixture(autouse=True)
def pauses(monkeypatch):
    return fresh_state(monkeypatch)


class TestWhichAnswersAreFinal:
    @pytest.mark.parametrize("lists", LISTS, ids=lambda lists: "+".join(lists) or "no lists")
    @pytest.mark.parametrize("status", [200, 201, 202, 203, 204, 205, 206, 304])
    def test_an_order_that_was_accepted_is_not_placed_again(self, monkeypatch, caplog, status, lists):
        site = serve(monkeypatch, [Reply(status, b"")])
        with caplog.at_level(logging.WARNING):
            assert web.get_url(URL, verb="post", json={"item": 1}, max_retries=4, **lists).status_code == status
        assert [sent.method for sent in site.sent] == ["POST"]
        assert caplog.text == ""

    def test_a_status_to_which_the_caller_gives_a_meaning_keeps_it(self, monkeypatch):
        """202 is the usual answer while a report is being prepared."""
        site = serve(monkeypatch, [Reply(202), Reply(202), Reply(200, b"report")])
        assert web.get_url(URL, retry_statuses=(202,)).content == b"report"
        assert len(site.sent) == 3

    @pytest.mark.parametrize("name", ["exit_statuses", "session_expired_statuses"])
    def test_a_successful_status_among_those_that_end_the_attempts_ends_them(self, monkeypatch, name):
        site = serve(monkeypatch, [Reply(204, b"")])
        assert web.get_url(URL, **{name: (204,)}).status_code == 204
        assert len(site.sent) == 1

    @pytest.mark.parametrize("max_retries", [0, -1])
    def test_there_is_at_least_one_attempt(self, monkeypatch, max_retries):
        serve(monkeypatch, [Reply()])
        assert web.get_url(URL, max_retries=max_retries).status_code == 200


class TestFailedAttempts:
    def test_an_earlier_answer_is_returned_and_the_failure_is_in_the_log(self, monkeypatch, caplog):
        serve(monkeypatch, [Reply(429), requests.ConnectionError("no route")])
        with caplog.at_level(logging.WARNING):
            assert web.get_url(URL, max_retries=2).status_code == 429
        assert f"Could not get url {URL}; an earlier attempt got status 429" in caplog.text

    def test_a_good_last_attempt_is_not_reported_as_a_failure(self, monkeypatch, caplog):
        serve(monkeypatch, [requests.ConnectionError("no route"), Reply()])
        with caplog.at_level(logging.WARNING):
            assert web.get_url(URL, max_retries=2).status_code == 200
        assert "no route" in caplog.text and "Could not get url" not in caplog.text

    def test_a_body_cut_short_is_asked_for_again(self, monkeypatch):
        site = serve(monkeypatch, [Reply(body=b"first half", missing=10), Reply(body=b"the whole document")])
        assert web.get_url(URL).content == b"the whole document"
        assert len(site.sent) == 2

    def test_half_a_document_is_never_returned(self, monkeypatch, caplog):
        serve(monkeypatch, [Reply(body=b"first half", missing=10)])
        with caplog.at_level(logging.WARNING):
            assert web.get_url(URL, max_retries=2) is None
        assert "the last 10 bytes of the answer did not arrive" in caplog.text


class TestPauses:
    """``random`` is fixed at a half, so a pause of ``delay`` seconds shows as half of that."""

    @pytest.fixture(autouse=True)
    def _half(self, monkeypatch):
        monkeypatch.setattr(web, "random", lambda: 0.5)
        monkeypatch.setattr(web, "delay", 8)

    @pytest.mark.parametrize("problem, options", [(requests.ConnectionError("no route"), {}), (Reply(500), {"retry_statuses": (500,)})], ids=["exception", "status"])
    def test_between_attempts_and_once_at_the_end(self, monkeypatch, pauses, problem, options):
        serve(monkeypatch, [problem])
        web.get_url(URL, max_retries=3, **options)
        assert pauses == [4.0, 4.0, 4.0]

    def test_a_rate_limit_is_not_waited_for_when_nothing_is_sent_afterwards(self, monkeypatch, pauses):
        serve(monkeypatch, [Reply(429)])
        web.get_url(URL, max_retries=3, ratelimited_sleep_interval=30)
        assert pauses == [30, 30, 4.0]

    def test_nor_is_the_time_that_the_server_asks_for(self, monkeypatch, pauses):
        serve(monkeypatch, [Reply(429, headers=("Retry-After: 7",))])
        web.get_url(URL, max_retries=2)
        assert pauses == [7.0, 4.0]

    @pytest.mark.parametrize("value", ["nan", "-1", "soon"])
    def test_a_retry_after_that_makes_no_sense_counts_as_none(self, monkeypatch, pauses, value):
        """``time.sleep`` raises for nan, and that used to come out of ``get_url``."""
        serve(monkeypatch, [Reply(429, headers=(f"Retry-After: {value}",)), Reply()])
        assert web.get_url(URL, ratelimited_sleep_interval=30).status_code == 200
        assert pauses == [30, 4.0]


class TestLog:
    SECRET = "s3cretvalue"  # pragma: allowlist secret
    PROBLEMS = {
        "refused": (Reply(403, b"denied: token=s3cretvalue"), {"blocking_statuses": (403,)}),
        "expired": (Reply(401, b"password=s3cretvalue"), {"session_expired_statuses": (401,)}),
        "outage": (Reply(500, b"api_key=s3cretvalue"), {}),
        "limited": (Reply(429, b"token=s3cretvalue"), {"verbose": True}),
        "no connection": (requests.ConnectionError("Max retries exceeded with url: /login?token=s3cretvalue"), {}),
    }

    @pytest.mark.parametrize("problem", PROBLEMS.values(), ids=PROBLEMS)
    def test_no_credential_of_the_request_or_the_answer_gets_into_it(self, monkeypatch, caplog, problem):
        reply, options = problem
        serve(monkeypatch, [reply])
        login = {"user": "bob", "password": self.SECRET, "nested": {"api_key": self.SECRET}}
        headers = {"X-Auth-Token": self.SECRET, "Authorization": f"Bearer {self.SECRET}"}
        with caplog.at_level(logging.DEBUG, logger="pyutilz"):
            web.get_url(f"{URL}?token={self.SECRET}", verb="post", params={"api_key": self.SECRET}, json=login, max_retries=1, inject_headers=headers, **options)
        assert "a.example/orders" in caplog.text
        assert self.SECRET not in caplog.text

    def test_what_is_not_a_secret_stays_readable(self, monkeypatch, caplog):
        serve(monkeypatch, [Reply(403)])
        with caplog.at_level(logging.INFO, logger="pyutilz"):
            web.get_url(URL, verb="post", data=[("user", "bob"), ("password", self.SECRET)], max_retries=1, blocking_statuses=(403,))
        assert "bob" in caplog.text and self.SECRET not in caplog.text

    @pytest.mark.parametrize("status, options", [(500, {}), (401, {"session_expired_statuses": (401,)}), (429, {"verbose": True})])
    def test_a_page_of_the_other_side_is_cut(self, monkeypatch, caplog, status, options):
        serve(monkeypatch, [Reply(status, b"<html>\n" + b"x" * 1_000_000)])
        with caplog.at_level(logging.DEBUG, logger="pyutilz"):
            web.get_url(URL, max_retries=1, **options)
        assert max(len(record.getMessage()) for record in caplog.records) < 1000
        assert "(1000007 characters)" in caplog.text
