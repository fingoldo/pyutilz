"""``get_url`` and the state it shares: which proxy a request goes through, when it gets a new session, and which proxy is marked. The network is a set of
prepared replies, see ``tests/web_site_support.py``."""

from __future__ import annotations

import datetime as dt
import logging
import threading

import pytest

pytest.importorskip("requests")

import requests
from joblib import hash as joblib_hash

import pyutilz.web.web as web
from pyutilz.web.exceptions import NoFreeProxyError
from pyutilz.web.web import fetching, proxy_pool
from tests.web_site_support import Reply, fresh_state, serve

URL = "https://a.example/page"
TIMEOUT = requests.ConnectTimeout("connection timed out")


@pytest.fixture(autouse=True)
def pauses(monkeypatch):
    return fresh_state(monkeypatch)


def _use_ports(first, last, **params):
    """Configure a pool of proxies, one on each of these ports of a gateway."""
    web.set_params(**params)
    web.connect(m_proxy_user="user", m_proxy_pass="pw", m_proxy_server="gate.example", m_proxy_min_port=first, m_proxy_max_port=last)  # pragma: allowlist secret


def _proxy(port):
    return web.make_proxies_dict("user", "pw", "gate.example", port, "http")


class TestWithoutProxy:
    @pytest.mark.parametrize("answer", [Reply(), TIMEOUT, Reply(429), Reply(403)], ids=["ok", "timeout", "rate limit", "block"])
    def test_a_request_that_asks_for_none_gets_none(self, monkeypatch, answer):
        """And leaves the one that others are using in place."""
        _use_ports(20001, 20002, m_failed_dict={}, m_last_used_dict={})
        web.proxies = configured = _proxy(20001)
        web.sess = requests.Session()
        site = serve(monkeypatch, [answer])
        web.get_url(URL, b_use_proxy=False, max_retries=3, blocking_statuses=(403,))
        assert set(site.ports) == {None}
        assert web.proxies is configured
        assert web.failed_dict == {} and web.last_used_dict == {}

    def test_its_session_does_not_serve_a_request_that_wants_a_proxy(self, monkeypatch):
        """That one would go out directly, and the site would see the real address."""
        _use_ports(20001, 20001)
        site = serve(monkeypatch, [Reply()])
        web.get_url(URL, b_use_proxy=False)
        web.get_url(URL)
        assert site.ports == [None, 20001]


class TestRotation:
    @pytest.mark.parametrize("problem", [TIMEOUT, Reply(429)], ids=["timeout", "rate limit"])
    def test_the_next_attempt_goes_through_another_port(self, monkeypatch, problem):
        _use_ports(20001, 20002)
        site = serve(monkeypatch, [problem])
        web.get_url(URL, max_retries=21)
        assert len(site.ports) == 21
        assert all(earlier != later for earlier, later in zip(site.ports, site.ports[1:]))

    def test_a_proxy_that_another_thread_has_changed_meanwhile_stays(self, monkeypatch):
        _use_ports(20001, 20009)

        def times_out(_request):
            web.proxies = _proxy(30000)
            return requests.ConnectTimeout("connection timed out")

        site = serve(monkeypatch, [times_out, Reply()])
        web.get_url(URL)
        assert site.ports[1] == 30000

    def test_a_trouble_that_is_not_of_the_proxy_does_not_change_it(self, monkeypatch):
        _use_ports(20001, 20009)
        site = serve(monkeypatch, [requests.exceptions.InvalidJSONError("not JSON"), Reply()])
        web.get_url(URL)
        assert site.ports[0] == site.ports[1]


class TestMarks:
    @pytest.mark.parametrize("answer, marked", [(Reply(), "last_used_dict"), (Reply(403), "failed_dict")], ids=["success", "block"])
    def test_the_proxy_that_was_used_is_marked_and_not_the_present_one(self, monkeypatch, answer, marked):
        _use_ports(20001, 20001, m_failed_dict={}, m_last_used_dict={})

        def answers(_request):
            web.proxies = _proxy(30000)  # another thread has rotated while this request was under way
            return answer

        serve(monkeypatch, [answers])
        web.get_url(URL, max_retries=1, blocking_statuses=(403,))
        assert list(getattr(web, marked)) == [joblib_hash(_proxy(20001))]


class TestBlocks:
    def test_the_next_attempt_uses_another_proxy_and_a_new_session(self, monkeypatch):
        _use_ports(20001, 20002, m_failed_dict={})
        site = serve(monkeypatch, [Reply(403, headers=("Set-Cookie: marked=1",)), Reply()])
        assert web.get_url(URL, blocking_statuses=(403,)).status_code == 200
        assert sorted(site.ports) == [20001, 20002]
        assert "Cookie" not in site.sent[1].headers

    def test_nothing_more_goes_through_a_blocked_proxy_when_there_is_no_other(self, monkeypatch, caplog):
        _use_ports(20001, 20001, m_failed_dict={}, m_max_proxy_wait_seconds=0)
        site = serve(monkeypatch, [Reply(403)])
        with caplog.at_level(logging.WARNING):
            assert web.get_url(URL, max_retries=3, blocking_statuses=(403,)).status_code == 403
            assert web.get_url(URL, max_retries=3, blocking_statuses=(403,)) is None
        assert site.ports == [20001]
        assert "no eligible proxy" in caplog.text

    @pytest.mark.parametrize("options", [{"max_retries": 1}, {"quit_on_blocking": True}], ids=["last attempt", "quit"])
    def test_a_call_that_is_over_does_not_wait_for_a_new_proxy(self, monkeypatch, pauses, options):
        """The next call gets one before it sends anything."""
        _use_ports(20001, 20001, m_failed_dict={}, m_max_proxy_wait_seconds=0)
        blocked = web.sess = requests.Session()
        web.proxies = _proxy(20001)
        serve(monkeypatch, [Reply(403)])
        web.get_url(URL, blocking_statuses=(403,), **options)
        assert pauses == []
        assert web.was_blocked is True
        assert web.sess is None and blocked is not None

    def test_two_threads_that_run_into_the_same_block_make_one_new_session(self, monkeypatch):
        """The second one finds the session replaced already; one more would waste a proxy."""
        _use_ports(20001, 20009, m_failed_dict={})

        def answers(_request):
            if len(site.sent) > 1:
                return Reply()
            web.handle_blocking("the other thread", proxies_used=web.proxies)
            answers.replacement = web.sess
            return Reply(403)

        site = serve(monkeypatch, [answers])
        assert web.get_url(URL, blocking_statuses=(403,)).status_code == 200
        assert web.sess is answers.replacement
        assert len(web.failed_dict) == 1


class TestWaitForAProxy:
    def test_the_limit_holds_for_a_whole_call(self, monkeypatch):
        """One fixed port that was blocked: without a limit the call waits for as long as the port rests, a day."""
        clock = {"now": dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)}

        class _Clock(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return clock["now"]

        def sleep(seconds):
            clock["now"] += dt.timedelta(seconds=seconds)

        monkeypatch.setattr(proxy_pool, "datetime", _Clock)
        monkeypatch.setattr(web, "sleep", sleep)
        web.set_params(m_failed_dict={}, m_last_used_dict={}, m_max_proxy_wait_seconds=12)
        web.connect(m_proxy_user="user", m_proxy_pass="pw", m_proxy_server="gate.example", m_proxy_port=20001)  # pragma: allowlist secret
        site = serve(monkeypatch, [Reply(403)])
        started = clock["now"]
        assert web.get_url(URL, blocking_statuses=(403,), max_retries=2).status_code == 403
        assert len(site.sent) == 1
        assert (clock["now"] - started).total_seconds() == 24  # once after the block and once in the second attempt


class _LockWithAMeeting:
    """The state lock; no thread goes on after its first look at the state before all of them have had theirs."""

    def __init__(self, n_threads):
        self._lock, self._meeting, self._own = threading.Lock(), threading.Barrier(n_threads), threading.local()

    def __enter__(self):
        self._lock.acquire()

    def __exit__(self, *_exc_info):
        self._lock.release()
        if not hasattr(self._own, "has_met"):
            self._own.has_met = True
            self._meeting.wait(timeout=30)


class TestNewSession:
    def test_the_template_of_the_caller_stays_as_it_is(self):
        template = {"User-Agent": "mine", "Accept": "*/*"}
        web.connect(m_template_headers=template)
        web.get_new_session(b_random_ua=True, b_use_proxy=False)
        assert {name.lower() for name in web.headers} == {"user-agent", "accept"}
        assert web.headers["user-agent"] == fetching._BROWSER_USER_AGENT
        web.get_new_session(b_random_ua=False, b_use_proxy=False)
        assert web.headers == template == {"User-Agent": "mine", "Accept": "*/*"}

    def test_the_present_session_goes_on_when_there_is_no_proxy_for_a_new_one(self):
        _use_ports(20001, 20001, m_failed_dict={}, m_max_proxy_wait_seconds=0)
        web.sess, web.headers, web.num_ip_queries = present = (requests.Session(), {"a": "b"}, 5)
        web.set_proxy_last_use_time(web.failed_dict, _proxy(20001))
        with pytest.raises(NoFreeProxyError):
            web.get_new_session()
        assert (web.sess, web.headers, web.num_ip_queries) == present

    def test_threads_that_find_the_budget_spent_together_make_one_session(self, monkeypatch):
        serve(monkeypatch, [Reply()])
        web.max_ip_queries, web.cur_max_ip_queries, web.num_ip_queries, web.sess = 100, 100, 101, requests.Session()
        n_threads, made, session = 8, [], requests.Session
        monkeypatch.setattr(web, "_state_lock", _LockWithAMeeting(n_threads))
        monkeypatch.setattr(web.requests, "Session", lambda: made.append(1) or session())  # requests.get() does not go through this name
        threads = [threading.Thread(target=web.get_url, args=(URL,), kwargs={"b_use_session": False}) for _ in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert made == [1]
