"""``download_to_file`` and ``download_in_parallel``: where a redirect may lead and what goes along, what is left on the disk after a failure, and what the
caller and the log get to know. The network is a set of prepared replies, see ``tests/web_site_support.py``."""

from __future__ import annotations

import logging
import os
import sys
import threading

import pytest

pytest.importorskip("requests")

import requests

import pyutilz.web.web as web
from pyutilz.web.exceptions import UnsafeURLError
from pyutilz.web.web import downloads
from tests.web_site_support import Reply, fresh_state, redirect, serve

A, B, OTHER = "https://a.example/file", "https://a.example/moved/file", "https://b.example/file"


@pytest.fixture(autouse=True)
def pauses(monkeypatch):
    return fresh_state(monkeypatch)


def _by_file(url, headers=None):
    """The body that ``download_to_file`` stores, None when it fails."""
    path = os.path.join(_by_file.folder, "stored")
    return open(path, "rb").read() if web.download_to_file(url, path, headers=headers, max_attempts=1) else None


def _by_batch(url, headers=None):
    """The body that ``download_in_parallel`` hands to its function, None when it reports the address as failed."""
    bodies = []
    failed = web.download_in_parallel([url], lambda response, _url: bodies.append(response.content), headers=headers)
    assert failed == ([] if bodies else [url])
    return bodies[0] if bodies else None


@pytest.fixture(params=[_by_file, _by_batch], ids=["file", "batch"])
def fetch(request, tmp_path):
    """Both ways to download, behind one signature."""
    _by_file.folder = str(tmp_path)
    return request.param


class TestWhereARedirectMayLead:
    @pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
    def test_it_is_followed(self, fetch, monkeypatch, status):
        site = serve(monkeypatch, {A: redirect("/moved/file", status=status), B: Reply(body=b"content")})
        assert fetch(A) == b"content"
        assert site.urls == [A, B]

    @pytest.mark.parametrize("target", ["http://a.example/file", "http://b.example/file", "ftp://a.example/file", "file:///etc/passwd"])
    def test_nothing_is_sent_to_an_address_that_is_not_allowed(self, fetch, monkeypatch, target):
        site = serve(monkeypatch, {A: redirect(target)})
        assert fetch(A) is None
        assert site.urls == [A]

    def test_plain_http_may_go_on_to_plain_http(self, fetch, monkeypatch):
        serve(monkeypatch, {"http://a.example/x": redirect("http://a.example/y"), "http://a.example/y": Reply(body=b"content")})
        assert fetch("http://a.example/x") == b"content"

    def test_after_https_there_is_no_way_back_by_a_detour(self, fetch, monkeypatch):
        site = serve(monkeypatch, {A: redirect(OTHER), OTHER: redirect("http://c.example/")})
        assert fetch(A) is None
        assert site.urls == [A, OTHER]

    @pytest.mark.parametrize("n_redirects, arrives", [(downloads.MAX_REDIRECTS, True), (downloads.MAX_REDIRECTS + 1, False)])
    def test_the_chain_is_limited_while_it_is_followed(self, fetch, monkeypatch, n_redirects, arrives):
        address = "https://a.example/{}".format
        site = serve(monkeypatch, {**{address(n): redirect(address(n + 1)) for n in range(n_redirects)}, address(n_redirects): Reply(body=b"content")})
        assert fetch(address(0)) == (b"content" if arrives else None)
        assert len(site.urls) == downloads.MAX_REDIRECTS + 1

    def test_a_redirect_that_names_no_address_is_a_failure(self, fetch, monkeypatch):
        serve(monkeypatch, {A: Reply(302, b"where to?")})
        assert fetch(A) is None


class TestWhatGoesAlong:
    HEADERS = {"Authorization": "Bearer t0ken", "X-Api-Key": "k3y", "Cookie": "own=1", "Accept-Language": "de"}  # pragma: allowlist secret

    def test_credentials_stay_with_the_host_they_were_given_for(self, fetch, monkeypatch):
        site = serve(monkeypatch, {A: redirect(OTHER), OTHER: Reply(body=b"content")})
        given = dict(self.HEADERS)
        assert fetch(A, given) == b"content"
        first, second = (sent.headers for sent in site.sent)
        assert {name: first.get(name) for name in self.HEADERS} == self.HEADERS
        assert {name: second.get(name) for name in self.HEADERS} == {**dict.fromkeys(self.HEADERS), "Accept-Language": "de"}
        assert given == self.HEADERS

    def test_within_the_host_they_go_along(self, fetch, monkeypatch):
        site = serve(monkeypatch, {A: redirect(B), B: Reply(body=b"content")})
        assert fetch(A, self.HEADERS) == b"content"
        assert {name: site.sent[1].headers.get(name) for name in self.HEADERS} == self.HEADERS

    def test_the_way_back_to_the_first_host_does_not_bring_them_back(self, fetch, monkeypatch):
        site = serve(monkeypatch, {A: redirect(OTHER), OTHER: redirect(B), B: Reply(body=b"content")})
        assert fetch(A, self.HEADERS) == b"content"
        assert "Authorization" not in site.sent[2].headers and "X-Api-Key" not in site.sent[2].headers

    def test_cookies_set_on_the_way_are_sent_where_they_belong(self, fetch, monkeypatch):
        site = serve(monkeypatch, {A: redirect(B, "Set-Cookie: seen=1; Path=/"), B: redirect(OTHER, "Set-Cookie: more=2; Path=/"), OTHER: Reply(body=b"content")})
        assert fetch(A) == b"content"
        assert [sent.headers.get("Cookie") for sent in site.sent] == [None, "seen=1", None]

    def test_they_join_the_cookies_of_the_caller_and_replace_those_of_the_same_name(self, fetch, monkeypatch):
        site = serve(monkeypatch, {A: redirect(B, "Set-Cookie: seen=new; Path=/"), B: Reply(body=b"content")})
        assert fetch(A, {"cookie": "own=1; seen=old"}) == b"content"
        assert [sent.headers.get("Cookie") or sent.headers.get("cookie") for sent in site.sent] == ["own=1; seen=old", "own=1; seen=new"]

    @pytest.mark.parametrize("target, kept", [(B, True), (OTHER, False)])
    def test_the_account_in_an_address_is_used_on_its_host_only(self, fetch, monkeypatch, target, kept):
        site = serve(monkeypatch, {A: redirect(target), target: Reply(body=b"content")})
        assert fetch(A.replace("https://", "https://user:pw@")) == b"content"  # pragma: allowlist secret
        assert site.sent[0].headers["Authorization"].startswith("Basic ")
        assert (site.sent[1].headers.get("Authorization") == site.sent[0].headers["Authorization"]) is kept


class TestTheFileOnDisk:
    FAILURES = {
        "outage": Reply(503, b"<html>try later</html>"),
        "no connection": requests.ConnectionError("no route"),
        "refused redirect": redirect("http://a.example/file"),
        "body cut short": Reply(body=b"first half", missing=10),
    }

    @pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES)
    def test_a_failure_leaves_the_older_file_and_nothing_else(self, monkeypatch, tmp_path, failure):
        path = tmp_path / "model.bin"
        path.write_bytes(b"older version")
        site = serve(monkeypatch, [failure])
        assert web.download_to_file(A, str(path), max_attempts=3) is False
        assert len(site.sent) == 3
        assert path.read_bytes() == b"older version"
        assert os.listdir(tmp_path) == ["model.bin"]

    @pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES)
    def test_where_there_was_no_file_there_is_none_afterwards(self, monkeypatch, tmp_path, failure):
        serve(monkeypatch, [failure])
        assert web.download_to_file(A, str(tmp_path / "model.bin"), max_attempts=2) is False
        assert os.listdir(tmp_path) == []

    def test_the_name_shows_the_older_version_until_the_new_one_is_complete(self, monkeypatch, tmp_path):
        path = tmp_path / "model.bin"
        path.write_bytes(b"older version")
        seen = []
        chunks = requests.Response.iter_content

        def watched(self, chunk_size=1, decode_unicode=False):
            for chunk in chunks(self, 4, decode_unicode):
                seen.append(path.read_bytes())
                yield chunk

        serve(monkeypatch, [Reply(body=b"new version")])
        monkeypatch.setattr(requests.Response, "iter_content", watched)
        assert web.download_to_file(A, str(path)) is True
        assert set(seen) == {b"older version"} and len(seen) > 1
        assert path.read_bytes() == b"new version"
        assert os.listdir(tmp_path) == ["model.bin"]

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no permission bits to keep")
    def test_the_permissions_of_the_older_file_are_kept(self, monkeypatch, tmp_path):
        path = tmp_path / "model.bin"
        path.write_bytes(b"older version")
        path.chmod(0o640)
        serve(monkeypatch, [Reply(body=b"new version")])
        assert web.download_to_file(A, str(path)) is True
        assert path.stat().st_mode & 0o777 == 0o640

    def test_a_symbolic_link_stays_one(self, monkeypatch, tmp_path):
        (tmp_path / "target").write_bytes(b"older version")
        link = tmp_path / "link"
        try:
            link.symlink_to(tmp_path / "target")
        except OSError as e:
            pytest.skip(f"this account may not create symbolic links: {e}")
        serve(monkeypatch, [Reply(body=b"new version")])
        assert web.download_to_file(A, str(link)) is True
        assert link.is_symlink() and (tmp_path / "target").read_bytes() == b"new version"

    def test_a_device_is_written_into_and_not_replaced(self, monkeypatch):
        serve(monkeypatch, [Reply(body=b"content")])
        monkeypatch.setattr(downloads, "_replace_with_retry", lambda *_args: pytest.fail("replaced the null device"))
        assert web.download_to_file(A, os.devnull) is True

    @pytest.mark.parametrize("obstacle", [("access", False), ("ismount", True)], ids=["folder takes no new files", "file is mounted by itself"])
    def test_a_file_that_cannot_be_replaced_is_written_into(self, monkeypatch, tmp_path, obstacle):
        path = tmp_path / "model.bin"
        path.write_bytes(b"older version")
        name, answer = obstacle
        monkeypatch.setattr(downloads.os if name == "access" else downloads.os.path, name, lambda *_args: answer)
        monkeypatch.setattr(downloads, "_replace_with_retry", lambda *_args: pytest.fail("tried to replace it"))
        serve(monkeypatch, [Reply(body=b"new version")])
        assert web.download_to_file(A, str(path)) is True
        assert path.read_bytes() == b"new version"

    def test_nothing_is_requested_for_an_address_that_is_not_http(self, monkeypatch, tmp_path):
        site = serve(monkeypatch, [Reply()])
        with pytest.raises(UnsafeURLError):
            web.download_to_file("ftp://a.example/file", str(tmp_path / "model.bin"))
        assert site.sent == []


class TestAttemptsAndReasons:
    def test_the_log_names_the_status(self, monkeypatch, tmp_path, caplog):
        site = serve(monkeypatch, [Reply(404, b"not here")])
        with caplog.at_level(logging.ERROR):
            assert web.download_to_file(A, str(tmp_path / "x"), max_attempts=2) is False
        assert len(site.sent) == 2
        assert caplog.text.count("unexpected status 404") == 2
        assert "not defined" not in caplog.text

    @pytest.mark.parametrize("max_attempts", [0, -1])
    def test_there_is_at_least_one_attempt(self, monkeypatch, tmp_path, max_attempts):
        serve(monkeypatch, [Reply(body=b"content")])
        assert web.download_to_file(A, str(tmp_path / "x"), max_attempts=max_attempts) is True

    def test_there_is_one_pause_fewer_than_attempts(self, monkeypatch, tmp_path, pauses):
        serve(monkeypatch, [Reply(503)])
        assert web.download_to_file(A, str(tmp_path / "x"), max_attempts=3) is False
        assert len(pauses) == 2

    @pytest.mark.parametrize("problem", [Reply(403), requests.ConnectionError(f"HTTPSConnectionPool: {A}?token=s3cret refused"), redirect("http://a.example/?token=s3cret")])
    def test_credentials_in_the_address_do_not_reach_the_log(self, fetch, monkeypatch, caplog, problem):
        serve(monkeypatch, [problem])
        with caplog.at_level(logging.DEBUG, logger="pyutilz"):
            assert fetch(f"{A}?token=s3cret") is None
        assert "a.example/file" in caplog.text
        assert "s3cret" not in caplog.text


class TestABatch:
    def test_the_function_sees_the_answers_in_the_order_of_the_addresses(self, monkeypatch):
        """The redirected one arrives last."""
        serve(monkeypatch, {A: redirect(B), B: Reply(body=b"first"), OTHER: Reply(body=b"second")})
        seen = []
        assert web.download_in_parallel([A, OTHER], lambda response, url: seen.append((url, response.content))) == []
        assert seen == [(A, b"first"), (OTHER, b"second")]

    def test_a_response_tells_how_it_was_reached(self, monkeypatch):
        serve(monkeypatch, {A: redirect(B), B: Reply(body=b"content")})
        seen = []
        web.download_in_parallel([A], lambda response, _url: seen.append((response.url, [earlier.status_code for earlier in response.history])))
        assert seen == [(B, [302])]

    def test_the_status_in_the_log_is_the_one_at_the_end_of_the_redirects(self, monkeypatch, caplog):
        serve(monkeypatch, {A: redirect(B, status=301), B: Reply(404)})
        with caplog.at_level(logging.ERROR):
            assert web.download_in_parallel([A], lambda *_args: None) == [A]
        assert "status_code=404" in caplog.text and "301" not in caplog.text

    def test_one_failure_does_not_stop_the_others(self, monkeypatch):
        """A refused address, a broken connection, half a body and an exception in the function are all reported, and the good one is delivered."""
        bad = [f"https://a.example/{n}" for n in range(3)]
        replies = {bad[0]: requests.ConnectionError("no route"), bad[1]: Reply(body=b"half", missing=4), bad[2]: Reply(body=b"poison"), A: Reply(body=b"content")}
        serve(monkeypatch, replies)
        seen = []

        def take(response, _url):
            if response.content == b"poison":
                raise RuntimeError("cannot parse it")
            seen.append(response.content)

        assert web.download_in_parallel(["file:///etc/passwd", *bad, A], take) == ["file:///etc/passwd", *bad]
        assert seen == [b"content"]

    def test_the_reason_of_a_failure_is_in_the_log(self, monkeypatch, caplog):
        serve(monkeypatch, {A: requests.ConnectionError("no route to host"), OTHER: redirect("http://b.example/file")})
        with caplog.at_level(logging.ERROR):
            assert web.download_in_parallel([A, OTHER], lambda *_args: None) == [A, OTHER]
        assert "ConnectionError: no route to host" in caplog.text
        assert "RedirectRefusedError: redirect from https to http" in caplog.text

    def test_the_rest_of_the_process_is_left_alone(self, monkeypatch):
        """The import of ``grequests`` replaces the sockets, ``time.sleep`` and ``subprocess`` for everybody in the process, also for other threads."""
        monkeypatch.setitem(sys.modules, "grequests", None)  # an import raises ImportError
        serve(monkeypatch, {A: Reply(body=b"content")})
        assert web.download_in_parallel([A], lambda *_args: None) == []

    @pytest.mark.parametrize("n_threads, at_once", [(1, 1), (3, 3), (0, 6)])
    def test_as_many_are_fetched_at_once_as_were_asked_for(self, monkeypatch, n_threads, at_once):
        """With fewer the barrier would not open; with more it would not fit the number of addresses."""
        barrier, busy, most = threading.Barrier(at_once, timeout=10), [], []

        def answer(_request):
            busy.append(1)
            most.append(len(busy))
            barrier.wait()
            busy.pop()
            return Reply(body=b"content")

        urls = [f"https://a.example/{n}" for n in range(6)]
        serve(monkeypatch, dict.fromkeys(urls, answer))
        assert web.download_in_parallel(urls, lambda *_args: None, nparallel_downloads=n_threads) == []
        assert max(most) == at_once

    def test_the_function_runs_in_the_thread_of_the_caller(self, monkeypatch):
        """It may use a database connection or a progress bar that belong to that thread."""
        serve(monkeypatch, [Reply(body=b"content")])
        threads = []
        web.download_in_parallel([A, B, OTHER], lambda *_args: threads.append(threading.current_thread()))
        assert threads == [threading.current_thread()] * 3

    def test_after_an_interruption_nothing_more_is_requested(self, monkeypatch):
        urls = [f"https://a.example/{n}" for n in range(200)]
        first_is_done, interrupted = threading.Event(), threading.Event()

        def answer(request):
            if first_is_done.is_set():
                interrupted.wait(10)
            first_is_done.set()
            return Reply(body=b"content")

        def stop(*_args):
            threading.Timer(0.3, interrupted.set).start()
            raise KeyboardInterrupt

        site = serve(monkeypatch, dict.fromkeys(urls, answer))
        with pytest.raises(KeyboardInterrupt):
            web.download_in_parallel(urls, stop, nparallel_downloads=1)
        assert len(site.sent) < len(urls)  # two of them, unless this machine is so busy that the interruption takes effect late
