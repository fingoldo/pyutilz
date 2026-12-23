"""``get_url(idempotent=False)``: a request that must not be carried out twice goes out once, unless it certainly did not arrive."""

from __future__ import annotations

import logging
import socket
import ssl
import threading

import pytest

pytest.importorskip("requests")

import requests
from urllib3 import exceptions as urllib3_errors

import pyutilz.web.web as web
from pyutilz.web.exceptions import OutcomeUnknownError
from tests.web_site_support import Reply, fresh_state, redirect, serve

URL = "https://a.example/orders"


@pytest.fixture(autouse=True)
def pauses(monkeypatch):
    return fresh_state(monkeypatch)


def _order(url=URL, **options):
    return web.get_url(url, verb="post", json={"item": 1}, max_retries=3, **{"idempotent": False, **options})


def _unreachable(request=None):
    """What ``requests`` raises when nobody listens at the other end."""
    return requests.ConnectionError(urllib3_errors.MaxRetryError(None, URL, urllib3_errors.NewConnectionError(None, "refused")), request=request)


# --------------------------------------------------------------------------------------------------------------------
# Real connections: what an error looks like depends on the installed versions of requests and urllib3
# --------------------------------------------------------------------------------------------------------------------
def _read_request(client):
    """The first line of the request that arrives, after all of it has been read."""
    data = b""
    while b"\r\n\r\n" not in data:
        data += client.recv(65536)
    head, _, body = data.partition(b"\r\n\r\n")
    length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")), 0)
    while len(body) < length:
        body += client.recv(65536)
    return head.split(b"\r\n")[0].decode()


@pytest.fixture
def listen(monkeypatch):
    """Start a server on this machine that reads each request and then calls ``answer(connection)``. Returns its port and the list of what it has received."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")  # a proxy in the settings of Windows is left out as well
    monkeypatch.setattr(web, "timeout", 0.5)
    listeners = []

    def start(answer):
        listener = socket.create_server(("127.0.0.1", 0))
        listeners.append(listener)
        received = []

        def run():
            while True:
                try:
                    client, _ = listener.accept()
                except OSError:
                    return  # the test is over
                with client:
                    received.append(_read_request(client))
                    answer(client)

        threading.Thread(target=run, daemon=True).start()
        return listener.getsockname()[1], received

    yield start
    for listener in listeners:
        try:
            listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # Windows does not shut down a listening socket; closing it is enough there
        listener.close()


@pytest.fixture
def closed_port():
    """A port at which nobody listens, and which nobody else can take during the test."""
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        yield holder.getsockname()[1]


def _hang_up(_client):
    """Say nothing; the caller then closes the connection."""


class TestRealConnections:
    def _assert_sent_again(self, caplog, url):
        with caplog.at_level(logging.WARNING):
            assert _order(url) is None
        assert caplog.text.count("get_url attempt") == 3

    def test_nobody_listens(self, listen, closed_port, caplog):
        self._assert_sent_again(caplog, f"http://127.0.0.1:{closed_port}/orders")

    def test_nobody_listens_at_the_proxy(self, monkeypatch, listen, closed_port, caplog):
        monkeypatch.setattr(web, "proxies", {"https": f"http://127.0.0.1:{closed_port}"})
        self._assert_sent_again(caplog, URL)

    def test_the_proxy_does_not_open_a_tunnel(self, monkeypatch, listen, caplog):
        port, received = listen(lambda client: client.sendall(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n"))
        monkeypatch.setattr(web, "proxies", {"https": f"http://127.0.0.1:{port}"})
        self._assert_sent_again(caplog, URL)
        assert {line.split()[0] for line in received} == {"CONNECT"}

    @pytest.mark.parametrize("through_a_proxy", [False, True], ids=["direct", "proxy"])
    @pytest.mark.parametrize(
        "answer",
        [
            _hang_up,
            lambda _client: threading.Event().wait(1),
            lambda client: client.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nhalf"),
        ],
        ids=["connection closed", "no answer in time", "half an answer"],
    )
    def test_the_answer_is_lost(self, monkeypatch, listen, answer, through_a_proxy):
        port, received = listen(answer)
        url = f"http://127.0.0.1:{port}/orders"
        if through_a_proxy:
            url = "http://a.example/orders"
            monkeypatch.setattr(web, "proxies", {"http": f"http://127.0.0.1:{port}"})
        with pytest.raises(OutcomeUnknownError, match="not known whether the server has carried out the request"):
            _order(url)
        assert [line.split()[0] for line in received] == ["POST"]

    def test_by_default_it_is_sent_again(self, listen):
        port, received = listen(_hang_up)
        assert _order(f"http://127.0.0.1:{port}/orders", idempotent=True) is None
        assert len(received) == 3


# --------------------------------------------------------------------------------------------------------------------
# Prepared replies
# --------------------------------------------------------------------------------------------------------------------
class TestWhatIsSentAgain:
    def test_a_request_that_found_no_connection(self, monkeypatch):
        site = serve(monkeypatch, [_unreachable(), Reply(201)])
        assert _order().status_code == 201
        assert len(site.sent) == 2

    def test_a_request_to_a_server_whose_certificate_is_refused(self, monkeypatch):
        """The certificate is looked at before anything is sent."""
        refused = urllib3_errors.SSLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))
        site = serve(monkeypatch, [requests.exceptions.SSLError(urllib3_errors.MaxRetryError(None, URL, refused))])
        assert _order() is None
        assert len(site.sent) == 3

    def test_a_request_when_there_was_no_proxy_to_send_it_through(self, monkeypatch):
        site = serve(monkeypatch, [Reply(201)])
        sessions = [ConnectionError("the proxy service does not answer"), None]
        real = web.get_new_session

        def flaky(**options):
            problem = sessions.pop(0)
            if problem is not None:
                raise problem
            real(**options)

        monkeypatch.setattr(web, "get_new_session", flaky)
        assert _order().status_code == 201
        assert len(site.sent) == 1

    @pytest.mark.parametrize("status, options", [(429, {}), (503, {"retry_statuses": (503,)}), (403, {"blocking_statuses": (403,)})])
    def test_a_request_that_the_server_refused_with_a_status_meant_for_that(self, monkeypatch, status, options):
        site = serve(monkeypatch, [Reply(status), Reply(201)])
        assert _order(**options).status_code == 201
        assert len(site.sent) == 2


class TestWhatIsNotSentAgain:
    def test_a_request_with_a_server_error(self, monkeypatch):
        """Without ``idempotent=False`` a list of blocking statuses makes every other error status count as passing."""
        site = serve(monkeypatch, [Reply(500), Reply(201)])
        assert _order(blocking_statuses=(403,)).status_code == 500
        assert len(site.sent) == 1

    def test_a_request_after_which_the_page_with_the_result_cannot_be_reached(self, monkeypatch):
        site = serve(monkeypatch, {URL: redirect("https://b.example/done"), "https://b.example/done": lambda request: _unreachable(request)})
        with pytest.raises(OutcomeUnknownError):
            _order()
        assert [sent.method for sent in site.sent] == ["POST", "GET"]

    def test_a_server_that_only_names_another_address_has_done_nothing(self, monkeypatch):
        site = serve(monkeypatch, {URL: redirect("https://b.example/orders", status=307), "https://b.example/orders": lambda request: _unreachable(request)})
        assert _order() is None
        assert [sent.method for sent in site.sent] == ["POST", "POST"] * 3


class TestTheError:
    def test_it_comes_at_once(self, monkeypatch, pauses):
        monkeypatch.setattr(web, "delay", 5)
        serve(monkeypatch, [requests.ConnectionError("aborted")])
        with pytest.raises(OutcomeUnknownError):
            _order()
        assert pauses == []

    def test_it_names_the_cause_without_the_secrets_of_the_address(self, monkeypatch):
        cause = requests.ConnectionError(f"Read timed out: {URL}?token=s3cret")
        serve(monkeypatch, [cause])
        with pytest.raises(OutcomeUnknownError, match="Read timed out") as info:
            _order(f"{URL}?token=s3cret")
        assert info.value.__cause__ is cause
        assert "s3cret" not in str(info.value)

    def test_nothing_that_repeats_calls_after_a_network_error_catches_it(self):
        assert not issubclass(OutcomeUnknownError, OSError)

    def test_the_next_request_goes_through_another_proxy(self, monkeypatch):
        site = serve(monkeypatch, [requests.ConnectionError("Connection broken"), Reply()])
        web.set_proxy("u", "p", "proxy.example", 8000, 8001)
        with pytest.raises(OutcomeUnknownError):
            _order()
        _order()
        assert sorted(site.ports) == [8000, 8001]
