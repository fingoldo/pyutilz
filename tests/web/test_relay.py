"""Behaviour of ``pyutilz.web.proxy.relay.ProxyRelay``: whatever a program sends to its port reaches the proxy with the user name and the password added, and
when the proxy cannot be used the program gets an error, not a question for the password. The proxy of these tests runs on this machine; nothing goes out."""

from __future__ import annotations

import base64
import http.client
import http.server
import logging
import socket
import threading
import time
from typing import Optional

import pytest

from pyutilz.web.proxy import ProxyRelay, relay as relay_module

_SECONDS = 20  # for one answer; everything happens on this machine


class _Proxy(http.server.BaseHTTPRequestHandler):
    """Wants the account of its server. Answers requests itself, and CONNECT with a tunnel to somebody who sends everything back in upper case."""

    protocol_version = "HTTP/1.1"

    def _refused(self) -> bool:
        given = self.headers.get_all("Proxy-Authorization") or []
        self.server.seen.append((self.command, self.path, given))
        if given == [self.server.account]:
            return False
        self.send_response(407)
        self.send_header("Proxy-Authenticate", 'Basic realm="gate"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def do_GET(self) -> None:
        if self._refused():
            return
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"page"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.do_GET()

    def do_CONNECT(self) -> None:
        if self._refused():
            return
        self.send_response(200, "Connection established")
        self.end_headers()
        while True:
            data = self.connection.recv(65536)
            if not data:
                break
            self.connection.sendall(data.upper())
        self.close_connection = True

    def log_message(self, *_args) -> None:
        """Nothing on the console."""


def _account(user: str, password: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


@pytest.fixture
def proxy():
    """A proxy that lets in ``us"er`` with a password full of characters that mean something elsewhere."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Proxy)
    server.daemon_threads = True
    server.password = 'p"a\\\\ss:/#@%\u0444'
    server.account = _account('us"er', server.password)
    server.seen = []
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def relay(proxy):
    with ProxyRelay("127.0.0.1", proxy.server_port, 'us"er', proxy.password) as opened:
        yield opened


def _ask(port: int, method: str = "GET", url: str = "http://site.example/a", body: bytes = b"", headers: Optional[dict] = None) -> tuple:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=_SECONDS)
    try:
        connection.request(method, url, body=body or None, headers=headers or {})
        answer = connection.getresponse()
        return answer.status, b"".join(answer)
    finally:
        connection.close()


def _tunnel(port: int) -> socket.socket:
    connection = socket.create_connection(("127.0.0.1", port), timeout=_SECONDS)
    connection.sendall(b"CONNECT site.example:443 HTTP/1.1\r\nHost: site.example:443\r\nProxy-Connection: keep-alive\r\n\r\n")
    return connection


def _wait_until(true) -> bool:
    end = time.monotonic() + _SECONDS
    while not true() and time.monotonic() < end:
        time.sleep(0.02)  # wallclock-ok: polls a relay thread, under a deadline
    return true()


class TestThroughTheProxy:
    def test_each_request_carries_the_account(self, proxy, relay):
        assert _ask(relay.port) == (200, b"page")
        assert _ask(relay.port, url="http://site.example/b") == (200, b"page")
        assert proxy.seen == [("GET", "http://site.example/a", [proxy.account]), ("GET", "http://site.example/b", [proxy.account])]

    def test_an_account_of_the_program_is_replaced(self, proxy, relay):
        assert _ask(relay.port, headers={"Proxy-Authorization": _account("some", "body")}) == (200, b"page")

    def test_a_long_body_arrives_in_full_in_both_directions(self, relay):
        body = bytes(range(256)) * 4000
        assert _ask(relay.port, "POST", body=body) == (200, body)

    def test_the_second_request_of_a_connection_is_not_sent_without_the_account(self, proxy, relay):
        """The proxy would keep the connection open; only the first request on it got the account, so the program has to open another one."""
        connection = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=_SECONDS)
        for path in ("/1", "/2"):
            connection.request("GET", f"http://site.example{path}")
            answer = connection.getresponse()
            assert (answer.status, answer.getheader("Connection"), answer.read()) == (200, "close", b"page")
        connection.close()
        assert [given for _method, _url, given in proxy.seen] == [[proxy.account]] * 2

    def test_a_tunnel_passes_everything_on_in_both_directions(self, proxy, relay):
        with _tunnel(relay.port) as connection:
            stream = connection.makefile("rb")
            assert stream.readline() == b"HTTP/1.1 200 Connection established\r\n"
            while stream.readline() != b"\r\n":
                pass
            for data in (b"hello", b"x" * 200_000):
                threading.Thread(target=connection.sendall, args=(data,), daemon=True).start()
                assert stream.read(len(data)) == data.upper()
        assert proxy.seen == [("CONNECT", "site.example:443", [proxy.account])]

    def test_a_tunnel_ends_on_both_sides_when_the_program_goes_away(self, relay):
        connection = _tunnel(relay.port)
        connection.recv(100)
        name = f"proxy-relay-{relay.port}"
        assert sum(thread.name == name for thread in threading.enumerate()) == 3  # one waits for connections, two copy
        connection.close()
        assert _wait_until(lambda: sum(thread.name == name for thread in threading.enumerate()) == 1)


class TestAProxyThatCannotBeUsed:
    @pytest.mark.parametrize("ask", [_ask, lambda port: _tunnel_answer(port)], ids=["request", "tunnel"])
    def test_a_refused_account_is_an_error_and_not_a_question(self, proxy, caplog, ask):
        """A browser that gets the 407 itself asks its user for the account, and the page waits for ever."""
        with ProxyRelay("127.0.0.1", proxy.server_port, "somebody", "wrong-word") as opened, caplog.at_level(logging.WARNING, logger=relay_module.__name__):
            assert ask(opened.port)[0] == 502
            assert ask(opened.port)[0] == 502
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 1  # the second time is no news
        assert "does not accept the user name and the password" in messages[0]
        assert "somebody" not in messages[0] and "wrong-word" not in messages[0]

    def test_a_proxy_that_is_down_is_an_error(self, caplog):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        with ProxyRelay("127.0.0.1", port, "u", "p") as opened, caplog.at_level(logging.WARNING, logger=relay_module.__name__):
            assert _ask(opened.port) == (502, b"The proxy could not be used.")
        assert "cannot be reached" in caplog.text

    def test_a_proxy_that_hangs_up_is_an_error(self, caplog):
        with socket.create_server(("127.0.0.1", 0)) as rude:

            def hang_up() -> None:
                connection, _address = rude.accept()
                connection.recv(65536)
                connection.close()

            threading.Thread(target=hang_up, daemon=True).start()
            with ProxyRelay("127.0.0.1", rude.getsockname()[1], "u", "p") as opened, caplog.at_level(logging.WARNING, logger=relay_module.__name__):
                assert _ask(opened.port)[0] == 502
        assert "without an answer" in caplog.text


def _tunnel_answer(port: int) -> tuple:
    with _tunnel(port) as connection:
        answer = http.client.HTTPResponse(connection, method="CONNECT")
        answer.begin()
        return answer.status, b""


class TestLife:
    def test_nobody_outside_this_machine_can_connect(self, relay):
        assert relay._listener.getsockname() == ("127.0.0.1", relay.port)
        assert relay.address == f"127.0.0.1:{relay.port}"

    def test_after_close_no_connection_is_taken(self, proxy):
        opened = ProxyRelay("127.0.0.1", proxy.server_port, 'us"er', proxy.password)
        assert _ask(opened.port)[0] == 200
        opened.close()
        opened.close()

        def refused() -> bool:
            try:
                socket.create_connection(("127.0.0.1", opened.port), timeout=1.0).close()
            except OSError:
                return True
            return False

        assert _wait_until(refused)
        assert _wait_until(lambda: not any(thread.name == f"proxy-relay-{opened.port}" for thread in threading.enumerate()))

    def test_a_connection_without_a_request_does_no_harm(self, relay):
        socket.create_connection(("127.0.0.1", relay.port), timeout=_SECONDS).close()
        assert _ask(relay.port)[0] == 200

    def test_a_failure_to_take_a_connection_does_not_end_the_relay(self, relay, monkeypatch, caplog):
        starts = []
        real = relay._start

        def no_thread_the_first_time(work, *args) -> None:
            starts.append(work)
            if len(starts) == 1:
                raise RuntimeError("can't start new thread")
            real(work, *args)

        monkeypatch.setattr(relay, "_start", no_thread_the_first_time)
        with caplog.at_level(logging.WARNING, logger=relay_module.__name__):
            with pytest.raises((http.client.HTTPException, OSError)):
                _ask(relay.port)
            assert _ask(relay.port)[0] == 200
        assert "can't start new thread" in caplog.text
