"""A proxy without a password on this machine, in front of one that wants a user name and a password.

Chrome takes no account for a proxy on its command line. The usual way round that was an extension that answers the question for the password, but a
current Chrome (seen with version 159) does not load an extension that ChromeDriver hands it, of either manifest version, and says nothing about it: the
browser then went to every site from the machine's own address. With a relay no extension is needed. The browser is told to use a port on 127.0.0.1,
and everything that arrives there is passed on to the proxy with the account added. When the relay or the proxy fails, the pages fail too; there is no
way around them.
"""

from __future__ import annotations

import base64
import logging
import socket
import threading
import time
from typing import Any, Callable, Optional, Tuple

_log = logging.getLogger(__name__)

__all__ = ["ProxyRelay"]

# How long the proxy may take to accept a connection.
_CONNECT_SECONDS = 30.0

# The lines of a request or an answer up to the empty line may not be longer than this.
_MAX_HEAD_BYTES = 256 * 1024

_CHUNK_BYTES = 64 * 1024

# Pause after a connection could not be taken, for example because the process has too many files open.
_ACCEPT_RETRY_SECONDS = 0.2

_BAD_GATEWAY = b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nContent-Length: 28\r\nConnection: close\r\n\r\nThe proxy could not be used."


class ProxyRelay:
    """Listens on ``127.0.0.1:<port>`` and passes every request on to the proxy ``host:port`` with the user name and the password added.

    The account is kept in memory and sent to the proxy only. While the relay is open, any program on this machine can use the proxy through it without
    knowing the password, so :meth:`close` it together with the program that it was opened for. Connections that are open at that moment go on until one
    of the two ends closes them.

    >>> with ProxyRelay("gate.example.com", 7000, "user", "word") as relay:  # doctest: +SKIP
    ...     options.add_argument(f"--proxy-server={relay.address}")
    """

    def __init__(self, host: str, port: int, user: str, password: str) -> None:
        self._upstream = (host, port)
        self._account = b"Proxy-Authorization: Basic " + base64.b64encode(f"{user}:{password}".encode())
        self._closed = False
        self._last_problem: Optional[str] = None
        self._listener = socket.create_server(("127.0.0.1", 0), backlog=128)
        self.port: int = self._listener.getsockname()[1]
        self._start(self._accept)

    @property
    def address(self) -> str:
        """``127.0.0.1:<port>``, the address of the proxy to give to a browser."""
        return f"127.0.0.1:{self.port}"

    def close(self) -> None:
        """Take no more connections. Can be called more than once and from any thread, and does not wait."""
        if self._closed:
            return
        self._closed = True
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=1.0).close()  # wakes the thread that waits for a connection
        except OSError as e:
            _log.debug("The proxy relay on port %d was gone already: %s", self.port, e)

    def __enter__(self) -> "ProxyRelay":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _start(self, work: Callable[..., None], *args: Any) -> None:
        """Run ``work`` in a thread that does not keep the program from ending."""
        threading.Thread(target=work, args=args, daemon=True, name=f"proxy-relay-{self.port}").start()

    def _accept(self) -> None:
        """Take the connections of the browser, each in a thread of its own, until the relay is closed."""
        with self._listener:
            while not self._closed:
                browser: Optional[socket.socket] = None
                try:
                    browser, _address = self._listener.accept()
                    if not self._closed:
                        self._start(self._serve, browser)
                        browser = None  # belongs to its thread now
                except (OSError, RuntimeError) as e:  # one connection that cannot be taken must not end the relay; RuntimeError: no more threads
                    self._report(f"a connection could not be taken: {e}")
                    time.sleep(_ACCEPT_RETRY_SECONDS)
                finally:
                    if browser is not None:
                        browser.close()

    def _serve(self, browser: socket.socket) -> None:
        """One connection of the browser: a tunnel (CONNECT, which is every https page), or a single request with its answer."""
        with browser:
            try:
                head, rest = _read_head(browser)
                if not head:  # Chrome opens connections in advance and closes those that it does not need
                    return
                upstream = self._connect()
                if upstream is None:
                    browser.sendall(_BAD_GATEWAY)
                    return
                with upstream:
                    self._pass_on(browser, upstream, head, rest)
            except OSError as e:
                _log.debug("A connection through the proxy relay on port %d has ended: %s: %s", self.port, type(e).__name__, e)

    def _connect(self) -> Optional[socket.socket]:
        """A connection to the proxy, or None after a warning."""
        try:
            upstream = socket.create_connection(self._upstream, timeout=_CONNECT_SECONDS)
        except OSError as e:
            self._report(f"it cannot be reached: {type(e).__name__}: {e}")
            return None
        upstream.settimeout(None)
        return upstream

    def _pass_on(self, browser: socket.socket, upstream: socket.socket, head: bytes, rest: bytes) -> None:
        """Send the request with the account to the proxy, and copy in both directions until one of the two ends closes its connection."""
        for connection in (browser, upstream):
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tunnel = head.startswith(b"CONNECT ")
        upstream.sendall(_rewritten(head, keep_open=tunnel, extra=self._account) + rest)
        self._start(_copy, browser, upstream)
        answer, rest = _read_head(upstream)
        status = answer.split(b" ", 2)[1:2]
        if status == [b"407"]:
            # Not passed on: the browser does not know the account, so it would ask the user for one and the page would hang.
            self._report("it does not accept the user name and the password")
        elif answer:
            self._last_problem = None
            browser.sendall((answer + b"\r\n\r\n" if tunnel else _rewritten(answer, keep_open=False)) + rest)
            _copy(upstream, browser)
            return
        else:
            self._report("it closed the connection without an answer")
        browser.sendall(_BAD_GATEWAY)
        _end(browser, upstream)

    def _report(self, problem: str) -> None:
        """Log what is wrong with the proxy; the same problem again is logged only after something has worked in between."""
        if problem != self._last_problem:
            self._last_problem = problem
            _log.warning("Proxy %s:%s, used through port %d of this machine: %s", *self._upstream, self.port, problem)


def _read_head(connection: socket.socket) -> Tuple[bytes, bytes]:
    """The lines of a request or an answer without the empty line that ends them, and what has arrived after it. Both are empty when the end does not come."""
    received = b""
    while len(received) < _MAX_HEAD_BYTES:
        data = connection.recv(_CHUNK_BYTES)
        if not data:
            break
        received += data
        head, end, rest = received.partition(b"\r\n\r\n")
        if end:
            return head, rest
    return b"", b""


def _rewritten(head: bytes, *, keep_open: bool, extra: bytes = b"") -> bytes:
    """``head`` with the line ``extra`` and the empty line at its end.

    Unless it opens a tunnel, a connection carries one request only (``keep_open=False``): the account has to be added to each request, and after the first
    one nobody here follows where the next one begins.
    """
    first, *lines = head.split(b"\r\n")
    dropped = {b"proxy-authorization"} if keep_open else {b"proxy-authorization", b"proxy-connection", b"connection", b"keep-alive"}
    kept = [line for line in lines if line.partition(b":")[0].strip().lower() not in dropped]
    added = [line for line in (extra, b"" if keep_open else b"Connection: close") if line]
    return b"\r\n".join([first, *kept, *added, b"", b""])


def _copy(source: socket.socket, sink: socket.socket) -> None:
    """Pass on what arrives at ``source`` until one of the two connections ends, then end both: that also ends the copying in the other direction."""
    try:
        while True:
            data = source.recv(_CHUNK_BYTES)
            if not data:
                break
            sink.sendall(data)
    except OSError as e:
        _log.debug("A connection of the proxy relay broke: %s: %s", type(e).__name__, e)
    finally:
        _end(source, sink)


def _end(*connections: socket.socket) -> None:
    """End each connection for both directions. Closing alone would not wake a thread that waits for data from it."""
    for connection in connections:
        try:
            connection.shutdown(socket.SHUT_RDWR)
        except OSError as e:  # noqa: PERF203 -- the others have to be ended as well
            _log.debug("A connection of the proxy relay had ended already: %s", e)
