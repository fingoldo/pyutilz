"""Keeps the test suite on this machine, see ``NetworkGuard``. ``tests/conftest.py`` puts it around every test without the mark ``live``."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any

import pytest


def is_this_machine(host: Any) -> bool:
    """Whether a connection to ``host`` stays on this machine."""
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    if not host or not isinstance(host, str):
        return True  # no name at all means every address of this machine
    name = host.split("%")[0].rstrip(".").lower()
    if name == "localhost" or name.endswith(".localhost") or name == socket.gethostname().lower():
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _is_address(host: Any) -> bool:
    """Whether ``host`` is written as an address, so that nobody has to be asked for it."""
    try:
        ipaddress.ip_address(str(host).split("%")[0])
    except ValueError:
        return False
    return True


class NetworkGuard:
    """Refuses to look up or to connect to anything outside this machine, and remembers it.

    A test that asks a server on the internet depends on that server and tells it that the suite runs. Where a firewall drops the packets it waits for a timeout.
    And because most code goes on after a failed request with a line in its log, the test passes, so nobody notices. Therefore a refusal fails the test where
    it happens, and ``refused`` tells the fixture about one that some ``except`` or another thread has swallowed.

    Libraries that open their sockets in C, such as libcurl and libpq, are out of reach, and so is a child process.
    """

    def __init__(self) -> None:
        self.refused: list[str] = []

    def refuse(self, what: str) -> None:
        """Fail the running test because of ``what`` it did."""
        self.refused.append(what)
        pytest.fail(self.report())

    def report(self) -> str:
        """What was refused, and what to do about it."""
        return (
            f"This test left the machine: {'; '.join(self.refused)}. Give the code under test a stub or a server on 127.0.0.1, or mark the test as live "
            "when a real server is the point of it."
        )

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Put the guard before the functions of ``socket`` for as long as ``monkeypatch`` lasts."""
        look_up, connect, connect_ex = socket.getaddrinfo, socket.socket.connect, socket.socket.connect_ex

        def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
            """``socket.getaddrinfo`` for names of this machine and for plain addresses."""
            if isinstance(host, str) and host.rstrip(".").lower().endswith(".invalid"):
                raise socket.gaierror(socket.EAI_NONAME, "this name never exists")  # RFC 6761, so there is no need to ask
            if not is_this_machine(host) and not _is_address(host):
                self.refuse(f"it looked up {host!r}")
            return look_up(host, *args, **kwargs)

        def checked(sock: socket.socket, address: Any) -> None:
            """Refuse ``address`` unless it is on this machine or no packet is sent to it."""
            # A datagram socket sends nothing when it "connects": that is how a program asks which of its own addresses it would use.
            if sock.family in (socket.AF_INET, socket.AF_INET6) and sock.type != socket.SOCK_DGRAM and not is_this_machine(address[0]):
                self.refuse(f"it connected to {address[0]}:{address[1]}")

        def guarded_connect(sock: socket.socket, address: Any) -> Any:
            """``socket.connect`` within this machine."""
            checked(sock, address)
            return connect(sock, address)

        def guarded_connect_ex(sock: socket.socket, address: Any) -> Any:
            """``socket.connect_ex`` within this machine."""
            checked(sock, address)
            return connect_ex(sock, address)

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(socket.socket, "connect", guarded_connect)
        monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
