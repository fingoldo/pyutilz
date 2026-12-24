"""The guard that keeps the suite on this machine (``tests/network_guard_support.py``)."""

from __future__ import annotations

import socket
import threading

import pytest

from tests.network_guard_support import NetworkGuard, is_this_machine

FAILED = pytest.fail.Exception


@pytest.fixture
def guard(monkeypatch):
    """A guard of the test's own, before the one of conftest: what it refuses does not count against the test."""
    own = NetworkGuard()
    own.install(monkeypatch)
    return own


@pytest.mark.parametrize("host", [None, "", "localhost", "LOCALHOST.", "db.localhost", "127.0.0.1", "127.8.9.10", "::1", "0.0.0.0", b"localhost"])
def test_these_are_this_machine(host):
    assert is_this_machine(host) is True


def test_so_is_its_own_name():
    assert is_this_machine(socket.gethostname()) is True


@pytest.mark.parametrize("host", ["openrouter.ai", "localhost.example.com", "10.0.0.1", "169.254.169.254", "2001:db8::1", b"example.com"])
def test_these_are_not(host):
    assert is_this_machine(host) is False


def test_a_name_outside_is_not_looked_up(guard):
    with pytest.raises(FAILED, match=r"looked up 'openrouter\.ai'"):
        socket.create_connection(("openrouter.ai", 443), timeout=1)
    assert guard.refused == ["it looked up 'openrouter.ai'"]


@pytest.mark.parametrize("way", ["connect", "connect_ex"])
def test_an_address_outside_is_not_connected_to(guard, way):
    with socket.socket() as sock:
        sock.settimeout(1)
        with pytest.raises(FAILED, match=r"connected to 192\.0\.2\.1:80"):
            getattr(sock, way)(("192.0.2.1", 80))
    assert guard.refused == ["it connected to 192.0.2.1:80"]


def test_code_that_goes_on_after_every_exception_does_not_hide_it(guard):
    def fetch():
        try:
            return socket.create_connection(("openrouter.ai", 443), timeout=1)
        except Exception:
            return None

    with pytest.raises(FAILED):
        fetch()


def test_a_refusal_in_another_thread_is_remembered(guard):
    def ask():
        with pytest.raises(FAILED):
            socket.getaddrinfo("openrouter.ai", 443)

    thread = threading.Thread(target=ask)
    thread.start()
    thread.join()
    assert guard.refused == ["it looked up 'openrouter.ai'"]


def test_a_server_on_this_machine_can_be_reached(guard):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(("localhost", server.getsockname()[1]), timeout=10) as client:
            assert client.getpeername()[0] == "127.0.0.1"
    assert guard.refused == []


def test_a_name_that_never_exists_is_unknown_without_a_question(guard):
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("no-such-host.invalid", 80)
    assert guard.refused == []


def test_the_own_address_can_be_asked_for_as_no_packet_leaves(guard):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 80))
        except OSError:
            pass  # a machine without any network has no route
    assert guard.refused == []


def test_every_test_runs_behind_a_guard():
    assert socket.getaddrinfo.__module__ == "tests.network_guard_support"
    assert socket.socket.connect.__module__ == "tests.network_guard_support"
