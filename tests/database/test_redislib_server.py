"""``rexecute`` with the real client against a small Redis server in the test process.

Whether a command may be sent again depends on what redis-py says when a connection breaks, so a stand-in for the client would
only repeat what its author believes. The server counts the commands that reach it, and can lose an answer after the command ran.
"""

from __future__ import annotations

import contextlib
import socket
import threading

import pytest

redis = pytest.importorskip("redis")

from pyutilz.database import redislib

_LOADING = b"-LOADING Redis is loading the dataset in memory\r\n"
_FULL = b"-ERR max number of clients reached\r\n"
_LOST = b""  # the command has run, but the connection breaks before its answer

_NAMES_ON_THE_WIRE = {"incr": "INCRBY", "delete": "DEL"}  # of the methods of the client that send a command of another name

# What the client itself asks: redis-py 4.0 for the list of commands when it is created, redis-py 8 for version 3 of the protocol on each connection.
_ANSWERS_TO_THE_CLIENT = {"COMMAND": b"*0\r\n", "HELLO": b"%1\r\n$5\r\nproto\r\n:3\r\n"}


def _wire_name(method_name: str) -> str:
    return _NAMES_ON_THE_WIRE.get(method_name, method_name.upper())


class FakeRedis:
    """Answers every command with 1. ``react`` gives the next commands that a method of the client sends other answers first."""

    def __init__(self, port: int = 0) -> None:
        self.received: list = []
        self._reactions: dict = {}
        self._listener = socket.create_server(("127.0.0.1", port))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def react(self, method_name: str, *answers: bytes) -> None:
        self._reactions[_wire_name(method_name)] = list(answers)

    def count(self, method_name: str) -> int:
        return self.received.count(_wire_name(method_name))

    def _accept(self) -> None:
        with contextlib.suppress(OSError):
            while True:
                client, _ = self._listener.accept()
                threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        with contextlib.suppress(OSError), client, client.makefile("rb") as incoming:
            while True:
                header = incoming.readline()
                if not header:
                    return
                words = [incoming.read(int(incoming.readline()[1:]) + 2)[:-2] for _ in range(int(header[1:]))]
                command = words[0].decode().upper()
                self.received.append(command)
                prepared = self._reactions.get(command)
                answer = prepared.pop(0) if prepared else _ANSWERS_TO_THE_CLIENT.get(command, b":1\r\n")
                if answer == _LOST:
                    return
                client.sendall(answer)

    def stop(self) -> None:
        with contextlib.suppress(OSError):
            self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()


@pytest.fixture
def server():
    fake = FakeRedis()
    yield fake
    fake.stop()


@pytest.fixture
def connect(monkeypatch):
    """Connect the module to a port; its pauses do not wait, and asking for more than 20 of them fails the test."""
    asked: list = []

    def pause(seconds):
        asked.append(seconds)
        if len(asked) > 20:
            pytest.fail("rexecute goes on trying without an end")

    monkeypatch.setattr(redislib, "rc", None)
    monkeypatch.setattr(redislib, "sleep", pause)
    yield lambda port: redislib.rconnect("127.0.0.1", port, 0, "")
    redislib.rclose()


@pytest.mark.parametrize(
    ("command", "args", "kwargs"),
    [
        ("incr", ("n",), {}),
        ("rpush", ("queue", 1), {}),
        ("lpop", ("queue",), {}),
        ("eval", ("return 1", 0), {}),
        ("set", ("lock", 1), {"nx": True}),
        ("set", ("lock", 1, None, None, True), {}),
        ("set", ("key", 1), {"get": True}),
        ("zadd", ("scores", {"a": 1}), {"incr": True}),
        ("zadd", ("scores", {"a": 1}, False, False, False, True), {}),
    ],
)
def test_a_command_that_may_have_run_is_not_sent_again(server, connect, caplog, command, args, kwargs):
    connect(server.port)
    server.react(command, _LOST)
    with pytest.raises(redis.ConnectionError):
        redislib.rexecute(command, *args, **kwargs)
    assert server.count(command) == 1
    assert f"before the answer to {command} arrived" in caplog.text


@pytest.mark.parametrize(
    ("command", "args", "kwargs"),
    [
        ("get", ("key",), {}),
        ("hlen", ("h",), {}),
        ("set", ("key", 1), {"ex": 60}),
        ("zadd", ("scores", {"a": 1}), {}),
        ("expire", ("key", 60), {}),
        ("delete", ("key",), {}),
    ],
)
def test_a_command_that_changes_nothing_the_second_time_is_sent_again(server, connect, command, args, kwargs):
    connect(server.port)
    server.react(command, _LOST)
    redislib.rexecute(command, *args, **kwargs)
    assert server.count(command) == 2


def test_the_caller_can_say_that_a_repetition_does_no_harm(server, connect):
    connect(server.port)
    server.react("incr", _LOST)
    assert redislib.rexecute("incr", "n", replay=True) == 1
    assert server.count("incr") == 2


@pytest.mark.parametrize("refusal", [_LOADING, _FULL], ids=["still loading", "too many clients"])
def test_any_command_that_the_server_has_refused_is_sent_again(server, connect, refusal):
    connect(server.port)
    server.react("incr", refusal)
    assert redislib.rexecute("incr", "n") == 1
    assert server.count("incr") == 2


def test_any_command_is_sent_when_the_server_comes_back(connect, monkeypatch):
    """Without a connection nothing was sent, so an outage does not lose a counter."""
    stopped = FakeRedis()
    stopped.stop()
    connect(stopped.port)
    started: list = []
    monkeypatch.setattr(redislib, "sleep", lambda _seconds: started or started.append(FakeRedis(stopped.port)))
    try:
        assert redislib.rexecute("incr", "n", max_retries=5) == 1
        assert started[0].count("incr") == 1
    finally:
        for server in started:
            server.stop()
