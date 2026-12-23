"""A small PostgreSQL server inside the test process, for the tests that need the real driver.

Whether a statement may be sent again depends on what psycopg2 does when a connection breaks: which exception it raises, with which
code, and in which state it leaves the connection. A stand-in for the driver only repeats what its author believes, so these tests
use the driver itself. The server speaks as much of the wire protocol as psycopg2 and SQLAlchemy need: it accepts every login,
answers a statement by its first word, and remembers all that it received.
"""

from __future__ import annotations

import contextlib
import os
import re
import select
import signal
import socket
import struct
import sys
import threading
import warnings

import pytest

_SSL_REQUEST, _GSS_REQUEST = 80877103, 80877104
_ASK_FOR_PASSWORD, _LOGIN_OK = 3, 0
_INTEGER, _TEXT = 23, 25
_SESSION_PARAMETERS = {"server_version": "14.0", "client_encoding": "UTF8", "standard_conforming_strings": "on", "DateStyle": "ISO"}

# Text that a statement contains, with the columns and rows of its answer: what SQLAlchemy asks on its first connection.
_WHAT_SQLALCHEMY_ASKS = {
    "version()": (("version",), [("PostgreSQL 14.0 on a test",)]),
    "current_schema()": (("current_schema",), [("public",)]),
    "show standard_conforming_strings": (("standard_conforming_strings",), [("on",)]),
    "show transaction isolation level": (("transaction_isolation",), [("read committed",)]),
}

DROP = "close the connection without an answer"


def error(code: str, text: str = "refused by the test") -> bytes:
    """An error answer; the connection stays open."""
    fields = {"S": "ERROR", "V": "ERROR", "C": code, "M": text}
    return _message(b"E", b"".join(name.encode() + value.encode() + b"\0" for name, value in fields.items()) + b"\0")


def _message(kind: bytes, body: bytes = b"") -> bytes:
    return kind + struct.pack("!I", len(body) + 4) + body


def _rows(columns, rows) -> bytes:
    """A row description and its rows, with the values as text; a column whose values are all integers is described as one."""
    described = b""
    for position, name in enumerate(columns):
        is_integer = bool(rows) and all(isinstance(row[position], int) for row in rows)
        described += name.encode() + b"\0" + struct.pack("!IHIhih", 0, 0, _INTEGER if is_integer else _TEXT, -1, -1, 0)
    answer = _message(b"T", struct.pack("!H", len(columns)) + described)
    for row in rows:
        texts = [None if value is None else str(value).encode() for value in row]
        answer += _message(b"D", struct.pack("!H", len(row)) + b"".join(struct.pack("!i", -1) if t is None else struct.pack("!i", len(t)) + t for t in texts))
    return answer


class _Session:
    """One client connection: the login, and then an answer to every statement until either side hangs up."""

    def __init__(self, server: "FakePostgres", client: socket.socket) -> None:
        self.server = server
        self.client = client
        self.status = b"I"  # idle; T inside a transaction, E inside a failed one
        self.cursors: dict = {}

    def _receive(self, size: int) -> bytes:
        received = b""
        while len(received) < size:
            part = self.client.recv(size - len(received))
            if not part:
                raise ConnectionError("the client has hung up")
            received += part
        return received

    def _receive_body(self) -> bytes:
        return self._receive(struct.unpack("!I", self._receive(4))[0] - 4)

    def _log_in(self) -> None:
        body = self._receive_body()
        while struct.unpack("!I", body[:4])[0] in (_SSL_REQUEST, _GSS_REQUEST):
            self.client.sendall(b"N")
            body = self._receive_body()
        words = body[4:].decode().split("\0")
        login = dict(zip(words[::2], words[1::2]))
        self.client.sendall(_message(b"R", struct.pack("!I", _ASK_FOR_PASSWORD)))
        assert self._receive(1) == b"p"
        login["password"] = self._receive_body()[:-1].decode()
        self.server.logins.append(login)
        parameters = b"".join(_message(b"S", f"{name}\0{value}\0".encode()) for name, value in _SESSION_PARAMETERS.items())
        self.client.sendall(_message(b"R", struct.pack("!I", _LOGIN_OK)) + parameters + _message(b"K", struct.pack("!II", len(self.server.logins), 1)) + _message(b"Z", b"I"))

    def run(self) -> None:
        with contextlib.suppress(OSError):
            self._log_in()
            while self._receive(1) == b"Q":
                statement = self._receive_body()[:-1].decode()
                self.server.statements.append(statement)
                answer = self.server.reaction_to(statement)
                if answer is DROP:
                    break
                if answer is None:
                    answer = self._answer(statement)
                elif self.status == b"T":
                    self.status = b"E"
                self.client.sendall(answer + _message(b"Z", self.status))
        hang_up(self.client)

    def _answer(self, statement: str) -> bytes:
        """What a server without any tables would say, except that it takes every write."""
        words = statement.split(None, 2)
        first = words[0].upper() if words else ""
        if first in ("COMMIT", "ROLLBACK", "BEGIN"):
            self.status = b"T" if first == "BEGIN" else b"I"
        elif self.status == b"E":
            return error("25P02", "current transaction is aborted, commands ignored until end of transaction block")
        rows = self._rows_for(first, statement)
        return (_rows(*rows) if rows is not None else b"") + _message(b"C", first.encode() + b"\0")

    def _rows_for(self, first: str, statement: str):
        """The column names and the rows of the answer, or None for a statement without a result set."""
        if re.search(r"\bpg_(?:class|type)\b", statement):  # SQLAlchemy and pandas look a name up in the catalog; there are no tables
            return ("oid",), []
        for fragment, result in self.server.results.items():
            if fragment in statement and first in ("SELECT", "WITH", "SHOW"):
                return result
        integers = [int(number) for number in re.findall(r"\b\d+\b", statement)]
        if first == "DECLARE":
            self.cursors[statement.split('"')[1]] = [(number,) for number in integers]
        elif first == "FETCH":
            name = statement.split('"')[1]
            rows, self.cursors[name] = self.cursors[name], []
            return ("id",), rows
        elif first in ("SELECT", "WITH"):
            return ("id",), [(number,) for number in integers[-1:]]
        elif "returning" in statement.lower():
            return ("id",), [(int(number),) for number in re.findall(r"\b\d+\b", statement.lower().split("values", 1)[-1].split("returning")[0])]
        return None


def hang_up(client: socket.socket) -> None:
    """Close a socket in a way that the other side notices at once, also while a thread waits for data on it."""
    with contextlib.suppress(OSError):
        client.shutdown(socket.SHUT_RDWR)
    client.close()


class FakePostgres:
    """The server. ``statements`` and ``logins`` list what arrived; ``results`` and ``react`` say what to answer."""

    def __init__(self) -> None:
        self.statements: list = []
        self.logins: list = []
        self.results = dict(_WHAT_SQLALCHEMY_ASKS)
        self._reactions: dict = {}
        self._clients: list = []
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        with contextlib.suppress(OSError):
            while True:
                client, _ = self._listener.accept()
                self._clients.append(client)
                threading.Thread(target=_Session(self, client).run, daemon=True).start()

    def react(self, fragment: str, *answers) -> None:
        """Give the next statements that contain ``fragment`` these answers (``DROP`` or ``error(...)``), and then the usual one."""
        self._reactions[fragment] = list(answers)

    def reaction_to(self, statement: str):
        """The next prepared answer for a statement, or None."""
        for fragment, answers in self._reactions.items():
            if answers and fragment in statement:
                return answers.pop(0)
        return None

    def count(self, fragment: str) -> int:
        """How often a statement with ``fragment`` arrived."""
        return sum(fragment in statement for statement in self.statements)

    def drop_connections(self) -> None:
        """Close every open connection from the server's side."""
        while self._clients:
            hang_up(self._clients.pop())

    def refuse_connections(self) -> None:
        """Accept no more connections; the open ones go on."""
        hang_up(self._listener)

    def stop(self) -> None:
        """Refuse new connections and close the open ones."""
        self.refuse_connections()
        self.drop_connections()


needs_fork = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs os.fork, which is not safe with libpq on macOS")


def in_a_forked_child(work) -> str:
    """Run ``work`` in a forked child and return its answer as text, or the error that it raised."""
    read_end, write_end = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Python 3.12 warns about a fork while the threads of the test server run
        child = os.fork()
    if child == 0:
        signal.alarm(30)  # a child that hangs is killed, and the test fails on the missing answer
        try:
            answer = str(work())
        except BaseException as e:
            answer = repr(e)
        os.write(write_end, answer.encode())
        os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end) as pipe:
        answer = pipe.read()
    os.waitpid(child, 0)
    return answer


@pytest.fixture
def postgres():
    server = FakePostgres()
    yield server
    server.stop()


@pytest.fixture
def pauses(monkeypatch):
    """The pauses that the database module asked for, in seconds; it does not really wait. Waiting for ever fails the test."""
    import pyutilz.database.db as facade

    asked: list = []

    def pause(seconds):
        asked.append(seconds)
        if len(asked) > 20:
            pytest.fail("the module goes on trying without an end")

    monkeypatch.setattr(facade, "sleep", pause)
    return asked


_CONNECTION_STATE = (
    "conn",
    "cur",
    "conn_alchemy",
    "db_flavor",
    "db_name",
    "db_host",
    "db_port",
    "db_schema",
    "username",
    "pwd",
    "init_params_fn",
    "db_sslmode",
    "connect_max_retries",
    "last_db_settings_read_at",
    "node_id",
)


@pytest.fixture
def fresh_db(monkeypatch, pauses):
    """``pyutilz.database.db`` as it is before the first ``connect_to_db``; what a test connects is closed afterwards."""
    import pyutilz.database.db as facade
    from pyutilz.database.db import connection

    for name in _CONNECTION_STATE:
        monkeypatch.setattr(facade, name, None, raising=False)
    monkeypatch.setattr(connection, "_last_used_at", None, raising=False)
    monkeypatch.setattr(connection, "_thread_local", threading.local())
    yield facade
    if facade.conn is not None:
        facade.conn.close()
    if facade.conn_alchemy is not None:
        facade.conn_alchemy.dispose()


@pytest.fixture
def db(fresh_db, postgres):
    """``pyutilz.database.db`` connected to the test server."""
    fresh_db.connect_to_db("d", "127.0.0.1", postgres.port, "u", "p", m_db_sslmode="disable", max_retries=1)
    return fresh_db


@pytest.fixture
def lose_connection(db, postgres):
    """Close the module connection from the server's side and wait until the client can see it."""

    def lose() -> None:
        lost = db.conn
        postgres.drop_connections()
        assert select.select([lost], [], [], 10)[0], "the client did not notice the closed connection"

    return lose
