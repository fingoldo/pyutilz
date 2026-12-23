"""``pyutilz.database.db`` as a fixture, connected to the server of ``tests/postgres_server_support.py`` through the real driver."""

from __future__ import annotations

import select
import threading

import pytest

from tests.postgres_server_support import FakePostgres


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
    from pyutilz.database.db import connection, execution

    for name in _CONNECTION_STATE:
        monkeypatch.setattr(facade, name, None, raising=False)
    monkeypatch.setattr(connection, "_last_used_at", None, raising=False)
    monkeypatch.setattr(connection, "_thread_local", threading.local())
    monkeypatch.setattr(execution, "_settings_reads", [])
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
