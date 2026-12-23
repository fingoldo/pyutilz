"""The connection pool with the real driver and the test server: what a borrower gets, and what becomes of connections that die."""

from __future__ import annotations

import psycopg2
import pytest
from psycopg2.extensions import TRANSACTION_STATUS_IDLE

from pyutilz.database import psycopg2_pool as pool_mod
from pyutilz.database.psycopg2_pool import close_pool, get_connection, get_connection_from_pool, managed_connection, release_connection
from tests.postgres_server_support import error, in_a_forked_child, needs_fork


@pytest.fixture
def dsn(postgres, monkeypatch):
    """The address of the test server; the pool that a test creates for it is closed afterwards."""
    monkeypatch.setattr(pool_mod, "register_vector", None)  # whether pgvector is installed must not matter here
    close_pool()
    yield f"host=127.0.0.1 port={postgres.port} dbname=d user=u password=p sslmode=disable"  # pragma: allowlist secret
    close_pool()


@pytest.fixture
def waits(monkeypatch):
    """The pauses that the pool asked for, in seconds."""
    asked: list = []
    monkeypatch.setattr(pool_mod.time, "sleep", asked.append)
    return asked


def _borrow_and_return(dsn, count):
    """Have ``count`` connections in use at the same time, and give all of them back."""
    borrowed = [get_connection(dsn) for _ in range(count)]
    for conn in borrowed:
        release_connection(conn)
    return borrowed


class TestWhatABorrowerGets:
    @pytest.mark.parametrize("borrow", [get_connection, get_connection_from_pool])
    def test_a_connection_with_no_transaction_open(self, dsn, postgres, borrow):
        get_connection(dsn)
        conn = borrow(dsn)
        assert conn.get_transaction_status() == TRANSACTION_STATUS_IDLE
        conn.autocommit = True  # refused inside a transaction; VACUUM and CREATE DATABASE need it
        assert postgres.count("BEGIN") == 0

    def test_the_default_mode_whatever_the_last_borrower_has_chosen(self, dsn):
        conn = get_connection(dsn)
        conn.set_session(isolation_level="SERIALIZABLE", readonly=True, autocommit=True)
        release_connection(conn)
        again = get_connection(dsn)
        assert again is conn
        assert (again.autocommit, again.readonly, again.isolation_level) == (False, None, None)

    def test_not_a_transaction_that_the_last_borrower_has_begun_by_hand(self, dsn, postgres):
        conn = get_connection(dsn)
        conn.autocommit = True
        conn.cursor().execute("begin")
        release_connection(conn)
        assert get_connection(dsn) is not conn
        assert conn.closed

    def test_a_connection_also_when_the_database_has_no_vector_extension(self, dsn, monkeypatch):
        pgvector = pytest.importorskip("pgvector.psycopg2")
        monkeypatch.setattr(pool_mod, "register_vector", pgvector.register_vector)
        assert get_connection(dsn).closed == 0
        assert get_connection_from_pool(dsn).closed == 0


class TestConnectionsInThePool:
    def test_all_connections_of_a_burst_are_kept(self, dsn, postgres):
        first = _borrow_and_return(dsn, 4)
        assert set(_borrow_and_return(dsn, 4)) == set(first)
        assert len(postgres.logins) == 4

    def test_a_pool_starts_with_one_connection(self, dsn, postgres):
        get_connection(dsn)
        assert len(postgres.logins) == 1

    def test_those_that_died_while_idle_are_replaced_without_a_pause(self, dsn, postgres, waits):
        _borrow_and_return(dsn, 5)
        postgres.drop_connections()
        conn = get_connection(dsn)
        conn.cursor().execute("select 7")
        assert waits == []
        assert len(postgres.logins) == 6

    def test_the_light_check_gets_past_several_dead_ones_too(self, dsn, postgres, waits, monkeypatch):
        monkeypatch.setattr(pool_mod, "_HEALTH_CHECK_IDLE_SEC", -1.0)
        _borrow_and_return(dsn, 5)
        postgres.drop_connections()
        get_connection_from_pool(dsn).cursor().execute("select 7")
        assert waits == []
        assert len(postgres.logins) == 6

    def test_a_larger_size_asked_for_later_is_reported_once(self, dsn, caplog):
        with caplog.at_level("WARNING", logger=pool_mod.logger.name):
            get_connection(dsn, pool_max=2)
            assert caplog.messages == []
            for _ in range(2):
                release_connection(get_connection(dsn, pool_max=32))
                release_connection(get_connection_from_pool(dsn, pool_max=32))
        assert caplog.messages == ["The connection pool keeps the size it was created with, 2; pool_max=32 has no effect before close_pool()"]


class TestManagedConnection:
    def test_a_failed_statement_that_the_block_catches_is_reported(self, dsn, postgres, caplog):
        """PostgreSQL answers the COMMIT of such a transaction with ROLLBACK and no error."""
        postgres.react("boom", error("22012", "division by zero"))
        with caplog.at_level("WARNING", logger=pool_mod.logger.name), managed_connection(dsn) as conn:
            conn.cursor().execute("insert into t values (1)")
            with pytest.raises(psycopg2.Error):
                conn.cursor().execute("select boom")
        assert [message for message in caplog.messages if "rolls back everything the block has written" in message]

    def test_a_block_without_a_failure_reports_nothing(self, dsn, postgres, caplog):
        with caplog.at_level("WARNING", logger=pool_mod.logger.name), managed_connection(dsn) as conn:
            conn.cursor().execute("insert into t values (1)")
        assert caplog.messages == []
        assert postgres.statements[-1] == "COMMIT"


class TestForkedChild:
    def test_it_starts_without_the_pool_of_its_parent(self, dsn, postgres, monkeypatch):
        monkeypatch.setattr(pool_mod, "_pools_of_parents", [])
        (inherited,) = _borrow_and_return(dsn, 1)
        pool_mod._leave_pool_to_parent()
        assert get_connection(dsn) is not inherited
        assert inherited.closed == 0, "closing it would end the session of the parent"
        assert len(postgres.logins) == 2
        inherited.close()

    @needs_fork
    def test_parent_and_child_talk_over_connections_of_their_own(self, dsn, postgres):
        (conn,) = _borrow_and_return(dsn, 1)
        child_pid = in_a_forked_child(lambda: get_connection(dsn).info.backend_pid)
        assert child_pid == "2"
        assert get_connection(dsn) is conn
        assert conn.info.backend_pid == 1
