"""Behaviour of ``pyutilz.database.db.connection``: connection parameters carry the database, host, port and credentials,
and add the SSL mode and the schema search path only when those are given; both the driver and the SQLAlchemy engine log in with
the password as it was given; the cursor cache key is the cursor class name, suffixed for a named (server-side) cursor; only
``postgres`` and ``mysql`` are accepted as a database flavour; a failed attempt to connect leaves the old connection in place;
and only inserts sent through the module's own engine skip duplicates. The tests that connect use the real driver against the
server in ``tests/postgres_server_support.py``."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import pytest

from pyutilz.database.db import _common, connection
from tests.postgres_server_support import in_a_forked_child, needs_fork

psycopg2 = pytest.importorskip("psycopg2")
sqlalchemy = pytest.importorskip("sqlalchemy")
from sqlalchemy.dialects import postgresql

_FAKE_PASSWORD = "not-a-real-password"  # pragma: allowlist secret


class TestConnectParams:
    def test_the_basic_parameters_name_the_database_and_credentials(self):
        assert connection._postgres_connect_params("db", "h", 5432, "user", _FAKE_PASSWORD, None, None) == {
            "dbname": "db",
            "host": "h",
            "port": 5432,
            "user": "user",
            "password": _FAKE_PASSWORD,
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        }

    def test_an_ssl_mode_and_a_schema_add_their_options(self):
        params = connection._postgres_connect_params("db", "h", 5432, "user", _FAKE_PASSWORD, "sch", "require")
        assert params["sslmode"] == "require"
        assert params["options"] == "--search_path=sch,public"


class TestCursorType:
    def test_a_plain_cursor_is_keyed_by_its_class_name(self):
        assert connection.get_cursor_type(None) == "cursor"

    def test_a_named_cursor_gets_its_own_key(self):
        assert connection.get_cursor_type(None, "named") == "cursor_named"


class TestDbFlavor:
    @pytest.mark.parametrize("flavor", ["postgres", "mysql"])
    def test_the_supported_flavours_are_accepted(self, flavor):
        assert connection._check_db_flavor(flavor) is None

    def test_any_other_flavour_is_refused(self):
        with pytest.raises(AssertionError, match="postgres"):
            connection._check_db_flavor("oracle")


# Characters that end a part of a URL, or that a URL decoder changes.
_PASSWORDS = ["p@ss", "p%41s", "a@b:c", "a b", "p/w#?x", "plus+sign"]  # pragma: allowlist secret


class TestPasswords:
    @pytest.mark.parametrize("password", _PASSWORDS)
    def test_the_driver_and_the_engine_log_in_with_the_password_as_given(self, fresh_db, postgres, password):
        """The engine got it through a formatted URL: ``p@ss`` turned a part of it into the host name, and ``%41`` became ``A``."""
        fresh_db.connect_to_db("d", "127.0.0.1", postgres.port, "u", password, m_db_sslmode="disable", max_retries=1)
        with fresh_db.conn_alchemy.connect():
            pass
        assert [login["password"] for login in postgres.logins] == [password, password]

    @pytest.mark.parametrize("password", _PASSWORDS)
    def test_the_mysql_engine_keeps_the_password(self, fresh_db, monkeypatch, password):
        monkeypatch.setitem(sys.modules, "pymysql", SimpleNamespace())
        urls = []
        monkeypatch.setattr(sqlalchemy, "create_engine", lambda url, **options: urls.append(url))
        fresh_db.connect_to_db("d", "h", 3306, "u", password, m_db_flavor="mysql", max_retries=1)
        assert (urls[0].password, urls[0].host, urls[0].port, urls[0].database) == (password, "h", 3306, "d")


class TestSessionOptions:
    def test_the_schema_reaches_both_connections(self, fresh_db, postgres):
        fresh_db.connect_to_db("d", "127.0.0.1", postgres.port, "u", "p", m_db_schema="shop", m_db_sslmode="disable", max_retries=1)
        with fresh_db.conn_alchemy.connect():
            pass
        assert [login["options"] for login in postgres.logins] == ["--search_path=shop,public"] * 2


class TestReplacingAConnection:
    def test_a_failed_attempt_leaves_the_old_connection_in_place(self, db, postgres):
        """Other threads still work with it; without any connection they are told to call ``connect_to_db`` first."""
        old = db.conn
        postgres.refuse_connections()
        with pytest.raises(psycopg2.OperationalError):
            db.connect_to_db("other", "127.0.0.1", postgres.port, "u", "p", m_db_sslmode="disable", max_retries=1)
        assert db.conn is old
        assert not old.closed

    def test_a_new_connection_closes_the_old_one(self, db, postgres):
        old = db.conn
        db.connect_to_db("other", "127.0.0.1", postgres.port, "u", "p", m_db_sslmode="disable", max_retries=1)
        assert db.conn is not old
        assert old.closed

    def test_an_unknown_flavour_changes_nothing(self, db):
        with pytest.raises(AssertionError, match="db_flavor"):
            db.connect_to_db("other", "h", 1, "u", "p", m_db_flavor="oracle")
        assert (db.db_flavor, db.db_name) == ("postgres", "d")

    def test_a_failing_init_function_closes_the_connection_it_got(self, fresh_db, postgres):
        seen = []

        def init():
            seen.append(fresh_db.conn)
            raise RuntimeError("no such setting")

        with pytest.raises(RuntimeError, match="no such setting"):
            fresh_db.connect_to_db("d", "127.0.0.1", postgres.port, "u", "p", init, m_db_sslmode="disable", max_retries=1)
        assert seen[0].closed

    def test_a_failing_init_function_does_not_count_as_a_reconnect(self, db, monkeypatch, lose_connection):
        """The closed connection it leaves behind is another one than the lost one, but nobody can use it."""
        calls = []

        def init():
            calls.append(db.conn)
            if len(calls) == 1:
                raise RuntimeError("not yet")

        monkeypatch.setattr(db, "init_params_fn", init)
        lose_connection()
        connection._reconnect_for_retry(db.conn, 2)
        assert len(calls) == 2
        assert not db.conn.closed

    def test_the_init_function_may_use_the_connection(self, fresh_db, postgres):
        seen = []
        fresh_db.connect_to_db(
            "d", "127.0.0.1", postgres.port, "u", "p", lambda: seen.append(fresh_db.safe_execute("select 7")), m_db_sslmode="disable", max_retries=1
        )
        assert seen == [[(7,)]]


class TestCachedCursors:
    def test_a_cursor_is_reused(self, db):
        assert db.get_cursor("cursor") is db.get_cursor("cursor")

    def test_a_fresh_cursor_is_not_shared(self, db):
        shared = db.get_cursor("cursor")
        fresh = db.get_cursor("cursor", fresh=True)
        assert fresh is not shared
        assert db.get_cursor("cursor") is shared

    def test_a_closed_cursor_is_replaced(self, db):
        """It stayed in the cache, so every later statement of the thread failed on it."""
        shared = db.get_cursor("cursor")
        shared.close()
        assert db.get_cursor("cursor") is not shared

    def test_a_cursor_of_a_replaced_connection_is_not_used(self, db, postgres):
        """Only the connecting thread clears its own cache; the others keep cursors of the connection that is gone."""
        stale = db.get_cursor("cursor")
        db.connect_to_db("d", "127.0.0.1", postgres.port, "u", "p", m_db_sslmode="disable", max_retries=1)
        connection._get_thread_cursors()["cursor"] = stale
        assert db.get_cursor("cursor").connection is db.conn

    def test_a_statement_is_shown_with_its_values(self, db):
        assert db.mogrify("select %s, %s", ("it's", None)) == "select 'it''s', NULL"


class TestSkippingDuplicates:
    @pytest.fixture
    def table(self):
        return sqlalchemy.table("t", sqlalchemy.column("a"))

    @pytest.fixture
    def own_dialect(self, db):
        return db.conn_alchemy.dialect

    def test_an_insert_through_the_module_s_engine_skips_duplicates(self, table, own_dialect):
        assert "ON CONFLICT DO NOTHING" in str(table.insert().compile(dialect=own_dialect))

    def test_an_insert_through_another_engine_is_left_alone(self, table):
        """The hook is global: every insert of the process lost its duplicates in silence as soon as this module was imported."""
        assert "ON CONFLICT" not in str(table.insert().compile(dialect=postgresql.dialect()))

    def test_a_clause_of_the_caller_is_kept(self, table, own_dialect):
        statement = postgresql.insert(table).on_conflict_do_update(index_elements=["a"], set_={"a": 1})
        assert "DO UPDATE SET" in str(statement.compile(dialect=own_dialect))

    def test_compiling_does_not_change_the_statement(self, table, own_dialect):
        """The clause stayed on the object, so it reached every other engine that ran the same statement."""
        statement = table.insert()
        statement.compile(dialect=own_dialect)
        assert "ON CONFLICT" not in str(statement.compile(dialect=postgresql.dialect()))


@pytest.mark.parametrize("missing", ["sqlalchemy", "psycopg2"])
def test_without_the_extra_the_import_names_it(monkeypatch, missing):
    """The import went through, and the first use failed with ``'NoneType' object has no attribute ...``."""
    spec = importlib.util.spec_from_file_location("pyutilz.database.db._common_without_extra", _common.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=r"pyutilz\[database\]"):
        spec.loader.exec_module(module)


class TestForkedChild:
    @pytest.fixture(autouse=True)
    def _nothing_inherited(self, monkeypatch):
        monkeypatch.setattr(connection, "_connect_on_first_use", False)
        monkeypatch.setattr(connection, "_left_to_parents", [])

    def test_it_connects_when_it_needs_a_cursor_and_not_before(self, db, postgres):
        inherited = db.conn
        connection._leave_connection_to_parent()
        assert len(postgres.logins) == 1
        assert db.safe_execute("select 5") == [(5,)]
        assert db.conn is not inherited
        assert inherited.closed == 0, "closing it would end the session of the parent"
        inherited.close()

    def test_its_engine_leaves_the_pooled_connections_to_the_parent(self, db):
        with db.conn_alchemy.connect():
            pass
        engine, inherited = db.conn_alchemy, db.conn_alchemy.pool
        connection._leave_connection_to_parent()
        assert db.conn_alchemy is engine
        assert (inherited.checkedin(), engine.pool.checkedin()) == (1, 0)
        inherited.dispose()

    def test_the_child_of_a_process_that_never_connected_is_told_to_do_so(self, fresh_db):
        connection._leave_connection_to_parent()
        with pytest.raises(AssertionError, match="connect_to_db"):
            fresh_db.safe_execute("select 1")

    @needs_fork
    def test_parent_and_child_talk_over_connections_of_their_own(self, db, postgres):
        assert in_a_forked_child(lambda: (db.safe_execute("select 5"), db.conn.info.backend_pid)) == "([(5,)], 2)"
        assert db.safe_execute("select 6") == [(6,)]
        assert db.conn.info.backend_pid == 1
