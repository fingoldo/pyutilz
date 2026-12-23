"""Behaviour of ``pyutilz.database.db.sqlite``: schema creation from a file, the bulk insert over explicit
connection and cursor, identifier validation, and the rollback that keeps a failed batch from leaking into a
later commit. An in-memory SQLite database is used throughout, so no server or file is needed."""

from __future__ import annotations

import sqlite3

import pytest

from pyutilz.database.db.sql_helpers import SQLValidationError
from pyutilz.database.db.sqlite import ensure_db_tables_created, insert_sqllite_data


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


class TestSchemaCreation:
    def test_a_schema_file_creates_its_tables(self, conn, tmp_path):
        schema = tmp_path / "schema.sql"
        schema.write_text("CREATE TABLE items (id INTEGER, name TEXT);", encoding="utf-8")
        cur = conn.cursor()
        assert ensure_db_tables_created(conn, cur, str(schema)) is True
        assert cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='items'").fetchone() is not None

    def test_a_missing_schema_file_returns_false(self, conn, tmp_path):
        assert ensure_db_tables_created(conn, conn.cursor(), str(tmp_path / "absent.sql")) is False

    def test_an_empty_schema_file_returns_false(self, conn, tmp_path):
        schema = tmp_path / "empty.sql"
        schema.write_text("", encoding="utf-8")
        assert ensure_db_tables_created(conn, conn.cursor(), str(schema)) is False


class TestInsert:
    @pytest.fixture
    def items_table(self, conn):
        conn.execute("CREATE TABLE items (id INTEGER, name TEXT)")
        return conn

    def test_rows_are_inserted_and_their_count_returned(self, items_table):
        rows = [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]
        assert insert_sqllite_data("items", rows, ["id", "name"], items_table.cursor(), items_table, verbose=0) == 2
        assert items_table.execute("SELECT id, name FROM items ORDER BY id").fetchall() == [(1, "a"), (2, "b")]

    def test_a_generator_of_columns_is_consumed_once(self, items_table):
        rows = [{"id": 3, "name": "c"}]
        columns = (c for c in ["id", "name"])
        assert insert_sqllite_data("items", rows, columns, items_table.cursor(), items_table, verbose=0) == 1
        assert items_table.execute("SELECT name FROM items").fetchall() == [("c",)]

    def test_a_missing_key_is_stored_as_null(self, items_table):
        assert insert_sqllite_data("items", [{"id": 4}], ["id", "name"], items_table.cursor(), items_table, verbose=0) == 1
        assert items_table.execute("SELECT name FROM items WHERE id=4").fetchone() == (None,)

    def test_an_invalid_table_name_is_refused_before_any_sql_runs(self, items_table):
        with pytest.raises(SQLValidationError):
            insert_sqllite_data("items; DROP TABLE items", [{"id": 1}], ["id"], items_table.cursor(), items_table, verbose=0)
        assert items_table.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [("items",)]

    def test_a_failing_batch_inserts_nothing_and_returns_zero(self, conn):
        conn.execute("CREATE TABLE strict (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        rows = [{"id": 1, "name": "ok"}, {"id": 2, "name": None}]
        assert insert_sqllite_data("strict", rows, ["id", "name"], conn.cursor(), conn, verbose=0) == 0
        assert conn.execute("SELECT COUNT(*) FROM strict").fetchone() == (0,)


class TestATransactionOfTheCaller:
    @pytest.fixture
    def family(self, conn):
        """A parent row that the caller has inserted but not committed, and a table for the children."""
        conn.execute("CREATE TABLE parents (id INTEGER)")
        conn.execute("CREATE TABLE children (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        conn.commit()
        conn.execute("INSERT INTO parents VALUES (1)")
        return conn

    def test_a_failing_batch_leaves_it_as_it_was(self, family):
        """The batch rolled the whole connection back, and the parent row was gone after the caller's commit."""
        children = [{"id": 1, "name": "ok"}, {"id": 2, "name": None}]
        assert insert_sqllite_data("children", children, ["id", "name"], family.cursor(), family, verbose=0) == 0
        assert family.in_transaction is True
        family.commit()
        assert family.execute("SELECT * FROM parents").fetchall() == [(1,)]
        assert family.execute("SELECT * FROM children").fetchall() == []

    def test_a_successful_batch_commits_it(self, family):
        assert insert_sqllite_data("children", [{"id": 1, "name": "ok"}], ["id", "name"], family.cursor(), family, verbose=0) == 1
        assert family.in_transaction is False
        assert family.execute("SELECT * FROM parents").fetchall() == [(1,)]

    def test_an_error_that_ends_the_transaction_itself_is_survived(self, family):
        family.execute("CREATE TABLE unforgiving (id INTEGER UNIQUE ON CONFLICT ROLLBACK)")
        family.commit()
        family.execute("INSERT INTO parents VALUES (2)")
        assert insert_sqllite_data("unforgiving", [{"id": 1}, {"id": 1}], ["id"], family.cursor(), family, verbose=0) == 0
        assert family.in_transaction is False
        assert family.execute("SELECT * FROM unforgiving").fetchall() == []

    def test_a_connection_without_implicit_transactions_is_left_without_one(self):
        connection = sqlite3.connect(":memory:", isolation_level=None)
        connection.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
        assert insert_sqllite_data("items", [{"id": 1}], ["id"], connection.cursor(), connection, verbose=0) == 1
        assert insert_sqllite_data("items", [{"id": 2}, {"id": 1}], ["id"], connection.cursor(), connection, verbose=0) == 0
        assert connection.in_transaction is False
        assert connection.execute("SELECT id FROM items").fetchall() == [(1,)]
        connection.close()
