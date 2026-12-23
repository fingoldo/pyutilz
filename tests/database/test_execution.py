"""Behaviour of ``pyutilz.database.db.execution``: a statement's field arguments are checked before it is built, a statement is
sent again only when it certainly was not applied or when repeating it does no harm, cursors and pages of rows reach the caller
complete, and settings, log rows and raw SQL through the engine arrive as documented. The classes that need a database use the
real driver against the server in ``tests/postgres_server_support.py``."""

from __future__ import annotations

import logging
import select
import socket
import threading
from unittest.mock import MagicMock

import pytest

psycopg2 = pytest.importorskip("psycopg2")
sqlalchemy = pytest.importorskip("sqlalchemy")

from pyutilz.database.db import connection, execution
from tests.postgres_server_support import DROP, error


class TestCommandArgs:
    def test_an_insert_with_set_fields_is_valid(self):
        assert execution._db_command_args_valid("insert", None, ["a"]) is True

    def test_no_where_and_no_set_fields_is_refused(self):
        assert execution._db_command_args_valid("select", None, None) is False

    def test_an_unknown_mode_is_refused(self):
        assert execution._db_command_args_valid("merge", ["id"], None) is False

    def test_an_update_with_a_where_list_is_valid(self):
        assert execution._db_command_args_valid("update", ["id"], ["a"]) is True

    def test_an_update_with_an_empty_where_list_is_refused(self):
        assert execution._db_command_args_valid("update", [], ["a"]) is False


class TestRetryArgs:
    def test_a_zero_budget_is_refused(self):
        with pytest.raises(ValueError, match="max_retries must be >= 1"):
            execution._validate_retry_args(0, True)

    def test_a_positive_budget_with_autocommit_is_silent(self, caplog):
        with caplog.at_level(logging.WARNING):
            execution._validate_retry_args(1, True)
        assert caplog.records == []

    def test_turning_autocommit_off_is_reported_as_not_honoured(self, caplog):
        with caplog.at_level(logging.WARNING):
            execution._validate_retry_args(1, False)
        assert any("auto_commit=False is not honoured" in rec.getMessage() for rec in caplog.records)


class TestALostConnection:
    """The server closes the connection. What it has done with the statement is known only when the statement was never sent."""

    def test_a_write_without_an_answer_is_sent_once_and_reported(self, db, postgres, caplog):
        postgres.react("insert", DROP)
        with pytest.raises(psycopg2.OperationalError), caplog.at_level(logging.ERROR):
            db.safe_execute("insert into t(a) values (1)")
        assert postgres.count("insert") == 1
        assert "may have been applied" in caplog.text

    def test_the_next_statement_goes_over_a_new_connection(self, db, postgres):
        postgres.react("insert", DROP)
        with pytest.raises(psycopg2.OperationalError):
            db.safe_execute("insert into t(a) values (1)")
        assert db.safe_execute("select 2") == [(2,)]
        assert len(postgres.logins) == 2

    def test_a_write_that_may_be_repeated_is_sent_again(self, db, postgres):
        postgres.react("insert", DROP)
        assert db.safe_execute("insert into t(a) values (1) returning id", replay=True) == [(1,)]
        assert postgres.count("insert") == 2

    def test_a_read_is_sent_again(self, db, postgres):
        postgres.react("select 5", DROP)
        assert db.safe_execute("select 5") == [(5,)]
        assert postgres.count("select 5") == 2

    def test_a_read_with_side_effects_is_not_sent_again_when_the_caller_says_so(self, db, postgres):
        postgres.react("nextval", DROP)
        with pytest.raises(psycopg2.OperationalError):
            db.safe_execute("select nextval('s')", replay=False)
        assert postgres.count("nextval") == 1

    def test_a_connection_closed_while_idle_is_replaced_before_a_write_is_sent(self, db, postgres, lose_connection):
        lose_connection()
        assert db.safe_execute("insert into t(a) values (1)") == []
        assert postgres.count("insert") == 1

    def test_a_connection_that_was_idle_for_long_is_tried_first(self, db, postgres, monkeypatch):
        db.safe_execute("select 5")
        monkeypatch.setattr(connection, "_last_used_at", connection._last_used_at - connection._IDLE_PROBE_SECONDS - 1)
        db.safe_execute("insert into t(a) values (1)")
        assert postgres.statements[-2:] == ["select 1", "insert into t(a) values (1)"]

    def test_a_connection_in_use_is_not_tried(self, db, postgres):
        db.safe_execute("select 5")
        db.safe_execute("insert into t(a) values (1)")
        assert postgres.count("select 1") == 0

    def test_inside_a_transaction_nothing_is_sent_again(self, db, postgres):
        db.safe_execute("begin")
        db.safe_execute("insert into t(a) values (1)")
        postgres.react("select 5", DROP)
        with pytest.raises(psycopg2.OperationalError):
            db.safe_execute("select 5")
        assert postgres.count("select 5") == 1

    def test_the_loss_of_a_transaction_is_reported_also_when_it_shows_before_the_statement(self, db, postgres, lose_connection):
        db.safe_execute("begin")
        lose_connection()
        with pytest.raises((psycopg2.DatabaseError, psycopg2.InterfaceError)):  # the class depends on whether libpq has noticed the loss
            db.safe_execute("insert into t(a) values (2)")
        assert db.safe_execute("select 6") == [(6,)]
        assert postgres.count("insert") == 0

    def test_an_error_without_a_code_counts_as_a_loss_also_for_the_probe(self, db, postgres, monkeypatch):
        """An old libpq that has not noticed the loss of the connection makes psycopg2 raise a plain ``DatabaseError``."""
        db.safe_execute("select 5")
        monkeypatch.setattr(connection, "_last_used_at", connection._last_used_at - connection._IDLE_PROBE_SECONDS - 1)
        postgres.react("select 1", error(None))
        assert db.safe_execute("insert into t(a) values (1)") == []
        assert (postgres.count("insert"), len(postgres.logins)) == (1, 2)

    def test_a_healthy_connection_stays_open_after_an_error_without_a_code(self, db, postgres):
        db.safe_execute("begin")
        postgres.react("insert", error(None))
        with pytest.raises(psycopg2.DatabaseError):
            db.safe_execute("insert into t(a) values (1)")
        assert not db.conn.closed

    @pytest.mark.parametrize(
        ("status", "hung_up", "closed"),
        [
            pytest.param(psycopg2.extensions.TRANSACTION_STATUS_INTRANS, True, True, id="lost inside a transaction"),
            pytest.param(psycopg2.extensions.TRANSACTION_STATUS_INTRANS, False, False, id="still there"),
            pytest.param(psycopg2.extensions.TRANSACTION_STATUS_ACTIVE, True, False, id="another thread waits for an answer"),
        ],
    )
    def test_a_lost_connection_that_the_driver_takes_for_open_is_closed(self, status, hung_up, closed):
        class Connection:
            closed = 0

            def __init__(self, own_end):
                self.fileno = own_end.fileno

            def get_transaction_status(self):
                return status

            def close(self):
                self.closed = 1

        client, server = socket.socketpair()
        with client, server:
            if hung_up:
                server.close()
                assert select.select([client], [], [], 10)[0]
            conn = Connection(client)
            connection._close_if_dropped(conn)
        assert bool(conn.closed) is closed

    def test_the_budget_also_bounds_the_attempts_to_reconnect(self, db, postgres, pauses):
        postgres.stop()
        with pytest.raises((psycopg2.OperationalError, psycopg2.InterfaceError)):
            db.safe_execute("select 5", max_retries=3)
        assert len(pauses) <= 3

    def test_without_a_budget_reconnecting_keeps_to_the_limit_given_to_connect_to_db(self, db, postgres, pauses):
        """The fixture connects with ``max_retries=1``; by default the application waits until the database is back."""
        postgres.stop()
        with pytest.raises((psycopg2.OperationalError, psycopg2.InterfaceError)):
            db.safe_execute("select 5")
        assert len(pauses) == 1

    def test_threads_that_lose_the_connection_together_connect_once(self, db, postgres, lose_connection):
        lose_connection()
        together = threading.Barrier(3)
        answers = []

        def read(number):
            together.wait()
            answers.append(db.safe_execute(f"select {number}"))

        threads = [threading.Thread(target=read, args=(number,)) for number in (11, 12, 13)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert sorted(answers) == [[(11,)], [(12,)], [(13,)]]
        assert len(postgres.logins) == 2


class TestWhatTheServerRefuses:
    def test_a_timeout_is_raised_at_once(self, db, postgres, pauses):
        postgres.react("select 5", error("57014"))
        with pytest.raises(psycopg2.errors.QueryCanceled):
            db.safe_execute("select 5")
        assert (postgres.count("select 5"), len(postgres.logins), pauses) == (1, 1, [])

    def test_a_deadlock_is_tried_again_on_the_same_connection(self, db, postgres):
        postgres.react("update", error("40P01"))
        assert db.safe_execute("update t set a=1") == []
        assert (postgres.count("update"), len(postgres.logins)) == (2, 1)

    def test_a_statement_that_works_in_several_transactions_is_not(self, db, postgres):
        """What it has done before the deadlock stays, for example an invalid index."""
        postgres.react("create index", error("40P01"))
        with pytest.raises(psycopg2.errors.DeadlockDetected):
            db.safe_execute("create index concurrently i on t(a)")
        assert postgres.count("create index") == 1

    def test_the_last_attempt_raises_the_error(self, db, postgres):
        """It used to fall through to an implicit None, which a caller reads as "no rows"."""
        postgres.react("update", error("40P01"), error("40P01"))
        with pytest.raises(psycopg2.errors.DeadlockDetected):
            db.safe_execute("update t set a=1", max_retries=2)
        assert postgres.count("update") == 2


class TestATableThatExistsAlready:
    def test_creating_it_again_is_not_an_error(self, db, postgres):
        postgres.react("create table", error("42P07"))
        assert db.safe_execute("create table t(a int)") == []

    def test_inside_a_transaction_it_is(self, db, postgres):
        """The server has given the transaction up. Its COMMIT rolls back without an error, so all rows were lost in silence."""
        db.safe_execute("begin")
        postgres.react("create table", error("42P07"))
        with pytest.raises(psycopg2.errors.DuplicateTable):
            db.safe_execute("create table t(a int)")


class TestCursors:
    def test_a_returned_cursor_keeps_its_rows(self, db):
        """It used to be the shared cursor of the thread, so the next statement replaced the rows under the caller."""
        cursor = db.safe_execute("select 5", return_cursor=True)
        db.safe_execute("select 6")
        assert cursor.fetchall() == [(5,)]

    def test_a_named_cursor_returns_its_rows_and_is_closed(self, db, postgres):
        assert db.safe_execute("select 5", cursor_name="big") == [(5,)]
        assert [statement.split()[0] for statement in postgres.statements[-3:]] == ["DECLARE", "FETCH", "CLOSE"]

    def test_a_taken_cursor_name_is_freed(self, db, postgres):
        postgres.react("DECLARE", error("42P03", 'cursor "big" already exists'))
        assert db.safe_execute("select 5", cursor_name="big") == [(5,)]
        assert postgres.statements[-4] == 'CLOSE "big"'

    def test_a_cursor_name_that_stays_taken_raises(self, db, postgres):
        """The loop used to end without a result, so the caller got None for a statement that never ran."""
        postgres.react("DECLARE", *[error("42P03", 'cursor "big" already exists')] * 2)
        with pytest.raises(psycopg2.errors.DuplicateCursor):
            db.safe_execute("select 5", cursor_name="big", max_retries=2)

    def test_the_fields_of_a_table_leave_out_the_excluded_ones(self, db, postgres):
        postgres.results["where 0=1"] = (("id", "name", "note"), [])
        assert db.get_table_fields("orders", "o", excluding="id, note") == "o.name name"
        assert db.get_table_fields("orders", "o", excluding=(name for name in ["name"])) == "o.id id,o.note note"


class TestPagesOfRows:
    INSERT = "insert into t(a) values %s returning id"

    def test_the_rows_of_all_pages_are_returned(self, db, postgres):
        """Only those of the last page came back."""
        assert db.safe_execute_values(self.INSERT, [(1,), (2,), (3,)], page_size=2) == [(1,), (2,), (3,)]
        assert postgres.count("insert") == 2

    def test_a_page_that_is_sent_again_does_not_repeat_the_earlier_ones(self, db, postgres):
        postgres.react("(3)", error("40P01"))
        assert db.safe_execute_values(self.INSERT, [(1,), (2,), (3,)], page_size=2) == [(1,), (2,), (3,)]
        assert [postgres.count("(1)"), postgres.count("(3)")] == [1, 2]

    def test_a_generator_survives_an_attempt_that_failed(self, db, postgres):
        """The first attempt used it up, so the second one inserted nothing and reported success."""
        postgres.react("insert", error("40P01"))
        assert db.safe_execute_values(self.INSERT, ((number,) for number in (1, 2))) == [(1,), (2,)]

    def test_no_rows_send_nothing(self, db, postgres):
        assert db.safe_execute_values(self.INSERT, []) == []
        assert postgres.count("insert") == 0

    @pytest.mark.parametrize("page_size", [0, -1])
    def test_a_page_without_rows_is_refused(self, db, page_size):
        with pytest.raises(ValueError, match="page_size"):
            db.safe_execute_values(self.INSERT, [(1,)], page_size=page_size)

    def test_an_unknown_way_to_execute_is_refused(self, db, postgres):
        """Nothing was sent, and the caller got the rows of the statement before."""
        with pytest.raises(ValueError, match="ex_type"):
            db.basic_db_execute("executemany", "insert into t(a) values (1)")


class TestSettings:
    @pytest.fixture
    def settings(self, db, postgres):
        postgres.results["from settings"] = (("name", "value", "type"), [("limit", "7", "int")])
        return postgres

    def test_every_namespace_gets_the_settings(self, db, settings):
        """A second one stayed empty until the interval of the first had passed."""
        first, second = {}, {}
        db.read_db_settings(first)
        db.read_db_settings(second)
        assert first == second == {"limit": 7}

    def test_a_new_namespace_with_values_of_its_own_is_not_taken_for_an_earlier_one(self, db, settings):
        """The earlier one was known by its address, which the next dict often gets."""
        for _ in range(20):
            namespace = {"limit": 1}
            db.read_db_settings(namespace)
            assert namespace == {"limit": 7}
            del namespace

    def test_the_same_namespace_is_read_once_per_interval(self, db, settings):
        namespace = {}
        db.read_db_settings(namespace)
        db.read_db_settings(namespace)
        assert settings.count("from settings") == 1
        db.read_db_settings(namespace, interval_minutes=0)
        assert settings.count("from settings") == 2

    def test_a_filter_is_a_read_of_its_own(self, db, settings):
        namespace = {}
        db.read_db_settings(namespace, settings_names_contains="limit")
        db.read_db_settings(namespace)
        assert settings.count("from settings") == 2

    def test_a_namespace_that_lost_its_settings_gets_them_again(self, db, settings):
        namespace = {}
        db.read_db_settings(namespace)
        namespace.clear()
        db.read_db_settings(namespace)
        assert namespace == {"limit": 7}

    def test_clearing_the_time_of_the_last_read_makes_all_due(self, db, settings):
        namespace = {}
        db.read_db_settings(namespace)
        db.last_db_settings_read_at = None
        db.read_db_settings(namespace)
        assert settings.count("from settings") == 2


class TestFetchInto:
    def test_a_dict_receives_the_fields_as_items(self, db, postgres):
        """The docstring of ``db_command`` offers it, and a dict has no attributes to set."""
        postgres.results["from  orders"] = (("id", "total"), [(5, 90)])
        target = {}
        db.db_command("select", "orders", where_fields="id", source={"id": 5}, returning="id,total", fetch_into=target)
        assert target == {"order_id": 5, "order_total": 90}

    def test_an_object_receives_them_as_attributes(self, db):
        class Order:
            pass

        order = Order()
        db.fetch_db_elements(order, [(5, 90)], "id, total", prefix="order_")
        assert vars(order) == {"order_id": 5, "order_total": 90}


class TestLogToDb:
    def _stored(self, postgres):
        return next(statement for statement in postgres.statements if statement.startswith("insert into logs"))

    def test_an_exception_is_stored_as_its_text(self, db, postgres):
        """The driver cannot bind an exception, so the row was lost together with the reason for it."""
        db.log_to_db(ValueError("no such order"), level="error", append_severity=True, application="shop")
        assert "'[ERROR] no such order'" in self._stored(postgres)

    def test_an_exception_without_a_text_is_stored_as_its_name(self, db, postgres):
        db.log_to_db(KeyError(), application="shop")
        assert "'KeyError()'" in self._stored(postgres)

    def test_details_can_be_a_dict_or_an_exception(self, db, postgres):
        db.log_to_db("failed", {"order": 5, 7: "x"}, OSError("disk full"), application="shop")
        stored = self._stored(postgres)
        assert '{"order":5,"7":"x"}' in stored.replace(": ", ":").replace(", ", ",")
        assert "'disk full'" in stored

    def test_no_message_is_stored_as_null(self, db, postgres):
        db.log_to_db(None, application="shop")
        assert self._stored(postgres).split("(")[2].split(",")[1].strip().upper() == "NULL"

    def test_a_row_is_written_again_when_the_connection_breaks(self, db, postgres):
        postgres.react("insert into logs", DROP)
        db.log_to_db("started", application="shop")
        assert postgres.count("insert into logs") == 2


class TestExecuteAlchemy:
    def test_the_statement_is_committed(self, db, postgres):
        db.execute_alchemy("update t set a=1")
        assert postgres.statements[-3:] == ["BEGIN", "update t set a=1", "COMMIT"]

    def test_a_refused_statement_is_sent_once(self, db, postgres, pauses):
        postgres.react("update", error("42P01"))
        with pytest.raises(sqlalchemy.exc.ProgrammingError):
            db.execute_alchemy("update missing set a=1")
        assert (postgres.count("update"), pauses) == (1, [])

    def test_a_deadlock_is_tried_again(self, db, postgres):
        postgres.react("update", error("40P01"))
        db.execute_alchemy("update t set a=1")
        assert postgres.count("update") == 2

    def test_a_statement_without_an_answer_is_not_sent_again(self, db, postgres):
        postgres.react("update", DROP)
        with pytest.raises(sqlalchemy.exc.OperationalError):
            db.execute_alchemy("update t set a=a+1")
        assert postgres.count("update") == 1

    def test_a_commit_without_an_answer_is_not_repeated(self, db, postgres):
        postgres.react("COMMIT", DROP)
        with pytest.raises(sqlalchemy.exc.OperationalError):
            db.execute_alchemy("update t set a=a+1")
        assert postgres.count("update") == 1

    def test_a_pooled_connection_that_died_is_replaced(self, db, postgres):
        db.execute_alchemy("update t set a=1")
        postgres.drop_connections()
        db.execute_alchemy("update t set a=2")
        assert postgres.count("a=2") == 1

    def test_connecting_is_tried_again_and_the_last_failure_is_raised_without_a_pause(self, db, postgres, pauses):
        postgres.stop()
        with pytest.raises(sqlalchemy.exc.OperationalError):
            db.execute_alchemy("update t set a=1", max_retries=3)
        assert len(pauses) == 2

    def test_sqlalchemy_1_4_commits_through_its_transaction(self, db, monkeypatch):
        """Its connections have no ``commit``; the statement ran and the call failed with an AttributeError."""
        old_connection = MagicMock(spec=["begin", "execute", "__enter__", "__exit__"])
        old_connection.__enter__.return_value = old_connection
        old_connection.__exit__.return_value = False
        monkeypatch.setattr(db, "conn_alchemy", MagicMock(connect=MagicMock(return_value=old_connection)))
        db.execute_alchemy("update t set a=1")
        old_connection.begin.return_value.commit.assert_called_once_with()


class TestDataFrames:
    def test_a_sample_of_a_table_is_limited_and_may_be_filtered(self, db, postgres):
        sqlglot = pytest.importorskip("sqlglot")
        postgres.results["FROM orders"] = (("id", "total"), [(5, 90)])
        assert db.showcase_table("orders", "total > 10", limit=3).to_dict("list") == {"id": [5], "total": [90]}
        parsed = [sqlglot.parse_one(statement, dialect="postgres") for statement in postgres.statements if "orders" in statement]
        (query,) = [each for each in parsed if each.find(sqlglot.exp.Table).name == "orders"]  # pandas also asks whether the text is the name of a table
        assert query.args["where"].this == sqlglot.parse_one("total > 10")
        assert query.args["limit"].expression == sqlglot.parse_one("3")

    def test_a_table_name_that_is_not_one_is_refused(self, db, postgres):
        with pytest.raises(ValueError):
            db.showcase_table("orders; drop table orders")
        assert postgres.count("orders") == 0
