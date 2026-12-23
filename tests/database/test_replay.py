"""Behaviour of ``pyutilz.database.db._replay``: which statements only read, what an error says about the statement that got it,
and whether the statement may be sent once more. Nothing here talks to a database."""

from __future__ import annotations

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2 import errors, sql

from pyutilz.database.db import _replay
from pyutilz.database.db._replay import Call, Outcome
from tests.timing_support import best_seconds


def _call(statement="insert into t(a) values (1)", cursor_name=None, replay=None):
    return Call("execute", statement, None, cursor_name, False, None, 100, None, replay)


class _WithCode(psycopg2.OperationalError):
    """An error as the driver raises it for an answer of the server, with the given SQLSTATE."""

    pgcode = None

    def __init__(self, code):
        super().__init__(f"error {code}")
        self.pgcode = code


class TestOnlyReads:
    @pytest.mark.parametrize(
        "statement",
        [
            "select 1",
            "  SELECT a from t",
            "(select 1) union (select 2)",
            "-- the newest rows\nselect * from t",
            "/* report * daily */ select 1",
            "with recent as (select * from t) select * from recent",
            "values (1), (2)",
            "table t",
            "show server_version",
            "select 1;",
            "select 1 ;  ",
            b"select 1",
            sql.SQL("select {} from {}").format(sql.Identifier("a"), sql.Identifier("update")),
        ],
    )
    def test_a_statement_that_reads(self, statement):
        assert _replay.only_reads(statement) is True

    @pytest.mark.parametrize(
        "statement",
        [
            "insert into t(a) values (1)",
            "update t set a=1",
            "delete from t",
            "with gone as (delete from t returning *) select * from gone",
            "with source as (select 1) insert into t select * from source",
            "select * into copy from t",
            "select 1; delete from t",
            "select 1; select nextval('s')",
            "create table t(a int)",
            "call refresh()",
            "",
            "-- select 1",
            b"delete from t",
            sql.SQL("insert into {} values (1)").format(sql.Identifier("t")),
            None,
        ],
    )
    def test_a_statement_that_may_write(self, statement):
        assert _replay.only_reads(statement) is False

    def test_a_writing_word_inside_a_literal_counts_too(self):
        """The text is not parsed, so in doubt a statement is taken for a write: it is only not repeated."""
        assert _replay.only_reads("select * from t where note = 'to update'") is False

    def test_a_column_that_only_contains_such_a_word_does_not_count(self):
        assert _replay.only_reads("select updated_at, deleted, insert_time from t") is True

    @pytest.mark.parametrize("unit", ["/* a */ ", "-- a\n", "*", "(", "/* "])
    def test_a_long_beginning_is_read_in_linear_time(self, unit):
        size = 50_000
        ordinary = best_seconds(lambda: _replay.only_reads("select " + "price, " * (size // 7)))
        assert best_seconds(lambda: _replay.only_reads("/*" * (unit == "*") + unit * (size // len(unit)) + "x")) < 60 * ordinary


class TestOutcome:
    def test_a_statement_that_was_never_sent_was_not_applied(self):
        assert _replay.outcome_of(psycopg2.OperationalError("connection refused"), _call(), False, False) is Outcome.NOT_APPLIED

    def test_a_closed_cursor_is_found_before_anything_is_sent(self):
        assert _replay.outcome_of(psycopg2.InterfaceError("cursor already closed"), _call(), True, False) is Outcome.NOT_APPLIED

    @pytest.mark.parametrize("code", [None, "08006", "08003"])
    def test_a_connection_that_broke_before_the_answer_leaves_it_open(self, code):
        assert _replay.outcome_of(_WithCode(code), _call(), True, False) is Outcome.UNKNOWN

    @pytest.mark.parametrize("code", ["57P01", "57P02", "57P03", "57P05", "40001", "40P01"])
    def test_a_server_that_ends_the_session_or_rolls_back_did_not_apply_it(self, code):
        assert _replay.outcome_of(_WithCode(code), _call(), True, False) is Outcome.NOT_APPLIED

    @pytest.mark.parametrize("code", ["57014", "55P03", "53100", "53300", "40003"])
    def test_a_timeout_a_lock_or_a_full_disk_is_final(self, code):
        assert _replay.outcome_of(_WithCode(code), _call(), True, False) is Outcome.FINAL

    @pytest.mark.parametrize("statement", ["create index concurrently i on t(a)", "REINDEX TABLE CONCURRENTLY t", "call refresh()", "do $$ begin end $$"])
    def test_a_statement_of_several_transactions_may_be_half_done(self, statement):
        assert _replay.outcome_of(_WithCode("40P01"), _call(statement), True, False) is Outcome.FINAL

    @pytest.mark.parametrize("error", [errors.UniqueViolation("duplicate key"), errors.UndefinedTable("no such table"), ValueError("bad value")])
    def test_any_other_error_is_final(self, error):
        assert _replay.outcome_of(error, _call(), True, False) is Outcome.FINAL

    def test_a_loss_that_libpq_has_not_noticed_leaves_it_open_too(self):
        """psycopg2 raises the base class of its errors then, without a code."""
        assert _replay.outcome_of(psycopg2.DatabaseError("could not receive data from server"), _call(), True, False) is Outcome.UNKNOWN

    def test_an_error_that_the_driver_finds_itself_is_final(self):
        """It has no code either, but a class of its own."""
        assert _replay.outcome_of(psycopg2.ProgrammingError("can't execute an empty query"), _call(""), True, False) is Outcome.FINAL

    @pytest.mark.parametrize("sent", [False, True])
    def test_inside_a_transaction_every_loss_is_final(self, sent):
        """The earlier statements went with the connection, so this one must not be applied without them."""
        assert _replay.outcome_of(psycopg2.OperationalError("server closed the connection"), _call("select 1"), sent, True) is Outcome.FINAL


class TestCursorCollision:
    def test_a_taken_cursor_name_can_be_tried_again(self):
        error = psycopg2.ProgrammingError('cursor "c1" already exists')
        assert _replay.outcome_of(error, _call("select 1", cursor_name="c1"), True, False) is Outcome.NOT_APPLIED

    def test_the_code_counts_whatever_the_language_of_the_message(self):
        class _Translated(psycopg2.ProgrammingError):
            pgcode = "42P03"

        assert _replay.is_cursor_collision(_Translated("курсор уже существует"), _call("select 1", cursor_name="c1")) is True

    def test_a_duplicate_value_in_a_column_named_like_a_cursor_is_not_a_collision(self):
        error = errors.UniqueViolation("Key (cursor_id)=(1) already exists.")
        assert _replay.outcome_of(error, _call(), True, False) is Outcome.FINAL


class TestMayRepeat:
    @pytest.mark.parametrize("replay", [None, True, False])
    def test_a_statement_that_was_not_applied_is_repeated(self, replay):
        assert _replay.may_repeat(Outcome.NOT_APPLIED, _call(replay=replay)) is True

    @pytest.mark.parametrize("replay", [None, True, False])
    def test_a_refused_statement_is_not(self, replay):
        assert _replay.may_repeat(Outcome.FINAL, _call(replay=replay)) is False

    @pytest.mark.parametrize(
        ("statement", "replay", "repeated"),
        [
            ("select 1", None, True),
            ("delete from t", None, False),
            ("delete from t", True, True),
            ("select nextval('s')", False, False),
        ],
    )
    def test_without_an_answer_a_read_is_repeated_and_a_write_only_on_request(self, statement, replay, repeated):
        assert _replay.may_repeat(Outcome.UNKNOWN, _call(statement, replay=replay)) is repeated


def test_the_preview_is_the_start_of_the_statement():
    assert _call("select " + "x" * 1000).preview == "select " + "x" * 493
