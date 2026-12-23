"""Behaviour of ``pyutilz.database.db.upsert``: a bare string names one hash field while ``""`` and ``None`` name none,
the insert list adds the timestamp-check fields and drops the skipped ones, a conflict update takes an explicit value when
one is given and casts to the declared type otherwise, and the generated upsert names the conflict target and the updated
columns. An identifier that is not a plain SQL name is refused before any SQL is built, and so is an argument that the
statement has no place for. The expected texts were run on a PostgreSQL 15 server."""

from __future__ import annotations

import pytest

from pyutilz.database.db import upsert
from pyutilz.database.exceptions import SQLValidationError


class TestNormalizeHashFields:
    def test_a_bare_string_names_one_field(self):
        assert upsert._normalize_hash_fields("h") == ["h"]

    def test_an_empty_string_or_none_names_no_fields(self):
        assert upsert._normalize_hash_fields("") == []
        assert upsert._normalize_hash_fields(None) == []

    def test_a_sequence_is_listed(self):
        assert upsert._normalize_hash_fields(("a", "b")) == ["a", "b"]


class TestActualInsertFields:
    def test_timestamp_check_fields_are_added_and_skipped_fields_removed(self):
        assert upsert._actual_insert_fields(["a", "b"], ["ts"], ["b"]) == ["a", "ts"]

    def test_without_timestamp_fields_the_data_fields_are_kept(self):
        fields = ["a", "b"]
        assert upsert._actual_insert_fields(fields, [], []) == ["a", "b"]
        assert fields == ["a", "b"]


class TestConflictUpdateValues:
    def test_an_explicit_value_is_used_as_given(self):
        assert upsert._conflict_update_values({}, ["c"], {"c": "c + 1"}) == ["c=c + 1"]

    def test_a_typed_field_is_cast_from_the_excluded_row(self):
        assert upsert._conflict_update_values({"a": "int"}, ["a"], {}) == ["a=excluded.a::int"]

    def test_an_untyped_field_is_taken_from_the_excluded_row(self):
        assert upsert._conflict_update_values({}, ["b"], {}) == ["b=excluded.b"]


class TestBuildUpsertQuery:
    def test_the_query_names_the_conflict_target_and_the_updated_columns(self):
        sql = upsert.build_upsert_query(["a", "b"], "t", conflict_fields=["a"], on_conflict_update_fields=["b"])
        assert "insert into t (a,b)" in sql
        assert "on conflict (a) do update set b=excluded.b" in sql

    def test_an_identifier_that_is_not_a_plain_name_is_refused(self):
        with pytest.raises(SQLValidationError, match="Invalid SQL identifier"):
            upsert.build_upsert_query(["a b"], "t")


HISTORY = {"history_table_name": "h", "history_fields": ["id", "v", "seen"]}
TIMES = {"timestamp_check_fields": ["seen"], "timestamp_update_fields": ["changed"]}


def _build(**kwargs) -> str:
    """The statement for a table ``t(id, v, md5)`` on one line."""
    return " ".join(upsert.build_upsert_query(["id", "v", "md5"], "t", raw_sql=True, **kwargs).split())


class TestNothingIsIgnored:
    @pytest.mark.parametrize("name, value", [("history_fields", ["id"]), ("hash_fields", "md5"), ("timestamp_update_fields", ["changed"])])
    def test_what_only_a_history_table_uses_needs_one(self, name, value):
        with pytest.raises(ValueError, match=f"history_table_name nothing uses {name}"):
            _build(**{name: value})

    def test_an_update_needs_a_conflict_key(self):
        """The rows that collided were skipped, with the request to update them."""
        with pytest.raises(ValueError, match="updating v on conflict needs conflict_fields"):
            _build(conflict_fields=[], on_conflict_update_fields=["v"])

    def test_a_clause_of_the_caller_may_name_the_key_itself(self):
        assert "on conflict (id) do update set v=1" in _build(conflict_fields=[], on_conflict_update_fields=["v"], custom_onconflict="on conflict (id) do update set v=1")

    def test_a_value_is_an_update_also_without_its_field_in_the_list(self):
        """The mapping alone gave DO NOTHING, and next to other fields it was left out."""
        assert "on conflict (id) do update set v=t.v || 'x' " in _build(on_conflict_update_values={"v": "t.v || 'x'"})
        assert "do update set md5=excluded.md5,v=t.v || 'x' " in _build(on_conflict_update_fields=["md5"], on_conflict_update_values={"v": "t.v || 'x'"})

    def test_a_field_in_both_is_set_once(self):
        assert "do update set v=t.v || 'x' " in _build(on_conflict_update_fields=["v"], on_conflict_update_values={"v": "t.v || 'x'"})

    def test_the_keys_of_the_values_are_identifiers(self):
        with pytest.raises(SQLValidationError):
            _build(on_conflict_update_values={"v=1; drop table t; --": "1"})


class TestReturnedRows:
    def test_the_plain_upsert_returns_a_constant_per_row(self):
        """PostgreSQL refused it: a WITH query without RETURNING cannot be read from."""
        assert _build().endswith("on conflict (id) do nothing returning 1) select 1 from fresh_data")

    def test_the_requested_fields_are_returned(self):
        assert _build(returning_fields=["id", "v"]).endswith("returning id,v) select id,v from fresh_data")

    def test_a_clause_with_a_returning_of_its_own_gets_no_second_one(self):
        statement = _build(custom_onconflict="on conflict (id) do nothing RETURNING id", returning_fields=["id"])
        assert statement.endswith("on conflict (id) do nothing RETURNING id) select id from fresh_data")


class TestStampingChangedRows:
    """``changed`` gets the time of the check for the rows that went into the history table."""

    def test_the_key_has_to_be_copied(self):
        """The history table answered with an id of its own, so other rows were stamped."""
        with pytest.raises(ValueError, match="add id to history_fields"):
            _build(history_table_name="h", history_fields=["v", "seen"], **TIMES)

    def test_a_copied_time_is_read_back(self):
        assert "insert into h(id,v,seen) select u.id,u.v,u.seen from fresh_data u returning id,seen) select * from changed_data" in _build(**HISTORY, **TIMES)

    def test_a_time_that_is_not_copied_is_computed_again(self):
        """The history table answered with its default, so ``changed`` became NULL."""
        statement = _build(history_table_name="h", history_fields=["id", "v"], **TIMES)
        assert "from fresh_data u returning id,now()::timestamptz at time zone 'utc' as seen) select * from changed_data" in statement
        assert "update t AS u set changed=c.seen from changed_data as c where u.id=c.id" in statement

    def test_without_times_nothing_is_read_from_the_history_table(self):
        """It need not have a column with the name of the key."""
        assert _build(history_table_name="h", history_fields=["v"]).endswith("insert into h(v) select u.v from fresh_data u returning 1) select 1 from changed_data")

    def test_a_second_upsert_in_the_same_transaction_makes_room_for_its_table(self):
        """The table of the first one lives until the commit. The second CREATE failed, and the COMMIT rolled everything back."""
        assert _build(**HISTORY, **TIMES).startswith("drop table if exists pg_temp.changed_data; create temp table changed_data ON COMMIT DROP as (")
