"""Pure upsert / history query builder carved out of db.py.

``build_upsert_query`` constructs a SQL string; it does NOT touch the
module-level connection globals. Re-exported by the db.__init__ facade.
"""
# ----------------------------------------------------------------------------------------------------------------------------
# Pure upsert / history query builder carved out of db.py.
# build_upsert_query constructs a SQL string; it does NOT touch the
# module-level connection globals. Re-exported by the db.__init__ facade.
# ----------------------------------------------------------------------------------------------------------------------------

import re

from pyutilz.database.db.sql_helpers import validate_sql_identifier
from typing import Iterable, Optional, TypeVar as _TypeVar

_T = _TypeVar("_T")

# A RETURNING clause that a custom ON CONFLICT clause brings along; there can be only one.
_RETURNING_RE = re.compile(r"\breturning\b", re.IGNORECASE)


def _fresh_data_returning_fields(history_fields, hash_fields, fields_names, history_table_name, conflict_fields) -> list:
    """Columns the ``fresh_data`` CTE must RETURN, given what the history CTE downstream reads.

    Split out of ``build_upsert_query`` to keep that function within the project's C901 budget.

    A COPY of ``history_fields`` is built, never an alias: ``returning_fields += [hash_field]`` is
    an in-place mutation, and binding to the caller's own list leaked hash fields into the history
    table's INSERT column list permanently.

    The history CTE joins ``fresh_data u`` to the base table on the conflict key
    (``u.<conflict_field>=c.<conflict_field>``), so every conflict field must be projected here.
    A caller who did not happen to also list the key in ``history_fields`` got
    ``ERROR: column u.<key> does not exist`` at execution time, from a builder whose only job is to
    emit valid SQL. ``dict.fromkeys`` preserves order while de-duplicating.
    """
    returning_fields = list(history_fields)
    if hash_fields:
        for hash_field in hash_fields:
            if hash_field not in fields_names:  # both lists already identifier-validated; hash_fields must be a subset of the insert columns
                raise AssertionError(f"hash field {hash_field!r} is not an insert column")
            if hash_field not in history_fields:
                returning_fields += [hash_field]
    if history_table_name:
        returning_fields = list(dict.fromkeys(returning_fields + list(conflict_fields)))
    return returning_fields


def _normalize_hash_fields(hash_fields: Optional[Iterable[str]]) -> list:
    """Return ``hash_fields`` as a list; a bare str names a single field, and ``""`` or None means no hash fields."""
    if isinstance(hash_fields, str):
        # A bare str would otherwise be iterated character-by-character below (for hash_field in
        # hash_fields), silently corrupting the generated SQL. "" (the default/no-op) stays as-is;
        # any other bare str is treated as a single field name, matching the pre-fix behavior most
        # callers actually relied on when they passed a single hash column.
        return [hash_fields] if hash_fields else []
    return list(hash_fields) if hash_fields is not None else []


def _validate_identifiers(
    table_name: str,
    history_table_name: Optional[str],
    history_fields: list,
    fields_names: list,
    conflict_fields: list,
    on_conflict_update_fields: list,
    returning_fields: list,
    timestamp_check_fields: list,
    timestamp_update_fields: list,
    skip_fields: list,
    history_fields_aliases: dict,
    hash_fields: list,
) -> None:
    """Validate every identifier spliced into the raw SQL and reject a history table without history fields."""
    # Validate every identifier that ends up spliced into the raw SQL below (table/history table/column names).
    # ``custom_onconflict``, ``on_conflict_update_values`` values and ``default_timestamp`` are accepted as raw SQL
    # fragments by design (see the WARNING in the docstring).
    validate_sql_identifier(table_name)
    if history_table_name:
        validate_sql_identifier(history_table_name)
        # Without history_fields the fresh_data CTE gets no RETURNING clause, so the history INSERT
        # below would emit `insert into <hist>() select  from fresh_data` -- a syntax error only
        # discovered at execution time.
        if not history_fields:
            raise ValueError("history_table_name requires a non-empty history_fields list")
    for _identifier_list in (
        fields_names,
        conflict_fields,
        on_conflict_update_fields,
        returning_fields,
        history_fields,
        timestamp_check_fields,
        timestamp_update_fields,
        skip_fields,
        list(history_fields_aliases.keys()),
        list(history_fields_aliases.values()),
    ):
        for _field in _identifier_list:
            validate_sql_identifier(_field)
    if hash_fields:
        for hash_field in hash_fields:
            validate_sql_identifier(hash_field)


def _refuse_what_would_be_ignored(
    history_table_name: Optional[str],
    history_fields: list,
    hash_fields: list,
    timestamp_update_fields: list,
    conflict_fields: list,
    conflict_updates: list,
    custom_onconflict: Optional[str],
) -> None:
    """Raise ValueError for a combination in which a part of the request has no place in the statement.

    Each of them used to be left out in silence: the statement ran, and what the caller had asked for did not happen.
    """
    if not history_table_name:
        needing_history = {"history_fields": history_fields, "hash_fields": hash_fields, "timestamp_update_fields": timestamp_update_fields}
        ignored = [name for name, value in needing_history.items() if value]
        if ignored:
            raise ValueError(f"without a history_table_name nothing uses {', '.join(ignored)}")
    elif timestamp_update_fields:
        # The rows to stamp are found through the history rows just written, so these must carry the key.
        not_copied = [field for field in conflict_fields if field not in history_fields]
        if not_copied:
            raise ValueError(f"timestamp_update_fields need the conflict key in the history table: add {', '.join(not_copied)} to history_fields")
    if conflict_updates and not conflict_fields and not custom_onconflict:
        raise ValueError(f"updating {', '.join(conflict_updates)} on conflict needs conflict_fields: PostgreSQL has no DO UPDATE without a key")


def _validate_fields_types(fields_names: list, fields_types: dict, timestamp_check_fields: list) -> None:
    """Check the duplicate-column invariants and that every field type is on the allow-list."""
    for field in timestamp_check_fields:
        if field in fields_names:  # duplicate column in the generated SELECT list; not injection
            raise AssertionError(f"timestamp check field {field!r} duplicates an insert column")
        if field in fields_types:  # same duplicate-column guard; fields_types keys are matched against validated fields_names
            raise AssertionError(f"timestamp check field {field!r} duplicates a field type entry")

    for field_name, field_type in fields_types.items():
        if field_name not in fields_names:  # field_name only used via membership tests below, so a stray key cannot reach the generated SQL
            raise AssertionError(f"field type entry {field_name!r} is not an insert column")
        if field_type not in "int bigint smallint float real numeric json jsonb text timestamp".split(" "):
            # field_type is spliced verbatim into the SQL as "field::<field_type>" below (line ~119/146); under
            # `python -O` a skipped assert would let an unvalidated field_type inject arbitrary SQL, so this must
            # be a real, non-disable-able check rather than an assert.
            raise ValueError(f"Invalid field_type for {field_name!r}: {field_type!r}")


def _actual_insert_fields(fields_names: list, timestamp_check_fields: list, skip_fields: list) -> list:
    """Return the insert column list: the data fields plus timestamp-check fields, minus skipped ones."""
    if len(timestamp_check_fields) > 0:
        actual_fields_names = fields_names + timestamp_check_fields
    else:
        actual_fields_names = fields_names.copy()

    for field in skip_fields:
        if field in actual_fields_names:
            actual_fields_names.remove(field)
    return actual_fields_names


def _time_of_check(default_timestamp: str) -> str:
    """Return the SQL expression for the time of this check: ``default_timestamp``, as a UTC clock time when it names a point in time."""
    conversion_clause = " at time zone 'utc' " if ("now" in default_timestamp.lower() or "to_timestamp" in default_timestamp.lower()) else ""
    return f"{default_timestamp}::timestamptz {conversion_clause}"


def _select_values(actual_fields_names: list, fields_types: dict, timestamp_check_fields: list, default_timestamp: str) -> list:
    """Return the SELECT-list expressions for the insert columns, casting typed fields and stamping timestamp-check fields."""
    values = []
    for field in actual_fields_names:
        if field in fields_types:
            values.append(field + "::" + fields_types[field])
        elif field in timestamp_check_fields:
            values.append(_time_of_check(default_timestamp))
        else:
            values.append(field)
    return values


def _on_conflict_clause(
    fields_names: list,
    conflict_fields: list,
    fields_types: dict,
    on_conflict_update_fields: list,
    on_conflict_update_values: dict,
    custom_onconflict: Optional[str],
) -> str:
    """Return the ON CONFLICT fragment appended to the fresh_data insert."""
    if custom_onconflict or (conflict_fields is not None and len(conflict_fields) > 0 and len(on_conflict_update_fields) > 0):
        if custom_onconflict:
            return custom_onconflict
        for field in conflict_fields:
            if field not in fields_names:  # both lists already identifier-validated; ON CONFLICT targets must also be insert columns
                raise AssertionError(f"ON CONFLICT field {field!r} is not an insert column")

        update_values = _conflict_update_values(fields_types, on_conflict_update_fields, on_conflict_update_values)
        # conflict_fields validated above; update_values entries are "field=..." fragments built from validated
        # field names plus on_conflict_update_values entries, which are accepted raw SQL fragments by design
        return f"on conflict ({','.join(conflict_fields)}) do update set {','.join(update_values)}"  # nosec B608
    if conflict_fields:
        # Regression fix: a caller wanting "skip duplicates on this specific key, but still
        # error on other unique-constraint violations" (conflict_fields=["id"],
        # on_conflict_update_fields=[] -- the natural way to express a targeted DO NOTHING)
        # previously fell all the way to the bare "on conflict do nothing" branch below,
        # completely ignoring conflict_fields. A bare ON CONFLICT DO NOTHING matches ANY
        # unique/exclusion constraint violation on the table, not just the intended one -- e.g.
        # a genuine duplicate-email bug on an unrelated unique constraint would be silently
        # swallowed too, when the caller only asked to tolerate collisions on `conflict_fields`.
        return f"on conflict ({','.join(conflict_fields)}) do nothing "  # nosec B608 - conflict_fields validated above
    return "on conflict do nothing "


def _conflict_update_values(fields_types: dict, on_conflict_update_fields: list, on_conflict_update_values: dict) -> list:
    """Return the ``field=...`` assignments for the ON CONFLICT DO UPDATE SET list."""
    update_values = []
    for field in on_conflict_update_fields:
        # assert field in actual_fields_names,f"{field} not in actual_fields_names"
        if field in on_conflict_update_values:
            update_values.append(field + "=" + on_conflict_update_values[field])
        elif field in fields_types:
            update_values.append(field + "=excluded." + field + "::" + fields_types[field])
        else:
            update_values.append(field + "=excluded." + field)
    return update_values


def _changed_data_returning(
    history_fields: list,
    history_fields_aliases: dict,
    conflict_fields: list,
    timestamp_check_fields: list,
    timestamp_update_fields: list,
    default_timestamp: str,
) -> list:
    """Return the RETURNING projection of changed_data: the conflict key and the times of the check, for the trailing UPDATE.

    These are columns of the HISTORY table. One that ``history_fields`` does not name was not written, so the server would
    return its default (NULL, or the history table's own serial id) or not know it at all: the time of the check is computed
    once more instead, and a key that is not copied has been refused already. Without timestamps to update nothing reads them.
    """
    if not timestamp_update_fields:
        return ["1"]
    projection = []
    for field in dict.fromkeys(conflict_fields + timestamp_check_fields):
        if field not in history_fields:
            projection.append(f"{_time_of_check(default_timestamp)} as {field}")
        elif field in history_fields_aliases:
            # Regression fix: an aliased field used to be DROPPED from changed_data's RETURNING list, yet
            # the trailing `update ... from changed_data as c where u.<key>=c.<key>` still referenced it
            # under its ORIGINAL name -- `ERROR: column c.<key> does not exist`, and only on the second
            # statement, after the first had already inserted into both tables. Project it back under the
            # original name instead.
            projection.append(f"{history_fields_aliases[field]} as {field}")
        else:
            projection.append(field)
    return projection


def _history_query(
    query: str,
    table_name: str,
    history_table_name: str,
    history_fields: list,
    history_fields_aliases: dict,
    timestamp_update_fields: list,
    timestamp_check_fields: list,
    conflict_fields: list,
    hash_fields: list,
    default_timestamp: str,
) -> str:
    """Append the changed_data history CTE, and the timestamp UPDATE when requested, to ``query``."""
    if not conflict_fields:  # arity guard: a history table needs a conflict key to join against, not an identifier check
        raise AssertionError("conflict_fields must not be empty")

    # history_fields validated above; history_fields_final entries come from history_fields_aliases (also validated) or
    # history_fields itself, so every element here is a validated identifier
    history_fields_final = [history_fields_aliases.get(field, field) for field in history_fields]
    hist_query = f"""
    ,changed_data as (insert into {history_table_name}({','.join(history_fields_final)}) select {','.join(['u.'+field for field in history_fields])} from fresh_data u
    """  # nosec B608
    f_ = _changed_data_returning(history_fields, history_fields_aliases, conflict_fields, timestamp_check_fields, timestamp_update_fields, default_timestamp)

    # The join predicate is the conflict key in BOTH branches: without it the trailing
    # UPDATE ... FROM changed_data below degenerates into a cross join that overwrites the
    # timestamp column on every row of the table.
    join_condtion = " and ".join([f"u.{field}=c.{field}" for field in conflict_fields])

    if hash_fields:
        hash_changing_conds = [
            f"((c.{hash_field} is null and u.{hash_field} is not null) or (c.{hash_field} is not null and u.{hash_field} is null) or (c.{hash_field}<>u.{hash_field}))"
            for hash_field in hash_fields
        ]
        hash_changing_cond = " OR ".join(hash_changing_conds)

        hist_query += f"left join {table_name} c on {join_condtion} where ({hash_changing_cond}) returning {','.join(f_)}"
    else:
        hist_query += f" returning {','.join(f_)}"

    hist_query += ")"
    query += hist_query

    if len(timestamp_update_fields) > 0:
        if len(timestamp_update_fields) != len(timestamp_check_fields):
            raise ValueError(
                f"timestamp_update_fields ({len(timestamp_update_fields)}) and timestamp_check_fields ({len(timestamp_check_fields)}) must pair 1:1"
            )

        upd_fields_and_vals = ",".join([f"{ufield}=c.{cfield}" for ufield, cfield in zip(timestamp_update_fields, timestamp_check_fields)])

        the_join_condtion = f"where {join_condtion}" if join_condtion else ""

        # table_name/upd_fields_and_vals built from validated identifiers above
        query += f" select * from changed_data); with tmp as (update {table_name} AS u set {upd_fields_and_vals} from changed_data as c {the_join_condtion}) select count(*) from changed_data;"  # nosec B608

        # Inside a transaction of the caller the table of the previous upsert is still there; pg_temp keeps away from a real one.
        query = "drop table if exists pg_temp.changed_data; create temp table changed_data ON COMMIT DROP as (" + query
    else:
        query += " select 1 from changed_data"
    return query


def build_upsert_query(
    fields_names: list,
    table_name: str,
    conflict_fields: Optional[list] = None,
    fields_types: Optional[dict] = None,
    skip_fields: Optional[list] = None,
    timestamp_check_fields: Optional[list] = None,
    timestamp_update_fields: Optional[list] = None,
    on_conflict_update_fields: Optional[list] = None,
    on_conflict_update_values: Optional[dict] = None,
    custom_onconflict: Optional[str] = None,
    returning_fields: Optional[list] = None,
    history_table_name: Optional[str] = None,
    history_fields: Optional[list] = None,
    history_fields_aliases: Optional[dict] = None,
    hash_fields: Optional[Iterable[str]] = "",
    default_timestamp: str = "now()",
    raw_sql: bool = False,
) -> str:
    """
    Inserts new records or Updates fields in a Postgres table
    Optionally saves data into History table after comparing Hash field of the new and old record.

    WARNING: ``default_timestamp``, ``custom_onconflict`` and the values of
    ``on_conflict_update_values`` are spliced verbatim into the generated statement (raw SQL
    fragments, unvalidated). ``custom_onconflict`` and ``on_conflict_update_values`` are refused unless ``raw_sql=True``
    is passed (audit finding X-09). They must NEVER be built from external/user-controlled input; only
    pass trusted, hard-coded or internally-constructed expressions. Every other argument is
    validated as a SQL identifier.

    The statement returns one row per written row with the ``returning_fields``, or a constant 1. With a history table it returns
    one row per changed row, and with ``timestamp_update_fields`` a single row with the number of them.

    Args:
        fields_names: Names of the columns written by the insert, in order.
        table_name: Target table.
        conflict_fields: Columns that form the ON CONFLICT key (default ``["id"]``).
        fields_types: Mapping of field name to its SQL type, used when building the VALUES cast list.
        skip_fields: Fields left out of the insert column list.
        timestamp_check_fields: when element was last checked (queried from source)
        timestamp_update_fields: when element was last updated (queried from source and found changed). Needs a history table
            whose history_fields include the conflict_fields.
        on_conflict_update_fields: Fields overwritten with the excluded row's values on conflict.
        on_conflict_update_values: Mapping of field name to the raw SQL expression used instead of the excluded value on conflict.
            Its fields are updated whether or not on_conflict_update_fields names them.
        custom_onconflict: Raw ON CONFLICT clause that replaces the generated one.
        returning_fields: Columns for the RETURNING clause; replaced by the history-comparison fields when history_table_name is set.
        history_table_name: Optional history table that receives changed rows.
        history_fields: Fields copied into the history table; needs history_table_name, like hash_fields.
        history_fields_aliases: Mapping of history field name to the column name used in the history table.
        hash_fields: Fields whose hash is compared between new and old records to detect a change. A bare str names a single field.
        default_timestamp: the SQL expression written for every timestamp_check_field in the insert's
            select list (default ``now()``).
        raw_sql: Must be True to pass ``custom_onconflict`` or ``on_conflict_update_values``; the default refuses them.

    Returns:
        The SQL statement text, with the ``%s`` placeholder for the VALUES list.
    """
    conflict_fields = ["id"] if conflict_fields is None else conflict_fields
    fields_types = {} if fields_types is None else fields_types
    history_fields = [] if history_fields is None else history_fields
    history_fields_aliases = {} if history_fields_aliases is None else history_fields_aliases
    on_conflict_update_fields = [] if on_conflict_update_fields is None else on_conflict_update_fields
    on_conflict_update_values = {} if on_conflict_update_values is None else on_conflict_update_values
    if (custom_onconflict or on_conflict_update_values) and not raw_sql:
        # X-09: these are spliced into the statement verbatim. Refused unless the caller says it is passing trusted SQL.
        raise TypeError("custom_onconflict and on_conflict_update_values are raw SQL fragments: pass raw_sql=True for trusted input")
    returning_fields = [] if returning_fields is None else returning_fields
    skip_fields = [] if skip_fields is None else skip_fields
    timestamp_check_fields = [] if timestamp_check_fields is None else timestamp_check_fields
    timestamp_update_fields = [] if timestamp_update_fields is None else timestamp_update_fields
    hash_fields = _normalize_hash_fields(hash_fields)
    conflict_updates = list(dict.fromkeys([*on_conflict_update_fields, *on_conflict_update_values]))
    # ------------------------------
    # Checks!
    # ------------------------------

    if not fields_names:  # arity guard against building a query with zero columns, not an identifier check
        raise AssertionError("fields_names must not be empty")

    _validate_identifiers(
        table_name,
        history_table_name,
        history_fields,
        fields_names,
        conflict_fields,
        conflict_updates,
        returning_fields,
        timestamp_check_fields,
        timestamp_update_fields,
        skip_fields,
        history_fields_aliases,
        hash_fields,
    )
    _refuse_what_would_be_ignored(
        history_table_name, history_fields, hash_fields, timestamp_update_fields, conflict_fields, conflict_updates, custom_onconflict
    )
    _validate_fields_types(fields_names, fields_types, timestamp_check_fields)

    # ------------------------------
    # Building query
    # ------------------------------

    query = f"with data({','.join(fields_names)}) as (VALUES %s)"

    actual_fields_names = _actual_insert_fields(fields_names, timestamp_check_fields, skip_fields)
    values = _select_values(actual_fields_names, fields_types, timestamp_check_fields, default_timestamp)
    # table_name/actual_fields_names validated above (actual_fields_names is derived from fields_names/timestamp_check_fields,
    # minus skip_fields, so its members were already validated as identifiers)
    fresh_query = f"""
    insert into {table_name} ({','.join(actual_fields_names)})
    select {','.join(values)}
    from data """  # nosec B608

    # ------------------------------
    # On conflict
    # ------------------------------

    fresh_query += _on_conflict_clause(
        fields_names,
        conflict_fields,
        fields_types,
        conflict_updates,
        on_conflict_update_values,
        custom_onconflict,
    )

    if history_table_name:
        # Regression fix: `returning_fields = history_fields` bound returning_fields to the SAME
        # list object as history_fields (which, unless the caller passed None, is literally the
        # caller's own list) -- the `returning_fields += [hash_field]` below is list.__iadd__, an
        # in-place mutation, so it also mutated history_fields (and the caller's original list)
        # permanently, leaking hash_field(s) into the history-table INSERT's column list
        # (history_fields_final, built from history_fields further down) even though the caller
        # never asked for them there.
        returning_fields = _fresh_data_returning_fields(history_fields, hash_fields, fields_names, history_table_name, conflict_fields)
    # PostgreSQL refuses to read from a WITH query that writes and has no RETURNING clause, so there is always one.
    returning = ",".join(returning_fields) or "1"
    if not (custom_onconflict and _RETURNING_RE.search(custom_onconflict)):
        fresh_query += f" returning {returning}"
    query += f", fresh_data as ({fresh_query})"

    if history_table_name:
        query = _history_query(
            query,
            table_name,
            history_table_name,
            history_fields,
            history_fields_aliases,
            timestamp_update_fields,
            timestamp_check_fields,
            conflict_fields,
            hash_fields,
            default_timestamp,
        )
    else:
        query += f" select {returning} from fresh_data"  # nosec B608 - returning_fields validated above
    return query
