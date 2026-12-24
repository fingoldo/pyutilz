"""DDL / schema helpers for ``pyutilz.database.db``.

Table existence + autocreation, id<->name lookup dictionaries, range-partition create/drop, enum
generation from a table, and the JSON-column optimization advisor. Everything here reaches the DB
through the facade's ``safe_execute``, so it carries no connection state of its own.
"""

from typing import Any, Dict, Optional, Sequence, Tuple, Union

from ._common import (
    logger,
    datetime,
    timezone,
    date,
    sql,
    weekofmonth,
    datetime_to_utc_timestamp,
    relativedelta,
    Enum,
)
from .sql_helpers import make_set_excluded_clause, validate_sql_identifier

# See the PROJECT IDIOM comment in connection.py.
import pyutilz.database.db as _facade

# NAMEDATALEN - 1 of a standard PostgreSQL build; a validated name is ASCII, so its characters are its bytes.
_MAX_IDENTIFIER_BYTES = 63
_NOT_CACHED = object()  # no entry in a cache that the caller supplies; None is a cached answer


def check_if_pg_table_exists(table_name: str, schema_name: Optional[str] = "public") -> Optional[bool]:
    """True when ``table_name`` exists in ``schema_name`` according to ``information_schema.tables``.

    Three-state on purpose: ``None`` means the probe itself did not come back (``safe_execute``
    swallowed an error, or the connection was lost), which is NOT the same as "the table is
    absent". A caller that must not act on an unknown has to test ``is False`` / ``is None``
    rather than truthiness.
    """
    # table_name/schema_name are compared against information_schema metadata columns as VALUES,
    # not identifiers -- parameterized via %s placeholders (correctness/consistency fix: this
    # previously used u()'s manual quote-doubling escape instead of driver-level parameter
    # binding, unlike log_to_db()'s equivalent query a few lines above in the same file, which
    # already used %s correctly for the same class of comparison).
    res = _facade.safe_execute(
        """
    SELECT EXISTS (
       SELECT FROM information_schema.tables
       WHERE  table_schema = %s AND table_name = %s
   )""",
        (schema_name, table_name),
    )
    if res:
        return bool(res[0][0])
    return None


def ensure_pg_table_exists(
    table: str, key_field_name: Optional[str] = "name", id_field_name: Optional[str] = "id", autocreate_id_type_name: Optional[str] = None
) -> None:
    """Create ``table`` (with ``key_field_name``/``id_field_name`` columns) if it doesn't exist yet.

    Also importable as :func:`EnsurePgTableExists` -- a deprecated alias, same function, kept for
    backward compatibility with the legacy PascalCase/Hungarian-notation name.
    """
    # Validate identifiers to prevent SQL injection
    validate_sql_identifier(table)
    validate_sql_identifier(key_field_name)
    validate_sql_identifier(id_field_name)
    # The existence probe must look in the schema this connection actually writes to: connect_to_db's
    # m_db_schema sets the search_path AND is stored on the facade, so a table living in "myschema"
    # was reported absent by a hard-coded "public" probe -- and the CREATE TABLE that followed then
    # failed with DuplicateTable, which basic_db_execute swallows as a warning.
    exists = _facade.check_if_pg_table_exists(table, schema_name=getattr(_facade, "db_schema", None) or "public")  # audit-exempt: default_via_or -- empty schema name means unset; the Postgres default is intended
    if exists is None:
        # The probe did not come back at all. Creating the table now would run a CREATE against a
        # database we could not even query -- and DuplicateTable is swallowed as a warning further
        # down, so a table that DOES exist would look like a successful autocreate.
        raise RuntimeError(f"Could not determine whether table {table!r} exists: the information_schema probe returned no rows.")
    if not exists:
        if autocreate_id_type_name:
            if autocreate_id_type_name.lower() not in ("smallserial serial bigserial uuid".split()):
                # autocreate_id_type_name is spliced verbatim into the CREATE TABLE statement below with no other
                # validation, so under `python -O` a skipped assert would let arbitrary SQL be injected via this arg.
                raise ValueError(f"Invalid autocreate_id_type_name: {autocreate_id_type_name!r}")
            # Regression fix: the validation above (2 lines up) correctly lowercases before
            # comparing against the whitelist, but this comparison didn't -- autocreate_id_type_name="UUID"
            # passed validation ("UUID".lower() == "uuid" is in the whitelist) but silently failed
            # THIS check ("UUID" == "uuid" is False), so `default_gen` stayed empty and the
            # generated DDL had no `default gen_random_uuid()` despite auto-generation having
            # been explicitly requested -- any insert omitting the id column (the whole point of
            # autocreate_id_type_name) would then fail with a NOT NULL constraint violation.
            default_gen = " default gen_random_uuid()" if autocreate_id_type_name.lower() == "uuid" else ""
            _facade.safe_execute(
                f"create table {table} ({id_field_name} {autocreate_id_type_name} primary key {default_gen},{key_field_name} text, added_at timestamp without time zone DEFAULT (now() at time zone 'utc'))"
            )


def _read_id_mapping(
    dict_enums: dict,
    table: str,
    key_field_name: Optional[str],
    condition: Optional[str],
    id_field_name: Optional[str],
    autocreate_id_type_name: Optional[str],
    reverse: bool,
) -> None:
    """Shared body of the two readers: fills ``dict_enums`` with key->id, or id->key when ``reverse``.

    Lives here, not in each public function, so the two cannot drift apart; the facade lookups stay on
    ``_facade`` so a test that patches ``pyutilz.database.db.safe_execute`` still reaches this code.
    """
    dict_enums.clear()
    _facade.ensure_pg_table_exists(table=table, key_field_name=key_field_name, id_field_name=id_field_name, autocreate_id_type_name=autocreate_id_type_name)
    # table/key_field_name/id_field_name validated inside ensure_pg_table_exists above; condition is an accepted raw WHERE fragment
    res = _facade.safe_execute(f"select {id_field_name},{key_field_name} from {table} {condition}")  # nosec B608
    for rs in res:
        if rs[1] is not None:
            if rs[0] is not None:
                the_id = rs[0]
                key = rs[1]
                if reverse:
                    dict_enums[the_id] = key
                else:
                    dict_enums[key] = the_id


def read_table_into_dict(
    dict_enums: dict,
    table: str,
    key_field_name: Optional[str] = "name",
    condition: Optional[str] = "",
    id_field_name: Optional[str] = "id",
    autocreate_id_type_name: Optional[str] = None,
) -> None:
    """
    Reads value->id mapping into a dictionary: ``dict_enums["US"]`` is the id of the row whose key field is "US".
    if autocreate_id_type_name is specified, if table does not exist, it gets created with specified key type

    WARNING: condition is spliced verbatim into the SQL statement (raw WHERE fragment,
    unvalidated). This function executes raw, unvalidated SQL - condition must NEVER
    be built from external/user-controlled input directly; only pass trusted, hard-coded
    or internally-constructed condition strings.

    Also importable as :func:`ReadTableIntoDic` -- a deprecated alias, same function, kept for
    backward compatibility with the legacy PascalCase/Hungarian-notation name.
    """

    _read_id_mapping(dict_enums, table, key_field_name, condition, id_field_name, autocreate_id_type_name, reverse=False)


def read_table_into_dict_reversed(
    dict_enums: dict,
    table: str,
    key_field_name: Optional[str] = "name",
    condition: Optional[str] = "",
    id_field_name: Optional[str] = "id",
    autocreate_id_type_name: Optional[str] = None,
) -> None:
    """Reads id->value mapping into a dictionary: ``dict_enums[1]`` is the key field of the row with the id 1.

    WARNING: condition is spliced verbatim into the SQL statement (raw WHERE fragment,
    unvalidated). This function executes raw, unvalidated SQL - condition must NEVER
    be built from external/user-controlled input directly; only pass trusted, hard-coded
    or internally-constructed condition strings.

    Also importable as :func:`ReadTableIntoDicReversed` -- a deprecated alias, same function,
    kept for backward compatibility with the legacy PascalCase/Hungarian-notation name.
    """

    _read_id_mapping(dict_enums, table, key_field_name, condition, id_field_name, autocreate_id_type_name, reverse=True)


def read_unique_table_field(
    table_name: str, field_name: str, container: Union[set, dict], clear: bool = True, placeholder_value: Any = None
) -> Union[set, dict]:
    """Loads the distinct values of one table column into ``container`` and returns it.

    A set receives the values themselves; a dict receives them as keys, each mapped to
    ``placeholder_value``. ``clear`` empties the container first, so repeated calls refresh rather
    than accumulate.
    """
    if clear:
        container.clear()
    res = _facade.safe_execute(
        sql.SQL("select distinct {field_name} from {table_name}").format(field_name=sql.Identifier(field_name), table_name=sql.Identifier(table_name))
    )
    if isinstance(container, set):
        for rec in res:
            container.add(rec[0])
    elif isinstance(container, dict):
        for rec in res:
            container[rec[0]] = placeholder_value
    return container


def _alternate_values_clause(alternate_fields_names: str, alternate_fields_values: Any, raw_sql: bool) -> Tuple[str, list]:
    """Return the VALUES text for the alternate fields and the values to bind to it (audit finding X-08).

    A sequence of values becomes one ``%s`` placeholder per value. A string is a raw SQL fragment and is refused unless
    ``raw_sql`` is set, so an injectable value cannot reach the statement by accident.
    """
    if alternate_fields_values is None or isinstance(alternate_fields_values, str):
        fragment = alternate_fields_values or ""
        if fragment and not raw_sql:
            raise TypeError(
                "alternate_fields_values is a SQL fragment: pass the values as a sequence (bound parameters), "
                "or set raw_sql=True to splice a trusted fragment"
            )
        return fragment, []
    values = list(alternate_fields_values)
    n_names = len([n for n in alternate_fields_names.split(",") if n])
    if values and n_names != len(values):
        raise ValueError(f"alternate_fields_names has {n_names} name(s) but alternate_fields_values has {len(values)} value(s)")
    return ",".join(["%s"] * len(values)), values


def get_id_by_key_field_and_insert_if_needed(
    dict_enums: dict,
    table: str,
    key_field_value: Optional[str],
    key_field_name: Optional[str] = "name",
    key_is_not_string: Optional[bool] = False,
    alternate_fields_names: Optional[str] = "",
    alternate_fields_values: Union[str, Sequence[Any], None] = "",
    unique_constraint_fields: Optional[str] = "",
    use_alternate_fields_only: Optional[bool] = False,
    id_field_name: Optional[str] = "id",
    add_updated_at_timestamp: Optional[str] = None,
    raw_sql: bool = False,
) -> Optional[str]:
    """Look up ``key_field_value``'s id in ``dict_enums`` (or the DB), inserting a new row if needed.

    Two values stand for "no key" and insert nothing: None gives None, a NULL when it is bound to a statement, and the text
    "null" (what ``u`` and ``nu`` make of a missing value) gives "null", for a caller that builds the statement as text. So a
    row whose key is the word "null" cannot be stored through this function.

    ``key_field_value`` is bound through a driver placeholder, so it is safe to pass externally
    sourced data there (``key_is_not_string`` only documents that the column is not textual; the
    value is parameterized either way).

    ``alternate_fields_values`` is a sequence of values, one per name in ``alternate_fields_names``. They are bound
    through driver placeholders, so they are safe to pass externally sourced data (audit finding X-08). A plain string is
    a raw SQL fragment spliced into the INSERT's VALUES list: it is refused unless ``raw_sql=True``, and it must then never
    be built from external or user-controlled input. Every identifier argument is validated.

    Also importable as :func:`GetIdByKeyFieldAndInsertIfNeeded` -- a deprecated alias, same
    function, kept for backward compatibility with the legacy PascalCase/Hungarian-notation name.
    """

    if key_field_value is None or key_field_value == "null":
        return key_field_value

    cached = dict_enums.get(key_field_value, _NOT_CACHED)  # one read: another thread may empty the dict after a test for the key
    if cached is not _NOT_CACHED:
        return cached  # type: ignore[no-any-return]  # dict_enums is a caller-supplied plain dict, so its values are untyped
    else:
        key_field_name = key_field_name if key_field_name is not None else "name"
        alternate_fields_names = alternate_fields_names if alternate_fields_names is not None else ""
        unique_constraint_fields = unique_constraint_fields if unique_constraint_fields is not None else ""
        id_field_name = id_field_name if id_field_name is not None else "id"

        # Validate identifiers to prevent SQL injection
        validate_sql_identifier(table)
        validate_sql_identifier(key_field_name)
        validate_sql_identifier(id_field_name)
        for _name in [n for n in alternate_fields_names.split(",") if n]:
            validate_sql_identifier(_name)
        alt_fragment, alt_values = _alternate_values_clause(alternate_fields_names, alternate_fields_values, raw_sql)
        if unique_constraint_fields == "":
            unique_constraint_fields = key_field_name
        for _name in [n for n in unique_constraint_fields.split(",") if n]:
            validate_sql_identifier(_name)

        # key_is_not_string still selects how the value is handed to the driver (as-is for a numeric /
        # boolean key column, coerced to text otherwise), it just no longer selects between "quoted"
        # and "spliced raw".
        bound_key_value = key_field_value if key_is_not_string else str(key_field_value)
        # Regression fix: key_field_value used to be spliced into the statement -- u()-quoted in the
        # string case, but VERBATIM under key_is_not_string=True (the documented way to pass a numeric
        # key), so a value like "1),(2" was executed as SQL. It is bound through a %s placeholder now,
        # which also removes the quote-doubling round trip for the string case.
        # All identifiers below (table, key_field_name, id_field_name, alternate_fields_names, unique_constraint_fields) are
        # validated above; alternate_fields_values remains an accepted raw fragment (see the docstring WARNING).
        if len(alternate_fields_names) > 0:
            if not use_alternate_fields_only:
                rs = _facade.safe_execute(
                    f"insert into {table} ({key_field_name} , {alternate_fields_names}) values (%s,{alt_fragment}) on conflict ({unique_constraint_fields}) do update set {make_set_excluded_clause(key_field_name, add_updated_at_timestamp)} returning {id_field_name}",  # nosec B608
                    (bound_key_value, *alt_values),
                    replay=True,  # an upsert that sets the same values: applying it twice gives the same row and the same id
                )
            else:
                rs = _facade.safe_execute(
                    f"insert into {table} ({alternate_fields_names}) values ({alt_fragment}) on conflict ({unique_constraint_fields}) do update set {make_set_excluded_clause(alternate_fields_names, add_updated_at_timestamp)} returning {id_field_name}",  # nosec B608
                    tuple(alt_values),
                    replay=True,
                )
        else:
            rs = _facade.safe_execute(
                f"insert into {table} ({key_field_name}) values (%s) on conflict ({unique_constraint_fields}) do update set {make_set_excluded_clause(key_field_name, add_updated_at_timestamp)} returning {id_field_name}",  # nosec B608
                (bound_key_value,),
                replay=True,
            )

        the_id = rs[0][0]
        dict_enums[key_field_value] = the_id

        return the_id  # type: ignore[no-any-return]  # the row comes from psycopg2 (no stubs) via safe_execute


def _iter_partition_dates(from_date: date, to_date: date, partition_size: str):
    """Yield ``(period_start, period_end)`` date pairs stepping from ``from_date`` to
    ``to_date`` at ``partition_size`` granularity.

    2026-08-02 near-duplicate-function-body finding: create_postgres_range_partitions and
    delete_postgres_range_partitions independently duplicated this date-walk loop.
    """
    if partition_size not in ("day", "week", "month", "year"):  # only selects a relativedelta branch below, never spliced into SQL
        raise AssertionError(f"partition_size must be day/week/month/year, got {partition_size!r}")
    d = from_date
    while d <= to_date:
        if partition_size == "day":
            n = d + relativedelta(days=1)
        elif partition_size == "week":
            n = d + relativedelta(weeks=1)
        elif partition_size == "month":
            n = d + relativedelta(months=1)
        elif partition_size == "year":
            n = d + relativedelta(years=1)
        yield d, n
        d = n


def _partition_table_name(table_name: str, d: date) -> str:
    """The ``z_<table>_y<YYYY>m<MM>w<WW>d<DD>`` partition-name convention shared by
    create_postgres_range_partitions and delete_postgres_range_partitions -- both must agree on
    exactly this name or a create/delete pair silently target different tables.

    PostgreSQL cuts a longer name to 63 bytes. The date at its end is lost first, so all partitions would get one name, and
    every CREATE after the first would be taken for a table that exists already."""
    name = f"z_{table_name}_y{d.year:04d}m{d.month:02d}w{weekofmonth(d):02d}d{d.day:02d}"
    if len(name) > _MAX_IDENTIFIER_BYTES:
        raise ValueError(f"The partition name {name!r} has {len(name)} characters, PostgreSQL keeps {_MAX_IDENTIFIER_BYTES}: use a shorter table name.")
    return name


def _as_utc_datetime(d: date) -> datetime:
    """A ``datetime.date`` as midnight UTC; an actual ``datetime`` is returned unchanged (only its
    missing tzinfo is filled in as UTC), so epoch conversion works for both."""
    if isinstance(d, datetime):
        return d if d.tzinfo is not None else d.replace(tzinfo=timezone.utc)
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def create_postgres_range_partitions(table_name: str, from_date: date, to_date: date, partition_size: str, bigint_degree: Optional[int] = 0) -> None:
    """Creates one range partition of ``table_name`` per period between ``from_date`` and ``to_date``.

    ``partition_size`` is the period granularity (``day``/``week``/``month``/``year``) and each
    partition is named by the shared ``z_<table>_y..m..w..d..`` convention. Bounds are written as
    timestamps by default; a non-zero ``bigint_degree`` writes them instead as UTC epoch numbers scaled
    by ten to that power, for tables partitioned on an integer timestamp column.
    """
    # Validate table name to prevent SQL injection
    validate_sql_identifier(table_name)
    for d, n in _iter_partition_dates(from_date, to_date, partition_size):
        part_name = _partition_table_name(table_name, d)
        if bigint_degree is None or bigint_degree == 0:
            cmd = f"CREATE TABLE {part_name} PARTITION OF {table_name} FOR VALUES FROM ('{d:%Y-%m-%d %H:%M:%S}') TO ('{n:%Y-%m-%d %H:%M:%S}')"
        else:
            # datetime_to_utc_timestamp() calls dt.utctimetuple(), which only datetime.datetime has --
            # so the bigint bounds branch used to raise AttributeError for exactly the datetime.date
            # arguments this function's own signature declares, on the very first period. Normalize the
            # period bounds to midnight-UTC datetimes here (a datetime is passed through unchanged).
            cmd = f"CREATE TABLE {part_name} PARTITION OF {table_name} FOR VALUES FROM ('{datetime_to_utc_timestamp(_as_utc_datetime(d))*int(10**bigint_degree)}') TO ('{datetime_to_utc_timestamp(_as_utc_datetime(n))*int(10**bigint_degree)}')"
        _facade.safe_execute(cmd)


def delete_postgres_range_partitions(table_name: str, from_date: date, to_date: date, partition_size: str) -> None:
    """Drops the range partitions of ``table_name`` covering every period between ``from_date`` and
    ``to_date``, using the same ``partition_size`` granularity and naming convention that
    ``create_postgres_range_partitions`` used to create them."""
    # Validate table name to prevent SQL injection
    validate_sql_identifier(table_name)
    for d, _n in _iter_partition_dates(from_date, to_date, partition_size):
        cmd = f"drop table {_partition_table_name(table_name, d)}"
        _facade.safe_execute(cmd)


def enable_tables_sizes_approximation() -> None:
    """
    Example usage after the function is created:

    select table_name,nrows
        FROM
            cozmee.get_approximate_tables_sizes(
                array['public.amazon_products','public.amazon_users_reviews','public.amazon_products_reviews']
                )

    """

    _facade.safe_execute("""

CREATE or replace FUNCTION get_approximate_tables_sizes(tables_names text[])
RETURNS  TABLE (table_name text,nrows bigint)  AS
$func$

	SELECT relname::text,reltuples::bigint AS estimate FROM pg_class WHERE  oid in (select unnest($1)::regclass)
$func$ LANGUAGE sql;
""")


def create_enum_from_table(enum_name: str, table_name: str, id_field_name: str, desc_field_name: str) -> object:
    """Uses values and ids from a PG database to fill in Python enum.

    LinksTypes=create_enum_from_table("LinksTypes",table_name="links_types",id_field_name="id",desc_field_name="name")

    The members are named by the descriptions in upper case. Raises ValueError for a row without a description and for two
    descriptions that differ only in case: one of the ids would have no member.
    """
    dct: Dict[str, Any] = {}
    for id_field, desc_field in _facade.safe_execute(
        sql.SQL("select {id_field},{desc_field} from {table}").format(
            table=sql.Identifier(table_name), id_field=sql.Identifier(id_field_name), desc_field=sql.Identifier(desc_field_name)
        )
    ):
        if not isinstance(desc_field, str):
            raise ValueError(f"{table_name}: the row with the id {id_field!r} has no text in {desc_field_name} to name an enum member by, but {desc_field!r}")
        member = desc_field.upper()
        if member in dct:
            raise ValueError(f"{table_name}: the rows with the ids {dct[member]!r} and {id_field!r} would both be the enum member {member!r}")
        dct[member] = id_field
    return Enum(enum_name, dct)


def _json_field_path(table_field: str, path: str) -> str:
    """The SQL expression that navigates to a JSON sub-path, or the bare column when ``path`` is empty."""
    if path == "" or path is None:
        return table_field
    # `path` is spliced verbatim into the query; restrict it to a JSON-navigation
    # fragment so it cannot close the surrounding expression.
    if not _facade._JSON_PATH_RE.match(path):
        raise ValueError(f"Invalid JSON navigation path: {path!r}")
    return table_field + "->" + path


def _value_distribution(vals) -> Tuple[bool, Any, int, int]:
    """``(has_none, most_frequent_value, its_count, total_count)`` over ``(value, count)`` rows."""
    has_none = False
    max_occurences = -1
    total_occurences = 0
    best_val = None
    for val, occs in vals:
        if val is None:
            has_none = True
        total_occurences += occs
        if occs > max_occurences:
            max_occurences = occs
            best_val = val
    return has_none, best_val, max_occurences, total_occurences


def suggest_json_optimization(table: str, table_field: str, path: str = "", fields: Optional[list] = None, min_occurence_percent: float = 0.5, max_vals: int = 5) -> dict:
    """
    Aim is to remove lengthy fields that mostly holds a default value from the JSON.
    Absence of some JSON field is interpreted as null in PostGres.
    Result will be an optimization of an existing table.
    """
    if fields is None:
        fields = []

    # Validate identifiers to prevent SQL injection
    validate_sql_identifier(table)
    validate_sql_identifier(table_field)

    # Кандидат должен быть лидером по встречаемости. Также должен покрывать как минимум 90% вариантов. Кандидат не должн быть не-None, если поле имеет None в уже существующих значениях:
    # minHoursWeek [(None, 1244198), ('0', 150675)] - OK
    # risingTalent [(None, 97558), ('true', 441321), ('false', 856003)] - FAIL. false мог бы быть хорошим кандидатом, но уже встречается None.

    res = {}

    for field in fields:
        # Validate the JSON field key: it is spliced (quoted) directly into the query below
        validate_sql_identifier(field)

        full_path = _json_field_path(table_field, path)

        # Ask DB
        # table/table_field/field/path all validated above (field is validated even though quoted, since it's spliced
        # directly; path is validated against _JSON_PATH_RE, which is the only grammar it may take)
        vals = _facade.safe_execute(f"""
                    select {full_path}->>'{field}' as val,count(*) as qty from {table} where {full_path} is not null group by {full_path}->>'{field}' order by qty desc
            """)  # nosec B608
        if not vals:  # safe_execute can return None/empty; nothing to analyse for this field
            continue

        # Compute distributiuon %
        has_none, best_val, max_occurences, total_occurences = _value_distribution(vals)

        # Print native values, if not too many
        if len(vals) <= max_vals:
            logger.info("%s %s", field, vals)
        else:
            logger.info("%s %s ...", field, vals[:max_vals])

        # Print opt suggestions for that field
        if total_occurences > 0 and max_occurences / total_occurences >= min_occurence_percent:
            if not (has_none and best_val is not None):
                logger.info(
                    "Suggestion: make %s as default for %s. That will save %.2f%% of space.",
                    best_val,
                    field,
                    max_occurences / total_occurences * 100,
                )
                res[field] = best_val

    return res
