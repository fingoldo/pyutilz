"""Query execution for ``pyutilz.database.db``.

The cursor-based execution core (``basic_db_execute`` and its ``safe_execute*`` wrappers), the
``db_command`` DML convenience layer, the settings/logging helpers built on them, and the
SQLAlchemy-engine raw-SQL escape hatches (``select``/``execute_alchemy``/``showcase_table``/
``explain_table``).
"""

from collections.abc import MutableMapping
from functools import partial
from itertools import islice
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Tuple, Union

from pyutilz.core import jsonlib
from pyutilz.database.exceptions import SQLValidationError

from ._common import (
    logger,
    pd,
    re,
    datetime,
    timezone,
    execute_values,
    DuplicateTable,
    InterfaceError,
    psycopg2,
    sqlalchemy,
    PAGE_SIZE,
)
from ._replay import ROLLED_BACK_CODES, Call, Outcome, in_transaction, is_cursor_collision, may_be_lost_connection, may_repeat, outcome_of
from .connection import _close_if_dropped, _note_connection_used, _probe_connection, _reconnect_for_retry
from .sql_helpers import construct_templates_and_values, validate_sql_identifier

# See the PROJECT IDIOM comment in connection.py: attribute access on the facade is what keeps the
# connection globals live and every cross-function call (safe_execute, get_cursor, ...) patchable.
import pyutilz.database.db as _facade

# pause before retrying a database command.
_DB_RETRY_SLEEP_SECONDS = 1

# pause before reconnecting after a dropped connection.
_DB_RECONNECT_SLEEP_SECONDS = 3

# Attempts for one statement when the caller does not set max_retries.
_DEFAULT_ATTEMPTS = 5


def get_table_fields(table: str, alias: str, prefix: str = "", suffix: str = "", excluding: Union[str, Iterable[str]] = "") -> str:
    """Returns a comma-separated ``<alias>.<column> <prefix><column><suffix>`` select list for a table.

    Column names are read from the driver's cursor description of an empty (``where 0=1``) probe query,
    so the list always follows the live schema. ``excluding`` accepts a comma-separated string (blanks around
    the names do not matter) or an iterable of column names to leave out.

    Always returns a string, never ``None``: the result exists to be concatenated into a larger
    SELECT, so a driver that reports no ``cursor.description`` for the probe raises here rather
    than letting ``None`` (or the literal text ``None``) reach the SQL.
    """
    excluded = {name.strip() for name in excluding.split(",")} if isinstance(excluding, str) else set(excluding)
    # Validate table name to prevent SQL injection
    validate_sql_identifier(table)
    # alias, prefix and suffix are spliced into the returned select list (audit X-18), so they get
    # the same identifier check as the table name. An empty prefix/suffix means "none".
    validate_sql_identifier(alias)
    if prefix:
        validate_sql_identifier(prefix)
    if suffix:
        validate_sql_identifier(suffix)
    # A cursor of its own: the module-global `cur` can be rebound by another thread before its description is read here.
    local_cur = _facade.safe_execute("select * from " + table + " where 0=1", return_cursor=True)  # nosec B608 - table validated by validate_sql_identifier above
    if local_cur.description is None:
        raise RuntimeError(f"Could not read the column list for table {table!r}: the driver reported no cursor description for the probe query.")
    return ",".join([alias + "." + col.name + " " + prefix + col.name + suffix for col in local_cur.description if col.name not in excluded])


def _close_local_named_cursor(cursor_name: Optional[str], local_cur: Any) -> None:
    """Close a named/server-side cursor this call declared, best-effort, before its error is re-raised.

    Only a NAMED cursor is closed here: an unnamed one is the shared per-thread cursor the module
    keeps alive on purpose.
    """
    if cursor_name is None or local_cur is None:
        return
    try:
        local_cur.close()
    except Exception as close_exc:
        logger.exception(close_exc)


def _close_colliding_named_cursor(cursor_name: Optional[str]) -> None:
    """CLOSE the server-side cursor whose name a DECLARE just collided with, best-effort.

    ``get_cursor`` never caches a named cursor, so closing it by its name is the only way to reach one that an
    earlier statement left open. Failure to close is logged and swallowed: the caller is already on a retry path,
    and a cursor that cannot be closed is not a reason to abandon the statement.
    """
    if cursor_name is None:
        return
    try:
        validate_sql_identifier(cursor_name)
        closing_cur = _facade.get_cursor(_facade.get_cursor_type(None, None))
        closing_cur.execute(f'CLOSE "{cursor_name}"')  # nosec B608 - cursor_name validated as an identifier one line above
        logger.info("Closed the colliding server-side cursor %r before retrying", cursor_name)
    except Exception as close_exc:
        logger.warning("Could not close the colliding server-side cursor %r: %s", cursor_name, close_exc)


def _validate_retry_args(max_retries: Optional[int], auto_commit: bool) -> None:
    """Reject a non-positive retry budget and warn that ``auto_commit=False`` is not honoured."""
    if max_retries is not None and max_retries < 1:
        # A non-positive budget made `while retry_count < max_retries` skip the body entirely: the
        # statement never reached the database and the function returned None -- indistinguishable
        # from a statement with no result set, with no log line either.
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    if not auto_commit:
        # The connection runs in ISOLATION_LEVEL_AUTOCOMMIT, so every statement commits on its own;
        # a caller batching statements under auto_commit=False has no transaction and no rollback.
        logger.warning("basic_db_execute: auto_commit=False is not honoured (connection is in autocommit mode); each statement commits independently")


def _execute_on_cursor(local_cur: Any, ex_type: str, statement: Any, data: Any, page_size: int) -> None:
    """Run ``statement`` on ``local_cur`` in the mode selected by ``ex_type``."""
    if ex_type == "execute":
        local_cur.execute(statement, data)
    elif ex_type == "execute_values":
        execute_values(local_cur, statement, data, page_size=page_size)


def _give_up(error: Exception, call: Call, conn: Any, outcome: Outcome, attempts: int) -> None:
    """Say why the statement is not sent again, and leave no failed connection to the next one; the caller raises the error."""
    if may_be_lost_connection(error) and getattr(error, "pgcode", None) is None:
        _close_if_dropped(conn)
    if may_repeat(outcome, call):
        logger.error("Max retries (%s) exceeded for database operation (statement=%s): %s", attempts, call.preview, error)
    elif outcome is Outcome.UNKNOWN:
        logger.error(
            "The connection was lost before the server answered. The statement may have been applied, so it is not sent again; "
            "pass replay=True if repeating it does no harm (statement=%s): %s",
            call.preview,
            error,
        )
    else:
        logger.error("Database operation failed (statement=%s): %s", call.preview, error, exc_info=error)


def _prepare_next_attempt(error: Exception, call: Call, conn: Any, attempts_left: int) -> None:
    """Pause, and then remove what stopped the statement: a taken cursor name or a lost connection."""
    _facade.sleep(_DB_RETRY_SLEEP_SECONDS)
    if is_cursor_collision(error, call):
        _close_colliding_named_cursor(call.cursor_name)
        return
    only_the_cursor_failed = isinstance(error, InterfaceError) and not getattr(conn, "closed", True)
    if getattr(error, "pgcode", None) not in ROLLED_BACK_CODES and not only_the_cursor_failed:
        _reconnect_for_retry(conn, None if call.max_retries is None else attempts_left)


def _open_cursor(call: Call) -> Any:
    """The cursor for one attempt; a caller that gets the cursor back gets one of its own, not the shared one of the thread."""
    options: Dict[str, Any] = {"cursor_factory": call.cursor_factory, "cursor_name": call.cursor_name, "itersize": call.itersize}
    if call.return_cursor and call.cursor_name is None:
        options["fresh"] = True
    return _facade.get_cursor(cursor_type=_facade.get_cursor_type(call.cursor_factory, call.cursor_name), **options)


def _run_statement(call: Call, data: Any) -> Any:
    """Send the statement, again where that is safe, and return its cursor; None when it creates a table that exists already."""
    attempts = _DEFAULT_ATTEMPTS if call.max_retries is None else call.max_retries
    attempt = 0
    while True:  # retry-safe: may_repeat() allows it only where the statement cannot have been applied or repeating it changes nothing
        attempt += 1
        conn = _facade.conn
        inside_transaction = in_transaction(conn)
        # `local_cur` (a genuine Python local, NOT the module-global `cur`) is what execute() and the later fetch work on: another
        # thread can rebind the module-global one in between. `cur` is still updated below, purely as a "last cursor used"
        # convenience for external callers and tests; nothing here reads it back.
        local_cur = None
        sent = False
        try:
            _probe_connection()
            local_cur = _open_cursor(call)
            sent = True
            _execute_on_cursor(local_cur, call.ex_type, call.statement, data, call.page_size)
        except DuplicateTable as e:
            logger.warning("DuplicateTable (statement=%s): %s", call.preview, e)
            _close_local_named_cursor(call.cursor_name, local_cur)
            if inside_transaction:
                # The error has ended the transaction. Its COMMIT would roll everything back without an error, so the caller has to know.
                raise
            return None
        except Exception as e:
            if not is_cursor_collision(e, call):
                _close_local_named_cursor(call.cursor_name, local_cur)
            outcome = outcome_of(e, call, sent, inside_transaction)
            if attempt >= attempts or not may_repeat(outcome, call):
                _give_up(e, call, conn, outcome, attempts)
                raise
            logger.warning("Database operation failed, trying again (%s/%s) (statement=%s): %s", attempt, attempts, call.preview, e)
            _prepare_next_attempt(e, call, conn, attempts - attempt)
        else:
            _note_connection_used()
            _facade.cur = local_cur
            return local_cur


def _pages(rows: Any, page_size: int) -> Iterator[Any]:
    """The rows of an ``execute_values`` call in lists of ``page_size``; a list that fits one page is passed on as it is."""
    if isinstance(rows, (list, tuple)) and len(rows) <= page_size:
        if rows:
            yield rows
        return
    remaining = iter(rows)
    while True:
        page = list(islice(remaining, page_size))
        if not page:
            return
        yield page


def _finish_execution(local_cur: Any, return_cursor: bool, cursor_name: Optional[str]) -> Any:
    """Return the cursor, or its fetched rows (closing a named cursor), depending on ``return_cursor`` and the result set.

    An unnamed cursor without a description has no result set. A named one has none until its first fetch, so it is always read.
    """
    # A named/server-side cursor (withhold=True) corresponds to a real Postgres
    # `DECLARE ... CURSOR ... WITH HOLD`, kept alive across commits until explicitly
    # closed. When this function isn't handing the cursor back to the caller
    # (return_cursor=False), IT is the only thing that can still close it -- otherwise
    # the server-side cursor leaks for the lifetime of the connection.
    if return_cursor:
        return local_cur
    rows = None
    try:
        rows = local_cur.fetchall() if cursor_name is not None or local_cur.description is not None else []
    finally:
        # A fetch that raises must not leave the named server-side cursor open: close it here, log (not
        # raise) any failure to close, and let the fetch error propagate. On success the close raises as before.
        if cursor_name is not None:
            if rows is None:
                _close_local_named_cursor(cursor_name, local_cur)
            else:
                local_cur.close()
    return rows


def basic_db_execute(
    ex_type: str,
    statement: Any,
    data: Any = None,
    auto_commit: bool = True,
    cursor_factory: Any = None,
    cursor_name: Optional[str] = None,
    return_cursor: bool = False,
    itersize: Optional[int] = None,
    page_size: int = PAGE_SIZE,
    max_retries: Optional[int] = None,
    replay: Optional[bool] = None,
) -> Any:
    """Runs one statement (``ex_type`` selects ``execute`` or psycopg2's batched ``execute_values``) and
    returns its rows, or the cursor itself when ``return_cursor`` is set.

    A statement that certainly was not applied is sent again: the connection turned out to be lost before anything was
    sent, the server was shutting down or starting, or it rolled the statement back because of a deadlock or a
    serialization conflict. When the connection breaks before the answer arrives, the statement may have been applied.
    Then it is repeated only if it just reads (a ``select`` that calls a function with side effects needs
    ``replay=False``), or if ``replay=True`` says that repeating it does no harm. Any other error of the server, such as a
    timeout or a taken lock, goes to the caller at once.

    ``max_retries`` bounds the attempts, those to reconnect included. None means 5 attempts for the statement, while
    reconnecting goes on for as long as ``connect_to_db`` was told to: by default until the database is back.

    A statement with no result set yields an empty list, and so does one that creates a table that exists already; inside a
    transaction the latter raises, because the server has ended the transaction. ``execute_values`` sends the rows in pages of ``page_size``, each
    of them a statement of its own that is committed on its own: after an error the earlier pages stay applied. The rows
    returned are those of all pages. A cursor handed back with ``return_cursor`` belongs to the caller, and after several
    pages it holds the rows of the last one. Server-side cursors this function does not hand back to the caller are closed
    here so they cannot leak for the connection's lifetime.
    """
    if ex_type not in ("execute", "execute_values"):
        raise ValueError(f"ex_type must be 'execute' or 'execute_values', got {ex_type!r}")
    if page_size < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}")
    _validate_retry_args(max_retries, auto_commit)

    call = Call(ex_type, statement, cursor_factory, cursor_name, return_cursor, itersize, page_size, max_retries, replay)
    rows: List[Any] = []
    local_cur = None
    for page in _pages(data, page_size) if ex_type == "execute_values" else [data]:
        local_cur = _run_statement(call, page)
        if local_cur is None:
            # Empty list, not None: a CREATE that collided produced no result set, which the docstring documents as an empty list.
            return []
        if not return_cursor:
            fetched = _finish_execution(local_cur, return_cursor, cursor_name)
            if rows:
                rows.extend(fetched)
            else:
                rows = fetched
    if return_cursor:
        return local_cur if local_cur is not None else _open_cursor(call)
    return rows


def safe_execute(
    statement: Any,
    data: Any = None,
    auto_commit: bool = True,
    cursor_factory: Any = None,
    cursor_name: Optional[str] = None,
    return_cursor: bool = False,
    itersize: Optional[int] = None,
    *,
    max_retries: Optional[int] = None,
    replay: Optional[bool] = None,
) -> Any:
    """Runs a single statement through ``basic_db_execute`` in plain ``execute`` mode; returns the rows, or the cursor when
    ``return_cursor`` is set.

    A lost connection is replaced, but a statement that may have been applied already is not sent twice: see
    ``basic_db_execute`` for the rule, for ``replay`` and for ``max_retries``."""
    return _facade.basic_db_execute(
        "execute", statement, data, auto_commit, cursor_factory, cursor_name, return_cursor, itersize=itersize, max_retries=max_retries, replay=replay
    )


def safe_execute_values(
    statement: Any,
    data: Any,
    auto_commit: bool = True,
    cursor_factory: Any = None,
    cursor_name: Optional[str] = None,
    return_cursor: bool = False,
    itersize: Optional[int] = None,
    page_size: int = PAGE_SIZE,
    *,
    max_retries: Optional[int] = None,
    replay: Optional[bool] = None,
) -> Any:
    """Runs a statement over many rows at once via psycopg2's ``execute_values``, sending them in
    batches of ``page_size``; otherwise behaves exactly like ``safe_execute``."""
    return _facade.basic_db_execute(
        "execute_values",
        statement,
        data,
        auto_commit,
        cursor_factory,
        cursor_name,
        return_cursor,
        itersize=itersize,
        page_size=page_size,
        max_retries=max_retries,
        replay=replay,
    )


def fetch_db_elements(self, elements: Any, fields: Any, indices: Any = None, prefix: str = "") -> None:
    """Copies fetched rows onto ``self`` as attributes named ``<prefix><field>``, or as items with such keys when it is a mapping.

    ``fields`` is a comma-separated string or a list of names; ``"*"`` resolves them from the last
    cursor's description. ``indices`` maps each field to its position within a row, defaulting to the
    field order. Every row in ``elements`` is applied in turn, so the last one wins.
    """
    if isinstance(fields, str):
        # .strip(): `returning` is documented as a raw fragment and "id, name" is its natural
        # spelling, so an unstripped split() used to create an attribute literally named " name",
        # reachable only via getattr() -- while the obvious `obj.<prefix>name` raised AttributeError
        # with nothing pointing at the whitespace.
        fields = [f.strip() for f in fields.split(",")]
    if elements is not None:
        if fields == ["*"]:
            # Per-thread cursor, for the same cross-thread-rebinding reason as get_table_fields().
            local_cur = _facade.get_cursor(_facade.get_cursor_type(None, None))
            assert local_cur is not None, "fetch_db_elements() requires connect_to_db() to have been called first"
            if local_cur.description is None:
                # A cursor that has not executed a result-returning statement (e.g. this thread never
                # ran a query of its own, the rows were fetched elsewhere and handed over) has no
                # description; the comprehension below would fail with an opaque
                # "'NoneType' object is not iterable" naming neither cause.
                raise ValueError(
                    "fetch_db_elements(fields='*') needs the calling thread's cursor to have executed a result-returning "
                    "statement; it has no description. Pass an explicit comma-separated fields list instead."
                )
            fields = [col.name for col in local_cur.description]
        if indices is None:
            indices = range(len(fields))
        into_mapping = isinstance(self, MutableMapping)
        store = self.__setitem__ if into_mapping else partial(setattr, self)
        # Keep each field's ORIGINAL position when skipping an unusable name, so the remaining
        # fields stay aligned with their columns.
        usable = []
        for i, field in enumerate(fields):
            if not into_mapping and not field.isidentifier():
                logger.warning("fetch_db_elements: skipping %r -- not a valid Python attribute name (expression or alias in the fields list?)", field)  # audit-exempt: unthrottled_hot_loop_log -- per invalid field of a caller-supplied field list, bounded by its length
                continue
            usable.append((i, field))
        for element in elements:
            for i, field in usable:
                store(prefix + field, element[indices[i]])


def _db_command_args_valid(mode: str, where_fields: Any, set_fields: Any) -> bool:
    """Log and return False when the mode/field combination cannot form a statement; True otherwise."""
    # ----------------------------------------------------------------------------------------------------------------------------
    # Sanity checks
    # ----------------------------------------------------------------------------------------------------------------------------

    if where_fields is None and set_fields is None:
        logger.error("Either where_fields or set_fields have to be defined")
        return False
    if mode not in ["select", "insert", "update"]:
        logger.error("Unknown mode: %s", mode)
        return False
    # Regression fix: "select"/"update" only ever consult where_fields to build the WHERE
    # clause, but the check above only required ONE of where_fields/set_fields to be non-None --
    # where_fields=None with set_fields=[...] passed silently, then crashed inside
    # construct_templates_and_values() with an opaque `TypeError: 'NoneType' object is not
    # iterable`. Separately, where_fields=[] (an empty list, not None) also passed the check
    # silently, producing a WHERE clause with no condition ("... where ") that Postgres itself
    # rejects with a syntax error at execution time, rather than failing fast with a clear
    # validation message here.
    if mode in ("select", "update") and not where_fields:
        logger.error("mode=%r requires a non-empty where_fields (got %r)", mode, where_fields)
        return False
    # "insert" and "update" both consult set_fields (for the VALUES list / the SET clause); without
    # this guard set_fields=None crashes two frames down inside construct_templates_and_values with
    # an opaque `TypeError: 'NoneType' object is not iterable`, and set_fields=[] builds
    # `insert into t () values ()` / `update t set  where ...`, invalid SQL rejected only at
    # execution time. "update" was originally left out of this guard even though it takes the same
    # path, so it still crashed opaquely after the "insert" half was fixed.
    if mode in ("insert", "update") and not set_fields:
        logger.error("mode=%r requires a non-empty set_fields (got %r)", mode, set_fields)
        return False
    return True


# One RETURNING item: "*", a column, or a table-qualified column/star. Used to validate `returning`
# before it is spliced into SQL (audit X-07).
_RETURNING_ITEM = r"(?:\*|[A-Za-z_][A-Za-z0-9_]*(?:\.(?:[A-Za-z_][A-Za-z0-9_]*|\*))?)"
_RETURNING_LIST_RE = re.compile(r"\s*" + _RETURNING_ITEM + r"(?:\s*,\s*" + _RETURNING_ITEM + r")*\s*\Z")


def _validate_returning(returning: str) -> None:
    """Reject a ``returning`` fragment that is not a plain column list (audit X-07).

    ``returning`` is concatenated into the SQL text, so anything beyond identifiers, ``*`` and commas
    (a semicolon, a comment marker, a subquery) is refused instead of being sent to the server.
    """
    if returning and not _RETURNING_LIST_RE.match(returning):
        raise SQLValidationError(f"Invalid returning clause {returning!r}: expected '*' or a comma-separated list of column names.")


def _build_dml_statement(
    mode: str,
    table_name: str,
    where_fields: Any,
    set_fields: Any,
    replace_values: dict,
    source: dict,
    jsonize: bool,
    returning: str,
) -> Tuple[str, Any]:
    """Return the SQL text and its bound values for a select/insert/update built from the field lists."""
    # ----------------------------------------------------------------------------------------------------------------------------
    # Smart params parsing
    # ----------------------------------------------------------------------------------------------------------------------------

    if isinstance(where_fields, str):
        where_fields = where_fields.split(",")
    if isinstance(set_fields, str):
        set_fields = set_fields.split(",")

    if mode in ["select", "update"]:
        where_values, sql_where_templates = construct_templates_and_values(mode, where_fields, replace_values, source, jsonize)
    if mode in ["insert", "update"]:
        set_values, sql_set_templates = construct_templates_and_values(mode, set_fields, replace_values, source, jsonize)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Carrying out exact sql text
    # ----------------------------------------------------------------------------------------------------------------------------

    # Validate table name to prevent SQL injection
    validate_sql_identifier(table_name)
    _validate_returning(returning)

    if mode == "select":
        # table_name validated above; where_fields/set_fields validated per-item in construct_templates_and_values;
        # `returning` is an accepted raw fragment (may be "*" or a comma list), not an identifier
        sql = "select " + returning + " from  " + table_name + " where " + " and ".join(sql_where_templates)  # nosec B608
        sql_fields_values = where_values
    elif mode == "insert":
        sql = "insert into " + table_name + " (" + ",".join(set_fields) + ") values (" + ",".join(sql_set_templates) + ")"  # nosec B608
        sql_fields_values = set_values
    elif mode == "update":
        # Fixed: SET clause must use comma separator, not "and"
        sql = "update  " + table_name + " set " + ", ".join(sql_set_templates) + " where " + " and ".join(sql_where_templates)  # nosec B608
        sql_fields_values = set_values + where_values

    if mode in ["insert", "update"]:
        if len(returning) > 0:
            sql += " returning " + returning
    return sql, sql_fields_values


def db_command(
    mode: str,
    table_name: str,
    where_fields: Any = None,
    set_fields: Any = None,
    replace_values: Optional[Dict[str, Any]] = None,
    returning: Optional[str] = "*",
    source: Optional[Dict[str, Any]] = None,
    jsonize: bool = True,
    fetch_into: Any = None,
    prefix: str = "",
) -> Any:
    """
    Executes DML commands easily, looking up sql fields in main and replacement dictionaries, optionally fetching returned values into separate class or dictionary instance[prefixed, if needed]
    This procedure is convenient when you have variables in local or global scope which names match exactly SQL table fields names. Using this sub, in your code you only mention fields names once, pass locals()
    and do not worry about duplicated code! Also it allows fetching returned data into some object in one go. ;-)
    """
    if replace_values is None:
        replace_values = {}
    if source is None:
        source = {}

    if not _db_command_args_valid(mode, where_fields, set_fields):
        return

    # `returning` is spliced into the SQL as a string; None is the natural way to say "no RETURNING".
    if returning is None:
        returning = ""
    if mode == "select" and not returning:
        returning = "*"

    sql, sql_fields_values = _build_dml_statement(mode, table_name, where_fields, set_fields, replace_values, source, jsonize, returning)
    res = _facade.safe_execute(sql, sql_fields_values)
    if fetch_into is not None:
        if prefix == "":
            if table_name.endswith("s"):
                prefix = table_name[:-1] + "_"
        _facade.fetch_db_elements(fetch_into, res, returning, prefix=prefix)
    return res


class _SettingsRead(NamedTuple):
    """One load of the ``settings`` table into a namespace. It holds the namespace itself: the id of a dict that is gone can pass to a new one."""

    namespace: Dict[str, Any]
    names_contain: Optional[str]
    names: FrozenSet[str]
    read_at: datetime
    interval_minutes: float

    def is_for(self, g: Dict[str, Any], settings_names_contains: Optional[str]) -> bool:
        """True when this load went into ``g`` with the same filter on the names."""
        return self.namespace is g and self.names_contain == settings_names_contains

    def is_older_than(self, minutes: float) -> bool:
        """True when the load is at least ``minutes`` old."""
        return (datetime.now(timezone.utc) - self.read_at).total_seconds() / 60 >= minutes


# The last load into each namespace with each filter.
_settings_reads: List[_SettingsRead] = []


def _settings_read_due(g: Dict[str, Any], interval_minutes: float, settings_names_contains: Optional[str]) -> bool:
    """True when these settings were never loaded into ``g``, the last load is at least ``interval_minutes`` old, or ``g`` has lost a name of it.

    Setting ``last_db_settings_read_at`` to None makes every namespace due again.
    """
    if _facade.last_db_settings_read_at is None:
        _settings_reads.clear()
    last = next((read for read in _settings_reads if read.is_for(g, settings_names_contains)), None)
    return last is None or last.is_older_than(interval_minutes) or any(name not in g for name in last.names)


def _remember_settings_read(g: Dict[str, Any], interval_minutes: float, settings_names_contains: Optional[str], names: FrozenSet[str]) -> None:
    """Record a load, and forget those that have run out, so that their namespaces are not held for ever."""
    now_time = datetime.now(timezone.utc)
    kept = [read for read in _settings_reads if not (read.is_for(g, settings_names_contains) or read.is_older_than(read.interval_minutes))]
    _settings_reads[:] = [*kept, _SettingsRead(g, settings_names_contains, names, now_time, interval_minutes)]
    _facade.last_db_settings_read_at = now_time


def _cast_number_setting(setting_name, typename, val, ltypename: str):
    """Cast a numeric setting (int, or float-like types); a value that fails to parse is returned untouched."""
    cast = int if ltypename == "int" else float
    try:
        return cast(val)
    except (ValueError, TypeError):
        kind = "an integer" if cast is int else "a number"
        logger.warning("Setting %r has type %r but value %r is not %s -- left untouched", setting_name, typename, val, kind)
        return val


def _cast_json_setting(setting_name, val):
    """Parse a json/jsonb setting; non-JSON text is returned untouched rather than crashing the settings load."""
    raw_val = val if isinstance(val, (str, bytes, bytearray)) else str(val)
    try:
        return jsonlib.loads(raw_val)
    except jsonlib.JSONDecodeError:
        # Leave non-JSON values untouched rather than crashing settings load.
        logger.warning("Setting %r has json/jsonb type but value is not valid JSON: %r", setting_name, val)
        return val


def _cast_setting_value(setting_name, typename, val):
    """Cast one settings value by its declared type; values that fail to parse are returned untouched."""
    if typename is None:
        typename = "string"
    ltypename = typename.lower()
    if val is None:
        return val
    # Regression fix: only the json branch used to be guarded, so ONE unparseable row
    # ("oops" typed int, or a genuine bool value typed bool -- bool has no .lower())
    # raised out of read_db_settings entirely, leaving the caller's namespace populated
    # with whichever settings sorted before it and last_db_settings_read_at unset, so the
    # very next call repeated the failure instead of being throttled by interval_minutes.
    # The docstring already promised the value is left untouched when it fails to parse.
    if ltypename in ("int", "float", "real", "double", "numeric"):
        return _cast_number_setting(setting_name, typename, val, ltypename)
    if ltypename in ["str", "string"]:
        return str(val)
    if ltypename in ["json", "jsonb"]:
        return _cast_json_setting(setting_name, val)
    if ltypename in ["bool", "boolean"]:
        # str(val) so an already-boolean (or numeric) column value does not blow up on
        # .lower(); True/1 still map to True via their str() forms.
        return str(val).lower() in ["true", "1", "t", "y", "yes"]
    return val


def read_db_settings(g: Dict[str, Any], interval_minutes: int = 10, settings_names_contains: Optional[str] = None) -> None:
    """Loads the ``settings`` table into the namespace dict ``g``, keyed by setting name.

    Each value is cast according to the row's declared type (int/float/str/json/bool), leaving it
    untouched when it fails to parse. Re-reads at most once per ``interval_minutes`` for the same ``g`` and the
    same ``settings_names_contains``, which restricts the load to settings whose name contains that substring.
    """
    if not _settings_read_due(g, interval_minutes, settings_names_contains):
        return
    sql = "select name,value,type from settings"
    sql_params = None
    if settings_names_contains:
        # Use parameterized query to prevent SQL injection
        sql += " where strpos(name,%s)>0"
        sql_params = (settings_names_contains,)

    names = []
    for setting_name, val, typename in _facade.safe_execute(sql, sql_params):
        g[setting_name] = _cast_setting_value(setting_name, typename, val)
        names.append(setting_name)
    _remember_settings_read(g, interval_minutes, settings_names_contains, frozenset(names))


_LOG_TO_DB_KNOWN_LEVELS = frozenset({"info", "warning", "warn", "error", "critical", "fatal"})

# Accepts only quoted JSON keys and array indices chained with -> / ->> , e.g. 'a'->'b'->>2
_JSON_PATH_RE = re.compile(r"^(?:'[A-Za-z0-9_ .-]+'|[0-9]+)(?:->>?(?:'[A-Za-z0-9_ .-]+'|[0-9]+))*$")


def _as_text(value: Any) -> str:
    """The text of ``value``; an object whose text is empty, such as an exception without arguments, is shown by its ``repr``."""
    if isinstance(value, str):
        return value
    text = str(value)
    return text if text else repr(value)


def _storable(value: Any) -> Any:
    """``value`` in a form the driver can bind: a dict becomes JSON, an exception or another object without an adapter its text."""
    try:
        psycopg2.extensions.adapt(value)
    except psycopg2.ProgrammingError:
        if not isinstance(value, dict):
            return _as_text(value)
        try:
            return jsonlib.dumps(value, default=str, non_str_keys=True)
        except TypeError:  # best-effort: a dict with a key that JSON does not know is logged as text
            return str(value)
    return value


def _compose_log_text(message: str, details: Any, more_details: Any) -> str:
    """Append ``details``/``more_details`` to ``message`` in brackets for the Python log line."""
    s = message
    if details:
        if more_details:
            s = s + " [" + str(details) + "/" + str(more_details) + "]"
        else:
            s = s + " [" + str(details) + "]"
    else:
        if more_details:
            s = s + " [" + str(more_details) + "]"
    return s


def _log_level_to_severity(level, s: str, message: str, append_severity: bool) -> Tuple[int, str]:
    """Emit ``s`` at the logger method matching ``level``; returns ``(severity, message)`` with the optional severity prefix."""
    cInfo = 1
    cWarning = 2
    cError = 3
    if level in ["warning", "warn"]:
        logger.warning(s)
        if append_severity:
            message = "[Warning] " + message
        return cWarning, message
    if level in ("error", "critical", "fatal"):
        logger.error(s)
        if append_severity:
            message = "[ERROR] " + message
        return cError, message
    logger.info(s)
    return cInfo, message


def _resolve_node_and_application(application):
    """Return ``(node, application)``, filling any missing value from the facade or the caller's stack."""
    node = _facade.node_id
    if node is None or application is None:
        if node is None:
            node = _facade.lookup_in_stack("node_id")
        if application is None:
            application = _facade.lookup_in_stack("app_name")
    return node, application


def log_to_db(
    message: Any,
    details: Any = None,
    more_details: Any = None,
    level: str = "info",
    append_severity: bool = False,
    application: Optional[str] = None,
    table_name: str = "logs",
) -> None:
    """Emits a message to the Python logger AND inserts it as a row into the ``logs`` table.

    ``details``/``more_details`` are appended to the logged text in brackets and stored in their own
    columns. The message can be any object, for example an exception; its text is logged and stored.
    ``level`` picks the logger method and the numeric severity, degrading to ``info`` (with a
    warning) when unrecognized; ``append_severity`` also prefixes the stored message with the level.
    The originating node and application default to the values found on the facade or in the caller's
    stack when not supplied.
    """
    # A falsy level (None, "") used to skip the entire body: no Python log record, no DB row, no
    # warning -- a wrapper forwarding an absent config key silently dropped every message.
    if not level:
        level = "info"

    # Regression fix: an unrecognized level (typo, case mismatch, a caller-invented
    # string like "critical" before it was added to the map below) used to fall through
    # to the `else` branch SILENTLY -- logged and persisted as plain "info" severity with
    # no signal the requested level wasn't honored. Now at least a warning marks the
    # mismatch, even though the message itself still degrades to info (log_to_db must not
    # raise over a bad level string and abort the caller's actual operation).
    if level not in _LOG_TO_DB_KNOWN_LEVELS:
        logger.warning("log_to_db: unrecognized level %r, treating as 'info' (known levels: %s)", level, sorted(_LOG_TO_DB_KNOWN_LEVELS))
    message_text = _as_text(message)
    severity, stored_message = _log_level_to_severity(level, _compose_log_text(message_text, details, more_details), message_text, append_severity)
    node, application = _resolve_node_and_application(application)

    # Validate table name to prevent SQL injection
    validate_sql_identifier(table_name)
    _facade.safe_execute(
        "insert into " + table_name + "(node,message,details,more_details,severity,application) values (%s,%s,%s,%s,%s,%s)",  # nosec B608 - table_name validated above
        (node, None if message is None else stored_message, _storable(details), _storable(more_details), severity, application),
        replay=True,  # a log row written twice does less harm than an error in place of the caller's own work
    )


def explain_table(table_name: str) -> Optional[object]:
    """Read table names along with comments from a DB table, return as Pandas dataframe"""
    # Validate table name to prevent SQL injection
    validate_sql_identifier(table_name)
    if _facade.db_flavor == "mysql":
        return pd.read_sql(f"SHOW FULL COLUMNS FROM {table_name}", con=_facade.conn_alchemy)["Field Type Comment".split()]  # type: ignore[no-any-return]  # untyped upstream source (pandas read_sql); return value verified correct at runtime
    # Returning a bare None here produced an unattributable TypeError at the call site; name the flavor.
    logger.warning("explain_table is only implemented for db_flavor='mysql' (current flavor: %r); returning None", _facade.db_flavor)
    return None


def showcase_table(table_name: str, condition: str = "", limit: int = 5) -> object:
    """Read a sample from a DB table, return as Pandas dataframe.

    WARNING: This function executes raw, unvalidated SQL. The 'condition' parameter is
    spliced verbatim into the query and must NEVER be built from external/user-controlled
    input directly - only pass trusted, hard-coded or internally-constructed condition
    strings. For user input, use parameterized queries instead of passing raw SQL conditions.
    """
    # Validate table name to prevent SQL injection
    validate_sql_identifier(table_name)
    # Note: condition parameter should ideally be deprecated in favor of parameterized queries
    # but kept for backward compatibility with warning
    if condition and not condition.strip().lower().startswith("where"):
        condition = "WHERE " + condition
    return pd.read_sql(f"SELECT * FROM {table_name} {condition} LIMIT {int(limit)}", con=_facade.conn_alchemy)  # nosec B608 - table_name validated above; condition is an accepted raw WHERE fragment  # audit-exempt: sql_limit_without_order_by -- generic SELECT * escape hatch: the table is a parameter, so arbitrary order is the documented contract


def select(sql: str) -> object:
    """Execute arbitrary SQL against DB table, return results as Pandas dataframe.

    WARNING: `sql` is executed verbatim, with zero validation or parameterization.
    This function is an intentional raw-SQL escape hatch - `sql` must NEVER be built
    from external/user-controlled input directly; only pass trusted, hard-coded or
    internally-constructed statements.
    """
    return pd.read_sql(sql, con=_facade.conn_alchemy)


def execute_alchemy(sql: str, max_retries: int = 3) -> None:
    """Execute arbitrary SQL against DB table using Alchemy directly.

    WARNING: `sql` is executed verbatim, with zero validation or parameterization.
    This function is an intentional raw-SQL escape hatch - `sql` must NEVER be built
    from external/user-controlled input directly; only pass trusted, hard-coded or
    internally-constructed statements.

    A failure to connect is tried again, up to `max_retries` attempts in all, and so is a statement that the server
    rolled back because of a deadlock or a serialization conflict. Any other error is raised at once: the statement
    would fail again, or it may have been applied already.
    """
    if max_retries < 1:
        # With a non-positive budget the loop body would never run: the statement would not be sent, and the caller would not be told.
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    conn_alchemy = _facade.conn_alchemy
    assert conn_alchemy is not None, "execute_alchemy() requires conn_alchemy to be configured first"
    attempt = 0
    while True:
        attempt += 1
        connected = False
        try:
            with conn_alchemy.connect() as connection:
                connected = True
                # SQLAlchemy 1.4 has no Connection.commit(); there the transaction that begin() returns is committed.
                transaction = connection if hasattr(connection, "commit") else connection.begin()
                connection.execute(sqlalchemy.text(sql))  # retry-safe: repeated only before a connection came about or after the server rolled it back
                transaction.commit()  # retry-safe: repeated only before a connection came about or after the server rolled it back
            return
        except Exception as e:
            logger.exception(e)
            rolled_back = getattr(getattr(e, "orig", None), "pgcode", None) in ROLLED_BACK_CODES
            if attempt >= max_retries or (connected and not rolled_back):
                logger.error("execute_alchemy: giving up after %d attempt(s)", attempt)
                raise
        _facade.sleep(_DB_RECONNECT_SLEEP_SECONDS)
