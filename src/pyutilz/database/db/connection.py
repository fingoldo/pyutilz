"""Connection / engine setup and cursor management for ``pyutilz.database.db``.

Holds ``connect_to_db``, the reconnect that all threads share, plus the per-thread cursor cache and the cursor
accessors built on it. The mutable connection state itself (``conn``/``cur``/``conn_alchemy``/credentials) lives on the
``pyutilz.database.db`` facade so every submodule reads and writes ONE namespace.
"""

import os
import select
from time import monotonic
from typing import Any, Callable, Dict, List, Optional, Union, cast

from ._common import (
    logger,
    psycopg2,
    threading,
    ISOLATION_LEVEL_AUTOCOMMIT,
    compiles,
    Insert,
    OnConflictDoNothing,
)
from ._replay import may_be_lost_connection

# PROJECT IDIOM for a re-export package's submodules (see the comment block in
# pyutilz/data/pandaslib/frames.py):
#   import <parent> as _facade    -- ALLOWED, and load-bearing.
#   from <parent> import <name>   -- FORBIDDEN at module top level.
# The facade imports this submodule, so importing the facade back is a genuine cycle: plain
# ``import x`` binds the PARTIALLY-INITIALISED sys.modules entry and defers every attribute lookup
# to call time, which both survives the cycle and keeps the connection globals LIVE (a from-import
# would snapshot ``conn``/``cur`` at import time, so a caller's -- or a test's -- later rebinding of
# ``pyutilz.database.db.conn`` would never be seen here).
from pyutilz.database._keepalives import TCP_KEEPALIVES
import pyutilz.database.db as _facade

# pause before retrying a failed database connection.
_CONNECT_RETRY_SLEEP_SECONDS = 5

# A connection that nobody has used for this long is probed before it gets the next statement.
_IDLE_PROBE_SECONDS = 30.0

# Set on the dialect of the engine that connect_to_db creates; prefix_inserts changes only the inserts compiled for such a dialect.
_SKIP_DUPLICATES_FLAG = "pyutilz_skip_duplicates"

# Held while the module connection is being replaced. Re-entrant: the caller's init function runs under it and may lose the connection itself.
_connect_lock = threading.RLock()

# time.monotonic() of the last statement sent over the module connection, None while there has been none.
_last_used_at: Optional[float] = None

# True in a forked child whose parent was connected: the child connects when it needs its first cursor.
_connect_on_first_use = False

# What a forked child has inherited and must not close, see _leave_connection_to_parent.
_left_to_parents: List[Any] = []


@compiles(Insert, "postgresql")
def prefix_inserts(insert: Any, compiler: Any, **kw: Any) -> Any:
    """SQLAlchemy compilation hook: inserts sent through ``conn_alchemy`` default to ``ON CONFLICT DO NOTHING``.

    SQLAlchemy calls the hook for every PostgreSQL insert of the process, so it looks at the dialect first: only the engine
    that ``connect_to_db`` created carries the mark, and the inserts of any other engine are compiled as they were written.
    A statement with a post-VALUES clause of its own (an explicit ``on_conflict_*``) is left alone too.
    """

    if getattr(compiler.dialect, _SKIP_DUPLICATES_FLAG, False) and insert._post_values_clause is None:
        # A copy: the statement object belongs to the caller, who may run it through another engine as well.
        insert = insert._clone()
        insert._post_values_clause = OnConflictDoNothing()
    return compiler.visit_insert(insert, **kw)


# Per-thread cursor cache (regression fix, 2026-07-21 audit round 2): psycopg2 cursors are NOT
# safe to share across threads -- only the underlying connection (`conn`, still module-global) is.
# The cache used to be one shared module-global dict, so two threads calling e.g. safe_execute()
# concurrently could interleave onto the SAME cursor object: thread B's execute() could land
# between thread A's own execute() and fetchall(), so thread A silently received thread B's query
# results. Each thread now gets its own independent cache, keyed the same way (by cursor_type).
_thread_local = threading.local()


def _get_thread_cursors() -> Dict[str, Any]:
    """Return the CALLING thread's own cursor cache (see module-level comment above)."""
    if not hasattr(_thread_local, "cursors"):
        _thread_local.cursors = {}
    return cast(Dict[str, Any], _thread_local.cursors)


def _close_replaced_connection(previous: Any, current: Any) -> None:
    """Close the psycopg2 connection a reconnect just replaced (audit R-01); best-effort, never raises."""
    if previous is None or previous is current:
        return
    try:
        previous.close()
    except Exception as close_exc:
        logger.debug("closing the replaced DB connection failed: %s", close_exc)


def _dispose_previous_engine() -> None:
    """Dispose the SQLAlchemy engine being replaced by a reconnect (audit R-02).

    Rebinding ``conn_alchemy`` without ``dispose()`` left the old engine's QueuePool holding its
    DBAPI sockets open until garbage collection. Checked-out connections are not closed by
    ``dispose()``; they are released when their holders return them.
    """
    old_engine = getattr(_facade, "conn_alchemy", None)
    if old_engine is None:
        return
    try:
        old_engine.dispose()
    except Exception as exc:
        logger.warning("disposing the previous SQLAlchemy engine failed: %s", exc)


def _engine_url(drivername: str, username: Any, pwd: Any, db_host: Any, db_port: Any, db_name: Any, query: Optional[Dict[str, str]] = None) -> Any:
    """The SQLAlchemy URL of the engine, built from its parts.

    Formatting the parts into a string changed every password with an ``@`` or a ``%``: the parser cut it at the first ``@`` and took
    the rest for the host name, and decoded ``%41`` to ``A``.
    """
    return _facade.sqlalchemy.engine.URL.create(drivername, username=username, password=pwd, host=db_host, port=db_port, database=db_name, query=query or {})


def _setup_postgres_session(
    conn: Any,
    username: Any,
    pwd: Any,
    db_host: Any,
    db_port: Any,
    db_name: Any,
    db_schema: Optional[str],
    db_sslmode: Optional[str],
) -> None:
    """Autocommit, SQLAlchemy engine, thread-cursor reset and default cursor for a fresh psycopg2 connection."""
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)

    query: Dict[str, str] = {}
    if db_sslmode:
        query["sslmode"] = db_sslmode
    if db_schema:
        query["options"] = f"--search_path={db_schema},public"
    url = _engine_url("postgresql+psycopg2", username, pwd, db_host, db_port, db_name, query)

    _dispose_previous_engine()
    # pool_pre_ping: a pooled connection that died while it was idle is replaced before it gets a statement, so execute_alchemy
    # does not have to send one twice.
    engine = _facade.sqlalchemy.create_engine(url, paramstyle="format", pool_pre_ping=True, connect_args=dict(TCP_KEEPALIVES))
    # https://stackoverflow.com/questions/25917741/sqlalchemy-with-postgres-insert-into-a-table-whose-columns-have-parentheses
    dialect = getattr(engine, "dialect", None)
    if dialect is not None:
        setattr(dialect, _SKIP_DUPLICATES_FLAG, True)
    _facade.conn_alchemy = engine

    # Only clears THIS (the connecting) thread's own cursor cache. The other threads still hold cursors of the
    # connection being replaced; get_cursor() compares a cached cursor's connection with the current one and drops them.
    thread_cursors = _get_thread_cursors()
    thread_cursors.clear()

    cur = conn.cursor()
    _facade.cur = cur

    # if db_schema: cur.execute(f"set search_path to '{db_schema}'")

    thread_cursors["cursor"] = cur


def _postgres_connect_params(db_name: Any, db_host: Any, db_port: Any, username: Any, pwd: Any, db_schema: Optional[str], db_sslmode: Optional[str]) -> Dict[str, Any]:
    """Keyword arguments for ``psycopg2.connect`` built from the optional sslmode and search_path."""
    params: Dict[str, Any] = dict(dbname=db_name, host=db_host, port=db_port, user=username, password=pwd, **TCP_KEEPALIVES)
    if db_sslmode:
        params["sslmode"] = db_sslmode
    if db_schema:
        params["options"] = f"--search_path={db_schema},public"
    return params


def _setup_mysql_engine(username: Any, pwd: Any, db_host: Any, db_port: Any, db_name: Any) -> None:
    """Build the SQLAlchemy engine for MySQL (import of pymysql doubles as the availability check)."""
    #!pip install pymysql
    import pymysql  # noqa: F401 -- the import IS the availability check for the engine URL built below

    _dispose_previous_engine()
    _facade.conn_alchemy = _facade.sqlalchemy.create_engine(_engine_url("mysql+pymysql", username, pwd, db_host, db_port, db_name), pool_pre_ping=True)


def _check_db_flavor(db_flavor: str) -> None:
    """Reject a db_flavor other than postgres/mysql; it only steers if/elif branching, never spliced into SQL."""
    if db_flavor not in ("postgres", "mysql"):
        raise AssertionError(f"db_flavor must be 'postgres' or 'mysql', got {db_flavor!r}")


def _connect_once() -> None:
    """One attempt to connect with the settings stored on the facade.

    The new connection takes the place of the old one only when its session is ready, so a failed attempt leaves the old one
    where it was. Threads that still use it get an error of a closed connection and take their turn at reconnecting, while
    without any connection they would be told to call ``connect_to_db`` first.
    """
    global _last_used_at
    new_conn = None
    try:
        settings = (_facade.username, _facade.pwd, _facade.db_host, _facade.db_port, _facade.db_name)
        if _facade.db_flavor == "postgres":
            #!pip install psycopg2
            params = _postgres_connect_params(
                _facade.db_name, _facade.db_host, _facade.db_port, _facade.username, _facade.pwd, _facade.db_schema, _facade.db_sslmode
            )
            new_conn = _facade.psycopg2.connect(**params)
            _setup_postgres_session(new_conn, *settings, _facade.db_schema, _facade.db_sslmode)
            previous_conn, _facade.conn = _facade.conn, new_conn
            _last_used_at = monotonic()
            # Rebinding the global alone let the old socket live until it was garbage collected; this path runs on every reconnect.
            _close_replaced_connection(previous_conn, new_conn)
        elif _facade.db_flavor == "mysql":
            _setup_mysql_engine(*settings)

        if _facade.init_params_fn is not None:
            _facade.init_params_fn()
    except Exception:
        if new_conn is not None:
            try:
                new_conn.close()
            except Exception as close_exc:
                logger.exception(close_exc)
        raise


def _was_replaced(lost: Any) -> bool:
    """True when another thread has already put an open connection in the place of ``lost``."""
    return _facade.conn is not None and _facade.conn is not lost and not getattr(_facade.conn, "closed", False)


def _connect_with_retries(max_retries: Optional[int], lost: Any = None) -> None:
    """Connect with the stored settings, pausing between the attempts; ``max_retries=None`` never gives up.

    With ``lost`` (the connection that a statement has just failed on) this is a reconnect. Threads share one connection, and
    connecting closes the connection it replaces, so only the first thread that reports the loss connects. The others wait for
    the lock, find a connection that is not the lost one, and go on with it.
    """
    attempt = 0
    while True:
        attempt += 1
        with _connect_lock:
            if lost is not None and _was_replaced(lost):
                return
            logger.info("Connecting to the DB %s...", _facade.db_name)
            try:
                _connect_once()
            except Exception as e:
                logger.exception(e)
                if max_retries is not None and attempt >= max_retries:
                    logger.error("connect_to_db: giving up after %d attempts", attempt)
                    raise
            else:
                logger.info("Connected to the DB %s", _facade.db_name)
                return
        # Outside the lock, so that several waiting threads pause at the same time and not one after another.
        _facade.sleep(_CONNECT_RETRY_SLEEP_SECONDS)


def _leave_connection_to_parent() -> None:
    """Make a forked child open connections of its own.

    The parent goes on using the inherited sockets. A statement of the child on such a socket would mix with those of the parent,
    and closing it would end the parent's session, so the inherited connections are only kept, open and unused.
    """
    global _connect_lock, _thread_local, _last_used_at, _connect_on_first_use
    _connect_lock = threading.RLock()  # another thread of the parent may have held the old one at the moment of the fork
    _thread_local = threading.local()
    _last_used_at = None
    if _facade.conn is not None:
        _left_to_parents.append((_facade.conn, _facade.cur))
        _facade.conn = _facade.cur = None
        _connect_on_first_use = True
    engine = _facade.conn_alchemy
    if engine is not None:
        _left_to_parents.append(engine.pool)
        engine.pool = engine.pool.recreate()


_register_at_fork = getattr(os, "register_at_fork", None)  # Windows has no fork
if _register_at_fork is not None:
    _register_at_fork(after_in_child=_leave_connection_to_parent)


def _reconnect_for_retry(lost: Any, max_retries: Optional[int]) -> None:
    """Reconnect after ``lost`` has failed, unless another thread has done so already.

    ``max_retries=None`` keeps to what the application chose in ``connect_to_db``: by default to wait until the database is back.
    """
    _connect_with_retries(max_retries if max_retries is not None else _facade.connect_max_retries, lost)


def connect_to_db(
    m_db_name: Optional[str],
    m_db_host: Optional[str],
    m_db_port: Any,
    m_db_username: Optional[str],
    m_db_pwd: Optional[str],
    m_init_params_fn: Optional[Callable[[], Any]] = None,
    m_db_flavor: str = "postgres",
    m_db_schema: Optional[str] = None,
    m_db_sslmode: Optional[str] = None,
    max_retries: Optional[int] = None,
) -> None:
    """Connect to a Postgres or MySQL database, retrying (5s backoff) on failure.

    ``max_retries=None`` (default) preserves the original retry-forever behavior for
    long-running services that should keep waiting out a DB outage. Pass an int to bound it
    (e.g. for a one-shot script/CLI where "wrong host/credentials" should fail fast instead of
    looping forever) -- once exhausted, the last connection exception is re-raised rather than
    silently retrying past a permanent (not transient) failure like bad credentials. The same limit applies when
    ``safe_execute`` and its relatives have to reconnect later, unless they get a ``max_retries`` of their own.

    ``m_db_flavor="mysql"`` is PARTIAL support: it only builds ``conn_alchemy`` (SQLAlchemy
    engine), so only the SQLAlchemy-based helpers (``select()``, ``execute_alchemy()``,
    ``explain_table()``) work against MySQL. It never assigns the module-level ``conn``/``cur``
    globals, so the entire cursor-based API this module otherwise exposes (``get_cursor``,
    ``basic_db_execute``, ``safe_execute``, ``get_table_fields``, ``db_command``, ``log_to_db``,
    ``EnsurePgTableExists``, ``ReadTableIntoDic*``, ``GetIdByKeyFieldAndInsertIfNeeded``,
    ``create/delete_postgres_range_partitions``, etc.) raises ``AssertionError`` on first use
    against a MySQL connection, even though ``connect_to_db()`` completed without error. Building
    a real ``pymysql`` conn/cur pair mirroring the Postgres branch is a real feature gap, not
    fixed here (pymysql's cursor semantics -- named/withhold server-side cursors in particular --
    don't map 1:1 onto psycopg2's, and this repo has no MySQL instance available to verify
    against); this docstring exists so the gap is discoverable up front instead of via a
    confusing assert deep in an unrelated helper.
    """
    _check_db_flavor(m_db_flavor)
    # The connection state lives on the facade (see the _facade comment above), so these are
    # facade attribute writes rather than the pre-split ``global`` statement.
    with _connect_lock:
        _facade.db_flavor = m_db_flavor
        _facade.db_name = m_db_name
        _facade.db_host = m_db_host
        _facade.db_port = m_db_port
        _facade.db_schema = m_db_schema
        _facade.username = m_db_username
        _facade.pwd = m_db_pwd
        _facade.init_params_fn = m_init_params_fn
        _facade.db_sslmode = m_db_sslmode
        _facade.connect_max_retries = max_retries
    _connect_with_retries(max_retries)


def get_cursor_type(cursor_factory: Any, cursor_name: Optional[str] = None) -> str:
    """Returns the cache key identifying a cursor flavour: the cursor factory's class name, suffixed
    with ``_named`` when a server-side cursor name is requested (named cursors are never cached)."""
    if cursor_factory is None:
        cursor_factory = psycopg2.extensions.cursor
    cursor_type = str(cursor_factory.__name__) + ("" if cursor_name is None else "_named")  # str(): cursor_factory is Any, so its __name__ is too

    return cursor_type


def _is_usable(cur: Any) -> bool:
    """True for a cached cursor that is open and belongs to the current module connection."""
    return not getattr(cur, "closed", False) and getattr(cur, "connection", _facade.conn) is _facade.conn


def _has_unasked_input(conn: Any) -> bool:
    """True when something has arrived that nobody asked for, which is how a connection closed by the server looks.

    While another thread waits for an answer it means nothing.
    """
    return conn.get_transaction_status() != psycopg2.extensions.TRANSACTION_STATUS_ACTIVE and bool(select.select([conn], [], [], 0)[0])


def _may_be_dropped(conn: Any) -> bool:
    """True when the server or a firewall may have dropped the connection since its last statement.

    Two signs are checked, without any traffic: nobody has used the connection for a while, or it has input that nobody asked for.
    """
    if _last_used_at is None or conn.get_transaction_status() == psycopg2.extensions.TRANSACTION_STATUS_ACTIVE:
        return False
    return monotonic() - _last_used_at > _IDLE_PROBE_SECONDS or _has_unasked_input(conn)


def _close_if_dropped(conn: Any) -> None:
    """Close a connection that has failed although libpq still counts it as open.

    Otherwise the transaction that was lost with it would seem to go on, and every later statement would be refused as a part of it.
    """
    if getattr(conn, "closed", True):
        return
    try:
        if _has_unasked_input(conn):
            conn.close()
    except Exception as exc:
        logger.debug("could not look at the state of the failed DB connection: %s", exc)


def _probe_connection() -> None:
    """Send ``select 1`` first when the module connection may have been dropped since its last statement.

    The probe finds the loss before the caller's statement is sent, so the statement can go over a new connection. Without it the
    loss shows on the statement itself, and after a write nobody can tell whether the server had applied it. Only a lost
    connection is reported; whatever else is wrong will show on the statement.
    """
    if _facade.conn is None:
        return
    try:
        if _may_be_dropped(_facade.conn):
            with _facade.conn.cursor() as probe:
                probe.execute("select 1")
            _note_connection_used()
    except Exception as exc:
        if may_be_lost_connection(exc):
            raise
        logger.debug("could not probe the DB connection: %s", exc)


def _note_connection_used() -> None:
    """Remember that the module connection has just answered."""
    global _last_used_at
    _last_used_at = monotonic()


def get_cursor(cursor_type: str, cursor_factory: Any = None, cursor_name: Optional[str] = None, itersize: Optional[int] = None, fresh: bool = False) -> Any:
    """Returns a cursor of the requested type, reusing the calling thread's cached one when possible.

    Unnamed cursors are cached per thread and per ``cursor_type``, for as long as they are open and the connection has not been
    replaced; ``fresh=True`` creates a new one that is not cached, for a caller that keeps it while other statements run. A
    named (server-side) cursor is created fresh every time, ``WITH HOLD``, and honours ``itersize`` as its fetch batch size.
    """
    thread_cursors = _get_thread_cursors()
    cacheable = "_named" not in cursor_type and not fresh
    if cacheable and cursor_type in thread_cursors and _is_usable(thread_cursors[cursor_type]):
        cur = thread_cursors[cursor_type]
    else:
        if _facade.conn is None and _connect_on_first_use:
            _connect_with_retries(_facade.connect_max_retries)
        assert _facade.conn is not None, "get_cursor() requires connect_to_db() to have been called first"
        cur = _facade.conn.cursor(cursor_factory=cursor_factory, name=cursor_name, withhold=(False if cursor_name is None else True))
        if itersize:
            if str(itersize).isnumeric():
                cur.itersize = itersize
        if cacheable:
            thread_cursors[cursor_type] = cur
    return cur


def mogrify(operation: Union[str, bytes], parameters: Any = None) -> str:
    """Returns the statement as the driver would actually send it, with ``parameters`` bound and
    escaped, decoded to ``str`` -- for logging and for building a statement out of a template."""
    cursor_type = _facade.get_cursor_type(None, None)
    cur = _facade.get_cursor(cursor_type)
    mogrified: str = cur.mogrify(operation, parameters).decode("utf-8")  # cursor is Any; psycopg2 mogrify returns bytes
    return mogrified
