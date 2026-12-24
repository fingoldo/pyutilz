"""Thread-safe psycopg2 connection pool with retry, staleness-tolerant health-checking, and
context-manager helpers.

Complements ``pyutilz.database.db`` (a single global connection, retried on connect) with a real
``psycopg2.pool.ThreadedConnectionPool`` -- ``ThreadedConnectionPool`` is thread-safe internally,
so concurrent access from multiple threads (or ``asyncio.to_thread()`` workers) needs no extra
locking beyond what this module already does around pool creation/teardown.

Ported from a downstream project's own pool module (independently duplicated, in slightly
different shapes, across at least two more downstream projects) -- generalized here by dropping
app-specific bits (a JSON-field parser, an unused client-id-prefix constant) and swapping its
private DSN-masking regex pair for the canonical :mod:`pyutilz.text.secrets_scrub`.

Module-level singleton design (mirrors ``pyutilz.database.db``'s own ``conn``/``cur`` global
pattern): call :func:`get_connection`/:func:`get_connection_from_pool` to borrow a connection,
:func:`release_connection` to return it, or use :func:`managed_connection` as a context manager.
Only ONE pool (one DSN) is supported per process; call :func:`close_pool` before switching DSNs.
A forked child process starts without a pool and opens connections of its own.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

# TCP keepalives so a connection through a silent-drop tunnel fails in about a minute instead of the OS default (two hours on Windows).
_KEEPALIVES_IDLE_S = 30
_KEEPALIVES_INTERVAL_S = 10
_KEEPALIVES_COUNT = 5

psycopg2: Any
try:
    import psycopg2  # type: ignore[no-redef]
    import psycopg2.extras  # type: ignore[no-redef]
    import psycopg2.pool  # type: ignore[no-redef]
except ImportError:  # optional extra 'database': absent in a core-only install
    psycopg2 = None

try:
    from pgvector.psycopg2 import register_vector
except ImportError:
    register_vector = None  # type: ignore[assignment]

from pyutilz.core._optional import require
from pyutilz.text.secrets_scrub import sanitize_dsn

logger = logging.getLogger(__name__)

_pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None
_pool_dsn: Optional[str] = None
_pool_max_asked = 0  # the largest pool_max that a caller has asked this pool for
_pool_lock = threading.Lock()  # protects pool creation/teardown only
_pools_of_parents: List[Any] = []  # pools that a forked child has inherited, see _leave_pool_to_parent
_conn_last_used: Dict[int, float] = {}  # backend_pid(conn) -> monotonic timestamp
_returned: "weakref.WeakSet[Any]" = weakref.WeakSet()  # connections that have been back in the pool, so they can have died while idle
_conn_last_used_lock = threading.Lock()  # guards _conn_last_used and _returned
_vector_registered: "weakref.WeakSet[Any]" = weakref.WeakSet()  # auto-expires when conn is GC'd
_vector_registered_lock = threading.Lock()  # guards WeakSet check-and-add
_HEALTH_CHECK_IDLE_SEC = 30.0  # skip SELECT 1 if used within this window
_CONN_USED_MAX_AGE = 600.0  # 10 minutes


def _conn_key(conn: Any) -> int:
    """Return a stable per-backend key for ``conn``.

    Uses ``conn.info.backend_pid`` -- unique per server-side backend process and immune to
    Python-object GC reuse (unlike ``id(conn)``). Falls back to ``id(conn)`` if the attribute is
    unavailable (e.g. connection closed before we could read it), with a warning.
    """
    try:
        pid = int(conn.info.backend_pid)
    except (AttributeError, psycopg2.Error) as e:
        logger.warning("backend_pid unavailable, falling back to id(conn): %s", e)
        return id(conn)
    if not pid:
        # psycopg2 2.9.x returns 0 (rather than raising) for a closed connection; keying every
        # closed connection under 0 would share one last_used timestamp between all of them.
        return id(conn)
    return pid


def _existing_pool(dsn: str, pool_max: int) -> Any:
    """Return the pool, or None when there is none yet. The caller holds ``_pool_lock``.

    Raises ValueError when the pool belongs to another DSN: without that check a second DSN silently receives connections to
    the first database.
    """
    global _pool_max_asked
    if (_pool is not None or _pool_dsn is not None) and _pool_dsn != dsn:
        raise ValueError("Connection pool already created with a different DSN. Close the existing pool first.")
    if _pool is not None and pool_max > _pool_max_asked:
        logger.warning("The connection pool keeps the size it was created with, %s; pool_max=%s has no effect before close_pool()", _pool.maxconn, pool_max)
        _pool_max_asked = pool_max
    return _pool


def _ensure_pool(dsn: str, pool_max: int = 8) -> psycopg2.pool.ThreadedConnectionPool:
    """Lazily create the connection pool (thread-safe).

    The ``(_pool, _pool_dsn)`` pair is read and written only under ``_pool_lock`` (audit C-03):
    a lock-free fast path could observe the two globals mid-update and raise a spurious
    DSN-mismatch error, or return a pool that a concurrent reset had just cleared.
    """
    global _pool, _pool_dsn, _pool_max_asked
    with _pool_lock:
        pool = _existing_pool(dsn, pool_max)
        if pool is None:
            pool = psycopg2.pool.ThreadedConnectionPool(
                1, pool_max, dsn, keepalives=1, keepalives_idle=_KEEPALIVES_IDLE_S, keepalives_interval=_KEEPALIVES_INTERVAL_S, keepalives_count=_KEEPALIVES_COUNT
            )
            # psycopg2 opens minconn connections at once, and later closes every returned one beyond minconn idle ones. Raised after the
            # start, it opens a single connection and still keeps all that a burst of work has opened.
            pool.minconn = pool_max
            _pool, _pool_dsn, _pool_max_asked = pool, dsn, pool_max
        return pool


def _forget_pool() -> None:
    """Drop the pool and all that is known about its connections, without closing anything. The caller holds ``_pool_lock``."""
    global _pool, _pool_dsn, _pool_max_asked
    _pool = None
    _pool_dsn = None
    _pool_max_asked = 0
    with _conn_last_used_lock:
        _conn_last_used.clear()
        _returned.clear()
    with _vector_registered_lock:
        _vector_registered.clear()


def _reset_pool(expected: Optional[Any] = None) -> None:
    """Close and discard the pool so the next access recreates it.

    With ``expected`` (a pool object, as passed by a per-call retry), the reset is a no-op when
    another thread has already replaced that pool, or when any connection is still checked out
    from it: closing a pool closes its checked-out connections too, which would fail other
    threads' in-flight queries for one thread's transient error (audit C-02). The bad connection
    the caller held has already been discarded, so the pool stays usable without the reset.
    Without ``expected`` (``close_pool``) the pool is always torn down.
    """
    with _pool_lock:
        if expected is not None:
            if _pool is not expected:
                return
            if getattr(_pool, "_used", None):
                return
        if _pool is not None:
            try:
                _pool.closeall()
            except psycopg2.Error:
                pass
        _forget_pool()


def _leave_pool_to_parent() -> None:
    """Make a forked child start without a pool.

    The parent goes on using the sockets of the inherited one. A statement of the child on such a socket would mix with those of
    the parent, and closing it would end the parent's session, so the inherited pool is only kept, open and unused.
    """
    global _pool_lock, _conn_last_used_lock, _vector_registered_lock
    _pool_lock = threading.Lock()  # another thread of the parent may have held the old locks at the moment of the fork
    _conn_last_used_lock = threading.Lock()
    _vector_registered_lock = threading.Lock()
    with _pool_lock:
        if _pool is not None:
            _pools_of_parents.append(_pool)
        _forget_pool()


_register_at_fork = getattr(os, "register_at_fork", None)  # Windows has no fork
if _register_at_fork is not None:
    _register_at_fork(after_in_child=_leave_pool_to_parent)


@contextmanager
def _outside_transaction(conn: Any) -> Iterator[None]:
    """Let a check of this module run without opening a transaction, which costs no extra round trip.

    A borrower who gets a connection inside a transaction cannot switch it to autocommit, and sees the time of the check as
    ``now()``. A connection whose check fails is closed or reset, so the mode is put back only after a success.
    """
    conn.autocommit = True
    yield
    conn.autocommit = False


def _discard(pool: Any, conn: Any) -> None:
    """Close a connection that is no longer usable and give its place in the pool back."""
    with _conn_last_used_lock:
        _returned.discard(conn)
    try:
        pool.putconn(conn, close=True)
    except Exception as put_err:
        logger.debug("putconn of failed conn raised: %s", put_err)


def _has_been_idle(conn: Any) -> bool:
    """True for a connection that has been back in the pool since it was opened."""
    with _conn_last_used_lock:
        return conn in _returned


def _ensure_connection(conn: Any) -> None:
    """Verify a connection is alive by running a simple query."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
    except psycopg2.Error as orig:
        try:
            conn.rollback()
        except Exception:  # nosec B110 - best-effort cleanup; the original error is what matters
            pass
        try:
            conn.reset()
        except Exception as reset_err:
            logger.warning("conn.reset() also failed: %s", reset_err)
        raise orig


def _register_vector_types(conn: Any) -> bool:
    """Teach the connection the ``pgvector`` types; False when the database does not have them."""
    try:
        register_vector(conn)
    except psycopg2.ProgrammingError as e:
        if "vector type not found" not in str(e):
            raise
        logger.debug("vectors stay text on this connection: %s", e)
        return False
    return True


def _maybe_register_vector(pool: psycopg2.pool.ThreadedConnectionPool, conn: Any) -> None:
    """``pgvector`` type registration, once per connection, when the package is installed.

    A database without the extension is no error, only its vectors stay text. It is asked again when the connection is borrowed
    the next time, because the extension may have been created since. After any other failure ``conn`` goes back to the pool
    (closed) and the error is raised, so the caller doesn't hand out a half-initialized connection.
    """
    if register_vector is None:
        return
    with _vector_registered_lock:
        if conn in _vector_registered:
            return
    try:
        with _outside_transaction(conn):
            has_vectors = _register_vector_types(conn)
    except Exception:
        pool.putconn(conn, close=True)
        raise
    if has_vectors:
        with _vector_registered_lock:
            _vector_registered.add(conn)


def _live_connection(pool: Any) -> Any:
    """Borrow a connection that answers.

    One that died while it was idle in the pool is closed, and the next one is tried: after a restart of the server all idle ones
    are dead, which says nothing about the server of now. A connection that was opened just now and does not answer is an error.
    """
    while True:
        conn = pool.getconn()
        try:
            with _outside_transaction(conn):
                _ensure_connection(conn)
            return conn
        except psycopg2.Error:
            was_idle = _has_been_idle(conn)
            _discard(pool, conn)
            if not was_idle:
                raise


def get_connection(dsn: str, pool_max: int = 8, max_retries: int = 3) -> Any:
    """Return a psycopg2 connection from a pool (created on first call), with no transaction open.

    Retries on ``OperationalError``/``InterfaceError`` with exponential backoff (1s, 2s, 4s, ...). Connections that died while
    they were idle in the pool are replaced without a pause and do not count as attempts. When all ``pool_max`` connections are
    in use, ``psycopg2.pool.PoolError`` is raised at once.
    Thread-safe: ``ThreadedConnectionPool.getconn()`` handles its own locking.
    """
    require(psycopg2, "psycopg2", "database")  # before the try below, whose except clause names psycopg2
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    for attempt in range(max_retries):
        is_last = attempt == max_retries - 1
        pool = None
        try:
            pool = _ensure_pool(dsn, pool_max)
            conn = _live_connection(pool)
            _maybe_register_vector(pool, conn)
            return conn
        except psycopg2.pool.PoolError:
            # Either every connection is in use, or another thread has closed this pool in the meantime; then the next attempt gets a new one.
            if is_last or pool is None or not pool.closed:
                raise
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
            if is_last:
                raise
            delay = 2**attempt
            logger.warning("DB connection failed (attempt %d/%d): %s -- retrying in %ds", attempt + 1, max_retries, sanitize_dsn(str(e)), delay)
            time.sleep(delay)
            if pool is not None:
                _reset_pool(expected=pool)
    raise AssertionError("unreachable")  # loop always returns or raises


def get_pool_dsn() -> Optional[str]:
    """Return the DSN used by the connection pool, or None if not initialized."""
    return _pool_dsn


def _probe_or_reset(conn: Any) -> None:
    """Check a connection that may have died in the pool; raises when it does not answer and cannot be reset either."""
    try:
        with _outside_transaction(conn):
            _ensure_connection(conn)
    except psycopg2.Error:
        logger.warning("Stale connection detected in pool, resetting")
        conn.reset()


def get_connection_from_pool(dsn: str, pool_max: int = 8, _recovering: bool = False) -> Any:
    """Return a connection from the pool with a lightweight stale-check, with no transaction open.

    Use this when the pool is already initialized and you need a connection for a short-lived
    operation. Falls back to :func:`get_connection` if the pool doesn't exist yet. A connection that was not used for a while is
    probed first, and replaced when it is dead; a new connection that does not answer either is replaced once before the error
    is raised. Thread-safe: ``ThreadedConnectionPool`` handles its own locking.
    """
    require(psycopg2, "psycopg2", "database")  # before the try below, whose except clause names psycopg2
    while True:  # audit-exempt: busy_retry_loop -- every turn takes a dead connection out of the pool, and the second new one that fails ends it
        with _pool_lock:
            pool = _existing_pool(dsn, pool_max)
        if pool is None:
            return get_connection(dsn, pool_max)
        try:
            conn = pool.getconn()
        except psycopg2.pool.PoolError:
            if not pool.closed:
                raise  # every connection is in use
            return get_connection(dsn, pool_max)  # another thread has closed the pool in the meantime
        key = _conn_key(conn)
        now = time.monotonic()
        with _conn_last_used_lock:
            last_used = _conn_last_used.get(key, 0.0)
            _conn_last_used[key] = now
        try:
            if now - last_used > _HEALTH_CHECK_IDLE_SEC:
                _probe_or_reset(conn)
        except Exception:
            is_new = not _has_been_idle(conn)
            _discard(pool, conn)
            _forget_last_use(key)
            if is_new and _recovering:
                raise
            _recovering = _recovering or is_new
            continue
        try:
            _maybe_register_vector(pool, conn)
        except Exception:
            _forget_last_use(key)
            raise
        return conn


def _forget_last_use(key: int) -> None:
    """Drop the time stamp of a connection that was closed."""
    with _conn_last_used_lock:
        _conn_last_used.pop(key, None)


def release_connection(conn: Any) -> None:
    """Return a connection to the pool.

    Always rolls back before returning to the pool so an aborted transaction state is not
    inherited by the next borrower (rollback on a clean connection is a harmless no-op). Autocommit, a read-only mode and an
    isolation level that this borrower has chosen end here too.
    """
    key = _conn_key(conn)
    with _conn_last_used_lock:
        _returned.add(conn)
        _conn_last_used[key] = time.monotonic()
        # Sweep stale entries on every release. Cost is O(pool_size) (typically tiny), and removes
        # the class of bug where a threshold-gated sweep would never fire because the pool is
        # smaller than the threshold. Snapshot (k, original_ts) pairs so that if another thread
        # re-inserts a fresh timestamp between snapshot and delete, we skip it.
        cutoff = time.monotonic() - _CONN_USED_MAX_AGE
        stale = [(k, v) for k, v in _conn_last_used.items() if v < cutoff]
        for k, original_ts in stale:
            if _conn_last_used.get(k) == original_ts:
                del _conn_last_used[k]
    try:
        conn.rollback()
        # Sends nothing unless the borrower has changed one of these.
        conn.set_session(isolation_level="DEFAULT", readonly="DEFAULT", deferrable="DEFAULT", autocommit=False)
        if conn.get_transaction_status() in (psycopg2.extensions.TRANSACTION_STATUS_INTRANS, psycopg2.extensions.TRANSACTION_STATUS_INERROR):
            conn.close()  # the borrower has sent a BEGIN of its own in autocommit mode, and rollback() does not see such a transaction
    except Exception as e:
        logger.warning("rollback on release failed: %s", e)
    pool = _pool
    returned = False
    if pool is not None:
        try:
            pool.putconn(conn)
            returned = True
        except psycopg2.pool.PoolError as e:
            # The pool was recreated (or closed) while this connection was checked out, so the
            # current pool object does not know this connection: psycopg2 raises PoolError
            # ("trying to put unkeyed connection" / "connection pool is closed"). Letting that
            # escape would mask whatever exception the caller was already unwinding AND leak the
            # server-side backend; fall through to the orphaned-connection close below instead.
            logger.warning("putconn refused the connection (pool recreated while it was checked out?): %s", e)
    if not returned:
        # The pool was closed (or reset) while this connection was checked out; dropping the
        # reference here would leak the server-side backend until GC or process exit.
        try:
            conn.close()
        except Exception as e:
            logger.warning("closing an orphaned connection (pool already gone) failed: %s", e)


@contextmanager
def managed_connection(dsn: str, pool_max: int = 8) -> Iterator[Any]:
    """Context manager that yields a connection, COMMITS on clean exit, and auto-releases it.

    Pooled connections are not in autocommit mode, so every statement runs inside an implicit
    transaction. Leaving the block normally commits that transaction; leaving it via an exception
    rolls it back (via release_connection) and re-raises. This matches psycopg2's own
    ``with connection:`` semantics -- and
    without it the unconditional rollback in :func:`release_connection` silently discarded every
    write made through this context manager.

    A statement that fails ends the transaction on the server, also when the block catches the error: PostgreSQL then keeps
    nothing of the block. A warning is logged in that case. Use a savepoint around a statement that is allowed to fail.

    Usage::

        with managed_connection(dsn) as conn:
            conn.cursor().execute("insert into t values (1)")
        # committed here, and the connection is returned to the pool
        # (on an exception the transaction is rolled back and the connection still returned)
    """
    conn = get_connection(dsn, pool_max)
    try:
        yield conn
        # Reached only when the body left the block cleanly (an exception propagates out of the
        # yield instead). The exception path needs no explicit rollback: release_connection()
        # below unconditionally rolls back before returning the connection to the pool, which is
        # exactly the abort semantics wanted here.
        if conn.get_transaction_status() == psycopg2.extensions.TRANSACTION_STATUS_INERROR:
            logger.warning("A statement in this managed_connection block has failed, so the server rolls back everything the block has written")
        conn.commit()
    finally:
        release_connection(conn)


def close_pool() -> None:
    """Close all connections in the pool and reset module state."""
    _reset_pool()
