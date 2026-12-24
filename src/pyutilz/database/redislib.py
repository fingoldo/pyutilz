"""Thin wrapper around a single global Redis connection, with retrying command execution."""

from __future__ import annotations
# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import socket
import logging
logger=logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, Dict, Optional, Tuple, Union

from time import sleep
from random import random
redis: Any
RedisAuthenticationError: Any
RedisConnectionError: Any
RedisNoBackoff: Any
RedisRetry: Any
try:
    import redis  # type: ignore[no-redef]
    from redis.backoff import NoBackoff as RedisNoBackoff  # type: ignore[no-redef]
    from redis.exceptions import AuthenticationError as RedisAuthenticationError  # type: ignore[no-redef]
    from redis.exceptions import ConnectionError as RedisConnectionError  # type: ignore[no-redef]
    from redis.retry import Retry as RedisRetry  # type: ignore[no-redef]
except ImportError:  # optional extra 'database': absent in a core-only install
    redis = None
    RedisAuthenticationError = None
    RedisConnectionError = None
    RedisNoBackoff = None
    RedisRetry = None

from pyutilz.database._keepalives import TCP_KEEPALIVES
from pyutilz.core._optional import require
from pyutilz.database.exceptions import DatabaseConnectionError

# Annotated: an unannotated `rc = None` makes mypy infer the type as exactly `None`, which types
# away the `if old_rc is not None: old_rc.close()` connection-leak guard below and removes all
# checking of redis method names on this module's central object.
rc: Optional[redis.Redis] = None

# upper bound of the random pause between Redis retries.
_REDIS_RETRY_JITTER_SECONDS = 1
# without keepalives a connection that a tunnel dropped silently is noticed only when the operating system gives up, hours later
_REDIS_CONNECT_TIMEOUT = 10.0


def _keepalive_options() -> Dict[int, int]:
    """The intervals of :data:`TCP_KEEPALIVES` as socket options, for those that this platform has."""
    names = {"TCP_KEEPIDLE": "keepalives_idle", "TCP_KEEPINTVL": "keepalives_interval", "TCP_KEEPCNT": "keepalives_count"}
    return {getattr(socket, option): TCP_KEEPALIVES[key] for option, key in names.items() if hasattr(socket, option)}

# Commands that only read, or that leave the same data behind when they run twice. The answer of a repeated write can differ from that of
# the first run, which was lost: ``delete`` counts no key and ``hset`` no new field.
_REPEATABLE_COMMANDS = frozenset(
    """
    bitcount bitpos client_list config_get dbsize dump echo exists expiretime geodist geohash geopos get getbit getrange hexists hget hgetall
    hkeys hlen hmget hscan hstrlen hvals info keys lastsave lindex llen lpos lrange memory_usage mget object pexpiretime pfcount ping
    pttl randomkey scan scard sdiff sinter sismember smembers smismember srandmember sscan strlen substr sunion time touch ttl type xinfo_groups
    xinfo_stream xlen xrange xrevrange zcard zcount zlexcount zmscore zrange zrangebylex zrangebyscore zrank zrevrange zrevrangebylex
    zrevrangebyscore zrevrank zscan zscore
    delete expire expireat hdel hmset hset lset mset persist pexpire pexpireat pfadd psetex sadd set setbit setex setrange srem unlink zadd zrem
    """.split()
)

# Parts of the messages of redis-py and of the server which say that the command did not run: there was no connection to send it over, it
# was not sent completely, or the server takes no commands yet or no more clients.
_NOT_RUN_MESSAGES = (
    " connecting to ",
    " while writing to socket",
    "Too many connections",
    "max number of clients reached",
    "is loading the dataset in memory",
)

def rconnect(
    redis_host: str, redis_port: int, redis_db_name: Union[int, str], redis_db_pwd: str, decode_responses: bool = True, socket_timeout: Optional[float] = None
) -> Any:
    """
    Create a Redis connection with the given credentials, store it as the module-level global ``rc``, and return it.

    The client does not repeat a command by itself; :func:`rexecute` does so where that is safe.

    ``redis_db_name`` is a Redis database INDEX, not a name: Redis databases are numbered (0..15 by
    default), so the value must be an int or a string of digits. Anything else raises ValueError
    before any state is touched.
    """
    require(redis, "redis", "database")
    global rc
    # Regression fix: int(redis_db_name) used to happen inside the redis.Redis(...) call, i.e. AFTER
    # old_rc had been read but BEFORE the new rc was bound -- a config value like "sessions" raised a
    # bare `invalid literal for int()` naming neither the argument nor the "index, not a name" rule,
    # leaving the previous connection installed and un-closed. Convert first, with a message that says
    # which argument is wrong.
    try:
        redis_db_index = int(redis_db_name)
    except (TypeError, ValueError):
        raise ValueError(f"redis_db_name must be a Redis database INDEX (an integer, e.g. 0), got {redis_db_name!r}") from None
    # Regression fix (meta-test-driven finding, proactive resource-lifecycle audit): a second
    # rconnect() call (e.g. reconnecting with new credentials) used to drop the previous
    # connection with no close(), leaking its connection pool -- same bug class fixed in
    # web.init_vars()/get_new_session() this round.
    old_rc = rc
    # From version 6 on the client sends every command again by itself after a lost connection. Only rexecute() knows which ones may be repeated.
    no_retry = RedisRetry(RedisNoBackoff(), 0)
    rc = redis.Redis(host=redis_host, port=redis_port, db=redis_db_index, password=redis_db_pwd, decode_responses=decode_responses, retry=no_retry,
                     socket_timeout=socket_timeout, socket_connect_timeout=_REDIS_CONNECT_TIMEOUT, socket_keepalive=True, socket_keepalive_options=_keepalive_options())
    if old_rc is not None:
        try:
            old_rc.close()
        except Exception as e:
            logger.exception(e)

    return rc

def rclose() -> None:
    """Close the global Redis connection and release its pool, if any."""
    global rc
    if rc is not None:
        try:
            rc.close()
        except Exception as e:
            logger.exception(e)
        finally:
            rc = None

def _did_not_run(error: Exception) -> bool:
    """True when the message of a connection error says that the server has not run the command."""
    return any(part in str(error) for part in _NOT_RUN_MESSAGES)


def _is_repeatable(method_name: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
    """True when a second run of the command changes nothing; its answer may only count less than the first one did."""
    if method_name == "set" and (kwargs.get("nx") or kwargs.get("get") or any(args[4:])):
        return False  # the second run meets the value of the first one: it reports the key as taken, or returns the new value for the old one
    if method_name == "zadd" and (kwargs.get("incr") or any(args[2:])):
        return False
    return method_name in _REPEATABLE_COMMANDS


def _log_failed_attempt(error: Exception, attempt: int) -> None:
    """Log the first failure of a streak with its traceback, and each further one as a DEBUG line.

    With ``max_retries=None`` a real outage would otherwise write about one full traceback per second for as long as it lasts,
    which drowns every other log line and can use up the quota of a log aggregator.
    """
    if attempt == 1:
        logger.error(error, exc_info=error)
    else:
        logger.debug("rexecute: still failing (attempt %d): %s", attempt, error)


def rexecute(method_name: str, *args, max_retries: Any = None, replay: bool = False, **kwargs) -> Any:
    """
    Execute any Redis command, riding out temporary network and server problems.

    A command that has not reached the server is sent again after a small random pause (up to ``max_retries``
    times; ``None``, the default, retries indefinitely -- pass an int to bound it). When the connection breaks before the
    answer arrives, the server may have run the command already. Commands that only read, and those that leave the same data
    behind when they run twice (``set``, ``hset``, ``expire``, ``delete``, ...), are sent again in that case too. All others
    (``incr``, ``rpush``, ``lpop``, ``set`` with ``nx=True``, ``eval``, ...) raise the error, since a second run would count twice
    or lose an element; pass ``replay=True`` to have them sent again nevertheless.

    A permanent error (e.g. missing connection, unknown method, or authentication failure) is logged and
    re-raised instead of retrying.

    WARNING: ``method_name``/``args``/``kwargs`` must never be built from external/user-controlled
    input -- this is a generic reflection-based dispatcher onto the ENTIRE redis-py client API
    (including e.g. ``eval``/``evalsha`` for arbitrary Lua, ``config_set``, ``flushall``,
    ``flushdb``, ``shutdown``), with no allow-list.
    """
    if rc is None:
        raise DatabaseConnectionError("Redis connection is not established. Call rconnect(...) first.")

    try:
        method = getattr(rc, method_name)
    except AttributeError as e:
        logger.exception(e)
        raise

    res = None
    attempt = 0
    while True:
        try:
            res = method(*args, **kwargs)  # retry-safe: the handler below sends again only what reads, what leaves the same data, or with replay=True
        except RedisAuthenticationError:  # noqa: PERF203 -- per-attempt retry loop; the try/except IS the retry mechanism
            # Regression fix: AuthenticationError (wrong password) is a SUBCLASS of
            # ConnectionError in redis-py -- a permanent, non-transient failure was previously
            # caught by the same "retry with jittered backoff" branch as a genuine network
            # blip, looping forever with no exception ever propagating to the caller.
            logger.exception("Redis authentication failed -- not retrying (permanent error)")
            raise
        except RedisConnectionError as e:
            # Transient: retry with backoff, bounded by max_retries if given.
            attempt += 1
            _log_failed_attempt(e, attempt)
            if not (replay or _did_not_run(e) or _is_repeatable(method_name, args, kwargs)):
                logger.error(
                    "rexecute: the connection broke before the answer to %s arrived, so it may have run already and is not sent again; "
                    "pass replay=True if repeating it does no harm",
                    method_name,
                )
                raise
            if max_retries is not None and attempt >= max_retries:
                logger.error("rexecute: giving up after %d attempts", attempt)
                raise
            sleep(_REDIS_RETRY_JITTER_SECONDS * random())  # nosec B311 - jitter for retry backoff timing, not a security/crypto use
        except Exception as e:
            # Permanent error: log and propagate instead of busy-looping forever.
            logger.exception(e)
            raise
        else:
            break
    return res
