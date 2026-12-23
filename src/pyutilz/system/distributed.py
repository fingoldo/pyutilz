"""Register the current process as a distributed scraper node and send periodic heartbeats to the DB."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
logger=logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import threading
from typing import Any, Optional, Tuple

from pyutilz.database import db
from pyutilz.system import system
from pyutilz.core import pythonlib
from pyutilz.web import web


class Container:
    """Mutable holder for the current process's resolved node id."""

    def __init__(self,):
        self.node_id = None


pid = None
_container = Container()
m_app_name, m_scraper_name, m_version, m_ip = None, None, None, None

# Guards concurrent reads/writes of the scraper-node identity globals above
# (_container, pid, m_app_name, m_scraper_name, m_version, m_ip) so a heartbeat
# built from them is always a consistent snapshot, never a mix of old/new fields.
_identity_lock = threading.Lock()


def _content_version(frame: Any) -> str:
    """``<date>.<8-hex md5 of the calling module's source>``, where ``frame`` is the caller's frame."""
    import hashlib
    import inspect
    import sys
    from datetime import datetime

    module = inspect.getmodule(frame)
    del frame  # drop the reference immediately: a live frame pins the caller's whole locals mapping
    if module is None or module.__file__ is None:
        raise ValueError("could not resolve the calling module's file to compute a content-based version; pass version= explicitly")
    with open(module.__file__, "rb") as f:
        payload = f.read()
    # `usedforsecurity=` arrived in python 3.9 (bpo-9216); on 3.8 hashlib.md5 rejects it with TypeError. The flag is purely declarative -- it says this
    # digest is a content tag, not a security primitive -- so it is passed wherever the interpreter can express it and omitted on 3.8, where the
    # resulting digest is byte-for-byte identical.
    if sys.version_info >= (3, 9):
        digest = hashlib.md5(payload, usedforsecurity=False)
    else:
        digest = hashlib.md5(payload)  # nosec B324 - content tag, not a security primitive; the 3.9+ branch above says so via usedforsecurity=False, which 3.8 cannot accept
    file_hash = digest.hexdigest()[:8]
    return f"{datetime.now().strftime('%Y.%m.%d')}.{file_hash}"  # noqa: DTZ005 -- date-only (%Y.%m.%d) version tag, not a point-in-time value; local calendar date is intentional


def _resolve_node_id(info: Any, scraper_name: Optional[str]) -> None:
    """Populate ``_container.node_id`` by selecting the node row, inserting it when absent; raises if neither yields an id."""
    fields = "host_name,os_machine_guid,os_serial"

    db.db_command("select", "nodes", where_fields=fields, returning="id", source=info, fetch_into=_container)
    # Re-read into a local after each call: db_command populates _container.node_id as a
    # side effect, which a type checker cannot see, so reading the attribute directly
    # keeps it narrowed to None from the enclosing `if` and types the raise below away.
    node_id = getattr(_container, "node_id", None)
    if node_id is None:
        db.db_command("insert", "nodes", set_fields=fields, returning="id", source=info, fetch_into=_container)
        node_id = getattr(_container, "node_id", None)
    if node_id is None:
        # Same contract as the get_system_info branch above: returning None here left
        # the caller with a scraper that never registered, never heartbeats and is
        # invisible to the monitoring system, without one log line saying why.
        raise RuntimeError(
            f"register_scraper: nodes table returned no id for scraper {scraper_name!r} (both select and insert failed to yield one); NOT registered"
        )


def register_scraper(scraper_name: Optional[str] = None, version: Optional[str] = None, app_name: Optional[str] = None, ip: Optional[str] = None) -> Optional[Any]:
    """Register the current process as a scraper node and emit a starting heartbeat.

    Resolves node identity from system info, upserts it into the ``nodes`` table,
    stores node stats, and sends an initial heartbeat.

    Args:
        scraper_name: logical name of the scraper.
        version: explicit version; when None, a content-hash-based version of the
            calling module is computed.
        app_name: application name; looked up from the call stack when None.
        ip: external IP; looked up from the stack / external service when None.

    Returns:
        The resolved ``node_id`` on success.

    Raises:
        Exception: propagates any error raised while gathering system info, so the
            caller learns the scraper did NOT register instead of failing silently.
        RuntimeError: when the ``nodes`` table yields no id from either the select or the
            insert -- for the same reason.
    """
    global pid
    global _container, pid, m_app_name, m_scraper_name, m_version, m_ip

    import os
    import sys

    with _identity_lock:
        pid = os.getpid()

    if version is None:
        # sys._getframe(1), not inspect.stack()[1]: the latter materialises a FrameInfo (with source
        # context) for EVERY frame on the stack and pins the caller's locals, all to read one module.
        version = _content_version(sys._getframe(1))
    if app_name is None:
        app_name = pythonlib.lookup_in_stack("app_name")

    if ip is None:
        ip = pythonlib.lookup_in_stack("ip")
    if ip is None:
        ip = web.get_external_ip()

    with _identity_lock:
        m_app_name, m_scraper_name, m_version, m_ip = app_name, scraper_name, version, ip

    # The whole check-then-act on _container.node_id (including the DB select/insert that
    # eventually sets it) runs under _identity_lock -- _container is explicitly named in the
    # lock's own docstring as protected, and without this two concurrent callers can both
    # observe node_id is None and race redundant/duplicate registration attempts against the
    # nodes table. heartbeat_scraper() (below) acquires _identity_lock itself via
    # get_heartbeat_sql, and threading.Lock is NOT reentrant, so it must be called AFTER
    # releasing the lock, not from inside this block.
    just_registered = False
    with _identity_lock:
        if _container.node_id is None:
            try:
                info = system.get_system_info(only_stats=False)
            except Exception as e:
                # Fail loudly: without system info the scraper cannot register at all,
                # and silently returning None here left callers believing registration
                # succeeded. Re-raise so the failure is visible.
                logger.exception(e)
                raise
            else:
                _resolve_node_id(info, scraper_name)
                db.db_command(
                    "insert",
                    "nodes_info",
                    set_fields=((set(info.keys()) - set(["host_name", "os_machine_guid", "os_serial"])) | set(["node"])),
                    replace_values={"node": _container.node_id},
                    returning="",
                    source=info,
                    jsonize=True,
                )
                logger.info("Registered as %s with node_id %s", m_scraper_name, _container.node_id)
                just_registered = True

    if just_registered:
        heartbeat_scraper(status="starting", ip=None)
    return _container.node_id


def get_heartbeat_sql(status: str = "ok", ip: Optional[str] = None) -> Tuple[str, Optional[tuple]]:
    """Generate a parameterized heartbeat UPSERT SQL query.

    Args:
        status: scraper status to record (e.g. "ok", "starting").
        ip: IP to record; falls back to the module-level registered IP when None.

    Returns:
        A ``(sql, params)`` tuple for safe parameterized execution. When the node
        has not been registered yet, returns ``("", None)``.
    """
    with _identity_lock:
        node_id_snapshot = _container.node_id
        pid_snapshot, version_snapshot, scraper_name_snapshot, app_name_snapshot, ip_snapshot = pid, m_version, m_scraper_name, m_app_name, m_ip

    if node_id_snapshot:
        sql = """
            INSERT INTO scrapers(node, pid, last_ping_at, version, name, status, ip, application)
            VALUES (%s, %s, (now() at time zone 'utc'), %s, %s, %s, %s, %s)
            ON CONFLICT(node, pid) DO UPDATE SET
                last_ping_at=excluded.last_ping_at,
                version=excluded.version,
                name=excluded.name,
                status=excluded.status,
                ip=excluded.ip,
                application=excluded.application
        """
        params = (node_id_snapshot, pid_snapshot, version_snapshot, scraper_name_snapshot, status, ip if ip else ip_snapshot, app_name_snapshot)
        return (sql, params)
    else:
        return ("", None)


def heartbeat_scraper(status: str = "ok", ip: Optional[str] = None) -> None:
    """Execute a heartbeat UPSERT for the currently registered scraper node.

    Args:
        status: scraper status to record.
        ip: IP to record; falls back to the registered IP when None.
    """
    # UNPACK the (sql, params) tuple: passing it whole handed the cursor a 2-tuple as query TEXT
    # and None as parameters, so no heartbeat could ever execute.
    sql, params = get_heartbeat_sql(status, ip)
    if sql:
        db.safe_execute(sql, params, replay=True)  # an upsert of the current state: applying it twice does no harm
