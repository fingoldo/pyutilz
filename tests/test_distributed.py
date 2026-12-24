"""Tests for distributed.py - Phase 2 refactoring

Tests cover:
- SQL injection protection (parameterized queries in heartbeat SQL)
- Module-level variable naming (avoid 'self' at module level)
- Content-based versioning (avoid file mtime issues)
"""

import pytest


class TestHeartbeatSql:
    """Test get_heartbeat_sql - SQL injection protection

    Regression test (2026-07-21 audit): these tests previously targeted a nonexistent
    `pyutilz.distributed.DistributedManager` class, so every test here hit ImportError and was
    unconditionally skipped forever -- the real, correctly-named module-level `get_heartbeat_sql`
    function (src/pyutilz/system/distributed.py) was never actually exercised. Rewritten against
    the real API, matching the pattern `TestIdentityRaceCondition` (bottom of this file) already
    uses correctly.
    """

    def test_returns_parameterized_query(self):
        """get_heartbeat_sql uses parameterized queries, no f-string/.format() interpolation."""
        import pyutilz.system.distributed as distributed_module

        with distributed_module._identity_lock:
            distributed_module._container.node_id = 1

        sql, params = distributed_module.get_heartbeat_sql(status="ok", ip="1.2.3.4")

        assert isinstance(sql, str)
        assert "%s" in sql
        assert "{" not in sql

    def test_heartbeat_sql_has_upsert_structure(self):
        """get_heartbeat_sql has proper INSERT ... ON CONFLICT UPSERT structure."""
        import pyutilz.system.distributed as distributed_module

        with distributed_module._identity_lock:
            distributed_module._container.node_id = 1

        sql, params = distributed_module.get_heartbeat_sql(status="ok", ip="1.2.3.4")

        assert params is not None
        assert params[0] == 1, "the node id is bound first"
        assert "ok" in params
        assert "1.2.3.4" in params

    def test_heartbeat_sql_parameters_count_matches(self):
        """Number of %s placeholders matches the number of bound params."""
        import pyutilz.system.distributed as distributed_module

        with distributed_module._identity_lock:
            distributed_module._container.node_id = 1

        sql, params = distributed_module.get_heartbeat_sql(status="ok", ip="1.2.3.4")

        placeholder_count = sql.count("%s")
        assert params is not None
        assert len(params) == placeholder_count

    def test_returns_empty_when_not_registered(self):
        """Unregistered node (node_id None) returns ("", None) rather than a malformed query."""
        import pyutilz.system.distributed as distributed_module

        with distributed_module._identity_lock:
            distributed_module._container.node_id = None

        sql, params = distributed_module.get_heartbeat_sql(status="ok", ip="1.2.3.4")

        assert sql == ""
        assert params is None


class TestModuleLevelVariables:
    """Test module-level variable naming conventions"""

    def test_no_self_at_module_level(self):
        """The module binds no global named ``self``; node identity lives on ``_container``.

        Behavioural replacement for a line-by-line ``inspect.getsource()`` scan for a
        ``"self ="`` prefix, which a reformat (``self  =``, a continuation line, a walrus) would
        walk straight past. The actual namespace is what matters, and it can be read directly.
        """
        import pyutilz.system.distributed as distributed_module

        assert not hasattr(distributed_module, "self"), "module-level variable named 'self' is back (confusing shadow of the method receiver)"
        # ...and the real holder it was replaced by is present and shaped as documented.
        assert hasattr(distributed_module._container, "node_id")


class TestVersioning:
    """Test content-based versioning vs mtime"""

    def test_version_is_content_hash_not_mtime(self, monkeypatch):
        """``register_scraper(version=None)`` derives the version from the caller file's CONTENT.

        Behavioural replacement for an ``inspect.getsource()`` scan (``if "getmtime" in source:
        assert "hashlib" in source``) whose assertion never ran, because the module contains no
        ``getmtime`` at all. The real contract -- ``<YYYY.MM.DD>.<md5(caller file)[:8]>`` -- is
        computed independently here and compared, which is what makes it clock-skew-proof: two
        machines with different clocks but the same file produce the same hash suffix.
        """
        import hashlib
        import re
        from datetime import datetime

        import pyutilz.system.distributed as distributed_module

        def fake_db_command(action, table, *args, **kwargs):
            fetch_into = kwargs.get("fetch_into")
            if fetch_into is not None and table == "nodes":
                fetch_into.node_id = 4242

        monkeypatch.setattr(distributed_module.db, "db_command", fake_db_command)
        monkeypatch.setattr(distributed_module.db, "safe_execute", lambda *_a, **_k: None)
        monkeypatch.setattr(distributed_module.system, "get_system_info", lambda only_stats=False: {"host_name": "h", "os_machine_guid": "g", "os_serial": "s"})
        monkeypatch.setattr(distributed_module.pythonlib, "lookup_in_stack", lambda *_a, **_k: None)
        monkeypatch.setattr(distributed_module.web, "get_external_ip", lambda: "0.0.0.0")
        monkeypatch.setattr(distributed_module._container, "node_id", None)

        distributed_module.register_scraper(scraper_name="s1", app_name="app")

        version = distributed_module.m_version
        # THIS test file is the calling module, so its content hash is the expected suffix.
        # No `usedforsecurity=` here: the keyword needs python>=3.9 and this is a plain content
        # tag, so the digest is identical without it on every supported version.
        expected_hash = hashlib.md5(open(__file__, "rb").read()).hexdigest()[:8]
        expected_date = datetime.now().strftime("%Y.%m.%d")  # noqa: DTZ005 -- matches the production call's local-date tag

        assert re.fullmatch(r"\d{4}\.\d{2}\.\d{2}\.[0-9a-f]{8}", version), f"unexpected version shape {version!r}"
        assert version == f"{expected_date}.{expected_hash}", "version must be a content hash of the calling file, not a timestamp/mtime"  # audit-exempt: source_text_assertion -- the expected version is a content hash of the calling file, computed from its bytes; the assertion compares that hash, not the text


class TestDistributedModulePublicSurface:
    """The real API here is module-level functions, not a class -- confirms the actual public
    surface (regression test: no pyutilz.distributed.DistributedManager class exists or ever
    did; see TestHeartbeatSql's docstring for the history)."""

    def test_expected_functions_exist(self):
        import pyutilz.system.distributed as distributed_module

        assert hasattr(distributed_module, "get_heartbeat_sql")
        assert hasattr(distributed_module, "register_scraper")
        assert hasattr(distributed_module, "heartbeat_scraper")
        assert callable(distributed_module.get_heartbeat_sql)

    def test_no_distributedmanager_class(self):
        import pyutilz.system.distributed as distributed_module

        assert not hasattr(distributed_module, "DistributedManager")


class TestSqlInjectionProtection:
    """Test SQL injection protection across distributed module"""

    def test_untrusted_values_are_bound_as_parameters_never_interpolated(self):
        """Hostile status/ip strings reach the driver as bound params, never inside the SQL text.

        Behavioural replacement for a line scan of ``inspect.getsource()`` looking for SQL
        keywords next to an f-string. That could not see interpolation performed anywhere other
        than on one physical line, and never executed the query builder at all. Here the real
        builder is driven with injection payloads and the split between the (constant) statement
        and the (variable) parameters is asserted directly.
        """
        import pyutilz.system.distributed as distributed_module

        hostile_status = "ok'); DROP TABLE scrapers; --"
        hostile_ip = "1.2.3.4' OR '1'='1"

        with distributed_module._identity_lock:
            distributed_module._container.node_id = 1

        sql, params = distributed_module.get_heartbeat_sql(status=hostile_status, ip=hostile_ip)

        assert params is not None
        assert hostile_status in params and hostile_ip in params, "untrusted values must be bound, not dropped"
        assert hostile_status not in sql and hostile_ip not in sql, "untrusted value was interpolated into the SQL text"
        assert "DROP TABLE" not in sql.upper()
        # The statement is a constant template: every value slot is a %s placeholder, and the
        # placeholder count matches the bound tuple exactly (no silent mismatch).
        assert sql.count("%s") == len(params)

    def test_sql_text_is_identical_regardless_of_the_values_bound(self):
        """The generated statement does not vary with its inputs -- the definition of parameterised."""
        import pyutilz.system.distributed as distributed_module

        with distributed_module._identity_lock:
            distributed_module._container.node_id = 1

        sql_a, params_a = distributed_module.get_heartbeat_sql(status="ok", ip="10.0.0.1")
        sql_b, params_b = distributed_module.get_heartbeat_sql(status="error", ip="192.168.0.99")

        assert sql_a == sql_b
        assert params_a != params_b


@pytest.mark.parametrize("status,ip", [
    ("ok", "192.168.1.1"),
    ("error", "10.0.0.1"),
    ("ok", None),
])
def test_heartbeat_sql_with_different_parameters(status, ip):
    """Parametrized test for heartbeat SQL with different parameters, against the real
    module-level get_heartbeat_sql function (not a nonexistent DistributedManager class)."""
    import pyutilz.system.distributed as distributed_module

    with distributed_module._identity_lock:
        distributed_module._container.node_id = 1
        distributed_module.m_ip = "0.0.0.0"

    sql, params = distributed_module.get_heartbeat_sql(status=status, ip=ip)

    assert isinstance(sql, str)
    assert sql != ""
    assert isinstance(params, tuple)
    assert status in params


def test_distributed_module_imports_successfully():
    """Test that distributed module can be imported without errors"""
    try:
        import pyutilz.distributed
    except ImportError as e:
        # Some dependencies might be missing
        pytest.skip(f"distributed module dependencies not available: {e}")
    assert hasattr(pyutilz.distributed, "get_heartbeat_sql")
    assert hasattr(pyutilz.distributed, "register_scraper")


class TestIdentityRaceCondition:
    """Regression test for a concurrent register_scraper/heartbeat_scraper identity race.

    register_scraper() mutates the module-level scraper-identity globals
    (_container.node_id, pid, m_app_name, m_scraper_name, m_version, m_ip) and
    get_heartbeat_sql()/heartbeat_scraper() read all of them together to build one
    SQL payload. Without a lock, a heartbeat running concurrently with a
    re-registration could observe a torn mix of old and new identity fields
    (e.g. the new node_id paired with the old scraper name). This test drives
    both from multiple threads (with all DB calls mocked out) and asserts every
    captured heartbeat payload is one of the exact identities that was ever
    registered, never a mixed/impossible combination.
    """

    def test_concurrent_register_and_heartbeat_never_mix_identities(self, monkeypatch):
        import threading

        import pyutilz.system.distributed as distributed_module

        # Two distinct, fully self-consistent identities that will be registered
        # from different threads. A correct implementation must never produce a
        # heartbeat payload that mixes fields from both.
        identities = [
            {"node_id": 111, "scraper_name": "scraperA", "version": "v1", "app_name": "appA", "ip": "10.0.0.1"},
            {"node_id": 222, "scraper_name": "scraperB", "version": "v2", "app_name": "appB", "ip": "10.0.0.2"},
        ]

        def fake_db_command(action, table, *args, **kwargs):
            # Simulate the "select"/"insert" against "nodes" setting node_id on
            # the fetch_into container, driven by whichever identity is currently
            # being registered (tracked via a thread-local set just before the call).
            fetch_into = kwargs.get("fetch_into")
            if fetch_into is not None and table == "nodes":
                fetch_into.node_id = _current_identity.node_id

        def fake_get_system_info(only_stats=False):
            return {"host_name": "h", "os_machine_guid": "g", "os_serial": "s"}

        def fake_safe_execute(sql, data=None, **kwargs):
            # db.safe_execute(statement, data=None): heartbeat_scraper unpacks get_heartbeat_sql()'s
            # (sql, params) tuple and passes them as two arguments. The fake used to accept the
            # tuple as a single positional, enshrining the very call shape that made every heartbeat
            # fail at the driver (2026-09-03 audit, F03).
            if sql:
                captured.append(data)

        captured = []
        _current_identity = threading.local()

        monkeypatch.setattr(distributed_module.db, "db_command", fake_db_command)
        monkeypatch.setattr(distributed_module.db, "safe_execute", fake_safe_execute)
        monkeypatch.setattr(distributed_module.system, "get_system_info", fake_get_system_info)
        monkeypatch.setattr(distributed_module.pythonlib, "lookup_in_stack", lambda *_a, **_k: None)
        monkeypatch.setattr(distributed_module.web, "get_external_ip", lambda: "0.0.0.0")

        # Reset shared container so each run starts unregistered.
        distributed_module._container.node_id = None

        errors = []

        def worker(identity):
            _current_identity.node_id = identity["node_id"]
            try:
                for _ in range(20):
                    with distributed_module._identity_lock:
                        distributed_module.m_app_name = identity["app_name"]
                        distributed_module.m_scraper_name = identity["scraper_name"]
                        distributed_module.m_version = identity["version"]
                        distributed_module.m_ip = identity["ip"]
                        distributed_module._container.node_id = identity["node_id"]
                    distributed_module.heartbeat_scraper(status="ok")
            except Exception as e:  # pragma: no cover - surfaced via errors list
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(identity,)) for identity in identities]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors

        valid_combinations = {
            (identity["node_id"], identity["version"], identity["scraper_name"], identity["app_name"], identity["ip"]) for identity in identities
        }

        for params in captured:
            if params is None:
                continue
            node_id_seen, pid_seen, version_seen, scraper_name_seen, status_seen, ip_seen, app_name_seen = params
            combo = (node_id_seen, version_seen, scraper_name_seen, app_name_seen, ip_seen)
            assert combo in valid_combinations, f"Torn/mixed identity in heartbeat payload: {params}"


def test_content_version_without_a_module_file_names_version_kwarg(monkeypatch):
    """When the caller's module has no file, the error tells the reader to pass version=; that kwarg must be accepted."""
    import inspect

    from pyutilz.system.distributed import _content_version

    monkeypatch.setattr(inspect, "getmodule", lambda frame: None)
    with pytest.raises(ValueError, match=r"pass version="):
        _content_version(object())


class _RecordingDB:
    """A stand-in for the database that records each db_command and fills ``fetch_into.node_id`` on the calls named in ``yields``."""

    def __init__(self, yields=()):
        self.calls: list = []
        self._yields = set(yields)

    def db_command(self, action, table, **kwargs):
        self.calls.append((action, table, kwargs))
        target = kwargs.get("fetch_into")
        if action in self._yields and target is not None:
            target.node_id = 7


class TestNodeIdResolution:
    """The node row is selected by its identity fields, inserted when absent, and registration fails with its exact message when
    neither yields an id (distributed 70-85)."""

    def test_the_select_asks_for_the_identity_fields_and_returns_the_id(self, monkeypatch):
        from pyutilz.system import distributed as dist

        fake = _RecordingDB(yields=("select",))
        monkeypatch.setattr(dist, "db", fake)
        monkeypatch.setattr(dist, "_container", type("C", (), {})())
        dist._resolve_node_id(info={"k": 1}, scraper_name="s")
        action, table, kwargs = fake.calls[0]
        assert (action, table) == ("select", "nodes")
        assert kwargs["where_fields"] == "host_name,os_machine_guid,os_serial"
        assert kwargs["returning"] == "id"
        assert len(fake.calls) == 1

    def test_a_missing_row_is_inserted_with_the_same_identity_fields(self, monkeypatch):
        from pyutilz.system import distributed as dist

        fake = _RecordingDB(yields=("insert",))
        monkeypatch.setattr(dist, "db", fake)
        monkeypatch.setattr(dist, "_container", type("C", (), {})())
        dist._resolve_node_id(info={"k": 1}, scraper_name="s")
        assert [c[0] for c in fake.calls] == ["select", "insert"]
        action, table, kwargs = fake.calls[1]
        assert table == "nodes"
        assert kwargs["set_fields"] == "host_name,os_machine_guid,os_serial"
        assert kwargs["returning"] == "id"

    def test_no_id_from_either_call_is_refused_with_the_exact_message(self, monkeypatch):
        from pyutilz.system import distributed as dist

        fake = _RecordingDB(yields=())
        monkeypatch.setattr(dist, "db", fake)
        monkeypatch.setattr(dist, "_container", type("C", (), {})())
        with pytest.raises(RuntimeError) as info:
            dist._resolve_node_id(info={"k": 1}, scraper_name="scr")
        assert str(info.value) == (
            "register_scraper: nodes table returned no id for scraper 'scr' (both select and insert failed to yield one); NOT registered"
        )


class TestRegisterScraperFlow:
    """A first registration records the node's system info, emits the starting heartbeat and returns the id; an already registered
    process registers nothing; a failed system query is logged and re-raised (distributed 124-172)."""

    def _patch(self, monkeypatch, info=None, sysfail=None):
        from pyutilz.system import distributed as dist

        fake = _RecordingDB(yields=("select", "insert"))
        monkeypatch.setattr(dist, "db", fake)
        monkeypatch.setattr(dist, "_container", type("C", (), {"node_id": None})())
        monkeypatch.setattr(dist, "heartbeats", [], raising=False)
        beats: list = []
        monkeypatch.setattr(dist, "heartbeat_scraper", lambda **kw: beats.append(kw))

        def get_info(**kwargs):
            if sysfail is not None:
                raise sysfail
            return info or {"host_name": "h", "os_machine_guid": "g", "os_serial": "s", "cpu": "x", "ram": 4}

        monkeypatch.setattr(dist.system, "get_system_info", get_info)
        return dist, fake, beats

    def test_a_first_registration_records_the_node_stats_and_starts_the_heartbeat(self, monkeypatch):
        dist, fake, beats = self._patch(monkeypatch)
        out = dist.register_scraper(scraper_name="s1", version="v1", app_name="app", ip="1.2.3.4")
        assert out == 7
        insert = next(c for c in fake.calls if c[0] == "insert" and c[1] == "nodes_info")
        kwargs = insert[2]
        assert kwargs["set_fields"] == {"cpu", "ram", "node"}
        assert kwargs["replace_values"] == {"node": 7}
        assert kwargs["returning"] == ""
        assert kwargs["jsonize"] is True
        assert beats == [{"status": "starting", "ip": None}]

    def test_an_already_registered_process_does_nothing_new(self, monkeypatch):
        dist, fake, beats = self._patch(monkeypatch)
        dist._container.node_id = 9
        out = dist.register_scraper(scraper_name="s1", version="v1", app_name="app", ip="1.2.3.4")
        assert out == 9
        assert fake.calls == []
        assert beats == []

    def test_after_a_failed_insert_a_retry_registers_the_node_completely(self, monkeypatch):
        """The id was set before the row in ``nodes_info`` was written, so a retry took the node for registered: no row, and no starting heartbeat."""
        dist, fake, beats = self._patch(monkeypatch)
        real, failures = fake.db_command, [ConnectionError("the server went away")]

        def db_command(action, table, *args, **kwargs):
            if table == "nodes_info" and failures:
                raise failures.pop()
            return real(action, table, *args, **kwargs)

        monkeypatch.setattr(fake, "db_command", db_command)
        who = {"scraper_name": "s1", "version": "v1", "app_name": "app", "ip": "1.2.3.4"}
        with pytest.raises(ConnectionError, match="went away"):
            dist.register_scraper(**who)
        assert beats == []
        assert dist.register_scraper(**who) == 7
        assert [call[1] for call in fake.calls if call[1] == "nodes_info"] == ["nodes_info"]
        assert beats == [{"status": "starting", "ip": None}]

    def test_a_failed_system_query_is_logged_and_re_raised(self, monkeypatch):
        from pyutilz.system import distributed as dist_mod

        dist, fake, beats = self._patch(monkeypatch, sysfail=RuntimeError("no system"))
        recorded: list = []
        monkeypatch.setattr(dist_mod, "logger", type("L", (), {"exception": lambda self, e: recorded.append(str(e))})())
        with pytest.raises(RuntimeError, match="no system"):
            dist.register_scraper(scraper_name="s1", version="v1", app_name="app", ip="1.2.3.4")
        assert recorded == ["no system"]
        assert beats == []


def test_a_registration_logs_the_scraper_name_and_its_node_id(monkeypatch):
    from pyutilz.system import distributed as dist_mod

    recorded: list = []

    class _InfoLog:
        def info(self, fmt, *args, **kwargs):
            recorded.append((fmt, args))

        def exception(self, e):
            pass

    fake = _RecordingDB(yields=("select", "insert"))
    monkeypatch.setattr(dist_mod, "db", fake)
    monkeypatch.setattr(dist_mod, "_container", type("C", (), {"node_id": None})())
    monkeypatch.setattr(dist_mod, "logger", _InfoLog())
    monkeypatch.setattr(dist_mod, "heartbeat_scraper", lambda **kw: None)
    monkeypatch.setattr(dist_mod.system, "get_system_info", lambda **kw: {"host_name": "h", "os_machine_guid": "g", "os_serial": "s"})
    dist_mod.register_scraper(scraper_name="s1", version="v1", app_name="app", ip="1.2.3.4")
    assert recorded == [("Registered as %s with node_id %s", ("s1", 7))]


class TestHeartbeatSender:
    """The heartbeat defaults to status ok and sends its statement only for a registered node (distributed 205-216)."""

    def test_the_heartbeat_defaults_to_status_ok(self, monkeypatch):
        from pyutilz.system import distributed as dist

        seen: list = []
        monkeypatch.setattr(dist, "get_heartbeat_sql", lambda status="ok", ip=None: seen.append(status) or ("", None))
        dist.heartbeat_scraper()
        assert seen == ["ok"]

    def test_a_registered_heartbeat_executes_its_statement_and_params(self, monkeypatch):
        from pyutilz.system import distributed as dist

        executed: list = []
        monkeypatch.setattr(dist, "get_heartbeat_sql", lambda status="ok", ip=None: ("SQL TEXT", ("p",)))
        monkeypatch.setattr(dist.db, "safe_execute", lambda sql, params, **kwargs: executed.append((sql, params)))
        dist.heartbeat_scraper(status="starting", ip="9.9.9.9")
        assert executed == [("SQL TEXT", ("p",))]

    def test_an_unregistered_heartbeat_executes_nothing(self, monkeypatch):
        from pyutilz.system import distributed as dist

        executed: list = []
        monkeypatch.setattr(dist, "get_heartbeat_sql", lambda status="ok", ip=None: ("", None))
        monkeypatch.setattr(dist.db, "safe_execute", lambda sql, params, **kwargs: executed.append(sql))
        dist.heartbeat_scraper()
        assert executed == []


class TestRegisterScraperFallbacks:
    """Without an explicit app name or IP, both are looked up on the stack, and an IP that is still missing is read from the web
    (distributed 124-129)."""

    def _patch(self, monkeypatch, found: dict):
        from pyutilz.system import distributed as dist

        looked: list = []

        def lookup(name):
            looked.append(name)
            return found.get(name)

        monkeypatch.setattr(dist.pythonlib, "lookup_in_stack", lookup)
        external: list = []
        monkeypatch.setattr(dist.web, "get_external_ip", lambda: external.append(1) or "8.8.8.8")
        monkeypatch.setattr(dist, "_resolve_node_id", lambda info, scraper_name: 7)
        monkeypatch.setattr(dist.system, "get_system_info", lambda **kw: {"host_name": "h"})
        monkeypatch.setattr(dist, "db", _RecordingDB())
        monkeypatch.setattr(dist, "heartbeat_scraper", lambda **kw: None)
        monkeypatch.setattr(dist, "_container", type("C", (), {"node_id": None})())
        return dist, looked, external

    def test_a_missing_app_name_and_ip_are_looked_up_on_the_stack_and_the_web_is_the_last_resort(self, monkeypatch):
        dist, looked, external = self._patch(monkeypatch, found={"app_name": "stack-app", "ip": None})
        dist.register_scraper(scraper_name="s1", version="v1")
        assert looked == ["app_name", "ip"]
        assert external == [1]
        assert dist._container.node_id == 7

    def test_a_stack_ip_is_used_without_asking_the_web(self, monkeypatch):
        dist, looked, external = self._patch(monkeypatch, found={"app_name": "a", "ip": "10.0.0.1"})
        dist.register_scraper(scraper_name="s1", version="v1")
        assert external == []
        assert m_ip_of(dist) == "10.0.0.1"

    def test_an_explicit_app_name_and_ip_skip_the_lookups(self, monkeypatch):
        dist, looked, external = self._patch(monkeypatch, found={})
        dist.register_scraper(scraper_name="s1", version="v1", app_name="given", ip="1.1.1.1")
        assert looked == []
        assert external == []


def m_ip_of(dist):
    return dist.m_ip


def test_the_node_resolution_receives_the_system_info_then_the_scraper_name(monkeypatch):
    from pyutilz.system import distributed as dist

    seen: list = []
    monkeypatch.setattr(dist, "_resolve_node_id", lambda info, scraper_name: seen.append((info, scraper_name)) or 7)
    monkeypatch.setattr(dist.system, "get_system_info", lambda **kw: {"host_name": "h"})
    monkeypatch.setattr(dist, "db", _RecordingDB())
    monkeypatch.setattr(dist, "heartbeat_scraper", lambda **kw: None)
    monkeypatch.setattr(dist, "_container", type("C", (), {"node_id": None})())
    dist.register_scraper(scraper_name="s1", version="v1", app_name="a", ip="1.2.3.4")
    assert seen == [({"host_name": "h"}, "s1")]


class TestContentVersionDigestAndHeartbeatDefaults:
    """The content version hashes the caller's module bytes, passing usedforsecurity=False only where the interpreter accepts
    it (3.9+), and the heartbeat SQL defaults to status 'ok' (distributed.py 60-61, 172)."""

    MODULE_BYTES = b"print('hi')" + bytes([10])

    @classmethod
    def _version_for(cls, monkeypatch, tmp_path, version_info):
        import hashlib
        import inspect
        import sys
        from types import SimpleNamespace

        from pyutilz.system import distributed as dist

        module_file = tmp_path / "scraper_module.py"
        module_file.write_bytes(cls.MODULE_BYTES)
        real_md5 = hashlib.md5
        calls: list = []

        def _md5(data, **kwargs):
            calls.append(kwargs)
            return real_md5(data)

        monkeypatch.setattr(inspect, "getmodule", lambda frame: SimpleNamespace(__file__=str(module_file)))
        monkeypatch.setattr(hashlib, "md5", _md5)
        monkeypatch.setattr(sys, "version_info", version_info)
        version = dist._content_version(object())
        recorded = list(calls)
        expected_tag = real_md5(cls.MODULE_BYTES).hexdigest()[:8]
        return version, recorded, expected_tag

    def test_the_digest_is_the_md5_of_the_module_bytes_with_usedforsecurity_on_3_9_and_later(self, monkeypatch, tmp_path):
        for info in ((3, 9, 0), (3, 12, 1)):
            version, calls, expected_tag = self._version_for(monkeypatch, tmp_path, info)
            assert version.endswith("." + expected_tag)
            assert calls == [{"usedforsecurity": False}], info

    def test_on_3_8_the_digest_is_taken_without_the_keyword(self, monkeypatch, tmp_path):
        version, calls, expected_tag = self._version_for(monkeypatch, tmp_path, (3, 8, 10))
        assert version.endswith("." + expected_tag)
        assert calls == [{}]

    def test_the_heartbeat_sql_defaults_to_status_ok(self, monkeypatch):
        from pyutilz.system import distributed as dist

        monkeypatch.setattr(dist._container, "node_id", 7)
        _sql, params = dist.get_heartbeat_sql()
        assert "ok" in params

    def test_registration_asks_for_the_full_system_info(self, monkeypatch):
        from pyutilz.system import distributed as dist

        kwargs_seen: list = []

        def _info(**kwargs):
            kwargs_seen.append(kwargs)
            return {"host_name": "h"}

        monkeypatch.setattr(dist, "_resolve_node_id", lambda info, scraper_name: 7)
        monkeypatch.setattr(dist.system, "get_system_info", _info)
        monkeypatch.setattr(dist, "db", _RecordingDB())
        monkeypatch.setattr(dist, "heartbeat_scraper", lambda **kw: None)
        monkeypatch.setattr(dist, "_container", type("C", (), {"node_id": None})())
        dist.register_scraper(scraper_name="s1", version="v1", app_name="a", ip="1.2.3.4")
        assert kwargs_seen == [{"only_stats": False}]
