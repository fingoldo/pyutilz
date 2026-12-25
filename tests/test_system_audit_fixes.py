"""Regression tests for the 2026-09-02 core/dev/system domain audit -- system/ findings."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from pyutilz.system.config import TomlLiveConfig
from pyutilz.system.hardware_monitor import UtilizationMonitor
from pyutilz.system.parallel import (
    applyfunc_parallel,
    mem_map_array,
    split_list_into_chunks_indices,
    split_list_into_nchunks_indices,
)
from pyutilz.system.resilience import CircuitBreaker, CircuitOpenError, DeadLetterQueue
from pyutilz.system.single_flight_cache import SingleFlightCache
from tests.probe_support import FakePrograms

# -------------------- F07: CircuitBreaker consecutive-failure semantics ------


def test_circuit_stays_closed_under_alternating_failures():
    """Never two failures in a row must never trip a breaker documented as consecutive-based."""
    cb = CircuitBreaker("t", failure_threshold=5, half_open_max_calls=10)
    state = {"i": 0}

    @cb.protect
    def flaky():
        state["i"] += 1
        if state["i"] % 2:
            raise RuntimeError("transient")
        return "ok"

    for _ in range(40):
        try:
            flaky()
        except RuntimeError:
            pass
    assert cb.state.is_open is False
    assert cb.state.failure_count <= 1


def test_circuit_opens_on_genuinely_consecutive_failures():
    cb = CircuitBreaker("t2", failure_threshold=3)

    @cb.protect
    def always_bad():
        raise RuntimeError("down")

    for _ in range(3):
        with pytest.raises(RuntimeError):
            always_bad()
    assert cb.state.is_open is True
    with pytest.raises(CircuitOpenError):
        always_bad()


# -------------------- F24: DeadLetterQueue bound --------------------


def test_dead_letter_queue_rejects_a_non_positive_bound():
    with pytest.raises(ValueError):
        DeadLetterQueue(max_size=0)
    with pytest.raises(ValueError):
        DeadLetterQueue(max_size=-2)


def test_dead_letter_queue_honours_its_bound():
    q = DeadLetterQueue(max_size=2)
    for i in range(5):
        q.add("op", {"i": i}, RuntimeError("x"))
    assert q.size() == 2


# -------------------- F14/F23/F22: parallel splitting boundaries -------------


def test_split_list_into_nchunks_indices_more_chunks_than_items():
    """No empty bands: every yielded band must be non-degenerate."""
    bands = list(split_list_into_nchunks_indices([1, 2, 3], 5))
    assert bands == [(0, 1), (1, 2), (2, 3)]


def test_split_list_into_nchunks_indices_rejects_zero():
    with pytest.raises(ValueError):
        list(split_list_into_nchunks_indices([1, 2, 3], 0))


def test_split_list_into_nchunks_indices_even_partition_unchanged():
    assert list(split_list_into_nchunks_indices(list(range(10)), 3)) == [(0, 3), (3, 6), (6, 10)]


def test_split_list_into_chunks_indices_rejects_non_positive_chunk_size():
    """Matches the value-returning sibling, which now RAISES for chunk_size < 1.

    Clamping 0 to 1 kept a caller error invisible, and it did not extend to a negative size, which
    made both chunkers yield nothing at all (2026-09-03 audit, F107). Both raise now."""
    import pytest

    for bad in (0, -3):
        with pytest.raises(ValueError, match="chunk_size must be >= 1"):
            list(split_list_into_chunks_indices([1, 2, 3], bad))


def test_applyfunc_parallel_on_an_empty_iterable():
    assert applyfunc_parallel([], lambda x: x, return_dataframe=False) == []
    assert applyfunc_parallel([], lambda x: x, return_dataframe=True).empty


# -------------------- F13: mem_map_array temp-dir reuse --------------------


def test_mem_map_array_reuses_one_temp_directory():
    from pyutilz.system import parallel

    arr = np.arange(16, dtype=np.float32)
    before = len(parallel._TEMP_DIRS)
    for _ in range(3):
        mem_map_array(arr, "reuse_probe")
    assert len(parallel._TEMP_DIRS) - before <= 1


# -------------------- F11/F18/F19: TomlLiveConfig --------------------


def _write(p, text):
    p.write_text(text, encoding="utf-8")


def test_config_survives_an_unreadable_file(tmp_path, monkeypatch):
    """PermissionError during an editor's save window must not crash the pipeline."""
    p = tmp_path / "cfg.toml"
    _write(p, "[limits]\nmax_retries = 3\n")
    cfg = TomlLiveConfig(p, check_interval=0.0)
    assert cfg.get("limits", "max_retries") == 3

    def boom(self):
        raise PermissionError(32, "sharing violation")

    monkeypatch.setattr(Path, "read_bytes", boom)
    later = time.time() + 10
    os.utime(p, (later, later))
    assert cfg.get("limits", "max_retries") == 3  # previous value kept, no raise


def test_config_warns_when_truncating_a_float_to_int(tmp_path, caplog):
    p = tmp_path / "cfg.toml"
    _write(p, "[http]\ntimeout_sec = 0.5\n")
    cfg = TomlLiveConfig(p, check_interval=0.0)
    with caplog.at_level("WARNING"):
        assert cfg.get("http", "timeout_sec") == 0
    assert any("truncated to int" in r.getMessage() for r in caplog.records)
    assert cfg.get("http", "timeout_sec", type_=float) == 0.5


def test_get_section_returns_a_copy_and_never_mutates_defaults(tmp_path):
    p = tmp_path / "cfg.toml"
    _write(p, "[db]\nhost = 'a'\n")
    defaults = {"limits": {"max_workers": 4}}
    cfg = TomlLiveConfig(p, defaults=defaults, check_interval=0.0)

    sect = cfg.get_section("limits")
    sect["max_workers"] = 32
    assert defaults["limits"]["max_workers"] == 4
    assert cfg.get_section("limits")["max_workers"] == 4

    live = cfg.get_section("db")
    live["host"] = "override"
    assert cfg.get_section("db")["host"] == "a"


def test_data_property_returns_a_copy(tmp_path):
    p = tmp_path / "cfg.toml"
    _write(p, "[db]\nhost = 'a'\n")
    cfg = TomlLiveConfig(p, check_interval=0.0)
    d = cfg.data
    d["injected"] = 1
    assert "injected" not in cfg.data


def test_empty_section_in_file_is_honoured_over_defaults(tmp_path):
    p = tmp_path / "cfg.toml"
    _write(p, "[db]\n")
    cfg = TomlLiveConfig(p, defaults={"db": {"host": "fallback"}}, check_interval=0.0)
    assert cfg.get_section("db") == {}


# -------------------- F05/F20: UtilizationMonitor lifecycle --------------------


def test_monitor_survives_a_failing_sample(monkeypatch):
    """The sampling thread must survive one raising sample and keep going.

    The stub replaces ``_collect_sample`` OUTRIGHT rather than delegating to the real one after the
    first call: the real sampler reaches psutil and nvidia-smi, and on a GPU-less CI runner it can
    raise on every call, so ``n_sampling_errors`` counted whatever number of intervals happened to
    elapse (32, 41, 54 on different legs) instead of the one injected failure. Waiting on an Event
    for the second call, rather than sleeping a wall-clock 1.5s, also removes the timing race.
    """
    m = UtilizationMonitor(sleep_interval_seconds=0.001)
    calls = {"n": 0}
    second_call_seen = threading.Event()

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("bad nvidia-smi field")
        m.n_samples += 1
        second_call_seen.set()

    monkeypatch.setattr(m, "_collect_sample", flaky)
    m.start()
    assert second_call_seen.wait(30), "the sampling thread died on the failing sample"
    m.stop(timeout=10)
    assert calls["n"] >= 2, calls  # the thread survived the failing sample
    assert m.n_sampling_errors == 1
    assert m.get_average_utilization()["n_sampling_errors"] == 1


def _wait_for_samples(monitor: UtilizationMonitor, minimum: int = 1, timeout: float = 30.0) -> bool:
    """Wait until the monitor's sampling thread has taken ``minimum`` samples, or give up.

    A fixed ``time.sleep`` here would make the assertion that follows a statement about the runner's
    speed rather than about the monitor: whether enough samples landed in the interval is set by how
    much of it the sampling thread was actually scheduled for. Polling returns as soon as the thread
    has done its job, and the generous ceiling is a diagnostic bound, not a measurement.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if monitor.n_samples >= minimum:
            return True
        threading.Event().wait(0.01)
    return monitor.n_samples >= minimum


def test_a_gpuless_host_still_collects_samples(monkeypatch):
    """A missing nvidia-smi is an absence, not a per-sample failure.

    The hardened `_resolve_binary` raised a plain OSError, which slipped past the
    `except FileNotFoundError` every probe was written against: GPU-less hosts - most CI
    runners among them - went from a clean None to an exception on every single sample, so
    the monitor recorded nothing at all while stop() still returned cleanly.
    """
    from pyutilz.system import hardware_monitor
    from pyutilz.system.system import probing

    FakePrograms(monkeypatch)
    assert probing.get_nvidia_smi_info(include_stats=True) is None

    m = UtilizationMonitor(sleep_interval_seconds=0.01)
    monkeypatch.setattr(hardware_monitor, "get_nvidia_smi_info", probing.get_nvidia_smi_info)
    with m:
        assert _wait_for_samples(m), "a GPU-less host collected no samples"
    assert m.n_sampling_errors == 0


def test_monitor_is_restartable_as_a_context_manager():
    m = UtilizationMonitor(sleep_interval_seconds=0.01)
    with m:
        assert _wait_for_samples(m), "the first run took no samples"
    with m:  # must not raise "threads can only be started once"
        assert _wait_for_samples(m, minimum=m.n_samples + 1), "the restarted monitor took no further samples"
    assert m.get_average_utilization()["n_samples"] > 0


def test_monitor_samples_immediately_for_a_short_run():
    """The first sample used to land only one full interval after start()."""
    m = UtilizationMonitor(sleep_interval_seconds=30)
    m.start()
    took_a_sample = _wait_for_samples(m)
    m.stop(timeout=10)
    assert took_a_sample, "no sample landed well inside the 30s interval - start() is not sampling immediately"
    assert m.get_average_utilization()["n_samples"] >= 1


# -------------------- F16/F17: SingleFlightCache --------------------


def test_single_flight_cache_works_on_a_non_main_thread_event_loop():
    """One event loop on a dedicated worker thread satisfies the documented contract."""
    sfc = SingleFlightCache()
    cache = {}
    result = {}

    async def main():
        async def fetch():
            return 42

        result["v"] = await sfc.get_or_fetch(cache, "k", fetch)

    t = threading.Thread(target=lambda: asyncio.run(main()))
    t.start()
    t.join()
    assert result["v"] == 42


def test_single_flight_cache_rejects_a_second_event_loop():
    sfc = SingleFlightCache()

    async def use():
        async def fetch():
            return 1

        return await sfc.get_or_fetch({}, "k", fetch)

    first = asyncio.new_event_loop()  # still open: a closed one is taken over
    try:
        first.run_until_complete(use())
        with pytest.raises(RuntimeError):
            asyncio.run(use())
    finally:
        first.close()


class _ExpireBetweenLookups(dict):
    """Reports a key as present, then raises KeyError on the very next __getitem__."""

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        raise KeyError(key)


def test_single_flight_cache_uses_one_lookup_per_probe():
    """A TTL boundary between `in` and `[]` must not surface as KeyError."""
    sfc = SingleFlightCache()
    cache = _ExpireBetweenLookups()

    async def main():
        async def fetch():
            return "fresh"

        return await sfc.get_or_fetch(cache, "k", fetch)

    assert asyncio.run(main()) == "fresh"


# -------------------- F15: register_scraper failed node insert --------------------


def test_register_scraper_raises_when_the_nodes_table_yields_no_id(monkeypatch):
    """Returning None left the caller with an unregistered, never-heartbeating scraper."""
    import pyutilz.system.distributed as distributed_module

    with distributed_module._identity_lock:
        distributed_module._container.node_id = None

    monkeypatch.setattr(distributed_module.system, "get_system_info", lambda **kwargs: {"host_name": "h"})
    monkeypatch.setattr(distributed_module.db, "db_command", lambda *a, **kw: None)
    monkeypatch.setattr(distributed_module.web, "get_external_ip", lambda *a, **kw: "1.2.3.4")

    with pytest.raises(RuntimeError, match="NOT registered"):
        distributed_module.register_scraper("worker-3", version="1.0", app_name="app", ip="1.2.3.4")


# -------------------- F36/F37: prefect scheduling helpers --------------------


@pytest.fixture
def prefect_helpers():
    """Yield ``pyutilz.system.scheduling.prefect``, stubbing the optional `prefect` client package
    if it is absent, and removing every module this fixture installed on teardown.

    Neither helper under test touches the client, so a stub keeps these behavioural checks running
    on hosts without the (heavy) prefect install instead of silently skipping.

    Teardown matters: a bare ``sys.modules["prefect"] = ...`` write with no removal stays visible
    to every test that runs after this file IN THE SAME PROCESS, so an attribute-less package looks
    INSTALLED to any later ``find_spec("prefect")`` capability probe -- order-dependently, since
    test order is randomised here. The helper module built against that stub is torn down the same
    way, restoring both its ``sys.modules`` entry and the parent package's attribute so the two
    import routes (``import pkg.sub`` / ``from pkg import sub``) cannot disagree afterwards.
    """
    import sys
    import types

    import pyutilz.system.scheduling as scheduling_pkg

    helper_name = "pyutilz.system.scheduling.prefect"
    installed_stub = False
    helper_was_imported = helper_name in sys.modules
    saved = {name: mod for name, mod in sys.modules.items() if name in ("prefect", helper_name)}

    if "prefect" not in sys.modules:
        try:
            import prefect  # noqa: F401
        except ImportError:
            sys.modules["prefect"] = types.ModuleType("prefect")
            installed_stub = True
    try:
        from pyutilz.system.scheduling import prefect as prefect_module

        yield prefect_module
    finally:
        if installed_stub:
            sys.modules.pop("prefect", None)
            if not helper_was_imported:
                # Built against the stub, so it must not outlive it by either import route.
                sys.modules.pop(helper_name, None)
                if getattr(scheduling_pkg, "prefect", None) is not None:
                    delattr(scheduling_pkg, "prefect")
        sys.modules.update(saved)


def test_get_running_flows_applies_both_label_filters(prefect_helpers, monkeypatch):
    flows = [
        {"id": "f1", "flow_runs": [{"id": "r1", "labels": ["gpu", "dev"]}]},
        {"id": "f2", "flow_runs": [{"id": "r2", "labels": ["gpu", "ml", "production"]}]},
    ]
    monkeypatch.setattr(prefect_helpers, "get_flows_and_runs", lambda status=None, **kw: flows)
    got = prefect_helpers.get_running_flows(anyof_labels={"gpu"}, allof_labels={"ml", "production"})
    assert [f["id"] for f in got] == ["f2"]


def test_wait_for_absense_of_tasks_sleeps_at_most_max_retries_times(prefect_helpers, monkeypatch):
    """Guards the documented ceiling: max_retries sleeps, one final check after the last one."""
    sleeps = []
    monkeypatch.setattr(prefect_helpers, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(prefect_helpers, "get_running_flows", lambda **kw: [{"id": "f"}])
    assert prefect_helpers.wait_for_absense_of_tasks(max_retries=3, sleep_seconds=1) is False
    assert sleeps == [1, 1, 1]


def test_get_schema_returns_empty_dict_when_no_client_is_connected(prefect_helpers, monkeypatch):
    """No connected client is an expected state (connect() sets `client` to None without a key), so
    the schema getter degrades to `{}` instead of dereferencing None."""
    prefect_helpers = prefect_helpers
    monkeypatch.setattr(prefect_helpers, "client", None)
    assert prefect_helpers.get_schema() == {}


def test_get_schema_delegates_to_graphql_when_a_client_is_connected(prefect_helpers, monkeypatch):
    prefect_helpers = prefect_helpers
    from pyutilz.web import graphql

    monkeypatch.setattr(prefect_helpers, "client", object())
    monkeypatch.setattr(graphql, "query_schema", lambda: {"__schema": {"types": []}})
    assert prefect_helpers.get_schema() == {"__schema": {"types": []}}


def test_lossy_int_cast_warning_names_type_float_fix(tmp_path, caplog):
    """The truncation warning tells the reader to pass type_=float; that call must keep the precision."""
    p = tmp_path / "cfg.toml"
    p.write_text("[http]\ntimeout_sec = 0.5\n", encoding="utf-8")
    cfg = TomlLiveConfig(p, check_interval=0.0)
    with caplog.at_level("WARNING"):
        cfg.get("http", "timeout_sec")
    assert any("pass type_=float to keep precision" in r.getMessage() for r in caplog.records)
    assert cfg.get("http", "timeout_sec", type_=float) == 0.5
