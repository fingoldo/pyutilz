"""Behaviour of ``pyutilz.performance.kernel_tuning.host_routing``: the forms are registered under ``host_route_<name>``; ``choose`` answers from the measurement and falls back to the caller's rule when the
lookup fails or names no registered form; the salt follows the CPU layout and the BLAS thread pools; and the sweep over a tiny grid names one of the forms in every region. No test starts a background sweep."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from pyutilz.performance.kernel_tuning import host_routing as hr
from pyutilz.performance.kernel_tuning.registry import _REGISTRY


@pytest.fixture(autouse=True)
def _clear_registry():
    """Each test starts with an empty registry and leaves it empty."""
    _REGISTRY.clear()
    yield
    _REGISTRY.clear()


def _small(x):
    return float(np.sum(x))


def _big(x):
    return float(np.add.reduce(x))


def _route(**kw):
    """A route over two equivalent forms, the fallback rule 'big from 1000 elements'."""
    return hr.host_route(
        kw.pop("name", "t"),
        {"small": _small, "big": _big},
        {"n": [10, 100]},
        lambda dims: (np.arange(int(dims["n"]), dtype=np.float64),),
        lambda n: "big" if int(n) >= 1000 else "small",
        **kw,
    )


def test_the_forms_are_registered_under_the_route_name():
    route = _route()
    assert route.spec.kernel_name == "host_route_t" and route.spec.gpu_capable is False
    assert "host_route_t" in _REGISTRY and set(route.spec.variant_fns) == {_small, _big}


def test_one_form_or_an_unknown_reference_is_refused():
    with pytest.raises(ValueError, match="at least two"):
        hr.host_route("one", {"a": _small}, {"n": [1]}, lambda d: (np.zeros(1),), lambda n: "a")
    with pytest.raises(ValueError, match="reference"):
        _route(reference="nope")


def test_choose_returns_the_measured_form(monkeypatch):
    route = _route()
    monkeypatch.setattr(route.spec, "choose", lambda **d: "big")
    assert route.choose(n=5) == "big"


def test_an_answer_naming_no_registered_form_is_replaced_by_the_fallback(monkeypatch):
    route = _route()
    monkeypatch.setattr(route.spec, "choose", lambda **d: "mkl")
    assert route.choose(n=5) == "small" and route.choose(n=5000) == "big"


def test_a_failing_lookup_falls_back_and_warns_once_per_size(monkeypatch, caplog):
    route = _route()

    def boom(**d):
        raise RuntimeError("cache unreadable")

    monkeypatch.setattr(route.spec, "choose", boom)
    with caplog.at_level(logging.WARNING, logger=hr.logger.name):
        assert route.choose(n=5) == "small" and route.choose(n=5) == "small" and route.choose(n=5000) == "big"
    assert sum("lookup failed" in r.getMessage() for r in caplog.records) == 2  # one per distinct size


def test_the_fallback_reads_its_threshold_at_call_time(monkeypatch):
    limit = {"v": 1000}
    route = hr.host_route("late", {"small": _small, "big": _big}, {"n": [10]}, lambda d: (np.zeros(3),), lambda n: "big" if n >= limit["v"] else "small")
    monkeypatch.setattr(route.spec, "choose", lambda **d: "")
    assert route.choose(n=500) == "small"
    limit["v"] = 100
    assert route.choose(n=500) == "big"


def test_the_route_taken_is_logged_when_first_seen_and_when_it_changes(monkeypatch, caplog):
    route = _route()
    answers = iter(["small", "small", "big"])
    monkeypatch.setattr(route.spec, "choose", lambda **d: next(answers))
    with caplog.at_level(logging.DEBUG, logger=hr.logger.name):
        for _ in range(3):
            route.choose(n=7)
    assert sum("host_route t:" in r.getMessage() for r in caplog.records) == 2


def test_the_salt_follows_the_cpu_layout_and_the_blas_pools(monkeypatch):
    base = {"logical": 8, "physical": 4, "libraries": [("blas", "openblas", 4)]}
    monkeypatch.setattr(hr, "host_signature", lambda: dict(base))
    a = hr.signature_salt(1)
    assert a == hr.signature_salt(1) and a != hr.signature_salt(2)
    monkeypatch.setattr(hr, "host_signature", lambda: dict(base, physical=8))
    assert hr.signature_salt(1) != a
    monkeypatch.setattr(hr, "host_signature", lambda: dict(base))
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert hr.signature_salt(1) != a
    assert 0 <= a < 2**31


def test_the_host_signature_reports_the_cpu_counts():
    sig = hr.host_signature()
    assert sig["logical"] and set(sig) == {"logical", "physical", "libraries"}
    assert sig["physical"] is None or sig["physical"] <= sig["logical"]


def test_the_sweep_over_a_tiny_grid_names_one_of_the_forms_in_every_region(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    route = _route(repeats=2, prune_dominated=False)
    regions = route.spec.tuner()
    assert regions and all(r["backend_choice"] in {"small", "big"} for r in regions)


def test_choose_reads_the_stored_measurement_and_starts_no_sweep(monkeypatch):
    """With a current stored tuning ``choose`` answers from it; on a miss the fallback answers and no background sweep is dispatched."""
    from pyutilz.performance.kernel_tuning.cache import KernelTuningCache
    from pyutilz.performance.kernel_tuning.registry import _run_spec_tuning

    route = _route(repeats=2, prune_dominated=False)
    cache = KernelTuningCache(in_memory=True)
    monkeypatch.setattr(KernelTuningCache, "load_or_create", classmethod(lambda cls, *a, **k: cache))
    spawned = []
    monkeypatch.setattr(KernelTuningCache, "_spawn_async_sweep", lambda self, *a, **k: spawned.append(1))
    assert route.choose(n=5) == "small" and route.choose(n=5000) == "big"  # empty cache: the fallback rule
    _run_spec_tuning(cache, route.spec, code_version=route.spec.code_version(), device_id=None, force=False, hooks=None)
    stored = cache.lookup(route.spec.kernel_name, n=5)["backend_choice"]
    assert stored in {"small", "big"}
    route.spec._choice_cache.clear()
    assert route.choose(n=5) == stored
    assert spawned == []


def test_a_stale_stored_tuning_is_ignored(monkeypatch):
    """A stored tuning of other code (stale code version) leaves the decision to the fallback."""
    from pyutilz.performance.kernel_tuning.cache import KernelTuningCache
    from pyutilz.performance.kernel_tuning.registry import _run_spec_tuning

    route = _route(repeats=2, prune_dominated=False)
    cache = KernelTuningCache(in_memory=True)
    monkeypatch.setattr(KernelTuningCache, "load_or_create", classmethod(lambda cls, *a, **k: cache))
    _run_spec_tuning(cache, route.spec, code_version="some-older-code", device_id=None, force=False, hooks=None)
    assert route.choose(n=5) == "small" and route.choose(n=5000) == "big"


def test_the_pickled_state_has_no_lock_and_the_restored_route_has_a_fresh_one():
    """The lock and the log memo stay out of the state; ``__setstate__`` gives a working route back."""
    route = _route()
    state = route.__getstate__()
    assert "_lock" not in state and "_seen" not in state
    clone = hr.HostRoute.__new__(hr.HostRoute)
    clone.__setstate__(state)
    assert clone.name == route.name and clone._seen == {} and clone._lock.acquire(False)


def test_signature_libraries_match_threadpool_info_and_follow_a_pool_change():
    """The libraries of the signature are those ``threadpool_info`` reports, and a thread limit set after the controller was built is seen (the counts are read live)."""
    threadpoolctl = pytest.importorskip("threadpoolctl")

    def direct():
        """The library triples straight from ``threadpool_info``."""
        return sorted((str(i.get("user_api")), str(i.get("internal_api")), int(i.get("num_threads", 0))) for i in threadpoolctl.threadpool_info())

    assert hr.host_signature()["libraries"] == direct()
    if not direct():
        pytest.skip("no BLAS / OpenMP library loaded")
    with threadpoolctl.threadpool_limits(1):
        limited = hr.host_signature()["libraries"]
        assert limited == direct()
        assert {n for _, _, n in limited} == {1}
    assert hr.host_signature()["libraries"] == direct()


def test_the_controller_is_rebuilt_only_when_an_extension_module_was_imported(monkeypatch):
    """The same controller serves the calls while the count of extension modules stays, a new one is built when it changes."""
    pytest.importorskip("threadpoolctl")
    count = [hr._extension_module_count()]
    monkeypatch.setattr(hr, "_extension_module_count", lambda: count[0])
    monkeypatch.setattr(hr, "_CONTROLLER", [None, -1])
    first = hr._threadpool_controller()
    assert hr._threadpool_controller() is first
    count[0] += 1
    second = hr._threadpool_controller()
    assert second is not first and hr._threadpool_controller() is second
