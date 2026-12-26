"""Behaviour of ``pyutilz.performance.kernel_tuning.cache.cache_class``: ``register_default_cache`` loads a project's default
tuning file into the shared default layer and degrades to no defaults for a missing or corrupt file, and
``_region_constraints_match`` applies each ``max``/``min``/``eq`` bound only to the axes the caller supplied, with a NaN
dimension failing a bound rather than passing it. The facade's default slot is restored after every test."""

from __future__ import annotations

import math
import os
import threading

import pytest

from pyutilz.core import jsonlib
from pyutilz.performance.kernel_tuning import cache as ktc
from pyutilz.performance.kernel_tuning import benchmark
from pyutilz.performance.kernel_tuning.cache import cache_base, cache_class, cache_tuning
from pyutilz.performance.kernel_tuning.cache._common import _facade


@pytest.fixture
def facade(monkeypatch):
    fac = _facade()
    monkeypatch.setattr(fac, "_DEFAULT_CACHE", None, raising=False)
    return fac


class TestRegisterDefaultCache:
    def test_a_valid_file_registers_its_kernels_as_the_default_layer(self, tmp_path, facade):
        path = tmp_path / "defaults.json"
        path.write_text(jsonlib.dumps({"schema_version": 4, "kernels": {"matmul": {"tuned_utc": "2026-01-01", "regions": []}}}), encoding="utf-8")
        assert cache_class.register_default_cache(str(path)) is True
        assert isinstance(facade._DEFAULT_CACHE, ktc.KernelTuningCache)
        assert "matmul" in facade._DEFAULT_CACHE._loaded["kernels"]

    def test_a_missing_file_registers_nothing_and_says_so(self, tmp_path, facade):
        assert cache_class.register_default_cache(str(tmp_path / "absent.json")) is False
        assert facade._DEFAULT_CACHE is None

    def test_a_corrupt_file_registers_nothing_without_raising(self, tmp_path, facade):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        assert cache_class.register_default_cache(str(path)) is False
        assert facade._DEFAULT_CACHE is None

    def test_a_file_without_a_schema_version_takes_the_current_one(self, tmp_path, facade):
        path = tmp_path / "defaults.json"
        path.write_text(jsonlib.dumps({"kernels": {}}), encoding="utf-8")
        assert cache_class.register_default_cache(str(path)) is True
        assert facade._DEFAULT_CACHE._loaded["schema_version"] == ktc.SCHEMA_VERSION


class TestRegionConstraints:
    def test_a_max_bound_is_inclusive(self):
        assert cache_class._region_constraints_match({"n": 8}, (("n", cache_class._OP_MAX, 8),)) is True
        assert cache_class._region_constraints_match({"n": 9}, (("n", cache_class._OP_MAX, 8),)) is False

    def test_a_min_bound_is_inclusive(self):
        assert cache_class._region_constraints_match({"n": 8}, (("n", cache_class._OP_MIN, 8),)) is True
        assert cache_class._region_constraints_match({"n": 7}, (("n", cache_class._OP_MIN, 8),)) is False

    def test_an_axis_the_caller_did_not_supply_is_unconstrained(self):
        assert cache_class._region_constraints_match({}, (("n", cache_class._OP_MAX, 1),)) is True

    def test_a_nan_dimension_fails_a_max_bound(self):
        assert cache_class._region_constraints_match({"n": math.nan}, (("n", cache_class._OP_MAX, 8),)) is False

    def test_every_constraint_must_hold(self):
        constraints = (("n", cache_class._OP_MAX, 8), ("m", cache_class._OP_MIN, 4))
        assert cache_class._region_constraints_match({"n": 8, "m": 3}, constraints) is False
        assert cache_class._region_constraints_match({"n": 8, "m": 4}, constraints) is True

    def test_an_equality_bound_compares_the_value(self):
        assert cache_class._region_constraints_match({"kind": "gpu"}, (("kind", cache_class._OP_EQ, "gpu"),)) is True
        assert cache_class._region_constraints_match({"kind": "cpu"}, (("kind", cache_class._OP_EQ, "gpu"),)) is False


class TestLocksAfterFork:
    """A lock that another thread held at the moment of a fork stays locked in the child for good, so the child's first lookup or sweep hung."""

    @pytest.fixture
    def module_locks(self, monkeypatch):
        """Every module-wide lock of the tuning cache as (module, name); the old ones come back after the test."""
        names = [(cache_base, "_tuned_guard_lock"), (cache_class, "_tuned_guard_lock"), (cache_tuning, "_tuned_guard_lock")]
        names += [(_facade(), "_DEFAULT_INSTANCE_LOCK"), (benchmark, "_HW_BUSY_LOCK")]
        for module, name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
        return names

    def test_the_child_gets_locks_that_nobody_holds(self, tmp_path, module_locks):
        cache = ktc.KernelTuningCache(path=str(tmp_path / "h"))
        old = [cache._lock, cache._remote_lock, *{id(lock): lock for lock in (getattr(module, name) for module, name in module_locks)}.values()]
        ready, done = threading.Event(), threading.Event()

        def hold() -> None:
            for lock in old:
                lock.acquire()
            ready.set()
            done.wait(60)
            for lock in old:
                lock.release()

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            assert ready.wait(60)
            assert not cache._lock.acquire(blocking=False)
            cache_class._new_locks_in_child()
            for lock in [cache._lock, cache._remote_lock, *(getattr(module, name) for module, name in module_locks)]:
                assert lock.acquire(blocking=False)
                lock.release()
        finally:
            done.set()
            holder.join()
        assert cache_base._tuned_guard_lock is cache_class._tuned_guard_lock is cache_tuning._tuned_guard_lock

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
    def test_a_forked_child_answers_while_a_thread_of_the_parent_holds_the_lock(self, tmp_path):
        import multiprocessing

        cache = ktc.KernelTuningCache(path=str(tmp_path / "h"))
        cache.update("k", axes=["n"], regions=[{"n_max": None, "variant": "v"}])
        cache._loaded = None  # the child has to load, which takes the lock
        ready, done = threading.Event(), threading.Event()

        def hold() -> None:
            with cache._lock:
                ready.set()
                done.wait(120)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            assert ready.wait(60)
            context = multiprocessing.get_context("fork")
            answers = context.SimpleQueue()
            child = context.Process(target=lambda: answers.put(cache.lookup("k", n=1)))
            child.start()
            child.join(60)
            hung = child.is_alive()
            if hung:
                child.kill()
                child.join()
            assert not hung, "the child waits for a lock that nobody will release"
            assert answers.get() == {"variant": "v"}
        finally:
            done.set()
            holder.join()
