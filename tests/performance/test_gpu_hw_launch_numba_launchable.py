"""numba_launchable_with_shared: the kernel a numba launch with a given dynamic shared-memory size should use, compiled and opted in above the default limit."""

from __future__ import annotations

import logging

from pyutilz.performance import gpu_hw_launch as hw

_AMPERE = {"shared_per_block": 49152, "shared_per_block_optin": 101376}


class _Spec:
    """A specialized dispatcher stand-in: what ``specialize`` returns."""

    overloads: dict = {}


class _Dispatcher:
    """A ``@cuda.jit`` dispatcher stand-in that records the arguments it was specialized for."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.specialized_for: list = []
        self.spec = _Spec()

    def specialize(self, *args):
        """Record ``args``; raise when built to fail."""
        if self.fail:
            raise RuntimeError("no compiler")
        self.specialized_for.append(args)
        return self.spec


def test_within_the_default_limit_the_dispatcher_itself_launches(monkeypatch):
    """Up to the non-opt-in limit nothing is compiled ahead: the dispatcher compiles on its first launch as before."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    d = _Dispatcher()
    assert hw.numba_launchable_with_shared(d, (1, 2), 49152) is d
    assert d.specialized_for == []


def test_above_the_default_limit_the_specialization_is_opted_in(monkeypatch):
    """Past 48 KB the kernel is specialized for the arguments' types and that specialization's cap is raised to the request."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    raised = []
    monkeypatch.setattr(hw, "numba_opt_in_dynamic_shared", lambda disp, dyn: raised.append((disp, dyn)) or True)
    d = _Dispatcher()
    assert hw.numba_launchable_with_shared(d, (1, 2), 80000) is d.spec
    assert d.specialized_for == [(1, 2)] and raised == [(d.spec, 80000)]


def test_a_refused_opt_in_declines(monkeypatch):
    """When the driver refuses the larger cap there is no kernel to launch: the caller takes its other route."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    monkeypatch.setattr(hw, "numba_opt_in_dynamic_shared", lambda disp, dyn: False)
    assert hw.numba_launchable_with_shared(_Dispatcher(), (1,), 80000) is None


def test_past_the_opt_in_limit_or_without_a_device_declines(monkeypatch):
    """A request over the device's opt-in limit, or no device information at all, gives ``None`` without compiling anything."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    d = _Dispatcher()
    assert hw.numba_launchable_with_shared(d, (1,), 101377) is None
    monkeypatch.setattr(hw, "device_props", lambda: {})
    assert hw.numba_launchable_with_shared(d, (1,), 16) is None
    assert d.specialized_for == []


def test_a_failed_specialization_declines_and_warns(monkeypatch, caplog):
    """A compile error while specializing is logged at warning and declines the launch."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    with caplog.at_level(logging.WARNING, logger=hw.logger.name):
        assert hw.numba_launchable_with_shared(_Dispatcher(fail=True), (1,), 80000) is None
    assert any("specializing a numba kernel" in r.getMessage() for r in caplog.records)
