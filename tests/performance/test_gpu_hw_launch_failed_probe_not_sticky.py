"""A device-property probe that could not read any device (cupy without CUDA, a stand-in module, a driver hiccup) must not blank the limits for the rest of the process:
the first readable device queries again, while no readable device keeps the empty answer without re-probing."""

from __future__ import annotations

import pytest

from pyutilz.performance import gpu_hw_launch as hw


@pytest.fixture(autouse=True)
def _clean_cache(monkeypatch):
    """Start every test from an empty property cache."""
    monkeypatch.setattr(hw, "_DEV_PROPS", None)
    monkeypatch.setattr(hw, "_DEV_PROPS_ID", None)


def test_a_readable_device_replaces_the_failed_probe(monkeypatch):
    """No device id at the first call caches an empty answer; once device 0 is readable the next call probes again and serves its limits."""
    calls = []
    real = {"sm_count": 6, "shared_per_block": 49152, "shared_per_block_optin": 49152}

    def fake_uncached():
        calls.append(1)
        dev = hw._cupy_device_id()
        props = {} if dev is None else dict(real)
        hw._DEV_PROPS, hw._DEV_PROPS_ID = props, (hw._NO_DEVICE_ID if dev is None else dev)
        return props

    monkeypatch.setattr(hw, "_device_props_uncached", fake_uncached)
    monkeypatch.setattr(hw, "_cupy_device_id", lambda: None)
    assert hw.device_props() == {}
    assert hw.device_props() == {}
    assert len(calls) == 1  # no readable device: the empty answer is served from the cache
    assert hw.shared_bytes_per_block() == 0

    monkeypatch.setattr(hw, "_cupy_device_id", lambda: 0)
    assert hw.device_props() == real
    assert len(calls) == 2
    assert hw.shared_bytes_per_block() == 49152


def test_a_known_device_whose_probe_failed_is_not_re_probed_every_call(monkeypatch):
    """A probe that read device 0 but then failed caches the empty answer for device 0, so it is not repeated (with its warning) on every call."""
    calls = []

    def fake_uncached():
        calls.append(1)
        hw._DEV_PROPS, hw._DEV_PROPS_ID = {}, 0
        return {}

    monkeypatch.setattr(hw, "_device_props_uncached", fake_uncached)
    monkeypatch.setattr(hw, "_cupy_device_id", lambda: 0)
    assert hw.device_props() == {}
    assert hw.device_props() == {}
    assert len(calls) == 1


def test_the_real_probe_under_a_cupy_stand_in_records_no_device(monkeypatch):
    """The real probe under a cupy module with no ``cuda`` attribute caches an empty answer marked as "no device", which a readable device later overrides."""
    import sys
    import types

    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))
    assert hw.device_props() == {}
    assert hw._DEV_PROPS_ID == hw._NO_DEVICE_ID
    assert not hw._cached_props_serve(0)
    assert hw._cached_props_serve(None)
