"""A failed property read, the width limit, the log memo and the stale sweep marker."""

import sys
import types

from pyutilz.performance import gpu_hw_launch as hw
from pyutilz.performance.kernel_tuning import host_routing

ATTRS = dict.fromkeys(
    ["MultiProcessorCount", "MaxThreadsPerBlock", "MaxThreadsPerMultiProcessor", "MaxBlocksPerMultiprocessor", "WarpSize", "MaxSharedMemoryPerBlock", "MaxRegistersPerBlock"], 64
)


def test_a_failed_property_read_is_repeated(monkeypatch):
    answers = [{}, ATTRS]
    cupy = types.ModuleType("cupy")
    cupy.cuda = types.SimpleNamespace(Device=lambda *a: types.SimpleNamespace(id=0, attributes=answers.pop(0) if answers else ATTRS), runtime=None)
    monkeypatch.setattr(hw, "_cupy_device_id", lambda: 0)
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(hw, "_DEV_PROPS", None)
    monkeypatch.setattr(hw, "_PROPS_BY_ID", {})
    assert hw.device_props() == {}
    assert hw.device_props()["warp"] == 64


def test_the_default_width_fits_max_width():
    assert hw._within(256, 16, False) == 16
    assert hw._within(256, 100, True) == 64
    assert hw._within(128, None, True) == 128


def test_the_log_memo_is_bounded():
    route = host_routing.HostRoute("r", None, lambda **kw: "a", ["a"])
    for size in range(2000):
        route._remember((size,), "a")
    assert len(route._seen) <= 1024
