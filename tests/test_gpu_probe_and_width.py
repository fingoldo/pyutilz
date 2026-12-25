"""A failed GPU probe is repeated, the current device stays selected, and block widths respect the limits."""

import sys
import types

import pytest

from pyutilz.system import gpu_dispatch as gd

CAPS = {"warp_size": 32, "max_threads_per_block": 1024, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32, "max_shared_mem_per_sm": 100_000}


@pytest.mark.parametrize("kwargs, width", [({"max_threads": 2048}, 1024), ({"max_threads": 16}, 16), ({"min_threads": 48}, 64)])
def test_the_width_respects_the_limits(kwargs, width):
    caps = CAPS if "min_threads" not in kwargs else {"warp_size": 32}
    assert gd.occupancy_aware_block_size(0, caps=caps, **kwargs)[0] == width


def test_the_current_device_is_asked_about_by_default(monkeypatch):
    asked = []
    monkeypatch.setattr(gd, "_current_device_id", lambda: 1)
    monkeypatch.setattr(gd, "_static_gpu_caps", lambda device_id: asked.append(device_id))
    gd.occupancy_aware_block_size(8)
    assert asked == [1]


def test_a_failed_probe_is_repeated(monkeypatch):
    answers = [None, {"COMPUTE_CAPABILITY_MAJOR": 8}]
    monkeypatch.setattr(gd, "is_cuda_available", lambda: True)
    monkeypatch.setattr(gd, "get_gpu_cuda_capabilities", lambda device_id=0, **kwargs: answers.pop(0))
    monkeypatch.setattr(gd, "get_gpuutil_gpu_info", lambda **kw: [])
    monkeypatch.setattr(gd, "query_cuda_device_attribute", lambda *a, **k: 0)
    gd._static_gpu_caps.cache_clear()
    try:
        assert gd.gpu_capability_summary() is None
        assert gd.gpu_capability_summary()["cc_major"] == 8
    finally:
        gd._static_gpu_caps.cache_clear()


def test_the_selected_device_is_restored(monkeypatch):
    current = [1]
    cuda = types.ModuleType("numba.cuda")
    cuda.get_current_device = lambda: types.SimpleNamespace(id=current[0])
    cuda.select_device = lambda i: current.__setitem__(0, i)
    driver = types.SimpleNamespace(USE_NV_BINDING=True, driver=types.SimpleNamespace(cuDeviceGetAttribute=lambda code, dev: 7))
    cudadrv = types.ModuleType("numba.cuda.cudadrv")
    cudadrv.driver = driver
    numba = types.ModuleType("numba")
    numba.cuda = cuda
    for name, module in (("numba", numba), ("numba.cuda", cuda), ("numba.cuda.cudadrv", cudadrv), ("numba.cuda.cudadrv.driver", driver)):
        monkeypatch.setitem(sys.modules, name, module)
    assert gd.query_cuda_device_attribute(1, device_id=0) == 7
    assert current == [1]
