"""numba_opt_in_dynamic_shared: a numba CUDA kernel gets the opt-in dynamic shared memory a cupy kernel gets, through the driver attribute numba does not expose."""

from __future__ import annotations

import pytest

from pyutilz.performance import gpu_hw_launch as hw


class _Attrs:
    shared = 1024


class _Func:
    """A numba CtypesFunction stand-in."""

    attrs = _Attrs()
    handle = 1234


class _Lib:
    def get_cufunc(self):
        return _Func()


class _Kernel:
    _codelibrary = _Lib()


class _Dispatcher:
    def __init__(self, n):
        self.overloads = {i: _Kernel() for i in range(n)}


_AMPERE = {"shared_per_block": 49152, "shared_per_block_optin": 101376}


def test_each_compiled_overload_is_raised(monkeypatch):
    """Above the static 48 KB each overload's cap is set to the request; the static shared memory counts against the opt-in limit."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    sets = []
    monkeypatch.setattr(hw._NumbaCufunc, "max_dynamic_shared_size_bytes", property(lambda self: 49152, lambda self, v: sets.append((self._handle, v))))
    assert hw.numba_opt_in_dynamic_shared(_Dispatcher(2), 80000)
    assert sets == [(1234, 80000), (1234, 80000)]
    assert not hw.numba_opt_in_dynamic_shared(_Dispatcher(1), 101376)  # plus 1 KB static: past the opt-in limit


def test_no_overload_yet_admits_only_the_default(monkeypatch):
    """Nothing compiled: a request within the 48 KB default is fine, a larger one is declined (there is no function to raise)."""
    monkeypatch.setattr(hw, "device_props", lambda: _AMPERE)
    assert hw.numba_opt_in_dynamic_shared(_Dispatcher(0), 40000)
    assert not hw.numba_opt_in_dynamic_shared(_Dispatcher(0), 60000)


def test_no_device_information_declines(monkeypatch):
    """Without device information nothing is admitted."""
    monkeypatch.setattr(hw, "device_props", lambda: {})
    assert not hw.numba_opt_in_dynamic_shared(_Dispatcher(1), 16)


def test_a_real_numba_kernel_reports_its_cap():
    """On a CUDA host the wrapper reads the real attribute of a compiled numba kernel (48 KB by default) and the opt-in within it succeeds."""
    cp = pytest.importorskip("cupy")
    numba_cuda = pytest.importorskip("numba.cuda")
    if not numba_cuda.is_available() or not cp.cuda.is_available():
        pytest.skip("no CUDA device")
    from numba import int32

    @numba_cuda.jit("void(int32[:])")
    def k(a):
        sh = numba_cuda.shared.array(0, int32)
        sh[numba_cuda.threadIdx.x] = 1
        a[0] = sh[0]

    func = hw._NumbaCufunc(next(iter(k.overloads.values()))._codelibrary.get_cufunc())
    assert func.max_dynamic_shared_size_bytes > 0
    assert hw.numba_opt_in_dynamic_shared(k, 4096)


class _Raw:
    """A cupy RawKernel stand-in with its compiled resources."""

    num_regs = 32
    shared_size_bytes = 0


def test_device_fill_blocks_follows_the_occupancy(monkeypatch):
    """6 SMs of 2048 threads and 32 blocks hold 8 blocks of 256 threads each at 32 registers: 48 blocks fill the card; a 24 KB dynamic table halves that."""
    props = {
        "sm_count": 6, "max_threads_per_block": 1024, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32, "warp": 32, "shared_per_block": 49152,
        "shared_per_block_optin": 49152, "regs_per_block": 65536, "regs_per_sm": 65536, "shared_per_sm": 98304, "reserved_shared_per_block": 0, "reg_alloc_unit": 256,
    }
    monkeypatch.setattr(hw, "device_props", lambda: props)
    assert hw.device_fill_blocks(_Raw(), 256) == 48
    assert hw.device_fill_blocks(_Raw(), 256, dyn_smem=24 * 1024) == 24
    monkeypatch.setattr(hw, "device_props", lambda: {})
    assert hw.device_fill_blocks(_Raw(), 256) == 0


def test_device_resident_threads_is_the_thread_capacity(monkeypatch):
    """SM count times threads an SM holds; 0 without device information."""
    monkeypatch.setattr(hw, "device_props", lambda: {"sm_count": 6, "max_threads_per_sm": 2048})
    assert hw.device_resident_threads() == 12288
    monkeypatch.setattr(hw, "device_props", lambda: {})
    assert hw.device_resident_threads() == 0
