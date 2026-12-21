"""Opt-in shared memory in the launch geometry, on synthetic device descriptions (no CUDA device needed)."""

import logging

from pyutilz.performance import gpu_hw_launch as hw

_AMPERE = {
    "sm_count": 108, "max_threads_per_block": 1024, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32, "warp": 32,
    "shared_per_block": 49152, "shared_per_block_optin": 166912, "regs_per_block": 65536, "regs_per_sm": 65536, "shared_per_sm": 167936,
    "reserved_shared_per_block": 1024, "reg_alloc_unit": 256,
}
_PASCAL = {**_AMPERE, "sm_count": 6, "shared_per_block_optin": 49152, "shared_per_sm": 98304, "reserved_shared_per_block": 0}


class _Kernel:
    """A stand-in compiled kernel: its static shared bytes and the dynamic shared limit the launch may raise."""

    def __init__(self, static: int = 0, refuse: bool = False):
        self.shared_size_bytes = static
        self.num_regs = 32
        self._limit = 0
        self._refuse = refuse

    @property
    def max_dynamic_shared_size_bytes(self) -> int:
        """The raised dynamic shared limit (0 until a launch raises it)."""
        return self._limit

    @max_dynamic_shared_size_bytes.setter
    def max_dynamic_shared_size_bytes(self, value: int) -> None:
        if self._refuse:
            raise RuntimeError("cudaFuncSetAttribute failed")
        self._limit = value


def _use(monkeypatch, props):
    """Pretend the current device is ``props``."""
    monkeypatch.setattr(hw, "device_props", lambda: props)


def test_dynamic_shared_past_48k_is_feasible_up_to_the_optin_limit():
    """A 100 KB dynamic table fits one block on an A100 SM (opt-in 163 KB) and no block on Pascal (48 KB, no opt-in); static shared stays capped at 48 KB."""
    assert hw._max_active_blocks_per_sm(256, 32, 0, 100 * 1024, _AMPERE) == 1
    assert hw._max_active_blocks_per_sm(256, 32, 0, 100 * 1024, _PASCAL) == 0
    assert hw._max_active_blocks_per_sm(256, 32, 50 * 1024, 0, _AMPERE) == 0
    assert hw._max_active_blocks_per_sm(256, 32, 0, 170 * 1024, _AMPERE) == 0


def test_shared_bytes_per_block_reads_the_optin_limit(monkeypatch):
    """The dynamic budget is the opt-in limit less the kernel's static bytes; without a device it is 0, so nothing is sized from a guess."""
    _use(monkeypatch, _AMPERE)
    assert hw.shared_bytes_per_block() == 166912
    assert hw.shared_bytes_per_block(4096) == 166912 - 4096
    _use(monkeypatch, _PASCAL)
    assert hw.shared_bytes_per_block(1024) == 49152 - 1024
    _use(monkeypatch, {})
    assert hw.shared_bytes_per_block() == 0


def test_opt_in_raises_the_kernel_limit_only_past_48k(monkeypatch, caplog):
    """Under 48 KB nothing is set; past it the kernel's limit is raised to the request; past the opt-in limit, or when the driver refuses, the launch is refused (logged)."""
    _use(monkeypatch, _AMPERE)
    small = _Kernel()
    assert hw.opt_in_dynamic_shared(small, 40 * 1024) and small.max_dynamic_shared_size_bytes == 0
    big = _Kernel(static=1024)
    assert hw.opt_in_dynamic_shared(big, 100 * 1024) and big.max_dynamic_shared_size_bytes == 100 * 1024
    assert not hw.opt_in_dynamic_shared(_Kernel(), 170 * 1024)
    with caplog.at_level(logging.WARNING, logger=hw.logger.name):
        assert not hw.opt_in_dynamic_shared(_Kernel(refuse=True), 100 * 1024)
    assert "dynamic shared memory" in caplog.text
    _use(monkeypatch, _PASCAL)
    assert not hw.opt_in_dynamic_shared(_Kernel(), 60 * 1024)
    _use(monkeypatch, {})
    assert not hw.opt_in_dynamic_shared(_Kernel(), 1024)
