"""What the registry of tuners refuses and reports."""

import logging

import pytest

from pyutilz.performance.kernel_tuning.registry import kernel_tuner


def _spec(name, variant, **kwargs):
    return kernel_tuner(kernel_name=name, variant_fns=(variant,), tuner=lambda: [], axes={"n": [1]}, fallback={"backend_choice": "cpu"}, **kwargs)


def test_an_unknown_tolerance_key_is_refused():
    with pytest.raises(ValueError, match="rel_error"):
        _spec("registry_contract_tol", len, equiv_tol={"rel_error": 1e-6})


def test_two_modules_under_one_name_are_reported(caplog):
    def first():
        return 1

    def second():
        return 2

    first.__module__, second.__module__ = "pkg.one", "pkg.two"
    with caplog.at_level(logging.WARNING):
        _spec("registry_contract_name", first)
        _spec("registry_contract_name", first)
        assert not caplog.records
        _spec("registry_contract_name", second)
    assert "pkg.one" in caplog.text and "pkg.two" in caplog.text


def test_a_background_sweep_waits_for_idle_hardware_before_the_tuner(monkeypatch):
    import threading

    from pyutilz.performance.kernel_tuning import benchmark
    from pyutilz.performance.kernel_tuning.cache import KernelTuningCache

    order, done = [], threading.Event()
    monkeypatch.setenv("PYUTILZ_KERNEL_SWEEP_START_DELAY", "0")
    monkeypatch.setattr(benchmark, "wait_for_idle_hardware", lambda **kwargs: order.append("wait") or True)

    def tuner():
        order.append("tune")
        done.set()
        return []

    KernelTuningCache(in_memory=True).get_or_tune(
        "registry_contract_wait", dims={}, tuner=tuner, axes=["n"], fallback={"backend_choice": "cpu"}, once_per_process=False, async_sweep=True
    )
    assert done.wait(60)
    assert order == ["wait", "tune"]
