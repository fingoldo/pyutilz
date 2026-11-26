"""A GPU-capable entry whose zero-argument tuner runs ``sweep_backend_grid`` is declared for host-in and device-in and swept once per placement."""

from __future__ import annotations

import numpy as np
import pytest

from pyutilz.performance.kernel_tuning import registry as reg

cp = pytest.importorskip("cupy")


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    """Each test registers into an empty registry."""
    monkeypatch.setattr(reg, "_REGISTRY", {})


def _inputs(dims):
    """Host inputs of a sweep cell."""
    return (np.arange(int(dims["n"]), dtype=np.float64),)


def _host(x):
    """A variant that only takes host arrays."""
    return np.asarray(x) * 2.0


def _device(x):
    """A variant that takes either side and returns a device array."""
    return cp.asarray(x) * 2.0


def _tuner():
    """The entry's zero-argument sweep."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return sweep_backend_grid({"host": _host, "device": _device}, {"n": [100, 1000]}, _inputs, reference="host", repeats=2, prune_dominated=False)


def _entry(**extra):
    """The registered entry of ``_tuner``."""
    return reg.kernel_tuner(
        kernel_name="placed_grid", variant_fns=(), tuner=_tuner, axes={"n": [100, 1000]}, fallback=lambda n: "host", gpu_capable=True, **extra
    )


def test_zero_arg_grid_tuner_gets_host_and_device_in_scenarios():
    """The entry declares host/host and device/host without the module saying so."""
    spec = _entry()
    assert tuple(spec.residencies) == (("host", "host"), ("device", "host"))


def test_each_scenario_sweeps_and_a_host_only_variant_survives_device_input():
    """Both scenarios return regions; the host-only variant is timed on host copies instead of being dropped by an error."""
    spec = _entry()
    for scenario in spec.scenario_specs():
        regions = scenario.tuner()
        assert regions and all(r["backend_choice"] in ("host", "device") for r in regions)


def test_a_cpu_only_entry_or_a_declared_one_is_left_alone():
    """No ``gpu_capable`` or explicit placements: the tuner is not wrapped."""
    spec = reg.kernel_tuner(kernel_name="cpu_only", variant_fns=(), tuner=_tuner, axes={"n": [100]}, fallback=lambda n: "host")
    assert tuple(spec.residencies) == (("host", "host"),) and spec.tuner is _tuner
    declared = _entry(residencies=(("host", "host"),))
    assert tuple(declared.residencies) == (("host", "host"),) and declared.tuner is _tuner


def test_host_in_scenario_leaves_inputs_that_are_device_arrays_by_construction():
    """A sweep whose ``make_inputs`` already builds device arrays (its variants need them) is not given host copies in the host-in scenario."""
    from pyutilz.dev.benchmarking import GRID_PLACEMENT, sweep_backend_grid

    def make(dims):
        """Device inputs by construction."""
        return (cp.arange(int(dims["n"]), dtype=cp.float64),)

    def only_device(x):
        """Breaks on a numpy array."""
        return (x * 2.0).get()

    token = GRID_PLACEMENT.set({"in": "host", "used": False})
    try:
        regions = sweep_backend_grid({"a": only_device, "b": only_device}, {"n": [100]}, make, reference="a", repeats=2, prune_dominated=False)
    finally:
        GRID_PLACEMENT.reset(token)
    assert regions
