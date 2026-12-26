"""Forced retunes, the environment override of a read-only entry, the decision memo, and GPU grouping."""

import sys
import types
from collections import OrderedDict

import pytest

from pyutilz.performance.kernel_tuning import registry
from pyutilz.performance.kernel_tuning.cache import KernelTuningCache


def _variant():
    return None


def _spec(name, tuner, **kwargs):
    return registry.TunerSpec(kernel_name=name, variant_fns=(_variant,), tuner=tuner, axes={"n": [1]}, fallback="slow", **kwargs)


@pytest.fixture(autouse=True)
def _own_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("pyutilz.performance.kernel_tuning.cache._DEFAULT_INSTANCE", None)  # it keeps the folder it was made with


@pytest.mark.parametrize("sweep_at_fit", [True, False])
def test_the_environment_override_wins_for_both_kinds(monkeypatch, sweep_at_fit):
    monkeypatch.setenv("MY_ROUTE", "forced")
    assert _spec("k_env", lambda: [], env_key="MY_ROUTE", sweep_at_fit=sweep_at_fit).choose(n=1) == "forced"


def test_a_retune_measures_again_and_keeps_the_old_tuning_when_it_fails(monkeypatch):
    calls = []

    def tuner():
        calls.append(1)
        if len(calls) > 2:
            raise RuntimeError("no device")
        return [{"backend_choice": "fast"}]

    spec = _spec("k_retune", tuner, env_key="MY_ROUTE")
    monkeypatch.setenv("MY_ROUTE", "forced")
    registry.tune_spec(spec, force=False, skip_existing=False)
    registry.tune_spec(spec, force=False, skip_existing=False)
    assert len(calls) == 2
    registry.tune_spec(spec, force=True)
    assert len(calls) == 3 and KernelTuningCache().get_regions("k_retune")


def test_a_key_dropped_by_another_thread_does_not_raise():
    class Dropping(OrderedDict):
        def get(self, key, default=None):
            value = super().get(key, default)
            self.pop(key, None)
            return value

    spec = _spec("k_memo", lambda: [], sweep_at_fit=False)
    spec._memo_epoch[:] = [registry._write_epoch()]
    spec._choice_cache = Dropping({(("n", 1),): "fast"})
    assert spec.choose(n=1) == "fast"


def test_an_eviction_resets_settled_decisions():
    spec = _spec("k_epoch", lambda: [{"backend_choice": "fast"}], sweep_at_fit=False)
    registry.tune_spec(spec)
    assert spec.choose(n=1) == "fast"
    assert KernelTuningCache.load_or_create().evict("k_epoch")
    assert spec.choose(n=1) == "slow"


def test_gpus_are_grouped_by_full_name_and_cuda_ordinal(monkeypatch):
    gpus = [types.SimpleNamespace(id=i, name=name, uuid=f"u{i}", load=float("nan")) for i, name in enumerate(["NVIDIA A", "NVIDIA B", ""])]
    monkeypatch.setitem(sys.modules, "GPUtil", types.SimpleNamespace(getGPUs=lambda: gpus))
    monkeypatch.setattr("pyutilz.system.gpu_dispatch._gputil_to_cuda_ids", lambda entries: [dict(e, id=9 - e["id"]) for e in entries])
    monkeypatch.setattr(registry, "_gpu_compute_capability", lambda device_id: (8, 6))
    assert registry._group_gpus_by_model() == {"NVIDIA_A_86": [9], "NVIDIA_B_86": [8], "unknown_86": [7]}
    assert registry._pick_least_loaded_device([8], 1, 0.0) == 8
