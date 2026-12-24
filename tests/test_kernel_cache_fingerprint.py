"""The key of a host: which device it is about, and when it is kept on disk."""

import logging

import pytest

from pyutilz.performance.kernel_tuning import cache as ktc
from pyutilz.performance.kernel_tuning.cache import cache_base

_GPUS = {0: ("small_card", "7.5"), 1: ("large_card", "8.9")}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A host with two different cards; ``host[0]`` is the one that is current."""
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    current = [0]
    monkeypatch.setattr(cache_base, "_current_device_id", lambda: current[0])
    monkeypatch.setattr(ktc, "_cpu_model_slug", lambda: "cpu", raising=False)
    monkeypatch.setattr(ktc, "_gpu_slug_and_cc", lambda: _GPUS[current[0]], raising=False)
    monkeypatch.setattr(cache_base, "_gpu_identity_suffix", lambda: f"d{current[0]}")
    ktc.hw_fingerprint.cache_clear()
    yield current
    ktc.hw_fingerprint.cache_clear()


def test_each_card_has_its_own_key_in_one_process_and_on_disk(host):
    first = ktc.hw_fingerprint()
    host[0] = 1
    second = ktc.hw_fingerprint()
    assert "small_card" in first and "large_card" in second
    ktc.hw_fingerprint.cache_clear()  # as in a new process that starts on device 1
    assert ktc.hw_fingerprint() == second


def test_a_failed_identity_probe_is_not_kept_for_a_week(host, monkeypatch):
    def fails():
        raise TimeoutError("nvidia-smi")

    monkeypatch.setattr(cache_base, "_gpu_identity_suffix", fails)
    assert "_dx_" in ktc.hw_fingerprint()
    assert cache_base._read_hw_fingerprint_from_disk() is None


def test_a_first_start_logs_no_warning(host, caplog):
    with caplog.at_level(logging.DEBUG):
        ktc.hw_fingerprint()
        cache_base._dist_version("no-such-distribution", "numpy")
    assert not [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
