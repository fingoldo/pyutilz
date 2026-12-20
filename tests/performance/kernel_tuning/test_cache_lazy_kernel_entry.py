"""``KernelTuningCache._kernel_entry``: a lookup before the full load reads only the kernel's own directory, returns the same entry
the full load would, drops its memo on a write of that kernel, and falls back to the full load when the layout cannot be read per kernel
(a legacy monolith, a directory outside the hashed layout, or a remote store). Everything runs under ``tmp_path``."""

from __future__ import annotations

import os

import pytest

from pyutilz.performance.kernel_tuning.cache import cache_base
from pyutilz.performance.kernel_tuning.cache import cache_persistence as cache_persistence_module
from pyutilz.performance.kernel_tuning.cache.cache_class import KernelTuningCache


def _entry(tuned: str) -> dict:
    return {"tuned_utc": tuned, "regions": [], "code_version": "v1", "salt": 0}


def _cache(path) -> KernelTuningCache:
    c = KernelTuningCache(path=str(path))
    c._remote = None  # no shared store in tests: the lazy path is only taken without one
    return c


@pytest.fixture(autouse=True)
def _no_legacy_monolith(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_persistence_module, "cache_path", lambda: str(tmp_path / "absent_monolith.json"))


def test_lookup_before_full_load_reads_only_that_kernel(tmp_path):
    writer = _cache(tmp_path)
    writer._persist_kernel("alpha_kernel", _entry("2026-12-01T00:00:00+00:00"), remote=False)
    writer._persist_kernel("beta_kernel", _entry("2026-12-02T00:00:00+00:00"), remote=False)

    reader = _cache(tmp_path)
    entry = reader._kernel_entry("alpha_kernel")

    assert entry is not None and entry["tuned_utc"] == "2026-12-01T00:00:00+00:00"
    assert reader._loaded is None, "a per-kernel lookup must not run the full scan"


def test_lazy_entry_equals_the_full_load_entry(tmp_path):
    writer = _cache(tmp_path)
    writer._persist_kernel("gamma_kernel", _entry("2026-12-03T00:00:00+00:00"), remote=False)

    lazy = _cache(tmp_path)._kernel_entry("gamma_kernel")
    full = _cache(tmp_path)._ensure_loaded()["kernels"].get("gamma_kernel")

    assert lazy == full


def test_missing_kernel_returns_none_without_full_load(tmp_path):
    reader = _cache(tmp_path)

    assert reader._kernel_entry("never_tuned") is None
    assert reader._loaded is None


def test_memo_is_dropped_when_the_kernel_is_written(tmp_path):
    reader = _cache(tmp_path)
    assert reader._kernel_entry("delta_kernel") is None  # memoises the miss

    reader._persist_kernel("delta_kernel", _entry("2026-12-04T00:00:00+00:00"), remote=False)

    entry = reader._kernel_entry("delta_kernel")
    assert entry is not None and entry["tuned_utc"] == "2026-12-04T00:00:00+00:00"


def test_eviction_drops_the_memo(tmp_path):
    writer = _cache(tmp_path)
    writer._persist_kernel("epsilon_kernel", _entry("2026-12-05T00:00:00+00:00"), remote=False)
    reader = _cache(tmp_path)
    assert reader._kernel_entry("epsilon_kernel") is not None

    reader._delete_kernel_files("epsilon_kernel")

    assert reader._kernel_entry("epsilon_kernel") is None


def test_legacy_monolith_forces_the_full_load(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy_monolith.json"
    legacy.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cache_persistence_module, "cache_path", lambda: str(legacy))
    writer = _cache(tmp_path)
    writer._persist_kernel("zeta_kernel", _entry("2026-12-06T00:00:00+00:00"), remote=False)

    reader = _cache(tmp_path)
    entry = reader._kernel_entry("zeta_kernel")

    assert entry["tuned_utc"] == "2026-12-06T00:00:00+00:00" and reader._lazy_entries == {}
    assert reader._loaded is not None, "with a legacy monolith present the per-kernel read is not safe"


def test_directory_outside_the_hashed_layout_forces_the_full_load(tmp_path):
    writer = _cache(tmp_path)
    writer._persist_kernel("eta_kernel", _entry("2026-12-07T00:00:00+00:00"), remote=False)
    os.makedirs(tmp_path / "legacy_lossy_slug", exist_ok=True)

    reader = _cache(tmp_path)
    entry = reader._kernel_entry("eta_kernel")

    assert entry["tuned_utc"] == "2026-12-07T00:00:00+00:00" and reader._lazy_entries == {}
    assert reader._loaded is not None


def test_a_remote_store_forces_the_full_load(tmp_path):
    writer = _cache(tmp_path)
    writer._persist_kernel("theta_kernel", _entry("2026-12-08T00:00:00+00:00"), remote=False)

    class _Remote:
        def read(self, fp):
            return None

    reader = _cache(tmp_path)
    reader._remote = _Remote()
    entry = reader._kernel_entry("theta_kernel")
    assert entry["tuned_utc"] == "2026-12-08T00:00:00+00:00" and reader._lazy_entries == {}

    assert reader._loaded is not None


def test_hashed_directory_name_matches_the_kernel_dir_helper(tmp_path):
    kdir = cache_base._kernel_dir(str(tmp_path), "some kernel/name")

    assert cache_persistence_module._HASHED_KERNEL_DIR.search(os.path.basename(kdir))


def test_a_slow_kernel_read_does_not_block_another_kernels_lookup(tmp_path, monkeypatch):
    """The directory read runs outside the cache lock: a lookup of one kernel completes while another kernel's first read (provenance build included) is still blocked."""
    import threading

    writer = _cache(tmp_path)
    writer._persist_kernel("slow_kernel", _entry("2026-12-09T00:00:00+00:00"), remote=False)
    writer._persist_kernel("fast_kernel", _entry("2026-12-10T00:00:00+00:00"), remote=False)
    reader = _cache(tmp_path)
    reader._lazy_entries["fast_kernel"] = reader._read_kernel_dir_all(cache_persistence_module._kernel_dir(str(tmp_path), "fast_kernel"))["fast_kernel"][1]
    real = reader._read_kernel_dir_all
    started, release = threading.Event(), threading.Event()

    def blocked_read(kdir):
        started.set()
        release.wait(30)
        return real(kdir)

    monkeypatch.setattr(reader, "_read_kernel_dir_all", blocked_read)
    slow = threading.Thread(target=reader._kernel_entry, args=("slow_kernel",))
    slow.start()
    assert started.wait(30)
    got = []
    fast = threading.Thread(target=lambda: got.append(reader._kernel_entry("fast_kernel")))
    fast.start()
    fast.join(30)
    finished_while_blocked = not fast.is_alive() and not release.is_set()
    release.set()
    slow.join(30)
    fast.join(30)
    assert finished_while_blocked, "the lookup waited behind another kernel's read"
    assert got[0]["tuned_utc"] == "2026-12-10T00:00:00+00:00"
    assert reader._lazy_entries["slow_kernel"]["tuned_utc"] == "2026-12-09T00:00:00+00:00"


def test_an_entry_read_across_a_write_is_not_kept(tmp_path, monkeypatch):
    """A tuning written while the unlocked read runs moves WRITE_EPOCH: the read's entry is returned but not memoised, so the next lookup reads the new one."""
    from pyutilz.performance.kernel_tuning.cache import cache_class

    monkeypatch.setattr(cache_class, "WRITE_EPOCH", [0])
    writer = _cache(tmp_path)
    writer._persist_kernel("racy_kernel", _entry("2026-12-11T00:00:00+00:00"), remote=False)
    reader = _cache(tmp_path)
    real = reader._read_kernel_dir_all

    def read_then_write(kdir):
        out = real(kdir)
        cache_class.WRITE_EPOCH[0] += 1
        return out

    monkeypatch.setattr(reader, "_read_kernel_dir_all", read_then_write)
    assert reader._kernel_entry("racy_kernel") is not None
    assert "racy_kernel" not in reader._lazy_entries


def test_has_regions_and_metadata_read_one_kernel_without_full_load(tmp_path):
    """``has`` / ``get_regions`` / ``get_metadata`` answer from the kernel's own entry: the full scan of every kernel directory (under the lock) is not run."""
    writer = _cache(tmp_path)
    tuned = dict(_entry("2026-12-12T00:00:00+00:00"), regions=[{"n_max": 10, "backend_choice": "cpu"}])
    writer._persist_kernel("delta_kernel", tuned, remote=False)
    writer._persist_kernel("other_kernel", _entry("2026-12-12T00:00:00+00:00"), remote=False)

    reader = _cache(tmp_path)
    assert reader.has("delta_kernel") and not reader.has("other_kernel") and not reader.has("never_tuned")
    assert reader.get_regions("delta_kernel") == [{"n_max": 10, "backend_choice": "cpu"}]
    assert reader.get_metadata("delta_kernel")["n_regions"] == 1
    assert reader._loaded is None, "a per-kernel read must not run the full scan"
