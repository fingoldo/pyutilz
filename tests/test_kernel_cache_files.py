"""Paths with glob characters, damaged records, copies of answers, reset and remote eviction."""

from pathlib import Path

from pyutilz.performance.kernel_tuning.cache import KernelTuningCache


def _stored(cache, name="k", region=None):
    cache.update(name, axes=["n"], regions=[region or {"n_max": 10, "variant": "gpu"}])


def test_a_bracket_in_the_path_and_a_damaged_record(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path / "cache[1]"))
    _stored(KernelTuningCache())
    record = next((tmp_path / "cache[1]").rglob("k/*.json"), None) or next(Path(tmp_path).rglob("*.json"))
    (record.parent / "damaged.json").write_bytes(b"\xff\xfe")
    assert KernelTuningCache().lookup("k", n=5) == {"variant": "gpu"}


def test_a_changed_answer_does_not_change_the_next_one(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    cache = KernelTuningCache()
    _stored(cache)
    cache.lookup("k", n=5).pop("variant")
    cache.get_regions("k")[0].clear()
    assert cache.lookup("k", n=5) == {"variant": "gpu"}


def test_a_list_of_tuples_matches_its_region(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    cache = KernelTuningCache()
    cache.update("v", axes=["shapes"], regions=[{"shapes_eq": [(10, 3), (10,)], "variant": "gpu"}])
    assert cache.lookup("v", shapes=[(10, 3), (10,)]) == {"variant": "gpu"}


def test_reset_reads_what_another_process_wrote(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    early = KernelTuningCache()
    assert early.lookup("k", n=5) is None
    _stored(KernelTuningCache())
    early.reset()
    assert early.lookup("k", n=5) == {"variant": "gpu"}


def test_an_eviction_does_not_merge_the_name_back(tmp_path, monkeypatch):
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    cache = KernelTuningCache()
    _stored(cache)

    class Remote:
        written: dict = {}

        def write(self, fingerprint, payload):
            self.written = payload

        def read(self, fingerprint):
            return {"schema_version": 1, "kernels": {"k": {"regions": []}, "other": {"regions": []}}}

    monkeypatch.setattr("pyutilz.performance.kernel_tuning.cache.cache_persistence.SCHEMA_VERSION", 1)
    cache._remote = Remote()
    assert cache.evict("k")
    assert set(cache._remote.written["kernels"]) == {"other"}
