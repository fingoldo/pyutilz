"""Behaviour of ``pyutilz.performance.kernel_tuning.cache.cache_persistence``: a reader takes the newest usable tuning of every kernel from the journal,
skips records of another schema, machine or software environment, and a failed write reaches the log and never the caller. Everything runs under ``tmp_path``."""

from __future__ import annotations

import os

import pytest

from pyutilz.performance.kernel_tuning import cache as ktc
from pyutilz.performance.kernel_tuning.cache import cache_base, journal
from pyutilz.performance.kernel_tuning.cache.cache_persistence import _CachePersistenceMixin


def _record(kernel, tuned_utc, *, schema=cache_base.SCHEMA_VERSION, hw=None, provenance=None, regions=()):
    return {
        "schema_version": schema,
        "hw_fingerprint": hw if hw is not None else cache_base.hw_fingerprint(),
        "kernel_name": kernel,
        "provenance": provenance,
        "entry": {"tuned_utc": tuned_utc, "regions": list(regions)},
    }


@pytest.fixture
def cache(tmp_path):
    return ktc.KernelTuningCache(path=str(tmp_path / "h"))


class TestLocalKernels:
    def test_the_newest_record_per_kernel_name_is_returned(self, tmp_path):
        journal.append(str(tmp_path), [_record("matmul", "2026-02-01"), _record("matmul", "2026-01-01"), _record("sum", "2026-01-01")])
        found = _CachePersistenceMixin._local_kernels(str(tmp_path))
        assert {name: entry["tuned_utc"] for name, entry in found.items()} == {"matmul": "2026-02-01", "sum": "2026-01-01"}

    def test_of_two_made_at_the_same_time_the_later_line_wins(self, tmp_path):
        journal.append(str(tmp_path), [_record("matmul", "2026-01-01", regions=[{"variant": v}]) for v in ("first", "second")])
        assert _CachePersistenceMixin._local_kernels(str(tmp_path))["matmul"]["regions"] == [{"variant": "second"}]

    def test_records_of_another_schema_hardware_or_environment_are_skipped(self, tmp_path):
        other_schema = _record("a", "2026-03-01", schema=cache_base.SCHEMA_VERSION - 1)
        other_hardware = _record("b", "2026-03-01", hw="some-other-machine")
        other_environment = _record("c", "2026-03-01", provenance={cache_base.MATERIAL_PROVENANCE_KEYS[0]: "of another machine"})
        journal.append(str(tmp_path), [other_schema, other_hardware, other_environment])
        assert _CachePersistenceMixin._local_kernels(str(tmp_path)) == {}

    def test_a_record_of_another_environment_does_not_hide_an_older_usable_one(self, tmp_path):
        journal.append(str(tmp_path), [_record("a", "2026-01-01"), _record("a", "2026-03-01", provenance={cache_base.MATERIAL_PROVENANCE_KEYS[0]: "other"})])
        assert _CachePersistenceMixin._local_kernels(str(tmp_path))["a"]["tuned_utc"] == "2026-01-01"

    def test_an_empty_directory_gives_nothing(self, tmp_path):
        assert _CachePersistenceMixin._local_kernels(str(tmp_path)) == {}


class TestTuningsOfOtherProcesses:
    REGIONS = ({"n_max": None, "variant": "v"},)

    def test_a_kernel_tuned_after_the_load_is_found(self, cache):
        """A long-lived process took the kernels it had not met before the load for untuned until its end, and swept them again."""
        cache.update("a", axes=["n"], regions=list(self.REGIONS))
        assert cache.lookup("b", n=1) is None
        ktc.KernelTuningCache(path=cache._path).update("b", axes=["n"], regions=list(self.REGIONS))
        assert cache.lookup("b", n=1) == {"variant": "v"}

    def test_the_journal_is_not_read_again_while_it_stays_the_same(self, cache, monkeypatch):
        cache.update("a", axes=["n"], regions=list(self.REGIONS))
        cache.lookup("b", n=1)
        monkeypatch.setattr(cache, "_local_kernels", lambda _path: pytest.fail("read again"))
        assert cache.lookup("b", n=1) is None

    def test_an_answer_that_was_given_does_not_change_under_the_caller(self, cache):
        cache.update("a", axes=["n"], regions=list(self.REGIONS))
        ktc.KernelTuningCache(path=cache._path).update("a", axes=["n"], regions=[{"n_max": None, "variant": "other"}])
        assert cache.lookup("b", n=1) is None
        assert cache.lookup("a", n=1) == {"variant": "v"}


class TestWrite:
    @pytest.mark.parametrize("obstacle", ["a value that is not JSON", "a folder that cannot be made"])
    def test_a_failed_write_is_not_the_business_of_the_caller(self, tmp_path, caplog, obstacle):
        """update() raised, although a failed cache write must never break dispatch."""
        (tmp_path / "taken").write_text("a file", encoding="utf-8")
        folder = tmp_path / ("h" if obstacle == "a value that is not JSON" else "taken")
        cache = ktc.KernelTuningCache(path=str(folder))
        variant = object() if obstacle == "a value that is not JSON" else "v"
        with caplog.at_level("WARNING"):
            cache.update("k", axes=["n"], regions=[{"n_max": None, "variant": variant}])
        assert str(folder) in caplog.text
        assert cache.lookup("k", n=1) == {"variant": variant}

    def test_nothing_but_the_journal_and_its_lock_is_left_on_disk(self, cache):
        cache.update("k", axes=["n"], regions=[{"n_max": None, "variant": "v"}])
        assert sorted(os.listdir(cache._path)) == [journal.JOURNAL_NAME, journal.LOCK_NAME]

    def test_an_evicted_kernel_is_gone_for_the_next_process_too(self, cache):
        cache.update("k", axes=["n"], regions=[{"n_max": None, "variant": "v"}])
        assert cache.evict("k") is True
        assert ktc.KernelTuningCache(path=cache._path).lookup("k", n=1) is None
