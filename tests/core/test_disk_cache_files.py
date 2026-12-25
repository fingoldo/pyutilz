"""Which files DiskCache reads, writes, counts and removes."""

from __future__ import annotations

import logging
import os
import pickle  # nosec B403 -- round trips of objects made here
import sys
import time
import types
from pathlib import Path

import pytest

from pyutilz.core import disk_cache as dc
from pyutilz.core.disk_cache import DiskCache


def _names(folder: Path) -> list:
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def scans(monkeypatch):
    """Counts how often the directory is listed."""
    calls = []
    real = dc._scan_cache_entries

    def counted(folder):
        calls.append(folder)
        return real(folder)

    monkeypatch.setattr(dc, "_scan_cache_entries", counted)
    return calls


class TestAnEntryThatCannotBeLoadedHere:
    """The class of the object was renamed, moved or is not installed: a miss, not an exception."""

    def test_a_module_that_is_gone_is_a_miss_every_time_and_the_next_put_repairs_it(self, tmp_path, monkeypatch, caplog):
        module = types.ModuleType("module_of_an_older_version")
        kind = type("Model", (), {"__module__": module.__name__})
        module.Model = kind
        monkeypatch.setitem(sys.modules, module.__name__, module)
        cache = DiskCache(tmp_path)
        assert cache.put("k", kind()) is True
        assert isinstance(cache.get("k"), kind)

        monkeypatch.delitem(sys.modules, module.__name__)
        with caplog.at_level(logging.WARNING, logger=dc.logger.name):
            assert [cache.get("k", "MISS") for _ in range(2)] == ["MISS", "MISS"]
        assert cache.misses == 2
        assert all("cannot be loaded here (ModuleNotFoundError: " in r.getMessage() for r in caplog.records) and len(caplog.records) == 2
        assert _names(tmp_path) == ["k.pkl", "k.pkl.sha256"], "a process that has the class can still load it"

        cache.put("k", "new")
        assert cache.get("k") == "new"

    @pytest.mark.parametrize("error", [AttributeError, ImportError, TypeError, ValueError, KeyError, PermissionError, MemoryError])
    def test_any_error_while_the_object_is_made_is_a_miss(self, tmp_path, monkeypatch, error):
        cache = DiskCache(tmp_path)
        cache.put("k", 1)

        def fail(path, **kwargs):
            raise error("no")

        monkeypatch.setattr(dc, "safe_load", fail)
        assert cache.get("k", "MISS") == "MISS"
        assert (cache.hits, cache.misses) == (0, 1)
        assert _names(tmp_path) == ["k.pkl", "k.pkl.sha256"]

    def test_an_entry_that_another_process_evicts_meanwhile_is_a_silent_miss(self, tmp_path, monkeypatch, caplog):
        cache = DiskCache(tmp_path)
        cache.put("k", 1)

        def evicted(path, **kwargs):
            for name in (path, f"{path}.sha256"):
                os.unlink(name)
            raise dc.PickleVerificationError("gone")

        monkeypatch.setattr(dc, "safe_load", evicted)
        monkeypatch.setattr(dc.time, "sleep", lambda seconds: None)
        with caplog.at_level(logging.WARNING, logger=dc.logger.name):
            assert cache.get("k", "MISS") == "MISS"
        assert caplog.records == []


class TestAReaderBetweenTheTwoFilesOfAnotherProcess:
    """A writer puts the payload in place first and its checksum right after it."""

    @pytest.mark.parametrize("before", [None, "0" * 64], ids=["no checksum yet", "checksum of the entry before"])
    def test_it_waits_for_the_checksum(self, tmp_path, monkeypatch, caplog, before):
        cache = DiskCache(tmp_path)
        cache.put("k", {"v": 1})
        sidecar = tmp_path / "k.pkl.sha256"
        complete = sidecar.read_bytes()
        if before is None:
            sidecar.unlink()
        else:
            sidecar.write_text(before)
        waits = []

        def other_process_goes_on(seconds):
            waits.append(seconds)
            if len(waits) == 2:
                sidecar.write_bytes(complete)

        monkeypatch.setattr(dc.time, "sleep", other_process_goes_on)
        with caplog.at_level(logging.WARNING, logger=dc.logger.name):
            assert cache.get("k") == {"v": 1}
        assert len(waits) == 2 and caplog.records == []
        assert (cache.hits, cache.misses) == (1, 0)

    def test_it_does_not_wait_for_an_entry_that_is_not_fresh(self, tmp_path, monkeypatch):
        cache = DiskCache(tmp_path)
        cache.put("k", 1)
        (tmp_path / "k.pkl.sha256").write_text("0" * 64)
        os.utime(tmp_path / "k.pkl", (1_000_000, 1_000_000))
        monkeypatch.setattr(dc.time, "sleep", lambda seconds: pytest.fail("waited"))
        assert cache.get("k", "MISS") == "MISS"
        assert _names(tmp_path) == []


class TestFileNames:
    @pytest.mark.parametrize(
        "first, second",
        [("Key", "KEY"), ("key", "Key"), ("a:b", "a"), ("a?", "a*"), ("nul", "NUL"), ("k" * 400, "k" * 401), ("ключ", "КЛЮЧ"), ("\ud800", "\ud801"), (" a", "a ")],
    )
    def test_two_keys_never_share_a_file(self, tmp_path, first, second):
        cache = DiskCache(tmp_path)
        assert cache.put(first, 1) is True and cache.put(second, 2) is True
        assert (cache.get(first), cache.get(second)) == (1, 2)
        assert len({name.lower() for name in _names(tmp_path)}) == 4

    def test_a_key_that_starts_like_a_temporary_file_is_counted_and_evicted(self, tmp_path):
        cache = DiskCache(tmp_path)
        cache.put("tmp_x", b"x" * 1000)
        assert cache.total_size() > 1000
        cache.max_size_bytes = 1000
        cache.put("k", 1)
        assert cache.get("tmp_x") is None
        assert cache.get("k") == 1

    @pytest.mark.parametrize("key", ["9e79357aee80ab97d4efd8194ac23949", "a" * 128, "v1.2_model-3"])  # pragma: allowlist secret
    def test_a_digest_is_its_own_file_name(self, tmp_path, key):
        """Entries written before other keys got a name of their own are still found."""
        assert DiskCache(tmp_path)._key_path(key) == tmp_path / f"{key}.pkl"

    def test_the_longest_name_leaves_room_for_the_temporary_checksum(self, tmp_path):
        longest = max((DiskCache(tmp_path)._key_path("k" * n).name for n in range(1, 300)), key=len)
        assert len(f"{longest}.sha256.tmp.{2**22}.{2**64}.{'0' * 32}") <= 255


class TestFilesOfSomebodyElse:
    def _others(self, folder: Path) -> list:
        """Files a user may keep in the same folder, all older than any entry."""
        for name in ("notes.txt", "model.pkl", "data.parquet", "data.parquet.sha256", "tmp_results.pkl", "archive.pkl.gz"):
            (folder / name).write_bytes(b"x" * 1000)
            os.utime(folder / name, (1_000_000, 1_000_000))
        return _names(folder)

    def test_eviction_neither_counts_nor_removes_them(self, tmp_path):
        others = self._others(tmp_path)
        cache = DiskCache(tmp_path, max_size_bytes=2500)
        for key in ("a", "b"):
            cache.put(key, b"y" * 1000)
        assert cache.evictions == 0
        assert cache.get("a") is not None and cache.get("b") is not None
        for key in ("c", "d"):
            cache.put(key, b"y" * 1000)
        assert cache.evictions == 2
        assert set(others) <= set(_names(tmp_path))

    def test_clear_removes_the_entries_only(self, tmp_path):
        others = self._others(tmp_path)
        cache = DiskCache(tmp_path)
        cache.put("a", 1)
        cache.put("B", 2)
        assert cache.total_size() == sum((tmp_path / name).stat().st_size for name in _names(tmp_path) if name not in others)
        cache.clear()
        assert _names(tmp_path) == others
        assert cache.total_size() == 0

    def test_clear_removes_what_an_interrupted_put_left(self, tmp_path):
        cache = DiskCache(tmp_path)
        (tmp_path / f"tmp_{'0a' * 16}.pkl").write_bytes(b"x")
        (tmp_path / f"k.pkl.sha256.tmp.12.34.{'0a' * 16}").write_bytes(b"x")
        cache.clear()
        assert _names(tmp_path) == []

    def test_looking_up_its_name_does_not_remove_it(self, tmp_path, caplog):
        others = self._others(tmp_path)
        cache = DiskCache(tmp_path)
        with caplog.at_level(logging.WARNING, logger=dc.logger.name):
            assert cache.get("model", "MISS") == "MISS"
        assert "has no sidecar" in caplog.text
        assert _names(tmp_path) == others


class TestHowOftenTheDirectoryIsListed:
    def test_once_for_many_puts(self, tmp_path, scans):
        cache = DiskCache(tmp_path)
        for i in range(dc._PUTS_PER_SCAN):
            cache.put(f"k{i}", i)
        assert len(scans) == 1
        cache.put("one_more", 1)
        assert len(scans) == 2

    def test_again_after_a_minute(self, tmp_path, scans, monkeypatch):
        cache = DiskCache(tmp_path)
        cache.put("a", 1)
        now = time.monotonic()
        monkeypatch.setattr(dc.time, "monotonic", lambda: now + dc._SECONDS_PER_SCAN + 1)
        cache.put("b", 1)
        assert len(scans) == 2
        cache.put("c", 1)
        assert len(scans) == 2

    def test_the_running_total_is_the_size_of_the_entries(self, tmp_path, scans):
        cache = DiskCache(tmp_path)
        for key, size in [("a", 1000), ("b", 2000), ("a", 10), ("a", 3000), ("c", 0), ("b", 1)]:
            cache.put(key, b"x" * size)
        assert len(scans) == 1
        assert cache._tracked_bytes == cache.total_size()

    def test_the_cap_holds_between_two_listings(self, tmp_path, scans):
        cache = DiskCache(tmp_path, max_size_bytes=10_000)
        for i in range(30):
            cache.put(f"k{i}", b"x" * 1000)
            assert cache.total_size() <= 10_000
        assert cache.evictions == 30 - 9
        assert cache.get("k29") is not None

    def test_a_key_written_again_and_again_evicts_nothing(self, tmp_path, scans):
        cache = DiskCache(tmp_path, max_size_bytes=5000)
        cache.put("other", b"x" * 1000)
        for _ in range(20):
            cache.put("same", b"x" * 1000)
        assert cache.evictions == 0 and len(scans) == 1

    @pytest.mark.parametrize(
        "forget",
        [lambda cache: cache.clear(), lambda cache: cache._drop_corrupt_entry(cache._key_path("a")), lambda cache: cache.__setstate__(cache.__getstate__())],
        ids=["clear", "a damaged entry", "a pickled copy"],
    )
    def test_at_the_next_put_when_the_total_is_not_known(self, tmp_path, scans, forget):
        cache = DiskCache(tmp_path)
        cache.put("a", b"x" * 1000)
        forget(cache)
        scans.clear()
        cache.put("b", 1)
        assert len(scans) == 1
        assert cache._tracked_bytes == cache.total_size()

    def test_what_another_process_wrote_is_seen_at_the_next_listing(self, tmp_path):
        cache, other = DiskCache(tmp_path, max_size_bytes=5000), DiskCache(tmp_path)
        cache.put("mine", 1)
        for i in range(8):
            other.put(f"k{i}", b"x" * 1000)
            os.utime(tmp_path / f"k{i}.pkl", (1_000_000 + i, 1_000_000 + i))
        for i in range(dc._PUTS_PER_SCAN):
            cache.put("mine", i)
        assert cache.total_size() <= 5000
        assert cache.get("mine") == dc._PUTS_PER_SCAN - 1

    def test_a_cache_pickled_by_an_earlier_version_still_works(self, tmp_path):
        cache = DiskCache(tmp_path)
        state = {name: value for name, value in cache.__getstate__().items() if name not in ("_tracked_bytes", "_puts_until_scan", "_next_scan_at")}
        copy = DiskCache.__new__(DiskCache)
        copy.__setstate__(pickle.loads(pickle.dumps(state)))  # nosec B301
        assert copy.put("a", 1) is True and copy.get("a") == 1
