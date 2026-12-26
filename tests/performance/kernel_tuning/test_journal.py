"""Tests of ``cache.journal``: the one file in which a host keeps its tunings."""

from __future__ import annotations

import errno
import logging
import os
import subprocess  # nosec B404 - starts this interpreter with a fixed script
import sys
from typing import Any, Dict, List, Optional

import pytest

from pyutilz.core import jsonlib
from pyutilz.performance.kernel_tuning import cache as ktc
from pyutilz.performance.kernel_tuning.cache import cache_base, journal


def _tuning(kernel: str = "k", variant: str = "v", day: int = 1, provenance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A record as the cache writes it."""
    return {
        "schema_version": ktc.SCHEMA_VERSION,
        "kernel_name": kernel,
        "provenance": provenance or {},
        "entry": {"variant": variant, "tuned_utc": f"2026-01-{day:02d}T00:00:00+00:00"},
    }


def _variants(host_dir: str) -> List[str]:
    """The variants that a reader finds, in the order of writing."""
    return [record["entry"]["variant"] for record in journal.read_tunings(host_dir)]


@pytest.fixture
def host(tmp_path):
    """A host directory that does not exist yet."""
    return str(tmp_path / "h")


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """A cache directory of its own."""
    monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path))
    return tmp_path


class TestAppendAndRead:
    def test_what_is_appended_is_read_in_the_same_order(self, host):
        assert journal.append(host, [_tuning(variant="a"), _tuning(variant="b")])
        assert journal.append(host, [_tuning(variant="c")])
        assert _variants(host) == ["a", "b", "c"]

    def test_no_journal_means_no_tunings(self, host):
        assert journal.read_tunings(host) == []

    def test_a_host_has_two_files_however_many_kernels_it_tunes(self, host):
        for number in range(30):
            journal.append(host, [_tuning(f"kernel {number} " + "x" * 300)])
        assert sorted(os.listdir(host)) == [journal.JOURNAL_NAME, journal.LOCK_NAME]
        assert len(journal.read_tunings(host)) == 30

    def test_a_line_cut_off_by_a_crash_costs_itself_and_not_the_next_one(self, host):
        journal.append(host, [_tuning(variant="a")])
        with open(journal.journal_path(host), "ab") as f:
            f.write(b'{"kernel_name": "k", "entry": {"var')
        assert _variants(host) == ["a"]
        journal.append(host, [_tuning(variant="b")])
        assert _variants(host) == ["a", "b"]

    @pytest.mark.parametrize("junk", [b"\xff\xfe\x00", b"[1, 2]", b"null", b'{"kernel_name": 5, "entry": {}}', b'{"kernel_name": "k", "entry": 1}', b""])
    def test_a_line_that_is_no_tuning_is_skipped(self, host, junk):
        journal.append(host, [_tuning(variant="a")])
        with open(journal.journal_path(host), "ab") as f:
            f.write(junk + b"\n")
        journal.append(host, [_tuning(variant="b")])
        assert _variants(host) == ["a", "b"]

    def test_a_value_that_json_cannot_hold_is_reported_and_not_raised(self, host, caplog):
        with caplog.at_level(logging.WARNING):
            assert journal.append(host, [{**_tuning(), "entry": {"regions": object()}}]) is False
        assert "nothing was written" in caplog.text
        assert journal.read_tunings(host) == []

    def test_a_directory_that_cannot_be_made_is_reported_and_not_raised(self, tmp_path, caplog):
        (tmp_path / "file").write_text("", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            assert journal.append(str(tmp_path / "file" / "h"), [_tuning()]) is False
        assert "nothing was written" in caplog.text


class TestLock:
    def test_a_writer_waits_no_longer_than_the_limit(self, host, monkeypatch, caplog):
        monkeypatch.setattr(journal, "_LOCK_TIMEOUT_S", 0.05)
        with journal._locked(host) as owned:
            assert owned is True
            with caplog.at_level(logging.WARNING):
                assert journal.append(host, [_tuning()]) is False
        assert "kept the lock" in caplog.text
        assert journal.append(host, [_tuning()]) is True

    def test_the_lock_is_free_again_after_an_error_in_the_block(self, host, monkeypatch):
        monkeypatch.setattr(journal, "_LOCK_TIMEOUT_S", 0.05)
        with pytest.raises(KeyError), journal._locked(host):
            raise KeyError("x")
        with journal._locked(host) as owned:
            assert owned is True

    def test_a_file_system_without_locks_still_stores_tunings_but_never_compacts(self, host, monkeypatch):
        def refuse(_f: Any) -> None:
            raise OSError(errno.ENOLCK, "no locks available")

        monkeypatch.setattr(journal, "_try_lock", refuse)
        monkeypatch.setattr(journal, "_MIN_COMPACT_BYTES", 1)
        monkeypatch.setattr(journal, "_compact", lambda *_a, **_k: pytest.fail("compacted without the lock"))
        assert journal.append(host, [_tuning(variant="a")])
        assert journal.append(host, [_tuning(variant="b")])
        assert _variants(host) == ["a", "b"]

    def test_processes_that_write_at_once_lose_nothing_even_while_the_file_is_compacted(self, host):
        script = (
            "import sys\n"
            "from pyutilz.performance.kernel_tuning.cache import journal\n"
            "journal._MIN_COMPACT_BYTES = 2000\n"
            "for i in range(40):\n"
            "    name = f'{sys.argv[2]}-{i}'\n"
            "    record = {'kernel_name': name, 'schema_version': 1, 'entry': {'variant': name, 'tuned_utc': ''}}\n"
            "    assert journal.append(sys.argv[1], [record])\n"
        )
        writers = [subprocess.Popen([sys.executable, "-c", script, host, str(number)]) for number in range(3)]  # nosec B603 - fixed script
        assert [writer.wait(timeout=240) for writer in writers] == [0, 0, 0]
        assert sorted(_variants(host)) == sorted(f"{writer}-{i}" for writer in range(3) for i in range(40))


class TestCompaction:
    def test_each_software_environment_keeps_its_own_newest_tunings(self, host):
        """Counting per kernel alone let the environment that tuned last delete all tunings of the other one, which then swept again at every start."""
        key = cache_base.MATERIAL_PROVENANCE_KEYS[0]
        journal.append(host, [_tuning(variant="other", day=1, provenance={key: "1.0"})])
        journal.append(host, [_tuning(variant=f"mine {day}", day=day, provenance={key: "2.0"}) for day in range(2, 9)])
        assert journal._compact(journal.journal_path(host))
        assert _variants(host) == ["other", "mine 5", "mine 6", "mine 7", "mine 8"]

    @pytest.mark.parametrize("key", cache_base.MATERIAL_PROVENANCE_KEYS)
    def test_everything_that_readers_compare_tells_environments_apart(self, host, key):
        journal.append(host, [_tuning(variant="one", day=1, provenance={key: "1"}), _tuning(variant="two", day=2, provenance={key: "2"})])
        assert journal._compact(journal.journal_path(host), keep=1)
        assert _variants(host) == ["one", "two"]

    def test_a_growing_journal_is_compacted_when_it_has_doubled(self, host, monkeypatch):
        monkeypatch.setattr(journal, "_MIN_COMPACT_BYTES", 3000)
        sizes = []
        for number in range(300):
            journal.append(host, [_tuning(variant=str(number), day=1 + number // 30)])
            sizes.append(os.path.getsize(journal.journal_path(host)))
        assert max(sizes) < 3500
        assert _variants(host)[-1] == "299"

    def test_a_journal_full_of_live_tunings_is_not_rewritten_at_every_write(self, host, monkeypatch):
        monkeypatch.setattr(journal, "_MIN_COMPACT_BYTES", 1000)
        rewrites = []
        real = journal._compact
        monkeypatch.setattr(journal, "_compact", lambda *a, **k: rewrites.append(1) or real(*a, **k))
        for number in range(200):
            journal.append(host, [_tuning(f"kernel {number}")])
        assert len(journal.read_tunings(host)) == 200
        assert len(rewrites) <= 8

    def test_a_file_that_is_in_use_stays_whole_and_leaves_no_temporary_file(self, host, monkeypatch):
        journal.append(host, [_tuning(variant=str(day), day=day) for day in range(1, 9)])

        def refuse(*_a: Any) -> None:
            raise PermissionError(errno.EACCES, "in use")

        monkeypatch.setattr(journal.os, "replace", refuse)
        assert journal._compact(journal.journal_path(host), backoff=0) is False
        assert len(_variants(host)) == 8
        assert sorted(os.listdir(host)) == [journal.JOURNAL_NAME, journal.LOCK_NAME]

    def test_import_notes_survive(self, host):
        journal.append(host, [_tuning(), {"imported": "source", "until": 5.0}])
        journal._compact(journal.journal_path(host))
        assert journal.imported_sources(host) == {"source": 5.0}


class TestEvict:
    def test_only_the_earlier_tunings_of_that_kernel_are_void(self, host):
        journal.append(host, [_tuning("a", "a1"), _tuning("b", "b1")])
        assert journal.evict(host, "a")
        assert _variants(host) == ["b1"]
        journal.append(host, [_tuning("a", "a2")])
        assert _variants(host) == ["b1", "a2"]
        journal._compact(journal.journal_path(host))
        assert _variants(host) == ["b1", "a2"]

    def test_without_a_journal_none_is_made(self, host):
        assert journal.evict(host, "a")
        assert not os.path.exists(host)


class TestImportNote:
    def test_a_source_is_written_once(self, host):
        for _ in range(2):
            assert journal.append(host, [_tuning(), {"imported": "s", "until": 1.0}], unless_imported="s")
        assert len(journal.read_tunings(host)) == 1

    def test_a_kernel_that_is_called_imported_is_no_note(self, host):
        journal.append(host, [_tuning('"imported"')])
        assert journal.imported_sources(host) == {}


class TestInTheCache:
    def test_paths_stay_far_below_the_limit_of_windows(self, cache_root, monkeypatch):
        """The path of one record had about 330 characters, which file managers and many programs on Windows cannot open."""
        monkeypatch.setattr(cache_base, "hw_fingerprint", lambda: "cpu_" + "x" * 200)
        cache = ktc.KernelTuningCache(path=cache_base.host_dir_of(str(cache_root), "cpu_" + "x" * 200))
        cache.update("kernel" * 40, axes=["n"], regions=[{"n_max": None, "variant": "v"}])
        below = [str(path.relative_to(cache_root)) for path in cache_root.rglob("*") if "h-" in str(path)]
        assert below
        assert max(map(len, below)) <= 40

    def test_records_name_their_kernel_hardware_and_environment(self, cache_root):
        cache = ktc.KernelTuningCache()
        cache.update("k", axes=["n"], regions=[{"n_max": None, "variant": "v"}])
        with open(journal.journal_path(cache._path), "rb") as f:
            header, record = (jsonlib.loads(line) for line in f.read().splitlines())
        assert header["journal"] == 1
        assert (record["kernel_name"], record["hw_fingerprint"], record["schema_version"]) == ("k", ktc.hw_fingerprint(), ktc.SCHEMA_VERSION)
        assert record["provenance"]
