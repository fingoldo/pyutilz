"""Tests of ``cache.old_layout``: tunings that earlier versions stored one to a file are carried over to the journal."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import pytest

from pyutilz.core import jsonlib
from pyutilz.performance.kernel_tuning import cache as ktc
from pyutilz.performance.kernel_tuning.cache import cache_base, journal, old_layout

_KEY = "cpu_Some_CPU_p8l16_gpu-none"
_OTHER = "cpu_Other_CPU_p4l8_gpu-none"
_OLD_KEY = "cpu_Some_CPU_gpu-none"


def _record(key: str, kernel: str, variant: str, day: int = 1, **extra: Any) -> Dict[str, Any]:
    """A record of the layout with one file for each."""
    entry = {"axes": ["n"], "regions": [{"n_max": None, "variant": variant}], "tuned_utc": f"2026-01-{day:02d}T00:00:00+00:00"}
    return {"schema_version": ktc.SCHEMA_VERSION, "hw_fingerprint": key, "kernel_name": kernel, "provenance": {}, "entry": entry, **extra}


def _store(root, key: str, name: str, record: Any, mtime: Optional[float] = None) -> None:
    """Write one old file."""
    path = root / key / "k-1" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(record if isinstance(record, bytes) else jsonlib.dumps_bytes(record))
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _variants(root, key: str = _KEY) -> "list[str]":
    """The variants in the journal of ``key``."""
    return [r["entry"]["regions"][0]["variant"] for r in journal.read_tunings(cache_base.host_dir_of(str(root), key))]


@pytest.fixture
def old_key(monkeypatch):
    """The key that this host had before the core counts were part of it."""
    monkeypatch.setattr(cache_base, "legacy_hw_fingerprint", lambda: _OLD_KEY)


def _import(root) -> None:
    """What the first load of a cache does."""
    old_layout.import_old_layout(cache_base.host_dir_of(str(root), _KEY), str(root), _KEY)


class TestImport:
    def test_all_three_sources_are_taken_over_oldest_first(self, tmp_path, old_key):
        monolith = {"schema_version": ktc.SCHEMA_VERSION, "hw_fingerprint": _KEY, "provenance": {}, "kernels": {"m": _record(_KEY, "m", "monolith")["entry"]}}
        (tmp_path / f"{_KEY}.json").write_bytes(jsonlib.dumps_bytes(monolith))
        _store(tmp_path, _OLD_KEY, "a.json", _record(_OLD_KEY, "k", "old key"))
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "own"))
        _import(tmp_path)
        assert _variants(tmp_path) == ["monolith", "old key", "own"]

    def test_it_happens_once_and_the_old_files_stay(self, tmp_path, old_key):
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "a"))
        _import(tmp_path)
        _import(tmp_path)
        assert _variants(tmp_path) == ["a"]
        assert (tmp_path / _KEY / "k-1" / "a.json").exists()

    def test_the_older_file_comes_first(self, tmp_path, old_key):
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "newer"), mtime=2000)
        _store(tmp_path, _KEY, "b.json", _record(_KEY, "k", "older"), mtime=1000)
        _import(tmp_path)
        assert _variants(tmp_path) == ["older", "newer"]

    @pytest.mark.parametrize(
        "record",
        [
            b"{half",
            [1],
            _record(_OTHER, "k", "of another host"),
            _record(_KEY, "k", "of another schema", schema_version=-1),
            _record(_KEY, "", "without a kernel"),
            {**_record(_KEY, "k", "x"), "entry": None},
        ],
        ids=["damaged", "no object", "other host", "other schema", "no kernel", "no entry"],
    )
    def test_what_readers_would_refuse_is_left_out(self, tmp_path, old_key, record):
        _store(tmp_path, _KEY, "bad.json", record)
        _store(tmp_path, _KEY, "good.json", _record(_KEY, "k", "good"))
        _import(tmp_path)
        assert _variants(tmp_path) == ["good"]

    def test_a_host_without_old_files_gets_no_journal_and_no_probe(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cache_base, "legacy_hw_fingerprint", lambda: pytest.fail("the old key was worked out for nothing"))
        _import(tmp_path)
        assert os.listdir(tmp_path) == []

    def test_a_cache_at_a_path_of_the_callers_choice_imports_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PYUTILZ_KERNEL_CACHE_DIR", str(tmp_path / "usual"))
        key = ktc.hw_fingerprint()
        _store(tmp_path / "usual", key, "a.json", _record(key, "k", "a"))
        assert ktc.KernelTuningCache(path=str(tmp_path / "own")).lookup("k", n=1) is None
        assert ktc.KernelTuningCache().lookup("k", n=1) == {"variant": "a"}


class TestConvert:
    def test_every_host_is_converted_and_only_then_removed(self, tmp_path):
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "a"))
        _store(tmp_path, _OTHER, "a.json", _record(_OTHER, "k", "b"))
        assert ktc.convert_old_layout(str(tmp_path)) == {_KEY: 1, _OTHER: 1}
        assert (tmp_path / _KEY).is_dir()
        assert ktc.convert_old_layout(str(tmp_path), remove=True) == {_KEY: 0, _OTHER: 0}
        assert not (tmp_path / _KEY).exists()
        assert (_variants(tmp_path), _variants(tmp_path, _OTHER)) == (["a"], ["b"])

    def test_a_directory_whose_host_cannot_be_told_and_foreign_files_are_left_alone(self, tmp_path):
        _store(tmp_path, _OLD_KEY, "a.json", _record(_OLD_KEY, "k", "a"))
        _store(tmp_path, "mine", "a.json", {})
        assert ktc.convert_old_layout(str(tmp_path), remove=True) == {}
        assert sorted(os.listdir(tmp_path)) == sorted([_OLD_KEY, "mine"])

    def test_what_an_older_version_wrote_after_the_import_is_carried_over_before_the_removal(self, tmp_path, old_key):
        """A process with the older code may still run when the host switches; its tunings must not go with the directory."""
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "a"), mtime=1000)
        _import(tmp_path)
        _store(tmp_path, _KEY, "b.json", _record(_KEY, "k", "late", day=2), mtime=2000)
        ktc.convert_old_layout(str(tmp_path), remove=True)
        assert _variants(tmp_path) == ["a", "late"]
        assert not (tmp_path / _KEY).exists()

    def test_a_directory_whose_records_could_not_be_stored_is_kept(self, tmp_path, monkeypatch):
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "a"))
        monkeypatch.setattr(journal, "append", lambda *_a, **_k: False)
        ktc.convert_old_layout(str(tmp_path), remove=True)
        assert (tmp_path / _KEY / "k-1" / "a.json").exists()


class TestFilesOfOtherPrograms:
    """``host_cache_dir()`` is public, and mlframe keeps the durations of its stages there."""

    def _foreign(self, root, key: str, text: str = '{"stage": 1.5}') -> None:
        (root / key).mkdir(parents=True, exist_ok=True)
        (root / key / "durations.json").write_text(text, encoding="utf-8")

    def _new(self, root, key: str = _KEY):
        return root / os.path.basename(cache_base.host_dir_of(str(root), key)) / "durations.json"

    def test_it_is_copied_to_the_new_directory_at_the_first_load(self, tmp_path, old_key):
        self._foreign(tmp_path, _KEY)
        _import(tmp_path)
        assert self._new(tmp_path).read_text(encoding="utf-8") == '{"stage": 1.5}'

    def test_a_file_that_is_in_the_new_directory_is_not_overwritten(self, tmp_path, old_key):
        self._foreign(tmp_path, _KEY)
        self._new(tmp_path).parent.mkdir(parents=True)
        self._new(tmp_path).write_text("newer", encoding="utf-8")
        _import(tmp_path)
        assert self._new(tmp_path).read_text(encoding="utf-8") == "newer"

    def test_removal_takes_the_records_and_the_copied_file(self, tmp_path):
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "a"))
        self._foreign(tmp_path, _KEY)
        ktc.convert_old_layout(str(tmp_path), remove=True)
        assert not (tmp_path / _KEY).exists()
        assert self._new(tmp_path).exists()

    def test_removal_keeps_what_the_new_directory_does_not_hold(self, tmp_path):
        _store(tmp_path, _KEY, "a.json", _record(_KEY, "k", "a"))
        _store(tmp_path, _KEY, "notes.txt", b"someone else")
        self._foreign(tmp_path, _KEY, "old history")
        self._new(tmp_path).parent.mkdir(parents=True)
        self._new(tmp_path).write_text("newer", encoding="utf-8")
        ktc.convert_old_layout(str(tmp_path), remove=True)
        assert (tmp_path / _KEY / "durations.json").read_text(encoding="utf-8") == "old history"
        assert (tmp_path / _KEY / "k-1" / "notes.txt").exists()
        assert not (tmp_path / _KEY / "k-1" / "a.json").exists()
