"""What ``pyutilz.data.pandaslib.io_ops`` does to the files on disk: which ones it merges and in what order, that no row is lost when the joint file lies
among its own sources, where a re-saved file goes, and which pickles it refuses to load."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from pyutilz.core.safe_pickle import PickleVerificationError, verify_sidecar, write_sidecar
from pyutilz.data.pandaslib import io_ops, read_stats_from_multiple_files


def _names(folder: Path) -> list[str]:
    return sorted(entry.name for entry in folder.iterdir())


def _part(folder: Path, name: str, *values: int) -> Path:
    path = folder / name
    pd.DataFrame({"id": values, "v": [value * 10 for value in values]}).to_pickle(path)
    return path


def _merge(folder: Path, **kwargs: Any) -> Any:
    options: dict[str, Any] = {"joint_file_name": str(folder / "joint"), "folder": str(folder), **kwargs}
    return read_stats_from_multiple_files(**options)


class TestJointFileAmongItsSources:
    @pytest.mark.parametrize("set_index", [None, "id"])
    @pytest.mark.parametrize("kind", ["pickle", "csv", "parquet"])
    def test_repeated_calls_that_delete_their_sources_accumulate_every_row(self, tmp_path: Path, kind: str, set_index: str | None) -> None:
        if kind == "parquet":
            pytest.importorskip("pyarrow")
        extension = {"pickle": "pckl"}.get(kind, kind)
        for number in (1, 2, 3):
            part = pd.DataFrame({"id": [number, number + 10], "v": [number * 0.5, number * 1.5]})
            path = tmp_path / f"a_{number}.{extension}"
            part.to_csv(path, index=False) if kind == "csv" else getattr(part, f"to_{kind}")(path)
            merged = _merge(
                tmp_path, template=f"*.{extension}", read_fcn=f"read_{kind}", write_fcn=f"to_{kind}", write_extension=extension, delete_after=True, set_index=set_index
            )
            assert _names(tmp_path) == [f"joint.{extension}"]
        rows = merged.reset_index() if set_index else merged
        assert sorted(rows.columns) == ["id", "v"]
        assert rows["id"].tolist() == [1, 11, 2, 12, 3, 13]
        assert rows["v"].tolist() == [0.5, 1.5, 1.0, 3.0, 1.5, 4.5]
        on_disk = getattr(pd, f"read_{kind}")(tmp_path / f"joint.{extension}")
        assert len(on_disk) == 6

    def test_a_call_without_new_files_keeps_the_joint_file(self, tmp_path: Path) -> None:
        _part(tmp_path, "a.pckl", 1, 2)
        _merge(tmp_path, delete_after=True)
        again = _merge(tmp_path, delete_after=True)
        assert again["id"].tolist() == [1, 2]
        assert pd.read_pickle(tmp_path / "joint.pckl")["id"].tolist() == [1, 2]

    def test_earlier_rows_keep_the_name_of_the_file_they_came_from(self, tmp_path: Path) -> None:
        for name, value in (("a.pckl", 1), ("b.pckl", 2)):
            _part(tmp_path, name, value)
            merged = _merge(tmp_path, delete_after=True, sentinel_field="source")
        assert merged["source"].tolist() == ["a.pckl", "b.pckl"]
        assert "source1" not in merged.columns

    def test_the_joint_file_does_not_count_towards_the_limit(self, tmp_path: Path) -> None:
        for value in (1, 2, 3):
            _part(tmp_path, f"a_{value}.pckl", value)
        assert _merge(tmp_path, delete_after=True, max_files=1)["id"].tolist() == [1]
        assert _merge(tmp_path, delete_after=True, max_files=1)["id"].tolist() == [1, 2]
        assert _names(tmp_path) == ["a_3.pckl", "joint.pckl"]

    def test_a_repeated_call_that_keeps_its_sources_says_that_rows_repeat(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        _part(tmp_path, "a.pckl", 1)
        with caplog.at_level(logging.WARNING):
            assert len(_merge(tmp_path)) == 1
            assert not caplog.records
            assert len(_merge(tmp_path)) == 2
        assert any("merged again" in record.getMessage() for record in caplog.records)
        caplog.clear()
        assert len(_merge(tmp_path, exclude="joint")) == 1
        assert not caplog.records

    def test_a_write_that_fails_halfway_loses_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _part(tmp_path, "a.pckl", 1)
        _merge(tmp_path, delete_after=True)
        _part(tmp_path, "b.pckl", 2)

        def full_disk(self: pd.DataFrame, path: str) -> None:
            Path(path).write_bytes(b"half")
            raise OSError("No space left on device")

        monkeypatch.setattr(pd.DataFrame, "to_pickle", full_disk)
        with pytest.raises(OSError, match="No space left"):
            _merge(tmp_path, delete_after=True)
        assert _names(tmp_path) == ["b.pckl", "joint.pckl"]
        assert pd.read_pickle(tmp_path / "joint.pckl")["id"].tolist() == [1]


class TestWhichFilesAreMerged:
    def test_files_are_taken_in_the_order_of_their_names(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        for value in (1, 2, 3):
            _part(tmp_path, f"a_{value}.pckl", value)
        listed = io_ops.glob.glob
        monkeypatch.setattr(io_ops.glob, "glob", lambda pattern: sorted(listed(pattern), reverse=True))
        assert _merge(tmp_path, joint_file_name=str(tmp_path / "out"), template="a_*.pckl")["id"].tolist() == [1, 2, 3]
        assert _merge(tmp_path, joint_file_name=str(tmp_path / "out"), template="a_*.pckl", max_files=2)["id"].tolist() == [1, 2]

    @pytest.mark.parametrize("max_files", [0, -1])
    def test_a_limit_of_no_files_reads_and_deletes_nothing(self, tmp_path: Path, max_files: int) -> None:
        _part(tmp_path, "a.pckl", 1)
        assert _merge(tmp_path, max_files=max_files, delete_after=True) is None
        assert _names(tmp_path) == ["a.pckl"]

    def test_the_name_of_the_folder_does_not_exclude_its_files(self, tmp_path: Path) -> None:
        folder = tmp_path / "joint_runs"
        folder.mkdir()
        _part(folder, "a.pckl", 1)
        _part(folder, "joint_old.pckl", 2)
        assert _merge(folder, joint_file_name=str(tmp_path / "out"), exclude="joint")["id"].tolist() == [1]

    def test_a_folder_with_brackets_in_its_name_is_read(self, tmp_path: Path) -> None:
        folder = tmp_path / "run[1]"
        folder.mkdir()
        _part(folder, "a.pckl", 1)
        _part(folder, "b.pckl", 2)
        assert _merge(folder, exclude="b.")["id"].tolist() == [1]

    def test_a_merge_without_files_says_why(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        _part(tmp_path, "test_1.pckl", 1)
        _part(tmp_path, "test_2.pckl", 2)
        with caplog.at_level(logging.WARNING, logger=io_ops.logger.name):
            assert _merge(tmp_path, exclude="test") is None
            assert _merge(tmp_path, template="*.parquet") is None
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 2
        assert all(str(tmp_path) in message for message in messages)
        assert "all 2 that match '*.pckl' are left out by exclude='test'" in messages[0]
        assert "none matches '*.parquet'" in messages[1]

    def test_a_merge_with_files_is_quiet(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        _part(tmp_path, "a.pckl", 1)
        with caplog.at_level(logging.WARNING, logger=io_ops.logger.name):
            _merge(tmp_path, delete_after=True)
            _merge(tmp_path, delete_after=True)  # only the joint file is there now
        assert caplog.records == []

    def test_only_a_pandas_reader_is_called(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="read_fcn"):
            _merge(tmp_path, read_fcn="eval")


class TestWhereAFileIsSavedAgain:
    @pytest.mark.parametrize(
        ("name", "extension", "written"),
        [
            ("features", "pckl", ["features", "features.pckl"]),
            ("a.b.pckl", "pckl", ["a.b.pckl"]),
            ("a.pckl.gz", "pckl.gz", ["a.pckl.gz"]),
            ("a.csv", "pckl", ["a.csv", "a.pckl"]),
        ],
    )
    def test_it_goes_beside_its_source(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, extension: str, written: list[str]) -> None:
        folder, elsewhere = tmp_path / "v1.2", tmp_path / "cwd"
        folder.mkdir()
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        (folder / name).write_bytes(b"old")
        io_ops._optimize_and_maybe_resave(pd.DataFrame({"v": [1, 2, 3]}), str(folder / name), 1.0, "to_pickle", extension, True, 0.0, 0.0)
        assert _names(folder) == written
        assert _names(elsewhere) == []
        assert pd.read_pickle(folder / written[-1])["v"].tolist() == [1, 2, 3]


class TestPickleChecksums:
    @pytest.fixture
    def changed(self, tmp_path: Path) -> Path:
        """A pickle that is not the one its checksum file was made for."""
        path = _part(tmp_path, "a.pckl", 1)
        write_sidecar(str(path))
        return _part(tmp_path, "a.pckl", 2)

    def test_a_file_that_does_not_match_is_refused(self, changed: Path) -> None:
        with pytest.raises(PickleVerificationError):
            io_ops.load_df(str(changed), 0)
        with pytest.raises(PickleVerificationError):
            _merge(changed.parent, delete_after=True)
        assert changed.exists()

    def test_a_file_that_matches_or_has_no_checksum_is_loaded(self, tmp_path: Path) -> None:
        plain, checked = _part(tmp_path, "a.pckl", 1), _part(tmp_path, "b.pckl", 2)
        write_sidecar(str(checked))
        assert [io_ops.load_df(str(path), 0)["id"].tolist() for path in (plain, checked)] == [[1], [2]]
        assert _merge(tmp_path, template="*")["id"].tolist() == [1, 2]

    def test_a_file_written_again_gets_a_new_checksum(self, changed: Path) -> None:
        io_ops._optimize_and_maybe_resave(pd.DataFrame({"v": [3]}), str(changed), 1.0, "to_pickle", "pckl", True, 0.0, 0.0)
        assert verify_sidecar(str(changed))
        assert io_ops.load_df(str(changed), 0)["v"].tolist() == [3]

    def test_the_checksum_goes_with_its_file(self, tmp_path: Path) -> None:
        path = _part(tmp_path, "a.pckl", 1)
        write_sidecar(str(path))
        _merge(tmp_path, delete_after=True)
        assert _names(tmp_path) == ["joint.pckl"]


@pytest.mark.skipif(os.name != "posix", reason="file modes and links as POSIX has them")
class TestWrittenInPlace:
    def test_the_mode_of_the_file_and_the_link_to_it_stay(self, tmp_path: Path) -> None:
        real, link = _part(tmp_path, "real.pckl", 1), tmp_path / "link.pckl"
        real.chmod(0o640)
        link.symlink_to(real)
        io_ops._write_frame(pd.DataFrame({"v": [5]}), str(link), "to_pickle")
        assert link.is_symlink()
        assert real.stat().st_mode & 0o777 == 0o640
        assert pd.read_pickle(real)["v"].tolist() == [5]


def test_reading_parquet_without_pyarrow_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(io_ops._facade, "dataset", None)
    with pytest.raises(ImportError, match=r"pyutilz\[pandas\]"):
        io_ops.read_parquet_with_pyarrow("data.parquet", 10)
