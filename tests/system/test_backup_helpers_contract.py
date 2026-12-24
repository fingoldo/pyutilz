"""Every helper that stores a copy of a file gives it back as the live one reads.

A hash of the copy proves only that it equals what was read. A database in WAL mode keeps part of its rows in a second file, so the question is what the restored
file shows when it is opened. A new helper gets a row in ``HELPERS``.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pytest

from pyutilz.data import git_checkpoint_cache as checkpoints
from pyutilz.system import incremental_backup as ib


def _to_folder_and_back(live: Path, work: Path) -> Path:
    """One backup run into the same destination each time, then a restore into a folder of its own."""
    staging, dest = work / "staging", work / "dest"
    staging.mkdir(exist_ok=True)
    manifest_path = dest / ib.FOLDER_MANIFEST
    manifest = ib.load_manifest(manifest_path)
    ib.copy_to_folder(dest, ib.find_changes([ib.BackupTarget("d", live.parent)], manifest, staging), manifest, manifest_path, ib.utc_day())
    out = work / f"restored{len(list(work.glob('restored*')))}"
    ib.restore_from_folder(dest, out)
    return out / "d" / live.name


def _snapshot_of_the_tree(live: Path, work: Path) -> Path:
    return ib.snapshot_tree(live.parent, work / "snapshots", stamp=str(len(list(work.glob("snapshots/*"))))) / live.name


def _checkpoint_and_back(live: Path, work: Path) -> Path:
    checkpoints.write_bytes_checkpoint(live, work / "checkpoint.gz")
    restored = work / "restored.db"
    restored.unlink(missing_ok=True)
    assert checkpoints.read_bytes_with_checkpoint_fallback(restored, work / "checkpoint.gz")
    return restored


HELPERS: Dict[str, Callable[[Path, Path], Path]] = {
    "copy_to_folder": _to_folder_and_back,
    "snapshot_tree": _snapshot_of_the_tree,
    "write_bytes_checkpoint": _checkpoint_and_back,
}


@pytest.fixture
def places(tmp_path: Path) -> Tuple[Path, Path]:
    """The live file a.db and a folder for the copies."""
    (tmp_path / "live").mkdir()
    (tmp_path / "work").mkdir()
    return tmp_path / "live" / "a.db", tmp_path / "work"


def _write(con: sqlite3.Connection, value: str) -> None:
    con.execute("BEGIN")
    con.execute("CREATE TABLE IF NOT EXISTS t (x TEXT)")
    con.execute("DELETE FROM t")
    con.executemany("INSERT INTO t VALUES (?)", [(value,)] * 50)
    con.execute("COMMIT")


def _rows(path: Path) -> List[Tuple[str, int]]:
    with closing(sqlite3.connect(str(path))) as con:
        return con.execute("SELECT x, count(*) FROM t GROUP BY x").fetchall()


@pytest.mark.parametrize("journal", ["delete", "wal"])
@pytest.mark.parametrize("helper", sorted(HELPERS))
def test_the_copy_of_an_open_database_shows_its_rows(places: Tuple[Path, Path], helper: str, journal: str) -> None:
    live, work = places
    with closing(sqlite3.connect(str(live), isolation_level=None)) as con:
        assert con.execute(f"PRAGMA journal_mode={journal}").fetchone() == (journal,)
        _write(con, "old")

        assert _rows(HELPERS[helper](live, work)) == [("old", 50)]


@pytest.mark.parametrize("helper", sorted(HELPERS))
def test_a_change_made_between_two_runs_is_in_the_second_copy(places: Tuple[Path, Path], helper: str) -> None:
    live, work = places
    for value in ("old", "new"):
        with closing(sqlite3.connect(str(live), isolation_level=None)) as con:
            con.execute("PRAGMA journal_mode=WAL")
            _write(con, value)
        copy = HELPERS[helper](live, work)

    assert _rows(copy) == [("new", 50)]


@pytest.mark.parametrize("helper", sorted(HELPERS))
def test_a_file_that_only_has_the_suffix_of_a_database_comes_back_byte_for_byte(places: Tuple[Path, Path], helper: str) -> None:
    live, work = places
    live.write_bytes(b"not a database at all\n" * 10)

    assert HELPERS[helper](live, work).read_bytes() == live.read_bytes()
