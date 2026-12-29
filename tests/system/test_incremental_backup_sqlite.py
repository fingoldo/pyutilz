"""Incremental backup of SQLite databases: a restored database holds the rows of the live one, whatever its name, its journal mode and its logs."""

from __future__ import annotations

import logging
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest

from pyutilz.system import incremental_backup as ib


@pytest.fixture
def live(tmp_path: Path) -> Path:
    """An empty data directory."""
    root = tmp_path / "live"
    root.mkdir()
    return root


def _connect(path: Path, wal: bool = False) -> sqlite3.Connection:
    """An autocommit connection to a new or existing database, in WAL mode when asked."""
    con = sqlite3.connect(str(path), isolation_level=None)
    if wal:
        assert con.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    return con


def _write(con: sqlite3.Connection, value: str, rows: int = 50) -> None:
    """Replace the content of table `t` by `rows` rows holding `value`, in one transaction."""
    con.execute("BEGIN")
    con.execute("CREATE TABLE IF NOT EXISTS t (x TEXT)")
    con.execute("DELETE FROM t")
    con.executemany("INSERT INTO t VALUES (?)", [(value,)] * rows)
    con.execute("COMMIT")


def _rows(path: Path) -> List[Tuple[str, int]]:
    """Each value of table `t` with its number of rows, read the way an application opens the file."""
    with closing(sqlite3.connect(str(path))) as con:
        return con.execute("SELECT x, count(*) FROM t GROUP BY x ORDER BY x").fetchall()


def _files(root: Path) -> Dict[str, bytes]:
    """Every file under `root` with its bytes."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _backup(live: Path, dest: Path, tmp_path: Path) -> ib.Manifest:
    """One folder backup run of `live` under the label `d`; returns the manifest."""
    staging = tmp_path / "staging"
    staging.mkdir(exist_ok=True)
    manifest_path = dest / ib.FOLDER_MANIFEST
    manifest = ib.load_manifest(manifest_path)
    changes = ib.find_changes([ib.BackupTarget("d", live)], manifest, staging)
    ib.copy_to_folder(dest, changes, manifest, manifest_path, ib.utc_day())
    return manifest


def _store_raw(files: List[Path], dest: Path) -> None:
    """Archive the files byte for byte with entries as they were written before `snapshot` was recorded."""
    manifest_path = dest / ib.FOLDER_MANIFEST
    manifest = ib.load_manifest(manifest_path)
    changes = [ib.Candidate(f"d/{path.name}", path, ib.file_sha256(path), path.stat().st_size) for path in files]
    ib.copy_to_folder(dest, changes, manifest, manifest_path, ib.utc_day())
    for entry in manifest.values():
        entry.pop("snapshot", None)
    ib.save_manifest(manifest_path, manifest)


def test_a_restored_wal_database_has_the_rows_of_the_live_one(live: Path, tmp_path: Path) -> None:
    """The first run sees the log of an open database, the second one the closed database: the old log must not be replayed into the newer copy."""
    dest, out = tmp_path / "share", tmp_path / "restored"
    with closing(_connect(live / "a.db", wal=True)) as con:
        _write(con, "old")
        assert (live / "a.db-wal").stat().st_size > 0
        assert list(_backup(live, dest, tmp_path)) == ["d/a.db"]
        _write(con, "new")
    assert not (live / "a.db-wal").exists()
    manifest = _backup(live, dest, tmp_path)
    assert list(manifest) == ["d/a.db"] and manifest["d/a.db"]["snapshot"] is True
    assert ib.restore_from_folder(dest, out) == 1
    assert _rows(out / "d" / "a.db") == _rows(live / "a.db") == [("new", 50)]


def test_logs_that_an_older_backup_stored_beside_a_snapshot_are_not_restored(live: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    dest, out = tmp_path / "share", tmp_path / "restored"
    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
    with closing(_connect(live / "a.db", wal=True)) as con:
        _write(con, "old")
        ib.snapshot_sqlite(live / "a.db", first / "a.db")
        shutil.copyfile(live / "a.db-wal", first / "a.db-wal")
        shutil.copyfile(live / "a.db-shm", first / "a.db-shm")
        _store_raw([first / "a.db", first / "a.db-wal", first / "a.db-shm"], dest)
        _write(con, "new")
    ib.snapshot_sqlite(live / "a.db", second / "a.db")
    _store_raw([second / "a.db"], dest)
    assert sorted(ib.load_manifest(dest / ib.FOLDER_MANIFEST)) == ["d/a.db", "d/a.db-shm", "d/a.db-wal"]
    with caplog.at_level("WARNING", logger=ib.__name__):
        assert ib.restore_from_folder(dest, out) == 1
    assert list(_files(out)) == ["d/a.db"]
    assert _rows(out / "d" / "a.db") == [("new", 50)]
    assert [record.getMessage() for record in caplog.records] == [
        "not restoring 2 SQLite log file(s) whose content the stored database has, e.g. d/a.db-shm; d/a.db-wal"
    ]


def test_a_file_named_like_a_log_of_an_ordinary_file_is_stored_and_never_lost(live: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """`trip-journal` beside `trip` has the name SQLite would give a log. It may also belong to a database that was copied raw, so an older one is renamed."""
    dest = tmp_path / "share"
    (live / "trip").write_bytes(b"day one")
    (live / "trip-journal").write_bytes(b"what we saw")
    assert sorted(_backup(live, dest, tmp_path)) == ["d/trip", "d/trip-journal"]
    with caplog.at_level("WARNING", logger=ib.__name__):
        assert ib.restore_from_folder(dest, tmp_path / "one") == 2
    assert not caplog.records
    assert _files(tmp_path / "one" / "d") == {"trip": b"day one", "trip-journal": b"what we saw"}
    (live / "trip").write_bytes(b"day two")
    _backup(live, dest, tmp_path)
    with caplog.at_level("WARNING", logger=ib.__name__):
        assert ib.restore_from_folder(dest, tmp_path / "two") == 2
    assert _files(tmp_path / "two" / "d") == {"trip": b"day two", "trip-journal.older": b"what we saw"}
    assert ["d/trip-journal.older" in record.getMessage() for record in caplog.records] == [True]


def test_restore_refuses_a_folder_whose_log_would_be_replayed_into_the_restored_database(live: Path, tmp_path: Path) -> None:
    dest, out = tmp_path / "share", tmp_path / "restored"
    with closing(_connect(live / "a.db")) as con:
        _write(con, "new")
    _backup(live, dest, tmp_path)
    (out / "d").mkdir(parents=True)
    (out / "d" / "a.db-wal").write_bytes(b"left by the database that was here")
    with pytest.raises(ValueError, match=r"a\.db-wal"):
        ib.restore_from_folder(dest, out)
    assert list(_files(out)) == ["d/a.db-wal"]
    (out / "d" / "a.db-wal").write_bytes(b"")
    assert ib.restore_from_folder(dest, out) == 1
    assert _rows(out / "d" / "a.db") == [("new", 50)]


@pytest.mark.parametrize(
    "name",
    [
        "C#/data.db",
        "sales#2026.db",
        "a%41.db",
        "with space.db",
        "DATA.DB",
        "history",
        "кассы.sqlite3",
        pytest.param("what?.db", marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows does not allow ? in a file name")),
    ],
)
def test_a_database_keeps_its_rows_whatever_it_is_called(name: str, live: Path, tmp_path: Path) -> None:
    dest, out = tmp_path / "share", tmp_path / "restored"
    path = live / name
    path.parent.mkdir(exist_ok=True)
    with closing(_connect(path)) as con:
        _write(con, "kept")
    before = _files(live)
    manifest = _backup(live, dest, tmp_path)
    assert _files(live) == before, "the backup changed the directory it reads"
    assert {rel: entry["snapshot"] for rel, entry in manifest.items()} == {f"d/{name}": True}
    assert ib.restore_from_folder(dest, out) == 1
    assert _rows(out / "d" / name) == [("kept", 50)]
    assert _rows(ib.snapshot_tree(live, tmp_path / "trees", stamp="s") / name) == [("kept", 50)]


@pytest.mark.parametrize(
    ("absolute", "uri"),
    [
        ("D:/a b/C#/50%.db", "file:///D:/a%20b/C%23/50%25.db?mode=ro"),  # audit-exempt: hardcoded_absolute_path_in_test -- text to convert, not opened
        ("/srv/what?.db", "file:///srv/what%3F.db?mode=ro"),
        ("//host/share/x.db", "file:////host/share/x.db?mode=ro"),
    ],
)
def test_the_uri_names_the_file_on_a_drive_from_the_root_and_on_a_share(absolute: str, uri: str) -> None:
    assert ib._read_only_uri(absolute) == uri


def test_files_that_sqlite_refuses_are_kept_byte_for_byte(live: Path, tmp_path: Path) -> None:
    """A `.db` file of another program, and a database cut short: neither can go through the online backup API."""
    (live / "Thumbs.db").write_bytes(b"not a database, " * 100)
    with closing(_connect(live / "whole.db")) as con:
        _write(con, "x", rows=2000)
    (live / "cut.db").write_bytes((live / "whole.db").read_bytes()[:5000])
    (live / "whole.db").unlink()
    (live / "z last.txt").write_bytes(b"sorted after them")
    dest, out = tmp_path / "share", tmp_path / "restored"
    manifest = _backup(live, dest, tmp_path)
    assert {rel: entry.get("snapshot") for rel, entry in manifest.items()} == {"d/Thumbs.db": False, "d/cut.db": False, "d/z last.txt": None}
    assert ib.restore_from_folder(dest, out) == 3
    assert _files(out / "d") == _files(live)
    assert _files(ib.snapshot_tree(live, tmp_path / "trees", stamp="s")) == _files(live)


def test_a_tree_snapshot_has_the_live_rows_and_no_logs(live: Path, tmp_path: Path) -> None:
    with closing(_connect(live / "a.db", wal=True)) as con:
        _write(con, "only in the log")
        made = ib.snapshot_tree(live, tmp_path / "trees", stamp="s")
    assert list(_files(made)) == ["a.db"]
    assert _rows(made / "a.db") == [("only in the log", 50)]


def test_a_database_that_stays_locked_is_skipped_and_the_rest_is_kept(
    live: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`Connection.backup` retries a locked database for ever; one busy program must not stop the whole backup, or this test until its time is up."""
    monkeypatch.setattr(ib, "LOCK_WAIT_SECONDS", 0.3)
    (live / "b.txt").write_bytes(b"kept")
    with closing(_connect(live / "a.db")) as con:
        _write(con, "x")
        con.execute("BEGIN EXCLUSIVE")
        with caplog.at_level("WARNING", logger=ib.__name__):
            manifest = _backup(live, tmp_path / "share", tmp_path)
        con.execute("ROLLBACK")
    assert list(manifest) == ["d/b.txt"]
    assert [record.getMessage() for record in caplog.records] == [f"1 file(s) NOT in this backup, cannot be read: {live / 'a.db'}: database is locked"]
    assert sorted(_backup(live, tmp_path / "share", tmp_path)) == ["d/a.db", "d/b.txt"]


@pytest.fixture
def crashed(live: Path, tmp_path: Path) -> Iterator[Path]:
    """A database as a crash leaves it: half a transaction in the file and the journal that undoes it beside the file."""
    work = tmp_path / "work.db"
    with closing(_connect(work)) as con:
        _write(con, "committed", rows=3000)
        con.execute("PRAGMA cache_size=1")
        con.execute("BEGIN")
        con.execute("UPDATE t SET x = 'not committed'")
        shutil.copyfile(work, live / "a.db")
        shutil.copyfile(f"{work}-journal", live / "a.db-journal")
        con.execute("ROLLBACK")
    assert b"not committed" in (live / "a.db").read_bytes()
    yield live / "a.db"


def test_a_database_left_by_a_crash_is_recovered_in_the_copy_only(crashed: Path, live: Path, tmp_path: Path) -> None:
    before = _files(live)
    dest, out = tmp_path / "share", tmp_path / "restored"
    assert list(_backup(live, dest, tmp_path)) == ["d/a.db"]
    assert _files(live) == before
    assert ib.restore_from_folder(dest, out) == 1
    assert _rows(out / "d" / "a.db") == [("committed", 3000)]


def test_a_crashed_database_that_changes_while_it_is_copied_is_left_for_the_next_run(crashed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = shutil.copyfile

    def copy_then_recover(src: Any, dst: Any) -> Any:
        """What another program does when it opens the database at this moment: the journal is applied and removed."""
        made = real(src, dst)
        Path(f"{crashed}-journal").unlink(missing_ok=True)
        return made

    monkeypatch.setattr(ib.shutil, "copyfile", copy_then_recover)
    with pytest.raises(sqlite3.OperationalError, match="changed while it was copied"):
        ib.snapshot_sqlite(crashed, tmp_path / "copy.db")
    assert not list(tmp_path.glob("copy.db*"))


def test_a_snapshot_that_fails_leaves_the_earlier_copy_alone_and_never_an_empty_one(live: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy.db"
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        ib.snapshot_sqlite(live / "missing.db", copy)
    assert not list(tmp_path.glob("copy.db*")) and not list(live.iterdir())
    with closing(_connect(live / "a.db")) as con:
        _write(con, "first")
    assert ib.snapshot_sqlite(live / "a.db", copy) == copy
    (live / "a.db").unlink()
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        ib.snapshot_sqlite(live / "a.db", copy)
    assert _rows(copy) == [("first", 50)]
    assert [path.name for path in tmp_path.glob("copy.db*")] == ["copy.db"]


@pytest.mark.parametrize("closed", ["closed", "live"])
def test_a_folder_that_cannot_be_listed_is_reported(
    closed: str, live: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (live / "closed").mkdir()
    (live / "closed" / "secret.txt").write_bytes(b"out of reach")
    (live / "open.txt").write_bytes(b"kept")
    real = ib.os.scandir

    def denied(path: Any = ".") -> Any:
        """`os.scandir` for a user without the right to list `closed`."""
        if Path(path).name == closed:
            raise PermissionError(13, "Permission denied")
        return real(path)

    monkeypatch.setattr(ib.os, "scandir", denied)
    with caplog.at_level(logging.WARNING, logger=ib.__name__):
        changes = ib.find_changes([ib.BackupTarget("d", live)], {}, tmp_path)
    folder = live if closed == "live" else live / closed
    assert "d/open.txt" in [change.rel for change in changes]
    assert changes.unreadable == [f"{folder}: [Errno 13] Permission denied"]
    assert [record.getMessage() for record in caplog.records] == [f"1 file(s) NOT in this backup, cannot be read: {changes.unreadable[0]}"]
