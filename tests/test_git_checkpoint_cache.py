"""Tests for pyutilz.data.git_checkpoint_cache."""

from __future__ import annotations

import gzip
import logging
import sqlite3
from contextlib import closing

import pytest

from pyutilz.core import jsonlib
from pyutilz.data.git_checkpoint_cache import (
    read_bytes_with_checkpoint_fallback,
    read_json_with_checkpoint_fallback,
    write_bytes_checkpoint,
    write_json_checkpoint,
)
from pyutilz.system import incremental_backup


def test_json_checkpoint_round_trips(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    obj = {"a": 1, "b": {"c": [1, 2, 3]}}
    write_json_checkpoint(obj, checkpoint_path)

    restored = jsonlib.loads(gzip.decompress(checkpoint_path.read_bytes()).decode("utf-8"))
    assert restored == obj


def test_json_checkpoint_is_deterministic_sort_keys():
    # A dict written in two different key orders must produce byte-identical checkpoints - callers
    # rely on this for `git diff` to show only real content changes, never key-order churn.
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        from pathlib import Path

        p1 = Path(d) / "a.json.gz"
        p2 = Path(d) / "b.json.gz"
        write_json_checkpoint({"z": 1, "a": 2}, p1)
        write_json_checkpoint({"a": 2, "z": 1}, p2)
        assert p1.read_bytes() == p2.read_bytes()


def test_read_json_prefers_live_cache_when_present(tmp_path):
    cache_path = tmp_path / "cache.json"
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    cache_path.write_text(jsonlib.dumps({"live": True}), encoding="utf-8")
    write_json_checkpoint({"live": False}, checkpoint_path)

    assert read_json_with_checkpoint_fallback(cache_path, checkpoint_path) == {"live": True}


def test_read_json_restores_from_checkpoint_when_cache_missing(tmp_path):
    cache_path = tmp_path / "missing" / "cache.json"
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    write_json_checkpoint({"restored": True}, checkpoint_path)

    result = read_json_with_checkpoint_fallback(cache_path, checkpoint_path)
    assert result == {"restored": True}
    # Restore also writes the live cache back out, so a second read doesn't need the checkpoint.
    assert cache_path.exists()
    assert jsonlib.loads(cache_path.read_text(encoding="utf-8")) == {"restored": True}


def test_read_json_restores_from_checkpoint_when_cache_is_empty(tmp_path):
    cache_path = tmp_path / "cache.json"
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    cache_path.write_text("", encoding="utf-8")
    write_json_checkpoint({"restored": True}, checkpoint_path)

    assert read_json_with_checkpoint_fallback(cache_path, checkpoint_path) == {"restored": True}


def test_read_json_returns_none_when_neither_exists(tmp_path):
    cache_path = tmp_path / "cache.json"
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    assert read_json_with_checkpoint_fallback(cache_path, checkpoint_path) is None


def test_bytes_checkpoint_round_trips(tmp_path):
    cache_path = tmp_path / "ledger.jsonl"
    checkpoint_path = tmp_path / "ledger_checkpoint.jsonl.gz"
    cache_path.write_bytes(b'{"a": 1}\n{"b": 2}\n')

    write_bytes_checkpoint(cache_path, checkpoint_path)
    assert gzip.decompress(checkpoint_path.read_bytes()) == b'{"a": 1}\n{"b": 2}\n'


def test_bytes_checkpoint_is_a_noop_when_cache_path_does_not_exist(tmp_path):
    cache_path = tmp_path / "missing.jsonl"
    checkpoint_path = tmp_path / "checkpoint.jsonl.gz"
    write_bytes_checkpoint(cache_path, checkpoint_path)
    assert not checkpoint_path.exists()


def test_read_bytes_restores_from_checkpoint_when_cache_missing(tmp_path):
    cache_path = tmp_path / "missing" / "ledger.jsonl"
    checkpoint_path = tmp_path / "checkpoint.jsonl.gz"
    _write_gz(checkpoint_path, b'{"row": 1}\n')

    restored = read_bytes_with_checkpoint_fallback(cache_path, checkpoint_path)
    assert restored is True
    assert cache_path.read_bytes() == b'{"row": 1}\n'


def test_read_bytes_does_nothing_when_live_cache_already_has_content(tmp_path):
    cache_path = tmp_path / "ledger.jsonl"
    checkpoint_path = tmp_path / "checkpoint.jsonl.gz"
    cache_path.write_bytes(b'{"row": "live"}\n')
    _write_gz(checkpoint_path, b'{"row": "stale"}\n')

    restored = read_bytes_with_checkpoint_fallback(cache_path, checkpoint_path)
    assert restored is False
    assert cache_path.read_bytes() == b'{"row": "live"}\n'


def test_read_bytes_returns_false_when_neither_exists(tmp_path):
    cache_path = tmp_path / "missing.jsonl"
    checkpoint_path = tmp_path / "checkpoint.jsonl.gz"
    assert read_bytes_with_checkpoint_fallback(cache_path, checkpoint_path) is False


def _write_gz(path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload))


def test_a_checkpoint_directory_may_already_exist(tmp_path):
    checkpoint_path = tmp_path / "sub" / "checkpoint.json.gz"
    write_json_checkpoint({"a": 1}, checkpoint_path)
    write_json_checkpoint({"a": 2}, checkpoint_path)
    assert jsonlib.loads(gzip.decompress(checkpoint_path.read_bytes()).decode("utf-8")) == {"a": 2}


def test_a_json_checkpoint_stores_indented_text_with_sorted_keys(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    write_json_checkpoint({"b": 1, "a": 2}, checkpoint_path)
    text = gzip.decompress(checkpoint_path.read_bytes()).decode("utf-8")
    assert "\n" in text
    assert text.index('"a"') < text.index('"b"')


def test_a_restored_json_cache_is_indented_with_sorted_keys(tmp_path):
    cache_path = tmp_path / "cache.json"
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    write_json_checkpoint({"b": 1, "a": 2}, checkpoint_path)
    read_json_with_checkpoint_fallback(cache_path, checkpoint_path)
    text = cache_path.read_text(encoding="utf-8")
    assert "\n" in text
    assert text.index('"a"') < text.index('"b"')


def test_a_checkpoint_has_a_zero_gzip_timestamp(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    write_json_checkpoint({"a": 1}, checkpoint_path)
    assert checkpoint_path.read_bytes()[4:8] == b"\x00\x00\x00\x00"


def test_a_bytes_checkpoint_has_a_zero_gzip_timestamp(tmp_path):
    cache_path = tmp_path / "ledger.jsonl"
    cache_path.write_bytes(b"row\n")
    checkpoint_path = tmp_path / "ledger.gz"
    write_bytes_checkpoint(cache_path, checkpoint_path)
    assert checkpoint_path.read_bytes()[4:8] == b"\x00\x00\x00\x00"


def test_a_one_byte_live_json_cache_is_kept(tmp_path):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text("7", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    write_json_checkpoint({"a": 1}, checkpoint_path)
    assert read_json_with_checkpoint_fallback(cache_path, checkpoint_path) == 7


def test_an_empty_live_bytes_cache_is_restored_from_the_checkpoint(tmp_path):
    cache_path = tmp_path / "ledger.jsonl"
    cache_path.write_bytes(b"row\n")
    checkpoint_path = tmp_path / "ledger.gz"
    write_bytes_checkpoint(cache_path, checkpoint_path)
    cache_path.write_bytes(b"")
    assert read_bytes_with_checkpoint_fallback(cache_path, checkpoint_path) is True
    assert cache_path.read_bytes() == b"row\n"


def test_a_one_byte_live_bytes_cache_is_kept(tmp_path):
    cache_path = tmp_path / "ledger.jsonl"
    cache_path.write_bytes(b"row\n")
    checkpoint_path = tmp_path / "ledger.gz"
    write_bytes_checkpoint(cache_path, checkpoint_path)
    cache_path.write_bytes(b"x")
    assert read_bytes_with_checkpoint_fallback(cache_path, checkpoint_path) is False
    assert cache_path.read_bytes() == b"x"


def test_a_checkpoint_in_a_missing_nested_directory_is_written(tmp_path):
    checkpoint_path = tmp_path / "a" / "b" / "checkpoint.json.gz"
    write_json_checkpoint({"a": 1}, checkpoint_path)
    assert jsonlib.loads(gzip.decompress(checkpoint_path.read_bytes()).decode("utf-8")) == {"a": 1}


def test_a_restored_cache_has_sorted_keys_even_when_the_checkpoint_does_not(tmp_path):
    cache_path = tmp_path / "cache.json"
    checkpoint_path = tmp_path / "checkpoint.json.gz"
    _write_gz(checkpoint_path, b'{"b": 1, "a": 2}')
    read_json_with_checkpoint_fallback(cache_path, checkpoint_path)
    text = cache_path.read_text(encoding="utf-8")
    assert text.index('"a"') < text.index('"b"')


def _database(path, rows, journal_mode="wal"):
    """An open connection to a new SQLite database with ``rows`` committed rows."""
    connection = sqlite3.connect(str(path), isolation_level=None)
    connection.execute(f"PRAGMA journal_mode={journal_mode}")
    connection.execute("BEGIN")
    connection.execute("CREATE TABLE verdicts (v INTEGER)")
    connection.executemany("INSERT INTO verdicts VALUES (?)", [(value,) for value in range(rows)])
    connection.execute("COMMIT")
    return connection


def _rows(path):
    with closing(sqlite3.connect(str(path))) as connection:
        return connection.execute("SELECT count(*) FROM verdicts").fetchone()[0]


@pytest.mark.parametrize("journal_mode", ["wal", "delete"])
def test_a_checkpoint_of_an_open_database_has_every_committed_row(tmp_path, journal_mode):
    cache_path, checkpoint_path, restored = tmp_path / "cache.db", tmp_path / "cache.db.gz", tmp_path / "restored" / "cache.db"
    with closing(_database(cache_path, 100, journal_mode)):
        write_bytes_checkpoint(cache_path, checkpoint_path)
        first = checkpoint_path.read_bytes()
        write_bytes_checkpoint(cache_path, checkpoint_path)
    assert checkpoint_path.read_bytes() == first, "an unchanged database must not show up as a change in git"
    assert read_bytes_with_checkpoint_fallback(restored, checkpoint_path) is True
    assert _rows(restored) == 100


def test_the_log_of_a_lost_database_is_not_replayed_into_the_restored_one(tmp_path, caplog):
    live, place, checkpoint_path = tmp_path / "live.db", tmp_path / "place" / "cache.db", tmp_path / "cache.db.gz"
    place.parent.mkdir()
    with closing(_database(live, 100)) as connection:
        write_bytes_checkpoint(live, checkpoint_path)
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("DELETE FROM verdicts WHERE v >= 5")
        (place.parent / "cache.db-wal").write_bytes((tmp_path / "live.db-wal").read_bytes())
    with caplog.at_level(logging.WARNING):
        assert read_bytes_with_checkpoint_fallback(place, checkpoint_path) is True
    assert _rows(place) == 100
    assert any("cache.db-wal" in record.getMessage() for record in caplog.records)


def test_a_locked_database_keeps_the_checkpoint_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(incremental_backup, "LOCK_WAIT_SECONDS", 0.1)
    cache_path, checkpoint_path = tmp_path / "cache.db", tmp_path / "cache.db.gz"
    with closing(_database(cache_path, 3, "delete")) as connection:
        write_bytes_checkpoint(cache_path, checkpoint_path)
        before = checkpoint_path.read_bytes()
        connection.execute("BEGIN EXCLUSIVE")
        connection.execute("INSERT INTO verdicts VALUES (3)")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            write_bytes_checkpoint(cache_path, checkpoint_path)
        connection.execute("ROLLBACK")
    assert checkpoint_path.read_bytes() == before


def test_a_damaged_database_keeps_the_checkpoint_as_it_was(tmp_path):
    cache_path, checkpoint_path = tmp_path / "cache.db", tmp_path / "cache.db.gz"
    _database(cache_path, 5000, "delete").close()
    write_bytes_checkpoint(cache_path, checkpoint_path)
    before = checkpoint_path.read_bytes()
    cache_path.write_bytes(cache_path.read_bytes()[:10_000])
    with pytest.raises(sqlite3.DatabaseError):
        write_bytes_checkpoint(cache_path, checkpoint_path)
    assert checkpoint_path.read_bytes() == before


def test_an_empty_file_does_not_replace_the_checkpoint(tmp_path):
    cache_path, checkpoint_path = tmp_path / "ledger.jsonl", tmp_path / "ledger.jsonl.gz"
    cache_path.write_bytes(b"row\n")
    write_bytes_checkpoint(cache_path, checkpoint_path)
    cache_path.write_bytes(b"")
    write_bytes_checkpoint(cache_path, checkpoint_path)
    assert read_bytes_with_checkpoint_fallback(cache_path, checkpoint_path) is True
    assert cache_path.read_bytes() == b"row\n"
