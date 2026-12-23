"""Tests for ``pyutilz.database.deltalakes``.

``is_local_path`` is public, is used by ``safe_delta_write`` (deltalakes.py:72) to decide whether
a file lock can be taken at all, and was previously never mentioned anywhere under tests/
(audit F20, 2026-09-02) -- a misclassified remote URI silently takes the local-lock path.
"""

import os

import pytest

from pyutilz.database import deltalakes
from pyutilz.database.deltalakes import is_local_path, safe_delta_write


@pytest.mark.parametrize(
    "path",
    [
        "/var/data/table",
        "relative/table",
        "table",
        "file:///var/data/table",
        "",
    ],
)
def test_local_paths_are_local(path):
    assert is_local_path(path) is True


@pytest.mark.parametrize("path", ["s3://bucket/table", "azure://container/table"])
def test_object_store_uris_are_not_local(path):
    assert is_local_path(path) is False


@pytest.mark.parametrize("path", ["gs://bucket/table", "https://example.com/table", "abfss://c@a.dfs.core.windows.net/t"])
def test_other_remote_schemes_are_not_local(path):
    """Any recognised URI scheme that is not "" / "file" is remote -- the function does not need
    an allow-list entry per cloud vendor to refuse the local-lock path."""
    assert is_local_path(path) is False


@pytest.mark.skipif(os.name != "nt", reason="Windows drive-letter parsing is Windows-only behaviour")
def test_windows_drive_letter_is_local_not_a_uri_scheme():
    """``urlparse("R:/data")`` reports scheme "r" -- without the single-letter special case a
    perfectly ordinary Windows path would be classified as a remote store."""
    assert is_local_path(r"R:\data	able") is True  # audit-exempt: hardcoded_absolute_path_in_test -- is_local_path classifies Windows paths; the literal is input data, no filesystem access
    assert is_local_path("C:/data/table") is True  # audit-exempt: hardcoded_absolute_path_in_test -- is_local_path classifies Windows paths; the literal is input data, no filesystem access


@pytest.fixture
def locks_taken(tmp_path, monkeypatch):
    """The lock files that ``safe_delta_write`` creates, which go to a folder of the test."""
    filelock = pytest.importorskip("filelock")
    taken = []

    class RecordingLock(filelock.FileLock):
        def __init__(self, lock_file, *args, **kwargs):
            taken.append(lock_file)
            super().__init__(lock_file, *args, **kwargs)

    (tmp_path / "locks").mkdir()
    monkeypatch.setattr(deltalakes.tempfile, "gettempdir", lambda: str(tmp_path / "locks"))
    monkeypatch.setattr(deltalakes, "FileLock", RecordingLock)
    return taken


class TestOneLockPerTable:
    """Two writers of one table must take the same lock, or they commit to its log at the same time."""

    def test_a_path_and_the_uris_of_it_share_a_lock(self, tmp_path, monkeypatch, locks_taken):
        table = tmp_path / "my table"
        monkeypatch.chdir(tmp_path)
        uri = table.as_uri()
        for spelling in (str(table), uri, uri.replace("file:///", "file://localhost/"), "my table", str(tmp_path / "x" / ".." / "my table")):
            safe_delta_write(spelling, lambda: None)
        assert len(locks_taken) == 5
        assert len(set(locks_taken)) == 1

    def test_a_link_to_a_table_shares_its_lock(self, tmp_path, locks_taken):
        (tmp_path / "table").mkdir()
        try:
            (tmp_path / "link").symlink_to(tmp_path / "table", target_is_directory=True)
        except OSError as e:
            pytest.skip(f"this user may not create links: {e}")
        safe_delta_write(str(tmp_path / "table"), lambda: None)
        safe_delta_write(str(tmp_path / "link"), lambda: None)
        assert len(set(locks_taken)) == 1

    def test_tables_of_the_same_name_in_two_folders_do_not_wait_for_each_other(self, tmp_path, locks_taken):
        safe_delta_write(str(tmp_path / "eu" / "orders"), lambda: None)
        safe_delta_write(str(tmp_path / "us" / "orders"), lambda: None)
        assert len(set(locks_taken)) == 2


class TestTimeouts:
    def test_a_timeout_inside_the_operation_does_not_say_that_the_write_was_skipped(self, tmp_path, locks_taken):
        """The operation has done a part of its work by then, so a caller must not repeat it as if nothing had happened."""

        def operation():
            raise deltalakes.Timeout("a lock that the operation needs")

        with pytest.raises(deltalakes.Timeout, match="a lock that the operation needs"):
            safe_delta_write(str(tmp_path / "table"), operation)

    def test_the_lock_is_free_again_after_an_operation_that_failed(self, tmp_path, locks_taken):
        with pytest.raises(ZeroDivisionError):
            safe_delta_write(str(tmp_path / "table"), lambda: 1 / 0)
        assert safe_delta_write(str(tmp_path / "table"), lambda: "written", lock_timeout=0) == "written"

    def test_a_table_that_someone_else_writes_is_reported_as_skipped(self, tmp_path, locks_taken):
        table = str(tmp_path / "table")
        ran = []

        def operation():
            with pytest.raises(TimeoutError, match="operation was skipped"):
                safe_delta_write(table, lambda: ran.append("inner"), lock_timeout=0)

        safe_delta_write(table, operation)
        assert ran == []
