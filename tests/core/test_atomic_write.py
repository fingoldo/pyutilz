"""``pyutilz.core.atomic_write`` and what writes through it: a file holds its old content or all of the new one, and who may do what with it stays as it was."""

from __future__ import annotations

import errno
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pyutilz.core import atomic_write
from pyutilz.core.atomic_write import replace_content, replace_with_retry
from pyutilz.core.safe_pickle import safe_dump
from pyutilz.core.serialization import atomic_write_bytes, serialize, unserialize
from pyutilz.data import git_checkpoint_cache
from pyutilz.text.strings.configfiles import read_config_file, write_config_file
from tests.symlink_support import make_link

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="access rights and sharing of Windows")


class _InUse:
    """``os.replace`` while somebody has the target open: refused the first ``times`` times."""

    def __init__(self, times: int) -> None:
        self.calls, self._times, self._replace = 0, times, os.replace

    def __call__(self, src, dst) -> None:
        self.calls += 1
        if self.calls <= self._times:
            raise PermissionError(errno.EACCES, "in use", str(dst))
        self._replace(src, dst)


@pytest.fixture
def pauses(monkeypatch):
    taken: list = []
    monkeypatch.setattr(atomic_write.time, "sleep", taken.append)
    return taken


def _names(folder) -> list:
    return sorted(path.name for path in folder.iterdir())


class TestReplaceWithRetry:
    def test_the_retry_backs_off_by_a_growing_tenth_of_a_second(self, monkeypatch, pauses, tmp_path):
        (tmp_path / "a").write_text("content")
        replace = _InUse(3)
        monkeypatch.setattr(os, "replace", replace)
        replace_with_retry(str(tmp_path / "a"), str(tmp_path / "b"))
        assert pauses == [0.01, 0.02, 0.03]
        assert replace.calls == 4 and _names(tmp_path) == ["b"]

    def test_the_retry_budget_is_ten_attempts(self, monkeypatch, pauses):
        replace = _InUse(99)
        monkeypatch.setattr(os, "replace", replace)
        with pytest.raises(PermissionError):
            replace_with_retry("a", "b")
        assert replace.calls == 10 and len(pauses) == 9

    def test_other_errors_are_not_retried(self, monkeypatch, pauses):
        calls = []

        def gone(src, dst):
            calls.append(src)
            raise OSError("disk gone")

        monkeypatch.setattr(os, "replace", gone)
        with pytest.raises(OSError, match="disk gone"):
            replace_with_retry("a", "b")
        assert calls == ["a"] and pauses == []

    def test_it_refuses_a_positional_attempts(self):
        with pytest.raises(TypeError):
            replace_with_retry("a", "b", 3)  # type: ignore[misc]  # the refusal is what is tested


WRITERS = {
    "atomic_write_bytes": lambda path: atomic_write_bytes(str(path), lambda f: f.write(b"x")),
    "replace_content": lambda path: replace_content(path, b"x"),
    "safe_dump": lambda path: safe_dump([1], str(path)),
    "serialize": lambda path: serialize([1], str(path)),
    "write_json_checkpoint": lambda path: git_checkpoint_cache.write_json_checkpoint([1], path),
    "write_config_file": lambda path: write_config_file(str(path), {"a": 1}),
}


class TestEveryWriter:
    @pytest.mark.parametrize("write", WRITERS.values(), ids=WRITERS)
    def test_a_target_that_is_in_use_for_a_moment_is_waited_for(self, monkeypatch, pauses, tmp_path, write):
        """A virus scanner or a reader is enough: the document was fetched or computed, and the write of it raised PermissionError."""
        monkeypatch.setattr(os, "replace", _InUse(2))
        write(tmp_path / "f")
        assert pauses == [0.01, 0.02]
        assert set(_names(tmp_path)) <= {"f", "f.sha256"}

    @pytest.mark.parametrize("write", WRITERS.values(), ids=WRITERS)
    def test_when_it_cannot_be_put_in_place_nothing_else_is_left(self, monkeypatch, tmp_path, write):
        """The folder of a checkpoint is one that git looks at, so the next commit could take the left-over in."""

        def refused(src, dst):
            raise OSError(errno.EIO, "no rename")

        monkeypatch.setattr(os, "replace", refused)
        try:
            write(tmp_path / "f")
        except OSError as e:
            assert e.errno == errno.EIO
        assert _names(tmp_path) == []


class _InterruptedPickle:
    def __reduce__(self):
        raise KeyboardInterrupt


class TestAnInterruption:
    """Ctrl-C in the middle of a long dump left a file of its size behind, which nothing ever removed."""

    def test_atomic_write_bytes(self, tmp_path):
        def interrupted(f):
            f.write(b"x" * 100)
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            atomic_write_bytes(str(tmp_path / "f"), interrupted)
        assert _names(tmp_path) == []

    def test_safe_dump(self, tmp_path):
        with pytest.raises(KeyboardInterrupt):
            safe_dump([b"x" * 100, _InterruptedPickle()], str(tmp_path / "f"))
        assert _names(tmp_path) == []


class _FullDisk:
    """A file that takes ten bytes and then reports that the disk is full."""

    def __init__(self, file) -> None:
        self._file = file

    def write(self, data):
        self._file.write(data[:10])
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self._file.close()

    def __getattr__(self, name):
        return getattr(self._file, name)


class TestOnAFullDisk:
    @pytest.fixture
    def full(self, monkeypatch):
        """After ``full()`` nothing can be written any more, through whatever call the file is opened."""
        real_open, real_fdopen = open, os.fdopen

        def _open(file, mode="r", *args, **kwargs):
            opened = real_open(file, mode, *args, **kwargs)
            return opened if set(mode) <= set("rbt") else _FullDisk(opened)

        def _start():
            monkeypatch.setattr("builtins.open", _open)
            monkeypatch.setattr(os, "fdopen", lambda *args, **kwargs: _FullDisk(real_fdopen(*args, **kwargs)))

        yield _start
        monkeypatch.undo()

    def test_a_dump_stays_readable(self, full, tmp_path):
        """The file was emptied first, so the older dump was lost, and what was left did not match its checksum."""
        path = str(tmp_path / "dump")
        serialize({"version": 1}, path)
        full()
        with pytest.raises(OSError):
            serialize({"version": 2}, path)
        assert unserialize(path) == {"version": 1}
        assert _names(tmp_path) == ["dump", "dump.sha256"]

    def test_the_other_sections_of_a_settings_file_stay(self, full, tmp_path):
        path = tmp_path / "settings.ini"
        for section in ("MAIN", "DB", "S3"):
            write_config_file(str(path), {"key": section}, section=section, encryption=None)
        full()
        assert write_config_file(str(path), {"key": "new"}, section="MAIN", encryption=None) is None
        found: dict = {}
        assert read_config_file(str(path), found, encryption=None) is True
        assert found == {"main_key": "MAIN", "db_key": "DB", "s3_key": "S3"}  # pragma: allowlist secret -- the names of the sections
        assert _names(tmp_path) == ["settings.ini"]

    def test_the_token_statistics_stay(self, full, tmp_path):
        from pyutilz.text import tokenizers

        base, loaded = str(tmp_path / "tokens"), {}  # type: str, dict
        tokenizers.AdvancedTokenizer.save_tokens_to_file(SimpleNamespace(NUM_OCCS=1), base, desired_vars=["NUM_OCCS"])
        full()
        with pytest.raises(OSError):
            tokenizers.AdvancedTokenizer.save_tokens_to_file(SimpleNamespace(NUM_OCCS=2), base, desired_vars=["NUM_OCCS"])
        tokenizers.AdvancedTokenizer.load_tokens(SimpleNamespace(), base, loaded, verify_sidecar=True)
        assert loaded == {"NUM_OCCS": 1}


class TestReplaceContent:
    @pytest.mark.parametrize("before", [None, b"older and longer content"], ids=["new", "there already"])
    def test_the_file_has_the_new_content(self, tmp_path, before):
        path = tmp_path / "f"
        if before is not None:
            path.write_bytes(before)
        replace_content(path, b"new", fsync=True)
        assert path.read_bytes() == b"new" and _names(tmp_path) == ["f"]

    def test_a_name_without_a_folder(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        for content in (b"first", b"second"):
            replace_content("f", content)
            assert (tmp_path / "f").read_bytes() == content

    def test_a_write_protected_file_is_refused(self, tmp_path):
        """Putting another file in its place would get around the protection."""
        path = tmp_path / "f"
        path.write_bytes(b"protected")
        path.chmod(0o444)
        try:
            if os.access(path, os.W_OK):
                pytest.skip("this account may write to protected files")
            with pytest.raises(PermissionError):
                replace_content(path, b"new")
            assert path.read_bytes() == b"protected" and _names(tmp_path) == ["f"]
        finally:
            path.chmod(0o666)

    @posix_only
    @pytest.mark.parametrize("mode", [0o640, 0o600, 0o664])
    def test_the_permissions_stay(self, tmp_path, mode):
        path = tmp_path / "f"
        path.write_bytes(b"old")
        path.chmod(mode)
        replace_content(path, b"new")
        assert (path.read_bytes(), path.stat().st_mode & 0o777) == (b"new", mode)

    def test_a_new_file_gets_the_usual_permissions(self, tmp_path):
        (tmp_path / "usual").write_bytes(b"x")
        replace_content(tmp_path / "f", b"x")
        assert (tmp_path / "f").stat().st_mode == (tmp_path / "usual").stat().st_mode

    @windows_only
    def test_the_access_rights_stay(self, tmp_path):
        """They are not in the mode there: a file put in the place of another one has those of the folder, so that everybody could read the settings."""
        path = tmp_path / "f"
        path.write_bytes(b"old")

        def rights(*change: str) -> str:
            return subprocess.run(["icacls", str(path), *change], capture_output=True, check=True, text=True, errors="replace").stdout  # noqa: S607 - from PATH

        inherited = rights()
        rights("/grant", "*S-1-1-0:R")  # everybody; the folder of a CI runner has only rights that look the same when they are no longer inherited
        own = rights()
        assert own != inherited
        replace_content(path, b"new")
        assert path.read_bytes() == b"new" and rights() == own

    def test_a_link_goes_on_pointing_to_its_file(self, tmp_path):
        (tmp_path / "file").write_bytes(b"old")
        link = make_link(tmp_path / "link", tmp_path / "file")
        replace_content(link, b"new")
        assert link.is_symlink() and (tmp_path / "file").read_bytes() == b"new"

    def test_a_device_is_written_into(self, monkeypatch):
        monkeypatch.setattr(atomic_write, "_write_beside", lambda *_args: pytest.fail("it would put a file in the place of the device"))
        replace_content(os.devnull, b"new")

    @pytest.mark.parametrize("obstacle", ["the folder takes no new files", "it is mounted by itself", "it cannot be replaced"])
    def test_what_can_only_be_written_into_is(self, monkeypatch, tmp_path, obstacle):
        """A single file that is mounted into a container is one of them. It must not be worse off than before."""
        path = tmp_path / "f"
        path.write_bytes(b"older and longer content")

        def refused(*_args):
            raise PermissionError(errno.EACCES, "refused")

        if obstacle == "the folder takes no new files":
            monkeypatch.setattr(os, "open", refused)
        elif obstacle == "it is mounted by itself":
            monkeypatch.setattr(os.path, "ismount", lambda _path: True)
            monkeypatch.setattr(atomic_write, "_write_beside", refused)
        else:
            monkeypatch.setattr(atomic_write, "_replace_keeping_rights", refused)
        replace_content(path, b"new")
        monkeypatch.undo()
        assert path.read_bytes() == b"new" and _names(tmp_path) == ["f"]

    @windows_only
    def test_a_file_that_a_program_keeps_open(self, pauses, tmp_path, caplog):
        path = tmp_path / "f"
        path.write_bytes(b"older and longer content")
        with open(path, "rb"), caplog.at_level(logging.INFO, logger=atomic_write.logger.name):
            replace_content(path, b"new")
        assert path.read_bytes() == b"new" and _names(tmp_path) == ["f"]
        assert len(pauses) == 9 and "its content is overwritten" in caplog.text

    def test_an_interruption_leaves_the_old_content_and_nothing_else(self, monkeypatch, tmp_path):
        path = tmp_path / "f"
        path.write_bytes(b"old")

        def interrupted(*_args):
            raise KeyboardInterrupt

        monkeypatch.setattr(atomic_write, "_replace_keeping_rights", interrupted)
        with pytest.raises(KeyboardInterrupt):
            replace_content(path, b"new")
        assert path.read_bytes() == b"old" and _names(tmp_path) == ["f"]


def test_each_write_has_a_temporary_name_of_its_own():
    assert atomic_write._atomic_write_counter() != atomic_write._atomic_write_counter()
