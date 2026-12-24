"""Where a program is looked up, and how it is run."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pyutilz.core import _programs
from pyutilz.core._programs import find_program, run_program

WINDOWS = os.name == "nt"
FILE = "sometool.exe" if WINDOWS else "sometool"


def _program(folder: Path, file_name: str = FILE) -> str:
    folder.mkdir(exist_ok=True)
    path = folder / file_name
    path.write_bytes(b"")
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def here(tmp_path, monkeypatch):
    """The current directory, with a planted program in it and in its folder ``bin``."""
    folder = tmp_path / "downloads"
    _program(folder)
    _program(folder / "bin")
    monkeypatch.chdir(folder)
    monkeypatch.setenv("PATHEXT", ".EXE")
    return folder


def _path(monkeypatch, *entries):
    monkeypatch.setenv("PATH", os.pathsep.join(str(entry) for entry in entries))


class TestFindProgram:
    @pytest.mark.parametrize("entries", [(), ("",), (".",), ("bin",), ("", ".", "bin")], ids=["nothing", "empty", "dot", "relative", "all three"])
    def test_the_current_directory_is_never_searched(self, here, monkeypatch, entries):
        """Windows looks there first, whatever PATH says; elsewhere an empty entry of PATH means the same."""
        _path(monkeypatch, *entries)
        assert find_program("sometool") is None

    def test_the_one_on_path_is_taken_although_a_planted_one_lies_here(self, here, monkeypatch, tmp_path):
        installed = _program(tmp_path / "programs")
        _path(monkeypatch, "", ".", tmp_path / "programs")
        found = find_program("sometool")
        assert found is not None and os.path.normcase(found) == os.path.normcase(installed)

    def test_the_current_directory_counts_when_path_names_it(self, here, monkeypatch):
        """Whoever puts a folder on PATH by its full name means it."""
        _path(monkeypatch, here)
        assert find_program("sometool") == str(here / ("sometool.EXE" if WINDOWS else "sometool"))

    def test_the_first_folder_wins(self, here, monkeypatch, tmp_path):
        first, second = _program(tmp_path / "first"), _program(tmp_path / "second")
        _path(monkeypatch, tmp_path / "missing", tmp_path / "first", tmp_path / "second")
        found = find_program("sometool")
        assert found is not None and os.path.normcase(found) == os.path.normcase(first) != os.path.normcase(second)

    def test_more_folders_come_after_those_of_path(self, here, monkeypatch, tmp_path):
        """dmidecode lies in /usr/sbin, which the PATH of an ordinary user of Debian does not have."""
        _path(monkeypatch, tmp_path / "first")
        for_admins = _program(tmp_path / "sbin")
        found = find_program("sometool", also_in=[str(tmp_path / "sbin")])
        assert found is not None and os.path.normcase(found) == os.path.normcase(for_admins)
        on_path = _program(tmp_path / "first")
        found = find_program("sometool", also_in=[str(tmp_path / "sbin")])
        assert found is not None and os.path.normcase(found) == os.path.normcase(on_path)

    def test_a_folder_of_that_name_is_no_program(self, here, monkeypatch, tmp_path):
        (tmp_path / "programs" / FILE).mkdir(parents=True)
        _path(monkeypatch, tmp_path / "programs")
        assert find_program("sometool") is None

    @pytest.mark.parametrize("name", ["bin/sometool", os.path.join("bin", "sometool"), "/usr/bin/sometool", "./sometool"])
    def test_a_name_with_a_folder_is_a_mistake_of_the_caller(self, here, name):
        with pytest.raises(ValueError, match="looks up a bare name"):
            find_program(name)

    def test_without_any_path_there_is_nothing(self, here, monkeypatch):
        monkeypatch.delenv("PATH")
        assert find_program("sometool") is None

    @pytest.mark.skipif(WINDOWS, reason="Windows has no such permission")
    def test_a_file_that_may_not_be_run_is_no_program(self, here, monkeypatch, tmp_path):
        Path(_program(tmp_path / "programs")).chmod(0o644)
        _path(monkeypatch, tmp_path / "programs")
        assert find_program("sometool") is None


@pytest.mark.skipif(not WINDOWS, reason="endings and quoted entries of PATH are a matter of Windows")
class TestFindProgramOnWindows:
    def test_every_ending_of_pathext_is_tried_in_its_order(self, here, monkeypatch, tmp_path):
        monkeypatch.setenv("PATHEXT", ".COM;.CMD")
        _path(monkeypatch, tmp_path / "programs")
        _program(tmp_path / "programs", "sometool.exe")
        assert find_program("sometool") is None, "PATHEXT does not name .EXE"
        script = _program(tmp_path / "programs", "sometool.CMD")
        assert find_program("sometool") == script
        assert find_program("sometool.cmd") == os.path.join(str(tmp_path / "programs"), "sometool.cmd"), "a name that has its ending gets no second one"

    @pytest.mark.parametrize("pathext", ["", ";"])
    def test_without_pathext_the_usual_endings_count(self, here, monkeypatch, tmp_path, pathext):
        monkeypatch.setenv("PATHEXT", pathext)
        _path(monkeypatch, tmp_path / "programs")
        _program(tmp_path / "programs")
        assert find_program("sometool") == os.path.join(str(tmp_path / "programs"), "sometool.EXE")

    def test_quotation_marks_are_no_part_of_the_folder(self, here, monkeypatch, tmp_path):
        monkeypatch.setenv("PATH", f'"{tmp_path / "programs"}"')
        _program(tmp_path / "programs")
        assert find_program("sometool") == os.path.join(str(tmp_path / "programs"), "sometool.EXE")

    def test_a_folder_without_its_drive_is_not_fixed(self, here, monkeypatch, tmp_path):
        r"""``\programs`` is another folder as soon as the process stands on another drive."""
        without_drive = os.path.splitdrive(str(tmp_path / "programs"))[1]
        _program(tmp_path / "programs")
        assert os.path.isdir(without_drive)
        _path(monkeypatch, without_drive)
        assert find_program("sometool") is None


def _python(code: str) -> "list[str]":
    return [sys.executable, "-I", "-S", "-c", code]


class TestRunProgram:
    def test_it_returns_what_the_program_wrote_and_its_exit_code(self):
        run = run_program(_python(r"import os, sys; os.write(1, b'\x98 out'); os.write(2, b'\xff err'); sys.exit(3)"), timeout=60)
        assert (run.returncode, run.stdout, run.stderr) == (3, b"\x98 out", b"\xff err")

    def test_a_program_that_asks_gets_no_answer(self):
        """One that asks for a password would otherwise wait for a terminal at which nobody sits."""
        assert run_program(_python("import sys; print(repr(sys.stdin.read()))"), timeout=60).stdout.strip() == b"''"

    def test_one_that_does_not_end_is_ended(self):
        with pytest.raises(subprocess.TimeoutExpired):
            run_program(_python("import time; time.sleep(60)"), timeout=0.5)

    def test_one_that_is_not_there_raises(self, tmp_path):
        with pytest.raises(OSError):
            run_program([str(tmp_path / "nosuch")], timeout=60)

    @pytest.mark.parametrize(("name", "language"), [("posix", b"C"), ("nt", b"ru_RU.UTF-8")])
    def test_outside_windows_it_answers_in_english(self, monkeypatch, name, language):
        """lscpu in Russian has no line "Socket(s)"."""
        monkeypatch.setattr(_programs, "os", SimpleNamespace(name=name, environ={**os.environ, "LC_ALL": "ru_RU.UTF-8"}))
        monkeypatch.setenv("LC_ALL", "ru_RU.UTF-8")
        assert run_program(_python("import os; print(os.environ['LC_ALL'])"), timeout=60).stdout.strip() == language
