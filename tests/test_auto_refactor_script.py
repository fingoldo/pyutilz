"""scripts/auto_refactor.py looks at the files of the library wherever the checkout lies, and says so when it found none."""

from __future__ import annotations

import sys

import pytest

from tests.ci_script_support import ci_script


@pytest.fixture(scope="module")
def script():
    with ci_script("auto_refactor") as module:
        yield module


@pytest.fixture
def source(tmp_path):
    """A source folder in a checkout whose path has the two names that used to drop every file below it."""
    folder = tmp_path / "scripts" / "tests" / "checkout" / "src"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def module(source):
    return source / "module.py"


def _contents(folder):
    return {path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8") for path in folder.rglob("*") if path.is_file()}


class TestTheWildcardImport:
    def test_the_names_that_the_code_uses_take_its_place(self, script, module):
        text = 'from typing import *  # noqa: F403\r\n\r\ndef f(a: Mapping[str, int], b: \'Optional[List[int]]\' = None) -> \'Iterator[int]\':\r\n    """Any other word, Dict included, is prose."""\r\n'
        expected = text.replace("import *  # noqa: F403", "import Iterator, List, Mapping, Optional")
        module.write_bytes(text.encode())
        assert script.fix_typing_wildcard_import(module) == ["Iterator", "List", "Mapping", "Optional"]
        # The names stand between the same line ends as before; reading and writing in text mode would have changed them on Windows.
        assert module.read_bytes().decode() == expected

    @pytest.mark.parametrize("text", ["from typing import List\n", "x = 'from typing import *'\nList = 1\n", "from typing import *\nx = 1\n"])
    def test_a_file_without_the_import_or_without_its_names_stays(self, script, module, text):
        module.write_text(text, encoding="utf-8")
        assert script.fix_typing_wildcard_import(module) == []
        assert module.read_text(encoding="utf-8") == text


class TestTheRun:
    @pytest.mark.skipif(sys.version_info < (3, 9), reason="py-ci-shared, which finds the defaults, needs Python 3.9")
    def test_every_file_is_looked_at_and_a_mutable_default_is_reported_only(self, script, source, capsys):
        (source / "package").mkdir()
        (source / "package" / "a.py").write_text("from typing import *\n\nx: List[int] = []\n", encoding="utf-8")
        default = "def collect(item, into=[]):\n    into.append(item)\n    return into\n"
        (source / "package" / "b.py").write_text(default, encoding="utf-8")
        assert script.scan_and_fix_all(source) == 0
        assert _contents(source) == {"package/a.py": "from typing import List\n\nx: List[int] = []\n", "package/b.py": default}
        out = capsys.readouterr().out
        assert "2 Python files" in out
        assert "[WARN] Mutable defaults in package/b.py:" in out and "line 1 [P0]: def collect(..., into=list())" in out

    def test_a_run_without_a_file_is_an_error(self, script, source, capsys):
        assert script.scan_and_fix_all(source) == 1
        assert "nothing was looked at" in capsys.readouterr().out

    def test_it_looks_at_the_library_by_default(self, script):
        assert (script.SOURCE_ROOT / "pyutilz" / "__init__.py").is_file()
