"""What :func:`split_out_module` and :func:`carve_by_name` refuse, with the reason, and what the two files look like afterwards.

``tests/test_dev_moved_code.py`` makes every move of a table of modules and compares what the program does; here are the texts, the reasons and the command
lines.
"""

from __future__ import annotations

import functools
import textwrap
from pathlib import Path
from typing import Callable, List

import pytest

from pyutilz.dev import _source_file
from pyutilz.dev import carve_by_name as carving
from pyutilz.dev import freevar_analysis as splitting
from pyutilz.dev.carve_by_name import carve_by_name
from pyutilz.dev.freevar_analysis import analyze_range, split_out_module
from tests.moved_code_support import Workshop, answers

STATE = """\
_N = 0


def bump():
    global _N
    _N += 1


def get():
    return _N
"""


def carve(regex: str) -> Callable[[Path], List[str]]:
    """The carve of the functions that ``regex`` fits, into ``part.py``."""
    return functools.partial(carve_by_name, sibling="part", name_regex=regex)


def split(first: str, last: str = "", **options: bool) -> Callable[[Path], List[str]]:
    """The split from ``first`` to ``last`` into ``part.py``."""
    return lambda path: split_out_module(path, path.with_name("part.py"), first, last or first, **options)


REFUSED = {
    "a_function_without_the_state_that_it_binds": (STATE, split("bump"), r"_N is state that a function binds through `global`.*used by what would stay: get"),
    "the_state_without_its_reader": (STATE, split("_N", "bump"), r"_N is state that a function binds through `global`.*: get"),
    "state_with_a_reader_that_no_pattern_fits": (STATE, carve("bump"), r"_N is state that a function binds through `global`.*: get"),
    "a_name_of_the_module_that_is_also_a_builtin": (
        "def print(x):\n    return x\n\n\ndef f(x):\n    return print(x)\n",
        split("f"),
        r"reads 1 module-level name\(s\) that would stay behind \(print\)",
    ),
    "one_of_two_versions": (
        "def f():\n    return 1\n\n\n_old = f\n\n\ndef f():\n    return _old() + 1\n",
        split("_old", "f"),
        "f: bound on both sides, so one side would not see what the other one does",
    ),
    "what_means_the_module": ("__all__ = ['f']\n\n\ndef f():\n    return 1\n", split("__all__"), "line 1 binds __all__, which means the module itself"),
    "reads_its_module_name": ("def f():\n    return __name__\n\n\ndef g():\n    return 1\n", split("f"), "line 2 reads __name__, which is another one"),
    "asks_for_all_globals": ("def f():\n    return sorted(globals())\n\n\ndef g():\n    return 1\n", split("f"), r"globals\(\)"),
    "a_statement_that_acts_too_early": (
        "SEEN = []\n\n\ndef f():\n    return 1\n\n\nSEEN.append(f())\nprint(SEEN)\n\n\ndef g():\n    return 2\n\n\nVALUE = g()\n",
        carve("g"),
        None,
    ),
    "half_a_line": ("a = 1; b = 2\n\n\ndef f():\n    return 1\n", split("b", "f"), "line 1 holds a statement that moves and one that stays"),
    "a_name_that_is_not_there_on_every_path": (
        "import sys\n\nif sys.flags.debug:\n    LIMIT = 3\n\n\ndef f():\n    return LIMIT\n",
        split("f", back_import_ok=True),
        "LIMIT: not bound on every path, so it cannot be imported back",
    ),
    "a_future_import": (
        "from __future__ import annotations\n\n\ndef f():\n    return 1\n",
        split("annotations", "f"),
        "a `from __future__` import belongs to its module",
    ),
}


@pytest.mark.parametrize("name", [name for name, (_, _, reason) in REFUSED.items() if reason is not None])
def test_the_reason_of_a_refusal(name: str, tmp_path: Path) -> None:
    source, move, reason = REFUSED[name]
    with Workshop(tmp_path) as shop:
        path = shop.package(source)
        before = path.read_bytes()
        with pytest.raises(ValueError, match=reason):
            move(path)
        assert path.read_bytes() == before and not path.with_name("part.py").exists()


def test_a_call_while_the_module_is_loaded_stays_where_it_is(tmp_path: Path) -> None:
    """The function moves, the calls that fill the module stay, in their old order."""
    source, move, _ = REFUSED["a_statement_that_acts_too_early"]
    with Workshop(tmp_path) as shop:
        path = shop.package(source)
        assert move(path) == ["g"]
        module = shop.loaded(path)
        assert (module.SEEN, module.VALUE) == ([1], 2)


class TestWhatTravels:
    def moved(self, shop: Workshop, source: str, move: Callable[[Path], List[str]]) -> Path:
        """A module after the move."""
        path = shop.package(source)
        move(path)
        return path

    def test_every_name_of_an_unpacking_is_given_back(self, tmp_path: Path) -> None:
        source = "def f():\n    return 0\n\n\nA, B = 1, 2\n\n\ndef g():\n    return A\n\n\ndef h():\n    return B\n"
        with Workshop(tmp_path) as shop:
            path = shop.package(source)
            assert split("f", "g")(path) == ["f", "A", "B", "g"]
            assert answers(shop.loaded(path), ["m.A, m.B, m.g(), m.h()"]) == ["(1, 2, 1, 2) | "]

    def test_an_import_guard_comes_along_and_stays(self, tmp_path: Path) -> None:
        source = """\
            try:
                import no_such_module as fastjson
            except ImportError:
                fastjson = None


            def f():
                return fastjson is None


            def g():
                return fastjson
            """
        with Workshop(tmp_path) as shop:
            path = self.moved(shop, source, split("f"))
            guard = "try:\n    import no_such_module as fastjson\nexcept ImportError:\n    fastjson = None\n"
            assert guard in path.with_name("part.py").read_text(encoding="utf-8")  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert answers(shop.loaded(path), ["m.f()", "m.g()"]) == ["True | ", "None | "]

    def test_an_import_in_the_range_stays_in_the_source_too(self, tmp_path: Path) -> None:
        source = "def f(x):\n    return x\n\n\nimport math\n\n\ndef g(x):\n    return math.floor(x)\n\n\ndef h(x):\n    return math.ceil(x)\n"
        with Workshop(tmp_path) as shop:
            path = self.moved(shop, source, split("f", "g"))
            assert path.with_name("part.py").read_text(encoding="utf-8").count("import math") == 1  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert answers(shop.loaded(path), ["m.f(1), m.g(1.5), m.h(1.5)"]) == ["(1, 1, 2) | "]

    def test_only_the_needed_names_of_an_import(self, tmp_path: Path) -> None:
        source = """\
            import os.path, os, json as j
            from math import (  # the numbers
                ceil,
                floor as down,
            )


            def f(x):
                return down(x), os.path.sep, os.sep


            def g(x):
                return ceil(x), j.dumps(x)
            """
        with Workshop(tmp_path) as shop:
            path = self.moved(shop, source, split("f"))
            head = path.with_name("part.py").read_text(encoding="utf-8").split("def f")[0]
            assert "import os.path\nimport os\nfrom math import floor as down\n" in head  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert "ceil" not in head and "json" not in head  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert answers(shop.loaded(path), ["m.f(1.5)[0], m.g(1.5)"]) == ["(1, (2, '1.5')) | "]

    def test_one_registry_for_both_modules(self, tmp_path: Path) -> None:
        source = "SEEN = {}\n\n\ndef note(x):\n    SEEN[x] = 1\n\n\ndef seen():\n    return sorted(SEEN)\n"
        with Workshop(tmp_path) as shop:
            path = shop.package(source)
            assert carve("note")(path) == ["SEEN", "note"]
            assert answers(shop.loaded(path), ["m.note('a')", "m.seen()"]) == ["None | ", "['a'] | "]

    def test_all_definitions_of_a_name(self, tmp_path: Path) -> None:
        source = """\
            from typing import overload


            @overload
            def f(x: int) -> int: ...
            @overload
            def f(x: str) -> str: ...
            def f(x):
                return x


            def g(x):
                return f(x)
            """
        with Workshop(tmp_path) as shop:
            path = self.moved(shop, source, carve("f"))
            assert path.with_name("part.py").read_text(encoding="utf-8").count("def f(") == 3  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert "def f(" not in path.read_text(encoding="utf-8")  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert answers(shop.loaded(path), ["m.g(1)", "m.g('a')"]) == ["1 | ", "'a' | "]

    @pytest.mark.parametrize(
        ("source", "regex", "asked", "wanted"),
        [
            ("def f(x):\n    return math.floor(x)\n\n\nimport math\n\n\ndef g():\n    return 1\n", "f", "m.f(1.5)", "1 | "),
            ("A, B = 1, 2\n\n\ndef f():\n    return A\n\n\ndef g():\n    return B\n", "f", "m.f(), m.g()", "(1, 2) | "),
            ("def _h():\n    return 3\n\n\nX = _h()\n\n\ndef g():\n    return X\n", "_h", "m.g()", "3 | "),
            ("def f():\n    return 1\n\n\ndef g():\n    return f()\n", "[fg]", "m.g()", "1 | "),
        ],
        ids=["late_import", "unpacking", "call_before_the_next_function", "every_function"],
    )
    def test_modules_of_ordinary_shape(self, source: str, regex: str, asked: str, wanted: str, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            assert answers(shop.loaded(self.moved(shop, source, carve(regex))), [asked]) == [wanted]

    def test_the_comments_above_a_carved_function(self, tmp_path: Path) -> None:
        function = "# Why it is so:\n# measured.\ndef f(x):\n    return math.floor(x)  # down\n"
        source = f"import math\n\n\ndef keep():\n    return 1\n\n\n{function}\n\ndef last():\n    return 2\n"
        with Workshop(tmp_path) as shop:
            path = self.moved(shop, source, carve("f"))
            assert function in path.with_name("part.py").read_text(encoding="utf-8")  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert "#" not in path.read_text(encoding="utf-8").replace("# noqa: F401  -- carved helpers", "")

    def test_a_name_that_only_an_annotation_mentions_is_imported_for_the_type_checker(self, tmp_path: Path) -> None:
        source = "from __future__ import annotations\n\n\nclass Big:\n    pass\n\n\ndef f(x: Big) -> Big:\n    return x\n"
        with Workshop(tmp_path) as shop:
            path = self.moved(shop, source, carve("f"))
            text = path.with_name("part.py").read_text(encoding="utf-8")
            assert "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    from .core import Big\n" in text  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert answers(shop.loaded(path), ["m.f(1)"]) == ["1 | "]


class TestTheFiles:
    SOURCE = "import math\n\n\ndef f(x):\n    return math.floor(x)\n\n\ndef g():\n    return 1\n"

    @pytest.mark.parametrize("move", [split("f"), carve("f")], ids=["split", "carve"])
    def test_an_existing_target_is_left_alone(self, move: Callable[[Path], List[str]], tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(self.SOURCE, {"part": "MINE = 1\n"})
            before = path.read_bytes()
            with pytest.raises(FileExistsError, match=r"part\.py already exists"):
                move(path)
            assert (path.read_bytes(), path.with_name("part.py").read_text(encoding="utf-8")) == (before, "MINE = 1\n")

    @pytest.mark.parametrize("move", [split("f"), carve("f")], ids=["split", "carve"])
    def test_line_ends_and_a_form_feed(self, move: Callable[[Path], List[str]], tmp_path: Path) -> None:
        """The new file gets the line end that most lines of the source have, and the lines that stay keep theirs."""
        text = self.SOURCE.replace("\n\n\ndef g", "\n\x0c\ndef g")
        with Workshop(tmp_path) as shop:
            path = shop.package(self.SOURCE)
            path.write_bytes(text.replace("import math\n", "import math\r\n").encode())
            move(path)
            assert (path.read_bytes().count(b"\r\n"), path.with_name("part.py").read_bytes().count(b"\r\n")) == (1, 0)  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert b"\x0c\ndef g():\n" in path.read_bytes()
            assert answers(shop.loaded(path), ["m.f(1.5), m.g()"]) == ["(1, 1) | "]

    @pytest.mark.parametrize("move", [split("f"), carve("f")], ids=["split", "carve"])
    def test_a_second_write_that_fails_takes_the_first_one_back(
        self, move: Callable[[Path], List[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Otherwise the function would exist twice, and the next try would refuse the file that the first one has left."""

        def full_disk(path: Path, data: bytes, **kwargs) -> None:
            raise OSError(f"no space left for {path.name}")

        monkeypatch.setattr(_source_file, "replace_content", full_disk)
        with Workshop(tmp_path) as shop:
            path = shop.package(self.SOURCE)
            before = path.read_bytes()
            with pytest.raises(OSError, match=r"no space left for core\.py"):
                move(path)
            assert path.read_bytes() == before and not path.with_name("part.py").exists()

    def test_a_target_in_another_folder_is_refused(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(self.SOURCE)
            with pytest.raises(ValueError, match="must be a sibling of"):
                carve_by_name(path, tmp_path / "part.py", "f")

    def test_the_command_lines_tell_the_reason_and_end_with_1(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(STATE)
            part = str(path.with_name("part.py"))
            assert carving.main([str(path), "part", "bump"]) == 1
            assert "_N is state that a function binds through `global`" in capsys.readouterr().err
            assert splitting._main(["--split", str(path), part, "bump", "bump"]) == 1
            assert "_N is state that a function binds through `global`" in capsys.readouterr().err
            assert not Path(part).exists()

    def test_the_command_lines_do_the_move(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(self.SOURCE)
            before = path.read_bytes()
            assert carving.main([str(path), "part", "f", "--dry-run"]) == 0
            assert (path.read_bytes(), capsys.readouterr().out) == (before, "would move 1 definitions: f\n")
            assert splitting._main(["--split", str(path), str(path.with_name("part.py")), "f", "f"]) == 0
            assert answers(shop.loaded(path), ["m.f(1.5)"]) == ["1 | "]


class TestARangeInTheMiddleOfAStatement:
    """A range that cuts a statement is read line by line, and has to say the same as the range of whole statements."""

    def names(self, folder: Path, source: str, start: int, end: int) -> List[str]:
        """The names that the range needs."""
        path = folder / "sample.py"
        path.write_text(textwrap.dedent(source), encoding="utf-8")
        return analyze_range(path, start, end).all_dependency_names()

    def test_an_augmented_assignment_reads_its_target(self, tmp_path: Path) -> None:
        source = "def f(total, xs):\n    for i in xs:\n        total += i\n    return total\n"
        assert self.names(tmp_path, source, 3, 3) == ["i", "total"]
        assert self.names(tmp_path, source, 2, 3) == ["total", "xs"]

    @pytest.mark.parametrize(
        ("lines", "needed"),
        [
            ("import os.path as p, sys\n    print(p, sys)", ["print", "x"]),
            ("from os import path as p\n    print(p)", ["print", "x"]),
            ("try: x()\n    except ValueError as p: print(p)", ["ValueError", "print", "x"]),
        ],
    )
    def test_what_an_import_or_a_handler_binds_is_not_needed(self, lines: str, needed: List[str], tmp_path: Path) -> None:
        source = f"def f(x):\n    {lines}\n    if (x and\n            x):\n        pass\n"
        assert self.names(tmp_path, source, 2, 4) == needed
