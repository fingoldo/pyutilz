"""What ``pyutilz.dev.block_extract`` finds out about a block, what it refuses, and what it leaves behind in the files.

``tests/test_dev_moved_code.py`` makes every move of a table of functions and compares what the program does. Here are the single answers: which names a block
needs and gives back, the reason of each refusal, and everything about the files that running the code does not show.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any, Tuple

import pytest

from pyutilz.dev import _source_file
from pyutilz.dev.block_extract import (
    ExtractionPlan,
    ExtractionResult,
    _to_state,
    absolutise_relative_imports,
    apply_extraction,
    plan_extraction,
    rename_in_function,
)
from tests.moved_code_support import Workshop, outcome

needs_match = pytest.mark.skipif(sys.version_info < (3, 10), reason="the match statement came with Python 3.10")


def planned(path: Path, first: str, last: str = "", func: str = "f") -> ExtractionPlan:
    """The plan for the lines from the one with the text ``first`` to the next one with the text ``last``."""
    lines = path.read_text(encoding="utf-8").split("\n")
    start = next(i for i, line in enumerate(lines, 1) if first in line)
    end = next(i for i, line in enumerate(lines, 1) if i >= start and (last or first) in line)
    return plan_extraction(path, func, start, end)


def written(folder: Path, source: str) -> Path:
    """The source as a file."""
    path = folder / "core.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def applied(plan: ExtractionPlan, helper: str = "_helper", **options: Any) -> ExtractionResult:
    """Move the block of a module in a :class:`Workshop` package into the module ``stages`` beside it."""
    package = plan.path.parent.name
    return apply_extraction(plan, helper, plan.path.parent / "stages.py", f"{package}.stages", core_module=f"{package}.core", **options)


PLANS = {
    "bare_annotation": (
        """\
        def f():
            x = 5
            x: int
            y = x + 1
            return y
        """,
        ("x: int", "y = x + 1"),
        {"x"},
        {"y"},
    ),
    "counter_that_only_the_block_reads": (
        """\
        def f(xs):
            count, log = 0, []
            for x in xs:
                count += 1
                log.append(count)
            return log
        """,
        ("count += 1", "log.append"),
        {"count", "log"},
        {"count"},
    ),
    "walrus_in_a_comprehension": (
        """\
        def f(xs):
            hit = None
            ok = any((hit := x) > 3 for x in xs)
            return ok, hit
        """,
        ("ok = any", ""),
        {"xs", "hit"},
        {"ok", "hit"},
    ),
    "name_of_a_handler": (
        """\
        def f(n):
            try:
                r = 10 // n
            except ZeroDivisionError as e:
                r = str(e)
            return r
        """,
        ("r = str(e)", ""),
        {"e"},
        {"r"},
    ),
    "deleted_name": (
        """\
        def f(big):
            size = len(big)
            del big
            return size
        """,
        ("size = len", "del big"),
        {"big"},
        {"size"},
    ),
    "exception_in_the_middle_of_a_try": (
        """\
        def f(n):
            step = "none"
            try:
                step = "divide"
                n = 1 // n
                step = "done"
            finally:
                print(step)
            return n
        """,
        ('step = "done"', ""),
        set(),
        {"step"},
    ),
}
MATCHES = {
    "captured_name": (
        """\
        def f(v):
            x = y = None
            match v:
                case [x, z]:
                    y = x + z
            return y, x
        """,
        ("match v", "y = x + z"),
        {"v", "x", "y"},
        {"x", "y"},
    ),
    "names_of_star_mapping_and_as": (
        """\
        def f(v):
            head = rest = more = None
            match v:
                case [head, *rest]:
                    pass
                case {"a": 1, **more} as head:
                    print(more)
            return head, rest, more
        """,
        ("match v", "print(more)"),
        {"v", "head", "rest", "more"},
        {"head", "rest", "more"},
    ),
    "after_a_match": (
        """\
        def f(v):
            match v:
                case 1:
                    y = 2
                case _:
                    y = 3
            z = y + 1
            return z
        """,
        ("z = y + 1", ""),
        {"y"},
        {"z"},
    ),
    "inside_a_case": (
        """\
        def f(v):
            match v:
                case [a, b]:
                    c = a + b
                    return c
        """,
        ("c = a + b", ""),
        {"a", "b"},
        {"c"},
    ),
}


class TestWhatGoesInAndOut:
    @pytest.mark.parametrize("name", PLANS)
    def test_the_names(self, name: str, tmp_path: Path) -> None:
        source, block, inputs, outputs = PLANS[name]
        plan = planned(written(tmp_path, source), *block)
        assert (plan.problems, set(plan.inputs), set(plan.outputs)) == ([], inputs, outputs)  # audit-exempt: source_text_assertion -- the file is the output of the tool under test

    @needs_match
    @pytest.mark.parametrize("name", MATCHES)
    def test_the_names_with_a_match_statement(self, name: str, tmp_path: Path) -> None:
        source, block, inputs, outputs = MATCHES[name]
        plan = planned(written(tmp_path, source), *block)
        assert (plan.problems, set(plan.inputs), set(plan.outputs)) == ([], inputs, outputs)  # audit-exempt: source_text_assertion -- the file is the output of the tool under test

    @needs_match
    def test_a_capture_that_is_new_and_read_later_is_refused(self, tmp_path: Path) -> None:
        """No pattern has to fit, so the helper could have nothing to return."""
        source = "def f(v):\n    y = None\n    match v:\n        case [x, z]:\n            y = x + z\n    return y, x\n"
        plan = planned(written(tmp_path, source), "match v", "y = x + z")
        assert any("only on some paths" in p and "'x'" in p for p in plan.problems), plan.problems  # audit-exempt: source_text_assertion -- the file is the output of the tool under test


REFUSED = {
    "closure_over_a_name_that_the_block_rebinds": (
        """\
        def f():
            n = 1
            get = lambda: n
            n = 2
            print(n)
            return get()
        """,
        ("n = 2", "print(n)"),
        "a function made before it can still read them: ['n']",
    ),
    "function_of_the_block_whose_name_is_bound_again": (
        """\
        def f():
            n = 1
            get = lambda: n
            n = 2
            return get()
        """,
        ("get = lambda", ""),
        "a function made in the block reads and that are bound again after it: ['n']",
    ),
    "continue_at_the_end": (
        """\
        def f(xs):
            for x in xs:
                y = x
                continue
        """,
        ("y = x", "continue"),
        "Continue at line 4 leaves the block",
    ),
    "break_in_the_else_of_a_loop": (
        """\
        def f(xs):
            while True:
                for x in xs:
                    print(x)
                else:
                    break
        """,
        ("for x in xs", "break"),
        "Break at line 6 leaves the block",
    ),
    "async_for": (
        """\
        async def f(xs):
            total = 0
            async for x in xs:
                total += x
            return total
        """,
        ("async for", "total += x"),
        "AsyncFor at line 3",
    ),
    "async_with": (
        """\
        async def f(lock):
            async with lock:
                print(1)
        """,
        ("async with", "print(1)"),
        "AsyncWith at line 2",
    ),
    "async_comprehension": (
        """\
        async def f(xs):
            out = [x async for x in xs]
            return out
        """,
        ("out = [", ""),
        "async comprehension at line 2",
    ),
    "yield": ("def f(x):\n    y = yield x\n    return y\n", ("yield x", ""), "Yield at line 2"),
    "nonlocal_in_a_function_of_the_block": (
        """\
        def f(xs):
            total = 0
            def add(y):
                nonlocal total
                total += y
            for x in xs:
                add(x)
            return total
        """,
        ("def add", "add(x)"),
        "a function made in the block binds (nonlocal) and that are used outside it: ['total']",
    ),
    "global_above_the_block": (
        """\
        COUNT = 0

        def f(n):
            global COUNT
            COUNT = COUNT + n
            a = COUNT
            return a
        """,
        ("COUNT = COUNT", ""),
        "declares global or nonlocal and that the block binds: ['COUNT']",
    ),
    "module_state": (
        """\
        CACHE = None

        def fill():
            global CACHE
            CACHE = 1

        def f():
            fill()
            a = CACHE
            return a
        """,
        ("a = CACHE", ""),
        "which a copy in another module would not follow: ['CACHE']",
    ),
    "deleted_and_read_later": (
        """\
        def f(x, flag):
            if flag:
                del x
            return x
        """,
        ("if flag", "del x"),
        "the block deletes and that are read later: ['x']",
    ),
    "seen_by_a_handler_outside": (
        """\
        def f(n):
            step = 0
            try:
                step = 1
                n = 1 // n
            except ZeroDivisionError:
                return step
            return n
        """,
        ("step = 1", "n = 1 // n"),
        "when the block is left by an exception: ['step']",
    ),
    "private_attribute": (
        """\
        class A:
            def f(self):
                self.__c = 1
                return self.__c
        """,
        ("self.__c = 1", ""),
        "a private name (two leading underscores) at line 3",
    ),
    "bare_super": (
        """\
        class A(dict):
            def f(self):
                n = super().__len__()
                return n
        """,
        ("n = super()", ""),
        "super() without arguments at line 3",
    ),
    "locals": ("def f(x):\n    y = locals()\n    return y\n", ("y = locals()", ""), "locals()"),
    "name_of_the_module": ("def f():\n    y = __name__\n    return y\n", ("y = __name__", ""), "names that every module has for itself: ['__name__']"),
    "range_that_begins_at_else": (
        """\
        def f(x):
            if x:
                y = 1
            else:
                y = 2
            return y
        """,
        ("else:", "y = 2"),
        "lines 4-5 are not whole statements of one body",
    ),
    "docstring": ('def f():\n    """What it does."""\n    return 1\n', ('"""What', ""), "line 2 is the docstring"),
    "never_reached": ("def f():\n    return 1\n    x = 2\n", ("x = 2", ""), "control never comes to lines 3-3"),
}


class TestWhatIsRefused:
    @pytest.mark.parametrize("name", REFUSED)
    def test_the_reason(self, name: str, tmp_path: Path) -> None:
        source, block, reason = REFUSED[name]
        path = written(tmp_path, source)
        plan = planned(path, *block)
        assert any(reason in problem for problem in plan.problems), plan.problems  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
        with pytest.raises(ValueError):
            apply_extraction(plan, "_helper", tmp_path / "stages.py", "stages", core_module="core")
        assert not (tmp_path / "stages.py").exists()
        assert path.read_text(encoding="utf-8") == textwrap.dedent(source)

    def test_a_range_past_the_end_of_the_function(self, tmp_path: Path) -> None:
        """What follows the function must not disappear with the block."""
        path = written(tmp_path, "def f(x):\n    y = x\n    print(y)\n\n\ndef g():\n    return 2\n")
        plan = plan_extraction(path, "f", 3, 7)
        assert plan.problems == ["lines 3-7 are not whole statements of one body of f"]


TWO_CLASSES = """\
class A:
    def fit(self, x):
        total = x
        total += 1
        return total


class B:
    def fit(self, x):
        total = x * 10
        total += 2
        return total


f = lambda x: (A().fit(x), B().fit(x))
"""


class TestTwoFunctionsOfOneName:
    def test_a_plan_is_for_the_one_that_has_the_lines(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(TWO_CLASSES)
            plan = plan_extraction(path, "fit", 11, 11)
            assert (plan.problems, plan.inputs, plan.outputs) == ([], ["total"], ["total"])
            applied(plan)
            assert outcome(shop.loaded(path).f, (1,)) == "(2, 12) | "

    def test_lines_in_neither_of_them(self, tmp_path: Path) -> None:
        plan = plan_extraction(written(tmp_path, TWO_CLASSES), "fit", 6, 7)
        assert plan.problems == ["lines 6-7 are in none of the functions named fit: A.fit (line 2), B.fit (line 9)"]

    def test_a_rename_asks_which_one(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(TWO_CLASSES)
            with pytest.raises(ValueError, match=r"more than one function .*A\.fit \(line 2\), B\.fit \(line 9\)"):
                rename_in_function(path, "fit", {"total": "acc"})
            assert path.read_text(encoding="utf-8") == TWO_CLASSES
            assert rename_in_function(path, "B.fit", {"total": "acc"}) == 3
            first, second = path.read_text(encoding="utf-8").split("class B:")
            assert ("acc" in first, "total" in second) == (False, False)
            assert outcome(shop.loaded(path).f, (1,)) == "(2, 12) | "


class TestTheTextOfTheHelper:
    @pytest.mark.parametrize("indent", ["", "              "])
    def test_a_text_over_several_lines_keeps_its_value(self, indent: str, tmp_path: Path) -> None:
        source = f'def f(n):\n    if n:\n        text = """one\n{indent}two\n{indent}   three"""\n    return text\n'
        with Workshop(tmp_path) as shop:
            path = shop.package(source)
            applied(plan_extraction(path, "f", 3, 5))
            assert shop.loaded(path).f(1) == f"one\n{indent}two\n{indent}   three"

    def test_a_name_of_the_module_that_is_also_a_builtin_comes_from_the_module(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package("def round(x):\n    return 'mine'\n\n\ndef f(x):\n    y = round(x)\n    return y\n")
            plan = planned(path, "y = round")
            assert plan.module_names == ["round"]  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            applied(plan)
            assert shop.loaded(path).f(1.6) == "mine"

    def test_the_block_below_a_form_feed_is_the_one_that_was_planned(self, tmp_path: Path) -> None:
        """Python counts a line for each line feed and for nothing else, not even for a U+2028 in a text."""
        with Workshop(tmp_path) as shop:
            path = shop.package("X = 'one\u2028two'\n\x0c\ndef f(x):\n    a = x\n    b = a + 1\n    return a, b\n")
            applied(planned(path, "b = a + 1"))
            assert "    b = a + 1\n" in (path.parent / "stages.py").read_text(encoding="utf-8")  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert shop.loaded(path).f(1) == (1, 2)

    def test_a_range_that_begins_with_an_empty_line(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package("def f(x):\n    a = x\n\n    # why\n    b = a + 1\n    return b\n")
            plan = plan_extraction(path, "f", 3, 5)
            assert applied(plan).call == "    b = _helper(a)"
            assert shop.loaded(path).f(1) == 2

    def test_a_last_line_without_a_line_end(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package("SEEN = []\n\n\ndef f(x):\n    if x:\n        n = x\n        SEEN.append(n + 1)")
            applied(planned(path, "SEEN.append(n"))
            module = shop.loaded(path)
            assert (module.f(1), module.SEEN) == (None, [2])

    def test_the_receiver_is_the_first_parameter(self, tmp_path: Path) -> None:
        source = "class A:\n    k = 2\n\n    def f(self, x):\n        y = x * self.k\n        return y\n"
        with Workshop(tmp_path) as shop:
            path = shop.package(source)
            assert applied(planned(path, "y = x")).call.strip() == "y = _helper(self, x)"  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert shop.loaded(path).A().f(4) == 8


STAGE = '"""Stages."""\n\n# --- imports (managed) ---\n# --- end imports ---\n\n\ndef first():\n    return 1\n'
SMALL = "import math\n\n\ndef f(x):\n    a = math.floor(x)\n    b = a + 1\n    return b\n"


class TestTheFiles:
    def test_each_file_keeps_its_own_line_ends(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            path.write_bytes(SMALL.encode())
            stages = path.parent / "stages.py"
            stages.write_bytes(STAGE.replace("\n", "\r\n").encode())
            applied(planned(path, "a = math"))
            assert (b"\r\n" in path.read_bytes(), stages.read_bytes().count(b"\n")) == (False, stages.read_bytes().count(b"\r\n"))  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert shop.loaded(path).f(1.5) == 2

    def test_a_single_foreign_line_end_does_not_change_the_others(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            path.write_bytes(SMALL.replace("import math\n", "import math\r\n").encode())
            applied(planned(path, "a = math"))
            assert path.read_bytes().count(b"\r\n") == 1
            assert path.read_bytes().startswith(b"import math\r\n\n\ndef f(x):\n")

    @pytest.mark.parametrize(("head", "encoding"), [("# -*- coding: cp1251 -*-\n", "cp1251"), ("", "utf-8-sig")])
    def test_the_source_keeps_its_encoding(self, head: str, encoding: str, tmp_path: Path) -> None:
        source = f'{head}def f():\n    a = "\u043f\u0440\u0438\u0432\u0435\u0442"\n    return a\n'
        with Workshop(tmp_path) as shop:
            path = shop.package(source)
            path.write_bytes(source.encode(encoding))
            before = path.read_bytes()
            plan = plan_extraction(path, "f", 2 + bool(head), 2 + bool(head))
            applied(plan)
            assert path.read_bytes()[:12] == before[:12]
            assert shop.loaded(path).f() == "\u043f\u0440\u0438\u0432\u0435\u0442"

    def test_a_plan_of_an_older_text_is_refused(self, tmp_path: Path) -> None:
        """Every extraction moves the lines below it, so the plans for the stages of a function are made one at a time."""
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            plans = [planned(path, "a = math"), planned(path, "b = a + 1")]
            applied(plans[0], "_first")
            text = path.read_text(encoding="utf-8")
            with pytest.raises(ValueError, match="has changed since the extraction of lines 6-6 was planned"):
                applied(plans[1], "_second")
            assert path.read_text(encoding="utf-8") == text

    def test_a_helper_name_that_is_taken_is_refused(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            applied(planned(path, "a = math"))
            before = [p.read_text(encoding="utf-8") for p in (path, path.parent / "stages.py")]
            with pytest.raises(ValueError, match="uses it already"):
                applied(planned(path, "b = a + 1"))
            with pytest.raises(ValueError, match=r"stages\.py already has a 'math'"):
                applied(planned(path, "b = a + 1"), "math")
            assert [p.read_text(encoding="utf-8") for p in (path, path.parent / "stages.py")] == before

    @pytest.mark.parametrize("text", ['"""Stages."""\n', "# --- end imports ---\n# --- imports (managed) ---\n"])
    def test_a_target_without_the_marker_lines_is_named_with_them(self, text: str, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            (path.parent / "stages.py").write_text(text, encoding="utf-8")
            with pytest.raises(ValueError, match=r"stages\.py needs the lines '# --- imports \(managed\) ---' and '# --- end imports ---'"):
                applied(planned(path, "a = math"))
            assert path.read_text(encoding="utf-8") == SMALL

    def test_a_second_write_that_fails_puts_the_target_back(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        real = _source_file.replace_content

        def full_disk(path: Path, data: bytes, **kwargs) -> None:
            if path.name == "core.py":
                raise OSError("no space left")
            real(path, data)

        monkeypatch.setattr(_source_file, "replace_content", full_disk)
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            (path.parent / "stages.py").write_text(STAGE, encoding="utf-8")
            before = [p.read_bytes() for p in (path, path.parent / "stages.py")]
            with pytest.raises(OSError, match="no space left"):
                applied(planned(path, "a = math"))
            assert [p.read_bytes() for p in (path, path.parent / "stages.py")] == before

    def test_the_source_file_cannot_be_the_target(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            with pytest.raises(ValueError, match="needs a module of its own"):
                apply_extraction(planned(path, "a = math"), "_helper", path, "x.core", core_module="x.core")
            assert path.read_text(encoding="utf-8") == SMALL

    def test_a_name_that_means_something_else_in_the_target(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(SMALL)
            (path.parent / "stages.py").write_text(STAGE + "\n\nmath = 3\n", encoding="utf-8")
            with pytest.raises(ValueError, match="already uses the name 'math' for something else"):
                applied(planned(path, "a = math"))

    def test_annotations_are_evaluated_in_both_modules_or_in_neither(self, tmp_path: Path) -> None:
        source = "from __future__ import annotations\n\n\ndef f():\n    def g(x: Missing): return x\n    return g(1)\n"
        with Workshop(tmp_path) as shop:
            path = shop.package(source)
            (path.parent / "stages.py").write_text(STAGE, encoding="utf-8")
            with pytest.raises(ValueError, match="from __future__ import annotations"):
                applied(planned(path, "def g"))
            (path.parent / "stages.py").unlink()
            applied(planned(path, "def g"))
            assert shop.loaded(path).f() == 1


class TestTheInitOfAPackage:
    def test_one_dot_means_the_package_itself(self, tmp_path: Path) -> None:
        source = "from .const import FACTOR\nfrom .util import twice\n\nBASE = 100\n\n\ndef f(x):\n    y = twice(x) * FACTOR + BASE\n    return y\n"
        with Workshop(tmp_path) as shop:
            package = shop.package("", {"const": "FACTOR = 3\n", "util": "def twice(x):\n    return x * 2\n"}).parent
            init = package / "__init__.py"
            init.write_text(source, encoding="utf-8")
            plan = planned(init, "y = twice")
            apply_extraction(plan, "_helper", package / "stages.py", f"{package.name}.stages", core_module=package.name)
            text = (package / "stages.py").read_text(encoding="utf-8")
            assert f"from {package.name}.const import FACTOR\nfrom {package.name}.util import twice\n" in text  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            assert f"from {package.name} import BASE\n" in text  # audit-exempt: source_text_assertion -- the file is the output of the tool under test
            loaded = shop.loaded(package / "stages.py")
            assert sys.modules[package.name].f(5) == loaded._helper(5) == 130

    @pytest.mark.parametrize(
        ("text", "wanted"),
        [
            ("from . import a\n", "from pkg.sub import a\n"),
            ("from .. import a\n", "from pkg import a\n"),
            ("from .b import c\n", "from pkg.sub.b import c\n"),
            ("if x: from .y import z\n", "if x: from pkg.sub.y import z\n"),
            ("def f(): from.y import z\n", "def f(): from pkg.sub.y import z\n"),
            ('t = """\nfrom .y import z\n"""\n', 't = """\nfrom .y import z\n"""\n'),
        ],
    )
    def test_every_form_of_a_relative_import(self, text: str, wanted: str) -> None:
        assert absolutise_relative_imports(text, "pkg.sub", is_package=True) == wanted
        assert absolutise_relative_imports(text, "pkg.sub.mod") == wanted

    def test_more_dots_than_packages(self) -> None:
        with pytest.raises(ValueError):
            absolutise_relative_imports("from ... import a\n", "pkg.mod")


class TestVariablesOnAnObject:
    @pytest.mark.parametrize(
        ("text", "wanted"),
        [
            ("vals = [i * 2 for i in range(3)]\n", "st.vals = [i * 2 for i in range(3)]\n"),
            ("f = lambda i: i + 1\n", "f = lambda i: i + 1\n"),
            ("vals = [i for _ in range(3)]\n", "st.vals = [st.i for _ in range(3)]\n"),
            ("i = {i: i for i in vals}\n", "st.i = {i: i for i in st.vals}\n"),
            ("def g(i=i):\n    return i\n", "def g(i=st.i):\n    return i\n"),
        ],
    )
    def test_only_the_variable_itself_is_renamed(self, text: str, wanted: str) -> None:
        assert _to_state(text, {"i", "vals"}, "st") == wanted

    def test_a_name_in_an_f_string_is_replaced_or_refused(self) -> None:  # audit-exempt: nondiscriminating_test -- the outcomes differ by parameter
        """The parser tells the place of such a name from Python 3.12 on."""
        text = 'msg = f"{total} and {total:>5}"\n'
        if sys.version_info >= (3, 12):
            assert _to_state(text, {"total"}, "st") == 'msg = f"{st.total} and {st.total:>5}"\n'
        else:
            with pytest.raises(ValueError, match="inside an f-string at line 1"):
                _to_state(text, {"total"}, "st")

    SOURCE = """\
    from types import SimpleNamespace

    limit = 3


    def f(n):
        st = SimpleNamespace()
        total = 0
        for i in range(n):
            total += i
        return total
    """

    def both(self, shop: Workshop) -> Tuple[Path, ExtractionPlan]:
        """The module and the plan for the loop."""
        path = shop.package(self.SOURCE)
        return path, planned(path, "for i in", "total += i")

    def test_the_rest_of_the_function_follows(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path, plan = self.both(shop)
            result = applied(plan, state_names=["total"])
            assert result.call.strip() == "_helper(st, n)"
            assert "st.total += i" in result.helper_source and "return" not in result.helper_source
            assert rename_in_function(path, "f", {"total": "st.total"}) == 2
            assert shop.loaded(path).f(4) == 6

    def test_a_name_whose_every_assignment_has_moved_is_renamed_too(self, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            path = shop.package(self.SOURCE)
            applied(planned(path, "total = 0", "total += i"), state_names=["total"])
            assert rename_in_function(path, "f", {"total": "st.total"}) == 1
            assert shop.loaded(path).f(4) == 6

    @pytest.mark.parametrize(
        ("change", "names", "state", "reason"),
        [
            (("total", "limit"), ["limit"], "st", r"\['limit'\] cannot live on 'st': the module has such names too"),
            (("total", "sum"), ["sum"], "st", r"\['sum'\] cannot live on 'st'"),
            (("", ""), ["total"], "state", r"has no 'state' at the block that could hold \['total'\]"),
        ],
    )
    def test_what_cannot_live_on_the_object(self, change: Tuple[str, str], names: list, state: str, reason: str, tmp_path: Path) -> None:
        with Workshop(tmp_path) as shop:
            source = textwrap.dedent(self.SOURCE).replace(*change) if change[0] else textwrap.dedent(self.SOURCE)
            path = shop.package(source)
            plan = planned(path, "for i in", f"{names[0]} += i")
            with pytest.raises(ValueError, match=reason):
                applied(plan, state_names=names, state_param=state)
            assert path.read_text(encoding="utf-8") == source and not (path.parent / "stages.py").exists()


class TestRename:
    @pytest.mark.parametrize(
        ("body", "mapping", "reason"),
        [
            ("import os\n    return os.sep", {"os": "st.os"}, "'os' is bound at line 2 in a way that only a plain variable can be"),
            ("a = 1\n    b = 2\n    return a, b", {"a": "b"}, "already uses the names"),
            ("a = 1\n    return locals()", {"a": "b"}, r"calls locals\(\) at line 3"),
            ("return 1", {"missing": "b"}, r"has no variables \['missing'\]"),
            ("return len('x')", {"len": "b"}, r"has no variables \['len'\]"),
        ],
    )
    def test_the_reason_of_a_refusal(self, body: str, mapping: dict, reason: str, tmp_path: Path) -> None:
        path = written(tmp_path, f"def f(st):\n    {body}\n")
        before = path.read_bytes()
        with pytest.raises(ValueError, match=reason):
            rename_in_function(path, "f", mapping)
        assert path.read_bytes() == before

    def test_a_comprehension_variable_of_the_same_name_stays(self, tmp_path: Path) -> None:
        path = written(tmp_path, "def f(xs):\n    x = 1\n    ys = [x for x in xs]\n    return x, ys\n")
        assert rename_in_function(path, "f", {"x": "first"}) == 2
        assert path.read_text(encoding="utf-8") == "def f(xs):\n    first = 1\n    ys = [x for x in xs]\n    return first, ys\n"
