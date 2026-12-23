"""scripts/ci_extras_alone.py: a module that needs a package of another extra is found, although it works where all extras are installed.

Nothing is installed here: the environments are replaced by the running interpreter or by prepared failures.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

from tests.ci_script_support import SCRIPTS, ci_script

pytest.importorskip("packaging")

METADATA = """Metadata-Version: 2.4
Name: pyutilz
Version: 9.9
Requires-Dist: numpy>=1.20
Requires-Dist: selenium; extra == "web"
Requires-Dist: google-genai; extra == "llm"
Requires-Dist: pyutilz[web,llm]; extra == "all"
Provides-Extra: web
Provides-Extra: llm
Provides-Extra: all
"""


@pytest.fixture(scope="module")
def script():
    with ci_script("ci_check_extras"), ci_script("ci_extras_alone") as module:
        yield module


@pytest.fixture
def wheel_file(tmp_path):
    path = tmp_path / "pyutilz-9.9-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("pyutilz/__init__.py", "pyutilz/web/__init__.py", "pyutilz/web/browser.py", "pyutilz/dev/__main__.py", "pyutilz/py.typed"):
            archive.writestr(name, "")
        archive.writestr("pyutilz-9.9.dist-info/METADATA", METADATA)
    return path


def test_the_wheel_says_what_is_in_it(script, wheel_file):
    wheel = script.read_wheel(wheel_file)
    assert wheel.modules == ["pyutilz", "pyutilz.web", "pyutilz.web.browser"], "a __main__ would run something when it is imported"
    assert wheel.extras == ["web", "llm", "all"]
    assert script.import_names(["web"], wheel.requirements) == {"selenium"}
    assert script.import_names(["all"], wheel.requirements) == {"selenium", "google.genai"}


class TestDefects:
    """One extra is installed and promises ``selenium``; ``google.genai`` belongs to another one."""

    OPTIONAL = {"selenium", "google.genai"}

    def _defects(self, script, *failures):
        return script.defects([script.Failure(*failure) for failure in failures], {"pyutilz.core"}, self.OPTIONAL, {"selenium"})

    @pytest.mark.parametrize("missing", ["google", "google.genai", "google.genai.types", "py_ci_shared"])
    def test_a_module_may_miss_the_package_of_another_extra(self, script, missing):
        assert self._defects(script, ("pyutilz.llm.gemini", True, missing, "ModuleNotFoundError: ...")) == []

    @pytest.mark.parametrize(
        ("failure", "why"),
        [
            (("pyutilz.core", True, "google", "ImportError: x"), "it promises to work without any extra"),
            (("selenium", True, "google", "ImportError: x"), "it is a package of the installed extra"),
            (("pyutilz.web.browser", True, "selenium", "ImportError: x"), "the extra is installed, so its package has to be there"),
            (("pyutilz.web.browser", True, "distutils", "ImportError: x"), "no extra brings that package"),
            (("pyutilz.web.browser", True, "googlemaps", "ImportError: x"), "a name that only starts like an allowed one"),
            (("pyutilz.web.browser", True, None, "ImportError: x"), "the error names no package"),
            (("pyutilz.web.browser", False, "google", "AttributeError: x"), "it is no ImportError"),
        ],
    )
    def test_everything_else_is_a_defect(self, script, failure, why):
        assert self._defects(script, failure) == [f"import {failure[0]}: {failure[3]}"], why


def test_the_tables_are_those_of_the_masking_test(script):
    own = script.shared_table("_LEAF_MODULE_OWN_GROUP")
    assert "web" in own.values()
    assert {name.partition(".")[0] for name in own} == {"pyutilz"}
    assert "pyutilz.data.pandaslib" in script.modules_that_must_work("core")
    assert {module for module, group in own.items() if group == "web"} <= script.modules_that_must_work("web")
    with pytest.raises(LookupError, match="no table _RENAMED"):
        script.shared_table("_RENAMED")


class TestProbe:
    def test_the_failures_of_an_interpreter(self, script, tmp_path):
        assert script.probe(Path(sys.executable), ["json", "not_there.at_all"], tmp_path) == [
            script.Failure("not_there.at_all", True, "not_there", "ModuleNotFoundError: No module named 'not_there'")
        ]

    def test_an_interpreter_that_does_not_answer(self, script, tmp_path, monkeypatch):
        """An import can end the whole process, and that must not count as "no failures"."""
        monkeypatch.setattr(script, "PROBE", "import os; os._exit(7)")
        (failure,) = script.probe(Path(sys.executable), ["json"], tmp_path)
        assert failure.module == "(the interpreter)" and failure.message.startswith("exit code 7")
        assert script.defects([failure], set(), {"selenium"}, set()) == ["import (the interpreter): " + failure.message]


class TestMain:
    @pytest.fixture(autouse=True)
    def _nothing_left_out(self, script, monkeypatch):
        monkeypatch.setattr(script, "NOT_CHECKED", {"all": "names the others"})

    def test_every_extra_is_checked_and_a_defect_fails_the_run(self, script, wheel_file, monkeypatch, capsys):
        cases = []

        def check(wheel, extra):
            cases.append(extra)
            return (["import pyutilz.web.browser: ImportError: x"] if extra == "web" else []), set()

        monkeypatch.setattr(script, "check", check)
        assert script.main([str(wheel_file)]) == 1
        assert cases == ["core", "web", "llm"]
        assert "::error::web: import pyutilz.web.browser: ImportError: x" in capsys.readouterr().out
        assert script.main([str(wheel_file), "--only", "core,llm"]) == 0
        assert cases[3:] == ["core", "llm"]

    def test_a_module_that_works_nowhere_fails_the_run(self, script, wheel_file, monkeypatch, capsys):
        """It misses a package of another extra in each environment, which is allowed in each of them."""
        failing = {"core": {"pyutilz.web", "pyutilz.web.browser"}, "web": {"pyutilz.web.browser"}, "llm": {"pyutilz.web", "pyutilz.web.browser"}}
        monkeypatch.setattr(script, "check", lambda wheel, extra: ([], failing[extra]))
        assert script.main([str(wheel_file)]) == 1
        assert "::error::no single extra is enough for pyutilz.web.browser" in capsys.readouterr().out
        assert script.main([str(wheel_file), "--only", "core"]) == 0, "one environment does not show that no other one works"

    def test_an_exemption_for_an_extra_that_is_gone_is_an_error(self, script, wheel_file, monkeypatch, capsys):
        monkeypatch.setattr(script, "NOT_CHECKED", {"all": "names the others", "gpu": "needs CUDA"})
        assert script.main([str(wheel_file)]) == 2
        assert "gpu" in capsys.readouterr().out


def test_the_masking_test_is_where_the_script_looks_for_it(script):
    assert script.TABLES == SCRIPTS.parent / "tests" / "test_meta" / "test_optional_deps_isolation.py" and script.TABLES.is_file()
