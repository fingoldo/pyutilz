"""scripts/ci_check_extras.py: a package that is installed for the tests and cannot be imported fails the job.

The tests of an optional package skip themselves when it cannot be imported, so such a job used to be green without them.
"""

from __future__ import annotations

import email.message
import sys

import pytest

from tests.ci_script_support import ci_script

pytest.importorskip("packaging")

REQUIREMENTS = [
    "numpy>=1.20",
    "pandas>=1.5",
    "orjson>=3; python_version < '99'",
    "pandas>=1.5; extra == 'pandas'",
    "pyarrow>=10; extra == 'pandas'",
    "Flask>=2; extra == 'dash'",
    "orjson>=3; extra == 'speedups'",
    "nltk; extra == 'nlp'",
    "spacy; python_version < '3' and extra == 'nlp'",
    "boto3; extra == 'google-cloud'",
    "pyutilz[pandas,nlp]; extra == 'all'",
    "pyutilz[all]; extra == 'everything'",
    "pyutilz[everything]; extra == 'all'",
]


@pytest.fixture(scope="module")
def script():
    with ci_script("ci_check_extras") as module:
        yield module


class TestPackages:
    @pytest.mark.parametrize(
        ("extras", "expected"),
        [
            (["dash"], ["flask"]),
            (["pandas"], ["pyarrow"]),  # pandas itself comes with the core
            (["speedups"], []),  # and so does orjson
            (["nlp"], ["nltk"]),  # the marker of spacy excludes this interpreter
            (["Google_Cloud"], ["boto3"]),
            (["pandas", "dash", "pandas"], ["flask", "pyarrow"]),
        ],
    )
    def test_what_an_extra_adds_to_the_core(self, script, extras, expected):
        assert sorted(script.packages(extras, REQUIREMENTS)) == expected

    def test_extras_that_name_each_other_are_followed_once(self, script):
        assert sorted(script.packages(["everything"], REQUIREMENTS)) == ["nltk", "pyarrow"]


class TestImportError:
    def test_a_package_that_works(self, script):
        assert script.import_error("json") is None

    def test_a_package_that_is_missing(self, script):
        assert script.import_error("not-installed-anywhere") == "import not_installed_anywhere: ModuleNotFoundError: No module named 'not_installed_anywhere'"

    def test_a_package_that_breaks_while_it_is_imported(self, script, tmp_path, monkeypatch):
        (tmp_path / "broken_on_this_python.py").write_text("raise RuntimeError('built for another interpreter')\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        assert script.import_error("broken-on-this-python") == "import broken_on_this_python: RuntimeError: built for another interpreter"

    def test_the_module_can_have_another_name_than_the_package(self, script, monkeypatch):
        monkeypatch.setitem(sys.modules, "bs4", email)
        assert script.import_error("beautifulsoup4") is None


class TestMain:
    @pytest.fixture(autouse=True)
    def _metadata(self, script, monkeypatch):
        """The metadata of an installed project with the extras above."""
        described = email.message.Message()
        for name in ("pandas", "dash", "speedups", "nlp", "google-cloud", "all", "everything"):
            described["Provides-Extra"] = name
        monkeypatch.setattr(script.importlib.metadata, "metadata", lambda name: described)
        monkeypatch.setattr(script.importlib.metadata, "requires", lambda name: REQUIREMENTS)

    def test_every_package_works(self, script, monkeypatch, capsys):
        monkeypatch.setattr(script, "import_error", lambda name: None)
        assert script.main(["pandas,dash"]) == 0
        assert capsys.readouterr().out.split() == ["ok", "flask", "ok", "pyarrow"]

    def test_one_that_does_not_fails_the_step_and_the_others_are_still_tried(self, script, monkeypatch, capsys):
        monkeypatch.setattr(script, "import_error", lambda name: "import flask: ImportError: no such symbol" if name == "flask" else None)
        assert script.main(["dash,pandas"]) == 1
        assert capsys.readouterr().out.splitlines() == ["::error::flask is installed for the tests but unusable: import flask: ImportError: no such symbol", "ok pyarrow"]

    @pytest.mark.parametrize("arguments", [["pandas,no-such-extra"], []])
    def test_a_name_that_is_no_extra_or_none_at_all_is_an_error(self, script, arguments, capsys):
        assert script.main(arguments) == 2
        assert "pyutilz has no extra" in capsys.readouterr().out
