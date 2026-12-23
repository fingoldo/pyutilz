"""scripts/ci_language_data.py: a download that fails is repeated, and one that keeps failing fails the step.

A job used to go on without the data, and the tests that need it skipped themselves.
"""

from __future__ import annotations

import importlib.util
import textwrap

import pytest

from tests.ci_script_support import ci_script


@pytest.fixture
def script(monkeypatch):
    with ci_script("ci_language_data") as module:
        monkeypatch.setattr(module, "PAUSE_SECONDS", 0.0)
        yield module


def _outcomes(*results):
    """An action that gives these results one after the other, and the list of its calls."""
    calls = []
    waiting = list(results)

    def action():
        calls.append(None)
        return waiting.pop(0)

    return action, calls


class TestRepeated:
    def test_a_success_ends_the_attempts(self, script):
        action, calls = _outcomes(False, True, True)
        assert script.repeated(action, "data") is True
        assert len(calls) == 2

    def test_the_pauses_grow_and_none_follows_the_last_attempt(self, script, monkeypatch, capsys):
        monkeypatch.setattr(script, "PAUSE_SECONDS", 15.0)
        pauses = []
        action, calls = _outcomes(*[False] * 10)
        assert script.repeated(action, "data", sleep=pauses.append) is False
        assert len(calls) == script.ATTEMPTS
        assert pauses == [15.0, 30.0, 45.0]
        assert f"data: attempt {script.ATTEMPTS} of {script.ATTEMPTS} failed" in capsys.readouterr().out


class TestMain:
    @pytest.fixture
    def with_spacy(self, script, monkeypatch):
        """Tell the script whether spaCy is installed."""
        find_spec = importlib.util.find_spec

        def answer(installed):
            spec = object() if installed else None
            monkeypatch.setattr(script.importlib.util, "find_spec", lambda name, *rest: spec if name == "spacy" else find_spec(name, *rest))

        return answer

    def test_both_are_there(self, script, monkeypatch, with_spacy):
        with_spacy(True)
        monkeypatch.setattr(script, "fetch_punkt", lambda: True)
        monkeypatch.setattr(script, "fetch_model", lambda: True)
        assert script.main() == 0

    @pytest.mark.parametrize(("punkt", "model", "named"), [(False, True, "nltk punkt_tab"), (True, False, "en_core_web_sm"), (False, False, "nltk punkt_tab, en_core_web_sm")])
    def test_what_does_not_come_fails_the_step_and_is_named(self, script, monkeypatch, with_spacy, capsys, punkt, model, named):
        with_spacy(True)
        monkeypatch.setattr(script, "fetch_punkt", lambda: punkt)
        monkeypatch.setattr(script, "fetch_model", lambda: model)
        assert script.main() == 1
        errors = [line for line in capsys.readouterr().out.splitlines() if line.startswith("::error::")]
        assert len(errors) == 1 and errors[0].endswith(f": {named}")

    def test_a_python_without_spacy_needs_no_model(self, script, monkeypatch, with_spacy, capsys):
        with_spacy(False)
        monkeypatch.setattr(script, "fetch_punkt", lambda: True)
        monkeypatch.setattr(script, "fetch_model", lambda: pytest.fail("the model of a missing library is downloaded"))
        assert script.main() == 0
        assert "en_core_web_sm is left out" in capsys.readouterr().out


class TestTheDownloads:
    @pytest.mark.parametrize(("sentences", "works"), [("return ['One.', 'Two.']", True), ("raise LookupError('punkt_tab')", False)])
    def test_punkt_counts_only_when_a_text_can_be_split(self, script, monkeypatch, tmp_path, sentences, works):
        """``nltk.download`` returns False when a download fails and raises nothing."""
        (tmp_path / "nltk.py").write_text(
            textwrap.dedent(
                f"""
                def download(name):
                    return {works}


                def sent_tokenize(text):
                    {sentences}
                """
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("PYTHONPATH", str(tmp_path))
        assert script.fetch_punkt() is works

    def test_a_model_that_does_not_load_does_not_count(self, script, monkeypatch):
        commands = []

        def run(*arguments):
            commands.append(arguments)
            return arguments[0] == "-m"  # the download works, loading does not

        monkeypatch.setattr(script, "_python", run)
        assert script.fetch_model() is False
        assert commands[0] == ("-m", "spacy", "download", "en_core_web_sm")
        assert "spacy.load('en_core_web_sm')" in commands[1][1]
