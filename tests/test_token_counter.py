"""``pyutilz.llm.token_counter``: which encoding counts, what happens while one cannot be loaded, and that no text can break the count.

tiktoken fetches the published encodings over the network. Most tests here therefore use a stand-in for the package, or an encoder of single bytes that is
built on the spot from the real class.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from collections import OrderedDict
from types import ModuleType

import pytest

from pyutilz.dev.logginglib import reset_log_throttles
from pyutilz.llm import token_counter as tc
from tests.token_encoding_support import SPECIAL_TOKENS, byte_encoding


class _Encoding:
    """Counts one token for every ``size`` characters, and keeps the texts it was given."""

    def __init__(self, name: str, size: int) -> None:
        self.name = name
        self.size = size
        self.texts: list[str] = []

    def encode_ordinary(self, text: str) -> list[int]:
        self.texts.append(text)
        return [0] * (len(text) // self.size)


class _Tiktoken:
    """tiktoken with two encodings. ``down`` holds the names whose files cannot be fetched at the moment, ``asked`` every lookup."""

    def __init__(self) -> None:
        self.encodings = {"cl100k_base": _Encoding("cl100k_base", 2), "o200k_base": _Encoding("o200k_base", 5)}
        self.down: set[str] = set()
        self.asked: list[str] = []

    def get_encoding(self, name: str) -> _Encoding:
        self.asked.append(name)
        if name in self.down:
            raise OSError(f"no route to the file of {name}")
        return self.encodings[name]

    def encoding_for_model(self, model: str) -> _Encoding:
        self.asked.append(model)
        if model.startswith("gpt-4o"):
            if "o200k_base" in self.down:
                raise OSError("no route to the file of o200k_base")
            return self.encodings["o200k_base"]
        if model.startswith("gpt-"):
            return self.encodings["cl100k_base"]
        raise KeyError(f"Could not automatically map {model} to a tokeniser.")


@pytest.fixture(autouse=True)
def _forget_encodings_and_warnings(monkeypatch):
    """Every test starts without a remembered encoding and leaves none behind."""
    monkeypatch.setattr(tc, "_encoding_cache", OrderedDict())
    reset_log_throttles()
    yield
    reset_log_throttles()


@pytest.fixture
def tiktoken(monkeypatch) -> _Tiktoken:
    stand_in = _Tiktoken()
    monkeypatch.setattr(tc, "tiktoken", stand_in)
    return stand_in


@pytest.fixture
def clock(monkeypatch) -> list[float]:
    """The time that the module sees, in its only element."""
    now = [5_000.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    return now


def _private_copy() -> ModuleType:
    """The module, run once more under another name. What is imported under its real name stays as it is."""
    spec = importlib.util.spec_from_file_location("token_counter_private_copy", tc.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestWithoutTiktoken:
    @pytest.fixture(autouse=True)
    def _no_tiktoken(self, monkeypatch):
        monkeypatch.setattr(tc, "tiktoken", None)

    @pytest.mark.parametrize(("text", "tokens"), [("", 0), ("abc", 0), ("hello world test", 4), ("The quick brown fox jumps over the lazy dog", 10)])
    def test_a_quarter_of_the_length_is_the_count(self, text, tokens):
        assert tc.count_tokens(text) == tokens
        assert tc.count_tokens(text, model="gpt-4o") == tokens


class TestImport:
    def test_a_package_that_is_missing_costs_the_exact_counts_only(self, monkeypatch, caplog):
        monkeypatch.setitem(sys.modules, "tiktoken", None)
        module = _private_copy()
        assert module.count_tokens("abcdefgh") == 2
        assert "tiktoken cannot be imported (ModuleNotFoundError" in caplog.text

    def test_so_does_one_whose_import_fails_in_another_way(self, monkeypatch, caplog):
        class _Broken:
            """A finder that stands for a tiktoken whose extension module cannot be loaded."""

            @staticmethod
            def find_spec(name, path=None, target=None):
                if name == "tiktoken":
                    raise OSError("the library does not load")
                return None

        monkeypatch.delitem(sys.modules, "tiktoken", raising=False)
        monkeypatch.setattr(sys, "meta_path", [_Broken, *sys.meta_path])
        assert _private_copy().count_tokens("abcdefgh") == 2
        assert "tiktoken cannot be imported (OSError: the library does not load)" in caplog.text

    def test_it_loads_no_encoding(self, monkeypatch):
        """The files of an encoding may come over the network, which is no business of an import."""
        stand_in = _Tiktoken()
        monkeypatch.setitem(sys.modules, "tiktoken", stand_in)
        module = _private_copy()
        assert stand_in.asked == []
        assert module.count_tokens("abcdefgh") == 4
        assert stand_in.asked == ["cl100k_base"]

    def test_the_size_of_the_cache_comes_from_its_variable(self, monkeypatch):
        monkeypatch.setenv("PYUTILZ_TOKEN_ENCODING_CACHE_MAX_SIZE", "3")
        assert _private_copy()._ENCODING_CACHE_MAX_SIZE == 3


class TestWhichEncodingCounts:
    def test_a_text_without_a_model_is_counted_with_cl100k_base(self, tiktoken):
        assert tc.count_tokens("a" * 20) == 10
        assert tc.count_tokens("") == 0
        assert tiktoken.asked == ["cl100k_base"], "the encoding is kept"

    def test_a_model_is_counted_with_its_own(self, tiktoken):
        assert tc.count_tokens("a" * 20, model="gpt-4o") == 4
        assert tc.count_tokens("a" * 20, model="gpt-3.5-turbo") == 10

    def test_a_name_that_tiktoken_does_not_know_is_asked_once(self, tiktoken, clock, caplog):
        for _ in range(3):
            assert tc.count_tokens("a" * 20, model="vendor/other") == 10
            clock[0] += 10_000
        assert tiktoken.asked == ["vendor/other", "cl100k_base"]
        assert caplog.text == ""

    @pytest.mark.live  # downloads the encoding where tiktoken has not kept it yet
    def test_the_published_encoding_gives_its_own_count(self):
        real = pytest.importorskip("tiktoken")
        text = "The quick brown fox jumps over the lazy dog, 12345."
        assert tc.count_tokens(text) == len(real.get_encoding("cl100k_base").encode(text))


class TestAnEncodingThatCannotBeLoaded:
    def test_it_is_asked_for_again_and_then_used(self, tiktoken, clock, caplog):
        """The fallback used to stay with the model for the life of the process."""
        text = "a" * 20
        tiktoken.down = {"o200k_base"}
        assert tc.count_tokens(text, model="gpt-4o") == 10, "counted with cl100k_base meanwhile"
        tiktoken.down = set()
        clock[0] += tc._RETRY_AFTER_S - 1
        assert tc.count_tokens(text, model="gpt-4o") == 10
        assert tiktoken.asked == ["gpt-4o", "cl100k_base"], "a dead network is not asked on every count"
        clock[0] += 1
        assert tc.count_tokens(text, model="gpt-4o") == 4
        clock[0] += 10 * tc._RETRY_AFTER_S
        assert tc.count_tokens(text, model="gpt-4o") == 4
        assert tiktoken.asked == ["gpt-4o", "cl100k_base", "gpt-4o"], "a loaded one is kept"
        assert re.findall("tiktoken cannot load.*", caplog.text) == [
            (
                "tiktoken cannot load the encoding for gpt-4o (OSError: no route to the file of o200k_base). Tokens are counted with cl100k_base until it can; "
                "the next attempt comes in 300 s."
            )
        ]

    @pytest.mark.parametrize("model", [None, "vendor/other", "gpt-4o"])
    def test_without_any_encoding_the_length_decides_until_one_loads(self, tiktoken, clock, caplog, model):
        text = "a" * 20
        tiktoken.down = {"cl100k_base", "o200k_base"}
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                assert tc.count_tokens(text, model=model) == 5
                clock[0] += 2 * tc._RETRY_AFTER_S
        warnings = [record.getMessage() for record in caplog.records]
        assert len(warnings) == len(set(warnings)), "each failure is reported once"
        assert all("estimated as len(text) // 4" in message for message in warnings) and warnings
        tiktoken.down = set()
        assert tc.count_tokens(text, model=model) == (4 if model == "gpt-4o" else 10)


class TestCacheOfEncodings:
    """One entry for every model name ever asked for would grow without end, in a process that goes through a catalogue of hundreds for example."""

    @pytest.fixture(autouse=True)
    def _room_for_two(self, monkeypatch, tiktoken):
        monkeypatch.setattr(tc, "_ENCODING_CACHE_MAX_SIZE", 2)

    def test_the_least_recently_used_model_makes_room(self):
        for model in ("gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"):
            tc.count_tokens("text", model=model)
        assert list(tc._encoding_cache) == ["gpt-4o-mini", "gpt-3.5-turbo"]

    def test_a_use_counts_as_recent(self):
        for model in ("gpt-4o", "gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"):
            tc.count_tokens("text", model=model)
        assert list(tc._encoding_cache) == ["gpt-4o", "gpt-3.5-turbo"]

    def test_so_does_a_new_attempt(self, tiktoken, clock):
        tiktoken.down = {"o200k_base"}
        tc.count_tokens("text", model="gpt-4o")
        tc.count_tokens("text")
        clock[0] += tc._RETRY_AFTER_S
        tc.count_tokens("text", model="gpt-4o")
        assert list(tc._encoding_cache) == [None, "gpt-4o"]


class TestAnyTextCanBeCounted:
    @pytest.mark.parametrize("token", SPECIAL_TOKENS)
    def test_a_special_token_counts_as_the_text_it_is(self, token):
        """A page about language models quotes them; the encoder refuses such a text unless it is told that it is ordinary."""
        encoding = byte_encoding()
        text = f"explain {token} please"
        with pytest.raises(ValueError, match="disallowed special token"):
            encoding.encode(text)
        assert tc.count_with(encoding, text) == len(text)

    @pytest.mark.parametrize("character", ["a", " ", "\n", "="], ids=["letters", "spaces", "newlines", "signs"])
    def test_a_million_equal_characters(self, character):
        """tiktoken panics on such a run, with an exception that ``except Exception`` lets through."""
        text = f"start {character * 1_000_000} end"
        assert tc.count_with(byte_encoding(), text) == len(text)

    @pytest.mark.parametrize(
        "run",
        [" " * 50_000, "x" * 50_000, "\n" * 7_001, ("x" * 1_999 + " ") * 10, "word " * 5_000],
        ids=["spaces", "letters", "newlines", "just_short_enough", "words"],
    )
    def test_the_encoder_gets_the_whole_text_without_a_long_run(self, run):
        """The time for one run grows with the square of its length."""
        encoding = _Encoding("recorder", 1)
        text = f"before{run}after"
        assert tc.count_with(encoding, text) == len(text)
        assert "".join(encoding.texts) == text
        assert max(len(found) for part in encoding.texts for found in re.findall(r"\s+|\S+", part)) < 4_000

    def test_a_text_without_a_long_run_is_not_cut(self):
        encoding = _Encoding("recorder", 1)
        text = "An ordinary line, as long as you like. " * 5_000
        tc.count_with(encoding, text)
        assert encoding.texts == [text]
