"""The runaway-decoder check: it must flag repetition and must NOT flag an honest verbose extraction."""

from __future__ import annotations

import random
import re

import pytest

from pyutilz.llm._progress import TAIL_CHARS
from pyutilz.llm.degeneracy import DegeneracyThresholds, degeneracy_report, repetition_loop
from tests.timing_support import best_seconds


def test_an_honest_extraction_is_not_flagged_and_the_report_says_what_it_measured() -> None:
    """A checker that reports only its hits cannot be told from one that never ran, so the counts travel."""
    honest = [((f"c{i}", "CAUSES", f"f{i}"), f"quote {i}") for i in range(12)]
    r = degeneracy_report(honest)
    assert r.degenerate is False
    assert r.n_records == 12 and r.duplicate_records == 0
    assert r.thresholds["max_records"] == DegeneracyThresholds().max_records


def test_the_three_shapes_a_repeating_decoder_leaves_behind_are_each_caught() -> None:
    """Identical records, one span reused across unrelated records, and an implausible count."""
    same_claim = [(("hanging", "CAUSES", "death"), f"q{i}") for i in range(10)]
    assert degeneracy_report(same_claim).degenerate is True

    one_span = [((f"s{i}", "CAUSES", f"o{i}"), "the same sentence") for i in range(12)]
    assert any("one_quote_reused" in f for f in degeneracy_report(one_span).flags)

    runaway = [((f"s{i}", "CAUSES", f"o{i}"), f"q{i}") for i in range(231)]
    assert any("record_count_implausible" in f for f in degeneracy_report(runaway).flags)


def test_re_wrapped_copies_of_one_span_count_as_one() -> None:
    """A decoder re-wrapping the sentence it is copying must not thereby escape the reuse count."""
    wrapped = [((f"s{i}", "CAUSES", f"o{i}"), "the  same\n sentence " if i % 2 else "the same sentence") for i in range(12)]
    assert any("one_quote_reused" in f for f in degeneracy_report(wrapped).flags)


def test_a_caller_may_raise_the_bound_without_silencing_the_check() -> None:
    """Documents that legitimately yield hundreds of records raise the bound; they do not disable it."""
    many = [((f"s{i}", "CAUSES", f"o{i}"), f"q{i}") for i in range(200)]
    assert degeneracy_report(many).degenerate is True
    generous = degeneracy_report(many, DegeneracyThresholds(max_records=500))
    assert generous.degenerate is False and generous.n_records == 200


def test_a_decoder_repeating_one_short_unit_to_the_end_is_a_loop() -> None:
    """The measured collapse: thousands of characters of "Hmm." back to back, whitespace varying."""
    text = "Let me check example 3 against the IPA. " * 5 + "Hmm.\nHmm. " * 400
    assert (repetition_loop(text) or "").strip() == "Hmm."


def test_repetition_that_the_stream_moved_past_is_not_a_loop() -> None:
    """A loop is something the decoder is still doing; one that ended and was followed by prose is not stuck."""
    text = "Hmm. " * 400 + " ".join(f"Example {i} is fine, the IPA matches the sentence." for i in range(60))
    assert repetition_loop(text) is None


def test_structured_but_varied_output_is_not_a_loop() -> None:
    """Verdict lists repeat structure, never one unit verbatim, so they must not trip the check."""
    text = "".join(f'{{"sense_id": "s{i}", "example_idx": {i % 7}, "status": "ok"}},' for i in range(300))
    assert repetition_loop(text) is None


def test_short_text_is_never_a_loop() -> None:
    assert repetition_loop("Hmm. " * 10) is None
    assert repetition_loop("") is None


@pytest.mark.parametrize("cut", ["", "H", "Hm", "Hmm", "Hmm."])
def test_a_loop_is_found_when_the_stream_ends_inside_a_unit(cut: str) -> None:
    unit = repetition_loop("Hmm. " * 400 + cut)
    assert unit is not None
    assert sorted(unit.replace(" ", "")) == sorted("Hmm.")


#: Loops that are mostly whitespace, each with the unit that is reported.
PADDED = {
    "newlines": ("\n" * 5_000, "\n"),
    "spaces": (" " * 5_000, " "),
    "indentation": ("\n                " * 300, " "),
    "indented row": ('            "value": 0,\n' * 300, ' "value": 0,'),
    "padded table row": ("| x                                        | 0        |\n" * 200, " | x | 0 |"),
    "line between blank lines": ("ok\n\n\n\n\n\n\n\n\n\n" * 1_000, " ok"),
}


@pytest.mark.parametrize("min_span", [300, 1_200])
@pytest.mark.parametrize("name", list(PADDED))
def test_whitespace_belongs_to_the_loop(name: str, min_span: int) -> None:
    """The text was shortened first and measured then, so a loop that is mostly indentation or padding never got long enough."""
    text, unit = PADDED[name]
    assert repetition_loop(f"The answer:{text}", min_span=min_span) == unit
    assert repetition_loop(f"The answer:{text}"[-TAIL_CHARS:], min_span=min_span) == unit, "what StreamProgress keeps is enough"


@pytest.mark.parametrize("min_span", [300, 1_200])
def test_a_loop_has_to_cover_the_span(min_span: int) -> None:
    before = "The rows of the table follow. "
    row = "| x       | 0  |\n"
    assert repetition_loop(before + row * (min_span // len(row) - 1), min_span=min_span) is None
    assert repetition_loop(before + row * (min_span // len(row) + 1), min_span=min_span) == " | x | 0 |"


def test_whitespace_after_an_answer_is_a_loop_only_when_it_goes_on() -> None:
    assert repetition_loop("A whole answer." + "\n" * 1_199) is None
    assert repetition_loop("A whole answer." + "\n" * 1_200) == "\n"


def _by_backtracking(tail: str, min_span: int) -> str | None:
    """The rule in its first form: a slow regular expression, exact for a text whose whitespace needs no shortening."""
    match = re.search(r"(.{1,80}?)(?:\1){12,}\Z", tail, re.DOTALL)
    return match.group(1) if match is not None and match.end() - match.start() >= min_span else None


def test_the_answers_are_those_of_the_regular_expression() -> None:
    """On random ends of a text: with a loop and without one, broken off inside a unit, and with units that contain a smaller loop."""
    rng = random.Random(20261223)
    found = 0
    for _ in range(300):
        unit = "".join(rng.choice("ab.") for _ in range(rng.choice([1, 2, 3, 7, 20, 79, 80, 81])))
        before = "".join(rng.choice("abc.") for _ in range(rng.randrange(60)))
        text = before + unit * rng.randrange(1, 40) + unit[: rng.randrange(len(unit) + 1)] + rng.choice(["", "", "", "c"])
        min_span = rng.choice([50, 150, 400])
        expected = _by_backtracking(text, min_span) if len(text) >= min_span else None
        assert repetition_loop(text, min_span=min_span) == expected, (text, min_span)
        found += expected is not None
    assert 50 < found < 250


@pytest.mark.parametrize(
    "tail",
    ["a" * 2_399 + "b", "abc " * 600 + "x", "| a | b |\n" * 240 + "end", "An ordinary sentence with some words in it, number 7. " * 45 + "Done"],
    ids=["one letter", "short words", "table", "prose"],
)
def test_an_end_that_is_almost_a_loop_is_judged_quickly(tail: str) -> None:
    """A watcher asks every second, in the event loop of all streams. Backtracking needed up to 0.9 s here."""
    assert repetition_loop(tail) is None
    assert 10 * best_seconds(lambda: repetition_loop(tail)) < best_seconds(lambda: _by_backtracking(tail, 1_200))
