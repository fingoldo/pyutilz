"""Behaviour of `pyutilz.text.inflection` on Russian, Spanish and made-up tables: the code itself knows no language."""

import doctest

import pytest

from pyutilz.text import inflection
from pyutilz.text.inflection import NounReplacer, agree, plural_category, recase, stem_words, strip_ending

RUSSIAN = {
    "stem": ["загад", "к"],
    "phrases": {"старой {stem}ой": "давним вопросом"},
    "nouns": {
        "а": [{"noun": "вопрос", "adjective": {"ая": "ый"}}],
        "ой": [{"noun": "вопросом", "adjective": {"ой": "ым", "щей": "щим"}}],
        "е": [
            {"noun": "вопросу", "adjective": {"ой": "ому", "щей": "щему"}, "after_words": ["к", "по"]},
            {"noun": "вопросе", "adjective": {"ой": "ом", "щей": "щем"}},
        ],
        "и": [
            {"noun": "вопроса", "adjective": {"ой": "ого"}, "after_words": ["от", "без"], "keeps_lower_case": True},
            {"noun": "вопросы", "adjective": {"ые": "ые"}},
            {"noun": "вопроса", "adjective": {"ой": "ого"}},
        ],
        "ами": [{"noun": "вопросами", "adjective": {"ыми": "ыми"}}],
    },
    "after": {"к": {"ый": "ий", "ым": "им"}},
}
RUSSIAN_PLURAL = [
    {"category": "one", "mod10": [1], "not_mod100": [11]},
    {"category": "few", "mod10": [2, 3, 4], "not_mod100": [12, 13, 14]},
    {"category": "many"},
]
ENGLISH_PLURAL = [{"category": "one", "is": [1]}, {"category": "other"}]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("трудная загадка", "трудный вопрос"),
        ("редкая загадка", "редкий вопрос"),
        ("стала загадкой.", "стала вопросом."),
        ("стала редкой загадкой", "стала редким вопросом"),
        ("Загадка", "Вопрос"),
        ("о загадке", "о вопросе"),
        ("к загадке", "к вопросу"),
        ("По трудной загадке", "По трудному вопросу"),
        ("в трудной загадке", "в трудном вопросе"),
        ("при следующей загадке", "при следующем вопросе"),
        ("к следующей загадке", "к следующему вопросу"),
        ("без загадки", "без вопроса"),
        ("от Загадки", "от вопроса"),
        ("трудные загадки", "трудные вопросы"),
        ("часть трудной загадки", "часть трудного вопроса"),
        ("загадки и загадками", "вопросы и вопросами"),
        ("старой загадкой", "давним вопросом"),
    ],
)
def test_the_new_noun_has_the_case_of_the_old_one(text: str, expected: str) -> None:
    assert NounReplacer(RUSSIAN).replace(text) == expected


@pytest.mark.parametrize("text", ["", "нет такого слова", "загадкам", "разгадка", "загадкология", "отгадка", "синих загадки" + "щ"])
def test_a_form_or_word_outside_the_table_stays(text: str) -> None:
    assert NounReplacer(RUSSIAN).replace(text) == text


def test_the_word_in_front_has_to_stand_next_to_the_phrase() -> None:
    replacer = NounReplacer(RUSSIAN)
    assert replacer.replace("по, загадке") == "по, вопросе"
    assert replacer.replace("тропо загадке") == "тропо вопросе"


def test_an_adjective_none_of_the_replacements_knows_leaves_the_phrase_alone() -> None:
    rules = {"stem": "x", "nouns": {"a": [{"noun": "y", "adjective": {"ta": "to"}, "after_words": ["de"]}]}}
    assert NounReplacer(rules).replace("de alta xa, alta xa, de xa") == "de alto y, alta xa, de y"


def test_a_table_without_adjectives() -> None:
    assert NounReplacer({"stem": "foo", "nouns": {"": [{"noun": "bar"}], "s": [{"noun": "bars"}]}}).replace("Foo and foos, food") == "Bar and bars, food"


@pytest.mark.parametrize("rules", [{}, {"stem": "x"}, {"nouns": {"a": []}}, {"stem": [], "nouns": {"a": []}}])
def test_an_empty_table_is_refused(rules: dict) -> None:
    with pytest.raises(ValueError, match="stem"):
        NounReplacer(rules)


@pytest.mark.parametrize(("found", "expected"), [("TERM", "WORD"), ("Term", "Word"), ("term", "word"), ("W", "Word"), ("", "word")])
def test_recase(found: str, expected: str) -> None:
    assert recase(found, "word") == expected


def test_strip_ending_takes_the_first_that_leaves_enough() -> None:
    assert strip_ending("kindern", ("ern", "rn"), 4) == "kind"
    assert strip_ending("kindern", ("ern", "rn"), 5) == "kinde"
    assert strip_ending("kindern", ("ern", "rn"), 6) == "kindern"
    assert strip_ending("kindern", ("",), 1) == "kindern"
    assert stem_words("  болью   болями ", ("ями", "ю"), 3) == "боль бол"


@pytest.mark.parametrize(("n", "form"), [(1, "день"), (21, "день"), (-1, "день"), (2, "дня"), (24, "дня"), (0, "дней"), (5, "дней"), (11, "дней"), (12, "дней"), (111, "дней")])
def test_russian_forms(n: int, form: str) -> None:
    assert agree(n, ("день", "дня", "дней"), RUSSIAN_PLURAL) == form


def test_forms_and_categories_of_different_number() -> None:
    assert [agree(n, ("дня", "дней"), RUSSIAN_PLURAL) for n in (1, 2, 21)] == ["дня", "дней", "дня"]
    assert [agree(n, ("day", "-", "days"), ENGLISH_PLURAL) for n in (1, 2)] == ["day", "days"]
    for forms in (("day",), ("a", "b", "c", "d")):
        with pytest.raises(ValueError, match="expected 2 or 3 forms"):
            agree(1, forms, ENGLISH_PLURAL)


def test_rules_that_leave_a_number_out_are_refused() -> None:
    assert plural_category(112, [{"category": "x", "mod100": [12]}]) == "x"
    with pytest.raises(ValueError, match="no plural rule holds for 2"):
        plural_category(2, ENGLISH_PLURAL[:1])


def test_the_examples_in_the_docstrings() -> None:
    assert doctest.testmod(inflection).failed == 0
