"""Inflected words without a morphological analyser: swap a noun and keep its case, strip an ending, pick the form that goes with a number.

The code knows no language. Every rule comes from the caller as plain data (a JSON file per language is the usual home), so a new language needs a new table, not new code:

- `NounReplacer` puts one noun in the place of another in running text. Case and number stay, and the adjective in front changes its ending with the noun.
- `strip_ending` and `stem_words` cut the ending off a word, so that inflected forms of a search meet.
- `plural_category` and `agree` pick the form of a counted noun by the CLDR plural category of the number.
"""

__all__ = ["NounReplacer", "agree", "plural_category", "recase", "stem_words", "strip_ending"]

import re
from typing import Any, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Tuple

# The word right in front of a match, with the one space between them.
_WORD_IN_FRONT = re.compile(r"([^\W\d_]+) \Z")


def _longest_first(endings: "Sequence[str]") -> str:
    """The endings as one alternation in which no ending hides a longer one."""
    return "|".join(re.escape(ending) for ending in sorted(endings, key=len, reverse=True))


def recase(found: str, replacement: str) -> str:
    """`replacement` in the case of the text it replaces: capitals stay capitals, a leading capital stays one, anything else is lower.

    >>> recase('Colour', 'color')
    'Color'
    """
    if len(found) > 1 and found.isupper():
        return replacement.upper()
    return replacement.capitalize() if found[:1].isupper() else replacement.lower()


class _Option(NamedTuple):
    """One replacement of one form of the old noun."""

    noun: str
    adjective: Tuple[Tuple[str, str], ...]
    after_words: Optional[FrozenSet[str]]
    keeps_lower_case: bool


class NounReplacer:
    """Puts one noun in the place of another, in the same case and number.

    `rules` is a mapping with these keys:

    - `stem`: the part of the old noun that all its forms share, as a text or as parts that are joined.
    - `nouns`: ending of the old noun -> the replacements to try in order. A replacement is a mapping with `noun`, the new form;
      `adjective`, ending of the adjective in front -> its new ending; `after_words` (optional), the words one of which has to stand right in front of the noun
      phrase, because one form of the old noun can stand for several cases and the preposition tells them apart; and `keeps_lower_case` (optional), which
      leaves the new noun in lower case after a capitalised old one.
    - `after` (optional): last letter of the adjective's stem -> {new ending: how it is spelled after that letter}.
    - `phrases` (optional): fixed text -> its replacement, put in before the nouns are looked at; `{stem}` stands for the stem.

    A replacement fits when its `after_words` allow it and the adjective, if there is one, has a listed ending. The first that fits is taken. A form of the
    noun the table does not list stays as it is. A table without a stem or without nouns raises a `ValueError` that names what is missing.

    >>> rules = {"stem": "cas", "nouns": {"a": [{"noun": "hogar", "adjective": {"a": "o"}}]}}
    >>> NounReplacer(rules).replace("mi casa, nueva casa")
    'mi hogar, nuevo hogar'
    """

    def __init__(self, rules: Mapping[str, Any]) -> None:
        stem = rules.get("stem")
        self.stem = stem if isinstance(stem, str) else "".join(stem or ())
        if not self.stem or not rules.get("nouns"):
            raise ValueError("the rules need a `stem` and at least one form in `nouns`")
        self._options: Dict[str, List[_Option]] = {
            ending.lower(): [
                _Option(
                    noun=option["noun"],
                    # The longest ending first: "-shchey" has to be tried before "-ey".
                    adjective=tuple(sorted(option.get("adjective", {}).items(), key=lambda pair: -len(pair[0]))),
                    after_words=frozenset(word.lower() for word in option["after_words"]) if "after_words" in option else None,
                    keeps_lower_case=bool(option.get("keeps_lower_case")),
                )
                for option in options
            ]
            for ending, options in rules["nouns"].items()
        }
        self._spelled_after: Mapping[str, Mapping[str, str]] = rules.get("after", {})
        self._phrases = [(phrase.replace("{stem}", self.stem), replacement) for phrase, replacement in rules.get("phrases", {}).items()]
        adjective_endings = {ending for options in self._options.values() for option in options for ending, _ in option.adjective}
        in_front = rf"(?:(?P<adjective>[^\W\d_]+?(?:{_longest_first(list(adjective_endings))})) )?" if adjective_endings else "(?P<adjective>(?!))?"
        noun = rf"(?P<noun>{re.escape(self.stem)}(?P<ending>{_longest_first(list(self._options))}))"
        self._pattern = re.compile(rf"(?<![^\W\d_]){in_front}{noun}(?![^\W\d_])", re.IGNORECASE)

    def replace(self, text: str) -> str:
        """`text` with the fixed phrases put in and then every listed form of the noun replaced."""
        for phrase, replacement in self._phrases:
            text = text.replace(phrase, replacement)
        return self._pattern.sub(self._swapped, text)

    def _swapped(self, match: "re.Match[str]") -> str:
        """One adjective and noun after the change, or as they stand when no replacement fits."""
        noun, adjective = match.group("noun"), match.group("adjective")
        in_front = _WORD_IN_FRONT.search(match.string, 0, match.start())
        word = in_front.group(1).lower() if in_front else None
        for option in self._options[match.group("ending").lower()]:
            if option.after_words is not None and word not in option.after_words:
                continue
            new = option.noun if option.keeps_lower_case or not noun[0].isupper() else option.noun[0].upper() + option.noun[1:]
            if adjective is None:
                return new
            for ending, put in option.adjective:
                if adjective.lower().endswith(ending.lower()):
                    stem = adjective[: len(adjective) - len(ending)]
                    return f"{stem}{self._spelled_after.get(stem[-1:].lower(), {}).get(put, put)} {new}"
        return match.group(0)


def strip_ending(word: str, endings: "Sequence[str]", shortest_stem: int = 1) -> str:
    """`word` without the first of `endings` it has, unless that leaves fewer than `shortest_stem` letters: a short word loses more by it than a search gains.

    >>> strip_ending('kindern', ('ern', 'en'), 3)
    'kind'
    """
    for ending in endings:
        if ending and word.endswith(ending) and len(word) - len(ending) >= shortest_stem:
            return word[: -len(ending)]
    return word


def stem_words(text: str, endings: "Sequence[str]", shortest_stem: int = 1) -> str:
    """Every word of `text` through `strip_ending`, joined by one space."""
    return " ".join(strip_ending(word, endings, shortest_stem) for word in text.split())


def _holds(rule: Mapping[str, Any], n: int) -> bool:
    """Whether every condition the rule states is true of `n`."""
    return (
        ("is" not in rule or n in rule["is"])
        and ("mod10" not in rule or n % 10 in rule["mod10"])
        and ("mod100" not in rule or n % 100 in rule["mod100"])
        and ("not_mod100" not in rule or n % 100 not in rule["not_mod100"])
    )


def plural_category(n: int, rules: "Sequence[Mapping[str, Any]]") -> str:
    """The plural category of the whole number `n`: the `category` of the first rule whose conditions hold.

    The conditions are `is` (the number itself), `mod10`, `mod100` (its last digits) and `not_mod100` (last two digits it must not have), each a list of numbers.
    A rule without a condition holds for every number, so the last one of a language is such a rule.

    >>> plural_category(1, [{"category": "one", "is": [1]}, {"category": "other"}])
    'one'
    """
    n = abs(int(n))
    for rule in rules:
        if _holds(rule, n):
            return str(rule["category"])
    raise ValueError(f"no plural rule holds for {n}; the last rule should have no condition")


def agree(n: int, forms: "Sequence[str]", rules: "Sequence[Mapping[str, Any]]") -> str:
    """The form of a counted phrase that goes with `n`.

    The forms stand in the order of the categories of `rules`. Two forms are "one" and everything else, in any language. The last category takes the last form,
    so three forms also work for a language with two categories.

    >>> agree(3, ('job', 'jobs'), [{"category": "one", "is": [1]}, {"category": "other"}])
    'jobs'
    """
    category = plural_category(n, rules)
    if len(forms) == 2:
        return forms[0 if category == "one" else 1]
    order = [str(rule["category"]) for rule in rules]
    if not 3 <= len(forms) <= max(3, len(order)):
        raise ValueError(f"expected 2 or 3 forms, got {len(forms)}: {list(forms)!r}")
    return forms[-1 if category == order[-1] else order.index(category)]
