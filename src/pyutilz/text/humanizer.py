"""De-LLM-ize text: strip AI-typical patterns and introduce realistic typos.

Usage::

    from pyutilz.text.humanizer import humanize

    text = humanize(ai_generated_text, typo_count=2)

The ``protected_spans`` parameter accepts ``(start, end)`` character-offset pairs
that the typo engine must leave untouched (e.g. attention-check compliance
phrases in cover letters).
"""

from __future__ import annotations

import logging
import random
import re
from typing import Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# QWERTY adjacency maps
# ---------------------------------------------------------------------------

# Standard US QWERTY layout (lowercase).  Each key maps to its immediate
# physical neighbours (including diagonal).  Used by ``adjacent_key`` typos.
_QWERTY_ADJACENT: dict[str, str] = {
    "q": "wa", "w": "qeas", "e": "wrds", "r": "etdf", "t": "ryfg",
    "y": "tugh", "u": "yijh", "i": "uojk", "o": "iplk", "p": "ol",
    "a": "qwsz", "s": "wedxza", "d": "erfcxs", "f": "rtgvcd",
    "g": "tyhbvf", "h": "yujnbg", "j": "uikmnh", "k": "iolmj",
    "l": "opk",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}

# Russian ЙЦУКЕН layout adjacency.
_YCUKEN_ADJACENT: dict[str, str] = {
    "й": "цф", "ц": "йуфыв", "у": "цквыа", "к": "уеапр",
    "е": "кнпро", "н": "егрол", "г": "нщолд", "ш": "щзлдж",
    "щ": "гшздж", "з": "шщжхэ", "х": "зэж", "ъ": "хэ",
    "ф": "йцыя", "ы": "цуфвач", "в": "укыапс", "а": "кевпрм",
    "п": "еналри", "р": "нгпоит", "о": "гшрлдь", "л": "щгодж",
    "д": "шщлжэб", "ж": "зхдэю", "э": "хъжю",
    "я": "фыч", "ч": "ыясв", "с": "вчмап", "м": "аспи",
    "и": "прмт", "т": "ориьб", "ь": "олтбю", "б": "лдьюж",
    "ю": "джэб",
}


def _get_adjacent(char: str) -> str | None:
    """Return string of adjacent keys for *char*, or None if unsupported."""
    lower = char.lower()
    adj = _QWERTY_ADJACENT.get(lower) or _YCUKEN_ADJACENT.get(lower)
    if adj is None:
        return None
    # Preserve case of original character.
    if char.isupper():
        return adj.upper()
    return adj


# ---------------------------------------------------------------------------
# What is a name and not a word
# ---------------------------------------------------------------------------

_CODE = r"```[\s\S]*?(?:```|\Z)|`[^`\n]+`"
_CODE_RE = re.compile(_CODE)

# Code, links, addresses, paths, file and module names, calls, keyword arguments and flags. Their words are names: a
# link to /robust-etl, "robust=True" or "--robust" stops working when the word in it is replaced.
_NAMES_RE = re.compile(
    "|".join(
        (
            _CODE,
            r"(?<!\S)(?=\S*(?:://|\w@\w))\S*[^\s.,;:!?)\]'\"\u201d\u2019]",
            r"(?<!\S)(?:(?:~|\.{1,2})?/|[A-Za-z]:\\)\S*\w",
            r"(?<!\S)(?=\S*/)\S*\.[a-z]{1,5}\b",
            r"(?<!\S)(?:[\w.-]+[/\\]){2,}[\w.-]*\w",
            r"(?<![\w.@/-])(?:[\w-]+\.)+[a-z]{2,}\b(?:/\S*\w)?",
            r"(?<![\w.-])\w+(?:=\S*[\w)\]}\"']|\(\))",
            r"(?<![\w-])--[A-Za-z][\w-]*",
        )
    )
)


def _outside(names: re.Pattern[str], text: str, rewrite: Callable[[str], str]) -> str:
    """Run *rewrite* over *text* while every match of *names* is hidden behind one character the text does not contain.

    The character comes from Unicode's private area, so it is neither a letter nor a blank for the patterns. *rewrite*
    must keep each of them where it stands.
    """
    kept = names.findall(text)
    if not kept:
        return rewrite(text)
    mark = next(char for char in map(chr, range(0xE000, 0xF900)) if char not in text)
    first, *others = rewrite(names.sub(mark, text)).split(mark)
    return first + "".join(name + part for name, part in zip(kept, others))


# ---------------------------------------------------------------------------
# AI-pattern replacement tables
# ---------------------------------------------------------------------------

# The places where a sentence begins: the start of the text or of a line (also behind the mark of a list item, a heading
# or a quotation), or straight after the end of the sentence before. It is captured and put back rather than looked
# behind, because `[.!?]\s+` is variable-width and Python's `re` rejects a variable-width lookbehind.
_SLOT = r"(?P<lead>(?:\A|\n)[ \t]*(?:(?:[-*+>\u2022]|\#{1,6}|\d{1,3}[.)])[ \t]+)*|[.!?][\"'\u201d\u2019)\]]*\s+)"

# The first letter of what follows a removed phrase. It is part of the match so that the removal itself can give it the
# capital of the phrase; a pass over the whole text afterwards also "corrected" "e.g. pandas" to "e.g. Pandas".
_NEXT = r"(?P<next>[^\W\d_]?)"

# The blanks after a removed phrase, and a line break when the sentence goes on in the next line.
_GAP = r"[ \t]*(?:\n[ \t]*(?=[^\W\d_]))?"

_ANSWERS = r"Certainly|Sure thing|Sure|Absolutely|Of course|Definitely"
_PRAISE = r"(?:Great|Excellent|Good) question"
_OFFERS = r"No problem|I(?:['\u2019]d| would) be (?:happy|glad) to help|(?:Happy|Glad) to help"

# Hedging / deference openers. They are positional: the words are perfectly ordinary mid-sentence ("we are certainly not
# done", "of course the build failed"), and only the opener slot makes them the assistant-voice tic this function exists
# to remove. The slot alone is not enough: "No problem was found in the log" and "I'd be happy to help you migrate" begin
# with the same words. So the phrase also has to end there, the offers with the end of their sentence ("No problem,
# however small, was ignored").
_AI_HEDGING_OPENER_RE = re.compile(
    rf"{_SLOT}(?P<gone>(?:(?:(?:{_ANSWERS}|{_PRAISE})(?:[!.,]+|[ \t]*[\u2014\u2013:]|[ \t]+--?(?=[ \t]))|(?:{_OFFERS})[!.]+)[ \t]*)+){_NEXT}",
    re.I,
)

# The same as the whole first line of the text, where a full stop is often left out.
_AI_HEDGING_FIRST_LINE_RE = re.compile(rf"\A\s*(?:{_ANSWERS}|{_PRAISE}|{_OFFERS})[ \t]*(?=\n)", re.I)

# What answers a question. After a question mark these words are not a tic: "Can you do it? Sure, but not today."
_ANSWER_RE = re.compile(rf"(?:{_ANSWERS}|{_OFFERS})\b", re.I)

# Filler adverbs, POSITIONAL -- the same reasoning as for the hedging openers above: the word is filler only in the
# opener slot, and only with its comma ("Fundamentally different designs need another review").
#
# 2026-09-03. `specifically` and `essentially` were deleted wherever they appeared. Measured cost on the Upwork proposal
# generator that consumes this module: 7 of its 19 stored cover letters had `specifically` removed mid-sentence, and
# mid-sentence is exactly where the word carries meaning. That system prompt REQUIRES it -- "State a gap as a matter of
# degree, not as a categorical absence, and scope it to the specific tool" -- so
#
#     "I haven't worked much with PostHog specifically"   (scoped, honest, door left open)
#
# reached a real client as
#
#     "I haven't worked much with PostHog"                (a categorical no)
#
# turning a softened gap into a flat denial inside a document written to win work. As an opener ("Specifically, we need
# X") the word genuinely is filler and is still removed.
_FILLER_ADVERB_OPENER_RE = re.compile(rf"{_SLOT}(?P<gone>(?:(?:Specifically|Essentially|Basically|Fundamentally),{_GAP})+){_NEXT}", re.I)

# Phrases that announce a sentence. They are set off by commas, at the start of a sentence or inside it; without the
# commas the same words belong to the sentence ("The model is able to summarize long texts", "I work as an AI consultant").
_ANNOUNCEMENT = r"(?:In conclusion|To summari[sz]e|As an AI(?:\s+language\s+model)?)"
_ANNOUNCEMENT_OPENER_RE = re.compile(rf"{_SLOT}(?P<gone>(?:{_ANNOUNCEMENT},{_GAP})+){_NEXT}", re.I)
# Not in a list of verbs: "trained to translate, to summarize, and to classify".
_ANNOUNCEMENT_INSIDE_RE = re.compile(rf",\s+{_ANNOUNCEMENT},(?!\s+(?:and|or|to)\b)", re.I)

_NOTING_RE = re.compile(rf"\bIt(?:['\u2019]s| is) (?:worth noting|important to note) that,?\s+(?=\S){_NEXT}", re.I)

# Words that turn "it's worth noting that" into a statement of its own: without the phrase, "We don't think it's worth
# noting that tests pass" says that the tests fail.
_DOUBT_RE = re.compile(r"\b(?:not|never|nor|whether|if|unless|hardly|doubt\w*)\b|n['\u2019]t\b", re.I)

# Parenthetical self-justifications ("(more idiomatic)", "(which is cleaner)") -- the model explaining its own stylistic
# choice inside the prose it was asked to write. The vocabulary is a CLOSED list and the whole parenthetical must consist
# of nothing else, so an ordinary aside that happens to contain one of these words ("(the robust variant ships in 3.12)")
# is left alone. The words of the last alternative also name a kind ("by email (preferred) or phone"), so on their own
# they stay. The match starts only where a run of blanks starts: tried at each of its blanks, a long run cost quadratic time.
_ASIDE_BEFORE = r"(?:which is |this is |and |or |a |an |the |more |much more |most |very )"
_ASIDE_AFTER = r"(?:[ \t]+(?:way|approach|choice|option|style|here|in Python|for clarity|for readability|for consistency))"
_ASIDE_PRAISE = r"(?:idiomatic|elegant|cleaner|clearer|concise|readable|best practice|self-explanatory)"
_ASIDE_KIND = r"(?:natural|clean|robust|efficient|standard|conventional|preferred)"
_AI_JUSTIFICATION_PARENTHETICAL_RE = re.compile(
    r"(?P<before>(?<![ \t])[ \t]*)\("
    rf"(?:{_ASIDE_BEFORE}*{_ASIDE_PRAISE}{_ASIDE_AFTER}?|{_ASIDE_BEFORE}+{_ASIDE_KIND}{_ASIDE_AFTER}?|{_ASIDE_KIND}{_ASIDE_AFTER})"
    r"\)(?P<after>[ \t]*)",
    re.I,
)

# A space that stands before a full stop or a comma. 2026-09-03: a rule that deleted the last word of a clause left one,
# and `"SaaS implementations specifically."` shipped to a client as `"SaaS implementations ."`. The removals take their
# own blanks along now; this closes the ones that the text came with.
#
# Restricted to `.` and `,` deliberately: French typography puts a space before `;` `:` `!` `?` and this module is used
# on non-English text elsewhere, but no convention puts one before a full stop or a comma. A dot counts only where a
# sentence ends: ".NET", ".env", "./run" and ".5" are words of their own.
_ORPHANED_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<=\w)[ \t]+(?=,|\.[\"'\u201d\u2019)\]]*(?:\s+[A-ZА-ЯЁ]|\s*\Z))")

_WORD_BEFORE_RE = re.compile(r"([^\W\d_][\w'\u2019]*)\s+\Z")
_CLAUSE_ENDS_RE = re.compile(r"\s*(?:[.,;:!?)]|\Z)")

_DETERMINERS = frozenset({"a", "an", "the", "our", "your", "their", "its", "his", "her", "my", "any", "no", "of"})
_BEFORE_A_NOUN = _DETERMINERS | frozenset(
    "this some more less much enough high higher low lower maximum financial operating negotiating strategic with without through for by as on under from "
    "have has had having give gives gave given giving gain gains gained gaining get gets got getting provide provides provided offer offers offered "
    "create creates created add adds added use uses used using is are was were".split()
)
_AFTER_A_NOUN = frozenset(
    "over ratio ratios point points effect effects buyout buyouts trading limit limits on in for to from with against at of by and or than when "
    "is are was were will can has had".split()
)
_BEFORE_AN_ADJECTIVE = _DETERMINERS | frozenset({"highly", "heavily", "more", "most", "less", "very"})
_LEVERAGED_THINGS = frozenset(
    "buyout buyouts loan loans fund funds position positions trade trades trading company companies firm firms finance investment investments portfolio "
    "portfolios etf etfs".split()
)
_FORMS_OF_BE = frozenset({"is", "are", "was", "were", "be", "been", "being"})
_AUXILIARIES = frozenset({"to", "can", "could", "will", "would", "may", "might", "must", "should"})
_DEGREES = frozenset({"more", "most", "less", "least", "very", "highly", "truly", "really", "extremely", "so", "too", "as", "how"})

# "ensure" becomes "make sure" only before a clause, because "make sure quality" is no English. A clause shows by "that",
# by a pronoun with its verb, or by one of these verbs within the next words.
_FINITE_VERBS = (
    r"(?:(?:is|are|was|were|has|have|had|could|would|should|must|might|do|does|did)(?:n['\u2019]t)?|can(?:['\u2019]t|not)?|will|won['\u2019]t|may|"
    r"gets?|stays?|remains?|pass(?:es)?|works|keeps?|meets?)"
)
_CLAUSE_FOLLOWS = (
    r"(?=\s+(?:it|they|we|you|he|she|everything|everyone|nothing)\s+(?!(?:a|an|the|in|at|on|for|with|by|via|and|or|to|from|before|after|during|through)\b)[^\W\d_]"
    rf"|(?:\s+(?!(?:that|which|who|whose|where|when|while|and|or|so|as|if)\b)[\w'\u2019-]+){{1,6}}?(?<!\bto)\s+{_FINITE_VERBS}\b)"
)


def _as_typed(typed: str, instead: str) -> str:
    """*instead* with a capital when *typed* begins with one ("Robust" gives "Solid"); a word all in capitals gives the plain form."""
    return instead[:1].upper() + instead[1:] if typed[:1].isupper() and not typed[1:].isupper() else instead


def _word_before(match: re.Match[str]) -> str:
    """The word straight before *match*, in lower case; empty after punctuation and at the start of the text."""
    found = _WORD_BEFORE_RE.search(match.string[max(0, match.start() - 30) : match.start()])
    return found.group(1).lower() if found else ""


def _sentence_before(match: re.Match[str]) -> str:
    """What stands before *match* in the same sentence, at most the last 120 characters of it."""
    return re.split(r"[.!?;\n]", match.string[max(0, match.start() - 120) : match.start()])[-1]


def _by_ending(plain: Mapping[str, str]) -> Callable[[re.Match[str]], str]:
    """A replacement that keeps the form of the word: *plain* maps the ending the pattern captured to the plain word with that ending."""

    def _replace(match: re.Match[str]) -> str:
        """The plain word in the form and with the capital of the matched one."""
        return _as_typed(match.group(), plain[match.group("form").lower()])

    return _replace


def _without_opener(match: re.Match[str]) -> str:
    """The text around a removed opener; the first letter of what follows gets the capital that the opener had."""
    lead, gone, following = match.group("lead", "gone", "next")
    if not following and match.string[match.end() : match.end() + 1] in ("", "\n"):
        return lead.rstrip(" \t")
    return lead + (following.upper() if gone[:1].isupper() else following)


def _without_hedge(match: re.Match[str]) -> str:
    """Remove a hedging opener, unless it is the answer to the question before it."""
    if "?" in match.group("lead") and _ANSWER_RE.match(match.group("gone")):
        return match.group()
    return _without_opener(match)


def _without_noting(match: re.Match[str]) -> str:
    """Remove "it's worth noting that" where the sentence states what follows."""
    if _DOUBT_RE.search(_sentence_before(match)):
        return match.group()
    return match.group("next").upper() if match.group()[:1].isupper() else match.group("next")


def _without_aside(match: re.Match[str]) -> str:
    """Remove a parenthetical with the blanks before it; at the start of a line these are its indentation, so the ones after it go."""
    at_line_start = match.start() == 0 or match.string[match.start() - 1] == "\n"
    return match.group("before") if at_line_start else match.group("after")


def _plain_leverage(match: re.Match[str]) -> str:
    """The verb "leverage" becomes "use"; the noun ("gives us leverage over them") and the term of finance ("a leveraged fund") stay."""
    form, before, after = match.group("form").lower(), _word_before(match), (match.group("after") or "").strip().lower()
    ends = _CLAUSE_ENDS_RE.match(match.string, match.end()) is not None
    if form == "d":
        stays = before in _BEFORE_AN_ADJECTIVE or after in _LEVERAGED_THINGS or (ends and before in _FORMS_OF_BE)
    else:
        stays = before in _BEFORE_A_NOUN or ends or (not form and after in _AFTER_A_NOUN)
    return match.group() if stays else _as_typed(match.group(), {"": "use", "s": "uses", "d": "used"}[form])


def _plain_ensure(match: re.Match[str]) -> str:
    """ "make sure" in the form of "ensure", with "of" before a single word: "ensure quality." has no clause to make sure of."""
    sure = {"": "make sure", "s": "makes sure", "d": "made sure"}[match.group("form").lower()]
    return _as_typed(match.group(), sure if match.group("of") is None else sure + " of")


def _plain_innovative(match: re.Match[str]) -> str:
    """ "new", with the article that fits it; "more innovative" has no counterpart and stays."""
    if match.group("article"):
        return match.group("article")[:1] + match.group("gap") + "new"
    return match.group() if _word_before(match) in _DEGREES else _as_typed(match.group(), "new")


def _plain_cutting_edge(match: re.Match[str]) -> str:
    """ "modern" for the adjective; "at the cutting edge of research" is the noun and stays."""
    after = (match.group("after") or "").strip().lower()
    noun = _word_before(match) == "the" and (after in _AFTER_A_NOUN or _CLAUSE_ENDS_RE.match(match.string, match.end()) is not None)
    return match.group() if noun else _as_typed(match.group(), "modern")


def _plain_role(match: re.Match[str]) -> str:
    """ "is important" in the form that the subject needs; it stays where that is not to be seen ("I play a key role", "does it play a vital role?")."""
    if match.group("form"):
        return "is important"
    before, sentence = _word_before(match), _sentence_before(match)
    if before in {"i", "we", "you", "he", "she", "it", "this"} or _DOUBT_RE.search(sentence) or re.search(r"\b(?:do|does|did)\b", sentence, re.I):
        return match.group()
    return "be important" if before in _AUXILIARIES else "are important"


def _plain_transition(match: re.Match[str]) -> str:
    """The short word for a formal one: "Also, " at the start of a sentence, "also" without a pause of its own inside it.

    "consequently" stays inside a sentence, because "slow and so expensive" says something else.
    """
    word, pause = match.group("word"), match.group("pause")
    instead = {"consequently": "so", "nevertheless": "still"}.get(word.lower(), "also")
    if word[:1].isupper():
        return instead.capitalize() + ("" if pause is None else ", ")
    return match.group() if instead == "so" else instead + (pause or "")


def _with_mark(before: str, after: str) -> Callable[[re.Match[str]], str]:
    """A replacement for a contraction that keeps the kind of apostrophe the text uses."""

    def _replace(match: re.Match[str]) -> str:
        """The contraction with the apostrophe of the matched one."""
        return before + (match.group("mark") or "'") + after

    return _replace


# Each entry is (compiled regex, replacement).
# Replacements are applied in order; use \b word boundaries to avoid
# false positives inside longer words.
#
# A replacement has to leave a correct sentence behind: the verbs keep their form ("utilizes" gives "uses"), and a word
# that is also another part of speech stays where it is that one.
_AI_PATTERNS: list[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]] = [
    # --- Overused phrases ---
    (
        re.compile(r"\bst(?P<form>ands|anding|and|ood)\s+as\s+a\s+testament\s+to\b", re.I),
        _by_ending({"and": "show", "ands": "shows", "ood": "showed", "anding": "showing"}),
    ),
    (
        re.compile(r"\bunderscore(?P<form>[sd]?)(?=\s+(?:its|the|their|your|our)\s+importance\b)", re.I),
        _by_ending({"": "show", "s": "shows", "d": "showed"}),
    ),
    # --- Vocabulary downgrades ---
    (re.compile(r"\bplay(?P<form>s?)\s+a\s+(?:vital|crucial|pivotal|key)\s+role\b", re.I), _plain_role),
    (re.compile(r"\bdelve(?P<form>[sd]?)\s+into\b", re.I), _by_ending({"": "look into", "s": "looks into", "d": "looked into"})),
    (re.compile(r"\bdelve(?P<form>[sd]?)\b", re.I), _by_ending({"": "dig", "s": "digs", "d": "dug"})),
    (re.compile(r"(?<![\w-])leverage(?P<form>[sd]?)(?![\w-])(?=(?P<after>\s+[^\W\d_]+)?)", re.I), _plain_leverage),
    (re.compile(r"\butilize(?P<form>[sd]?)\b", re.I), _by_ending({"": "use", "s": "uses", "d": "used"})),
    (re.compile(r"\bfacilitate(?P<form>[sd]?)\b(?!\s+by\b)", re.I), _by_ending({"": "help with", "s": "helps with", "d": "helped with"})),
    (re.compile(r"\bstreamline(?P<form>[sd]?)\b", re.I), _by_ending({"": "simplify", "s": "simplifies", "d": "simplified"})),
    (re.compile(r"\bcomprehensive\b", re.I), lambda match: _as_typed(match.group(), "thorough")),
    (
        re.compile(rf"\bensure(?P<form>[sd]?)(?:\s+that\b|{_CLAUSE_FOLLOWS}|(?P<of>(?=\s+[^\W\d_]+\s*(?:[.,;!?]|\Z))))", re.I),
        _plain_ensure,
    ),
    (re.compile(r"\bpivotal\b", re.I), lambda match: _as_typed(match.group(), "key")),
    (re.compile(r"\bseamless(?P<form>(?:ly)?)\b", re.I), _by_ending({"": "smooth", "ly": "smoothly"})),
    (re.compile(r"\brobust\b", re.I), lambda match: _as_typed(match.group(), "solid")),
    (re.compile(r"\bmeticulous(?P<form>(?:ly)?)\b", re.I), _by_ending({"": "careful", "ly": "carefully"})),
    (re.compile(r"\b(?:(?P<article>an)(?P<gap>\s+))?innovative\b", re.I), _plain_innovative),
    (re.compile(r"\bcutting[- ]edge\b(?=(?P<after>\s+[^\W\d_]+)?)", re.I), _plain_cutting_edge),
    # --- Transition word downgrades ---
    (
        re.compile(
            r"\b(?P<word>Furthermore|Moreover|Additionally|Consequently|Nevertheless)\b" r"(?:(?P<pause>,[ \t]*|[ \t]+)(?=[\w\"'(\u201c\u2018\ue000-\uf8ff]))?",
            re.I,
        ),
        _plain_transition,
    ),
    # --- Enthusiasm / self-promotion downgrades ---
    (re.compile(r"\bI(?:(?P<mark>['\u2019])m| am) (?:thrilled|excited) to\b", re.I), _with_mark("I", "m glad to")),
    (re.compile(r"\bI(?:(?P<mark>['\u2019])d| would) love to\b", re.I), _with_mark("I", "d like to")),
    (re.compile(r"\bI bring (?=\d+\+?\s+years? of\b)", re.I), "I have "),
]


def _plain_words(text: str) -> str:
    """Apply the rules of :func:`strip_ai_patterns` to a text in which the names are hidden."""
    cleaned = _AI_HEDGING_FIRST_LINE_RE.sub("", text)
    cleaned = _AI_HEDGING_OPENER_RE.sub(_without_hedge, cleaned)
    cleaned = _AI_JUSTIFICATION_PARENTHETICAL_RE.sub(_without_aside, cleaned)
    cleaned = _FILLER_ADVERB_OPENER_RE.sub(_without_opener, cleaned)
    cleaned = _ANNOUNCEMENT_OPENER_RE.sub(_without_opener, cleaned)
    cleaned = _ANNOUNCEMENT_INSIDE_RE.sub(",", cleaned)
    cleaned = _NOTING_RE.sub(_without_noting, cleaned)
    for pattern, replacement in _AI_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _ORPHANED_SPACE_BEFORE_PUNCT_RE.sub("", cleaned).strip()
    # Each removal gives its capital to the next letter by itself. This is the net under them for the first letter of the
    # text, and it asks about the RESULT, not about which rule fired.
    #
    # 2026-09-04: it used to also require a count of the removed openers. Four rules removed an opener and were not
    # counted, so 'In conclusion, the approach works.' shipped as 'the approach works.'; a count has to be updated every
    # time a rule is added, and the omission is silent.
    #
    # A deliberately lowercase input is excluded by the first condition.
    if text.lstrip()[:1].isupper() and cleaned[:1].islower():
        cleaned = cleaned[:1].upper() + cleaned[1:]
    # A text that is nothing but an opener ("Certainly!") is an answer, and it is all there is.
    return cleaned or text.strip()  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended


def strip_ai_patterns(text: str) -> str:
    """Replace common AI-generated phrases with more natural alternatives.

    Covers these families: hedging openers ("Certainly!", "Great question,") and filler adverbs ("Specifically, ") at the
    start of a sentence, announcements set off by commas ("In conclusion, ", "It's worth noting that"), parenthetical
    self-justifications ("(more idiomatic)"), and the ``_AI_PATTERNS`` table of vocabulary and transition-word downgrades.

    Words that belong to the sentence stay ("No problem was found"), and so do names: code in backticks, links, addresses,
    file names, calls and flags. Indentation and columns are kept; blanks at both ends of the text are removed.
    """
    return _outside(_NAMES_RE, text, _plain_words)


# ---------------------------------------------------------------------------
# Typography fixes
# ---------------------------------------------------------------------------

# A dash with the spaces around it. The runs of spaces are taken ONLY here: an unconditional re.sub(" {2,}", " ")
# destroyed aligned tables, indented code and any ASCII layout in a document that contained no dash at all -- far outside
# what this function is asked to do -- and so did a collapse around every hyphen ("    - item", "value   -5"). A double
# hyphen counts between two words; at the start of a line it opens a comment in SQL.
_DASH_RE = re.compile(r"(?<! )(?P<before> *)[\u2014\u2013]+ *|(?<=\S) +-- +(?=\S)")


def _spaced_hyphen(match: re.Match[str]) -> str:
    """ " - " between two words; at the start of a line the indentation stays, and no blank is left at the end of one."""
    text, (start, end) = match.string, match.span()
    before = match.group("before") if start == 0 or text[start - 1] == "\n" else " "
    return f"{before}-{'' if text[end : end + 1] in ('', chr(10)) else ' '}"


def fix_dashes(text: str) -> str:
    """Replace em/en-dashes and double hyphens outside code with `` - `` and smart quotes with ASCII."""
    text = _outside(_CODE_RE, text, lambda prose: _DASH_RE.sub(_spaced_hyphen, prose))
    text = text.replace("\u201c", '"')  # left double smart quote
    text = text.replace("\u201d", '"')  # right double smart quote
    text = text.replace("\u2018", "'")  # left single smart quote
    text = text.replace("\u2019", "'")  # right single smart quote
    return text


# ---------------------------------------------------------------------------
# Emoji removal
# ---------------------------------------------------------------------------

# Broad regex covering common emoji ranges + variation selectors + ZWJ.
_EMOJI_RE = re.compile(
    "["
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f300-\U0001f5ff"  # misc symbols & pictographs
    "\U0001f680-\U0001f6ff"  # transport & map
    "\U0001f900-\U0001f9ff"  # supplemental symbols
    "\U0001fa00-\U0001fa6f"  # chess symbols
    "\U0001fa70-\U0001faff"  # symbols extended-A
    # Misc Symbols + Dingbats MINUS U+2713 CHECK MARK / U+2714 HEAVY CHECK MARK: those are ordinary
    # typographic bullets in a checklist, and stripping them mangled the list they introduced.
    "\U00002600-\U00002712"  # misc symbols + dingbats (lower part)
    "\U00002715-\U000027bf"  # misc symbols + dingbats (upper part)
    "\U0001f1e6-\U0001f1ff"  # regional indicators (flag emoji), previously not covered at all
    "\U000020e3"  # combining enclosing keycap, the tail of a keycap sequence
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d"  # ZWJ
    "\U000e0020-\U000e007f"  # tag characters, the letters of a subdivision flag
    # (U+2702-U+27B0 used to be listed here as well; it is fully contained in the two dingbat
    # ranges above, and repeating it would have re-added the check marks they deliberately skip.)
    "\U0000231a-\U0000231b"
    "\U000023e9-\U000023f3"
    "\U000023f8-\U000023fa"
    "\U000025aa-\U000025ab"
    "\U000025b6"
    "\U000025c0"
    "\U000025fb-\U000025fe"
    "\U00002934-\U00002935"
    "\U00002b05-\U00002b07"
    "\U00002b1b-\U00002b1c"
    "\U00002b50"
    "\U00002b55"
    "\U00003030"
    "\U0000303d"
    "\U00003297"
    "\U00003299"
    "]+",
    flags=re.UNICODE,
)


def strip_emojis(text: str) -> str:
    """Remove emoji characters from *text*."""
    return _EMOJI_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# Typo engine
# ---------------------------------------------------------------------------

# Typo types with weights (must sum to 1.0).
_TYPO_TYPES: list[tuple[str, float]] = [
    ("adjacent_key", 0.30),
    ("transpose", 0.20),
    ("double_letter", 0.15),
    ("skip_letter", 0.10),
    ("extra_space", 0.10),
    ("missing_space_comma", 0.10),
    ("missing_space_period", 0.05),
]

_SPACE_TYPOS = frozenset({"extra_space", "missing_space_comma", "missing_space_period"})


def _is_protected(pos: int, length: int, protected: Sequence[tuple[int, int]]) -> bool:
    """Return True if the range [pos, pos+length) overlaps any protected span."""
    end = pos + length
    for ps, pe in protected:
        if pos < pe and end > ps:
            return True
    return False


def _pick_word_for_typo(
    words: list[tuple[int, str]],
    protected: Sequence[tuple[int, int]],
    rng: random.Random,
    min_len: int = 5,
) -> tuple[int, str] | None:
    """Pick a random word suitable for a character-level typo.

    Returns (start_offset, word) or None.
    Skips first/last words, short words, capitalised proper-noun-like words,
    and words overlapping protected spans.
    """
    candidates = []
    for i, (offset, word) in enumerate(words):
        if i == 0 or i == len(words) - 1:
            continue
        # Only alphabetic, long enough.
        if not word.isalpha() or len(word) < min_len:
            continue
        # Skip if it looks like a proper noun (capital + rest lower) in mid-sentence.
        if word[0].isupper() and word[1:].islower():
            continue
        if _is_protected(offset, len(word), protected):
            continue
        candidates.append((offset, word))
    if not candidates:
        return None
    return rng.choice(candidates)


def _apply_char_typo(
    text: str,
    typo_type: str,
    protected: Sequence[tuple[int, int]],
    rng: random.Random,
) -> "tuple[str, int, int]":
    """Apply a single character-level typo to *text*.

    Returns ``(new_text, edit_position, length_delta)``. The caller needs the last two to keep
    ``protected_spans`` offsets valid across successive length-changing typos.
    """
    # Build word list with offsets.
    words: list[tuple[int, str]] = [(m.start(), m.group()) for m in re.finditer(r"\S+", text)]
    target = _pick_word_for_typo(words, protected, rng)
    if target is None:
        return text, 0, 0
    offset, word = target

    if typo_type == "adjacent_key":
        # Replace one character with an adjacent QWERTY/ЙЦУКЕН key.
        indices = [i for i in range(len(word)) if word[i].isalpha() and _get_adjacent(word[i])]
        if not indices:
            return text, 0, 0
        idx = rng.choice(indices)
        adj = _get_adjacent(word[idx])
        if adj is None:
            return text, 0, 0
        new_char = rng.choice(adj)
        new_word = word[:idx] + new_char + word[idx + 1 :]

    elif typo_type == "transpose":
        if len(word) < 3:
            return text, 0, 0
        idx = rng.randint(1, len(word) - 2)
        new_word = word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]

    elif typo_type == "double_letter":
        idx = rng.randint(1, len(word) - 2)
        new_word = word[:idx] + word[idx] + word[idx:]

    elif typo_type == "skip_letter":
        idx = rng.randint(1, len(word) - 2)
        new_word = word[:idx] + word[idx + 1 :]

    else:
        return text, 0, 0

    return text[:offset] + new_word + text[offset + len(word) :], offset, len(new_word) - len(word)


def _apply_space_typo(
    text: str,
    typo_type: str,
    protected: Sequence[tuple[int, int]],
    rng: random.Random,
) -> "tuple[str, int, int]":
    """Apply a single spacing typo to *text*.

    Returns ``(new_text, edit_position, length_delta)`` -- see :func:`_apply_char_typo`.
    """
    if typo_type == "extra_space":
        # Find multi-word gaps (single spaces between words).
        gaps = [m.start() for m in re.finditer(r"(?<=\S) (?=\S)", text)]
        gaps = [g for g in gaps if not _is_protected(g, 1, protected)]
        if not gaps:
            return text, 0, 0
        pos = rng.choice(gaps)
        return text[:pos] + "  " + text[pos + 1 :], pos, 1

    elif typo_type == "missing_space_comma":
        # Find ", " patterns and remove the space.
        hits = [m.start() for m in re.finditer(r", ", text)]
        hits = [h for h in hits if not _is_protected(h, 2, protected)]
        if not hits:
            return text, 0, 0
        pos = rng.choice(hits)
        return text[: pos + 1] + text[pos + 2 :], pos + 1, -1  # remove space after comma

    elif typo_type == "missing_space_period":
        # Find ". X" patterns (sentence boundary) and remove the space.
        hits = [m.start() for m in re.finditer(r"\. [A-ZА-ЯЁ]", text)]
        hits = [h for h in hits if not _is_protected(h, 2, protected)]
        if not hits:
            return text, 0, 0
        pos = rng.choice(hits)
        return text[: pos + 1] + text[pos + 2 :], pos + 1, -1  # remove space after period

    return text, 0, 0


def introduce_typos(
    text: str,
    count: int = 1,
    rng: random.Random | None = None,
    protected_spans: Sequence[tuple[int, int]] = (),
) -> str:
    """Introduce *count* realistic typos into *text*.

    Parameters
    ----------
    text:
        Input text.
    count:
        Number of typos to introduce; fewer when the text has no place for more.
    rng:
        Optional seeded Random instance for reproducibility.
    protected_spans:
        Sequence of ``(start, end)`` character-offset pairs that must not be
        modified (e.g. attention-check compliance phrases).
    """
    if rng is None:
        rng = random.Random()  # rng-entropy-ok: typo injection is deliberately different on every call unless the caller passes a seeded rng  # nosec B311 - non-cryptographic text-variation sampling (typo injection), not security-sensitive
    protected = list(protected_spans)
    for _ in range(count):
        # A kind that finds no place (no comma, no word of five letters) or changes nothing (two equal letters swapped)
        # gives way to another one, so that the text gets the number of typos that was asked for.
        kinds = list(_TYPO_TYPES)
        while kinds:
            typo_type = rng.choices([name for name, _ in kinds], weights=[weight for _, weight in kinds], k=1)[0]
            apply = _apply_space_typo if typo_type in _SPACE_TYPOS else _apply_char_typo
            changed, edit_pos, delta = apply(text, typo_type, protected, rng)
            if changed != text:
                break
            kinds = [kind for kind in kinds if kind[0] != typo_type]
        else:
            logger.debug("introduce_typos(): the text has no place for another typo")
            break
        text = changed
        if delta:
            # Every typo that changes the string LENGTH shifts every offset after the edit point.
            # `protected` was previously captured once and reused verbatim for all `count` rounds,
            # so after the first insertion/deletion the guarded window pointed at the wrong
            # characters and a later typo could land inside the protected phrase.
            protected = [(start + delta, end + delta) if start >= edit_pos else (start, end + delta if end > edit_pos else end) for start, end in protected]
    return text


def _places(text: str, snippet: str) -> list[int]:
    """Where *snippet* starts in *text*, overlapping places included."""
    return [match.start() for match in re.finditer(f"(?={re.escape(snippet)})", text)]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def humanize(
    text: str,
    typo_count: int = 1,
    rng: random.Random | None = None,
    protected_spans: Sequence[tuple[int, int]] = (),
) -> str:
    """Full humanization pipeline.

    1. Strip AI-typical phrases.
    2. Fix em/en-dashes and smart quotes.
    3. Remove emoji.
    4. Introduce realistic typos (respecting *protected_spans*).

    Parameters
    ----------
    text:
        AI-generated text.
    typo_count:
        How many typos to inject (0 to skip).
    rng:
        Seeded Random for reproducibility.
    protected_spans:
        ``(start, end)`` pairs of character offsets computed against the ORIGINAL (pre-cleaning)
        ``text``. Each span's exact substring content is captured before the strip/fix stages
        run (which can insert/delete text and shift every downstream offset), together with which
        copy of that substring it is; the same copy is then looked up in the cleaned text. When the
        number of copies has changed, every remaining one is protected. A substring that an earlier
        stage altered (rather than merely shifted) can no longer be found and is logged (WARNING)
        and NOT protected -- silent partial protection would defeat the whole point of this
        parameter for a compliance-verification use case.
    """
    # Which copy of its text each span is. Looking the text up alone finds the FIRST copy: when the
    # writer used a term twice, the second span stayed unprotected and could be corrupted by typo
    # injection ("PostgreAQL"), and protecting only the second of two equal words guarded the first.
    wanted: list[tuple[str, int, int]] = []
    for start, end in sorted((s, e) for s, e in protected_spans if e > s):
        snippet = text[start:end]
        if snippet:
            places = _places(text, snippet)
            wanted.append((snippet, sum(1 for place in places if place < start), len(places)))
    text = strip_ai_patterns(text)
    text = fix_dashes(text)
    text = strip_emojis(text)
    remapped_spans: list[tuple[int, int]] = []
    lost: list[str] = []
    dropped: list[str] = []
    for snippet, copy, copies in wanted:
        places = _places(text, snippet)
        if not places:
            lost.append(snippet[:60])
            continue
        if len(places) < copies:
            dropped.append(snippet[:60])
        chosen = [places[copy]] if len(places) == copies else places
        remapped_spans.extend((place, place + len(snippet)) for place in chosen)
    # Reported once, after the loop, rather than once per miss: a caller that passes many spans
    # through a stage that rewrites all of them would otherwise emit one warning line each.
    if lost:
        logger.warning("humanize(): %d protected span(s) not found after cleaning -- NOT protected from typo injection: %s", len(lost), lost)
    if dropped:
        logger.warning(
            "humanize(): cleaning removed a copy of %d protected span(s) -- the remaining copies are protected, the span itself may be the removed one: %s",
            len(dropped),
            dropped,
        )
    if typo_count > 0:
        text = introduce_typos(text, count=typo_count, rng=rng, protected_spans=remapped_spans)
    return text
