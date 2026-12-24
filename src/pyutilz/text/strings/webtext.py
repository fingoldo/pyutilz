"""Cleanup/normalization helpers for scraped web text: HTML, quotations, broken sentences, emojies."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

from ._logproxy import logger

from typing import List, Optional
import re
import string
# pandas is imported INSIDE the one function that needs it. `pyutilz/system/__init__.py` eagerly imports
# its lightweight psutil helpers, and that chain reaches this module through `system/probing.py`, so a
# module-level pandas here made EVERY `pyutilz.system.*` import depend on pandas - and therefore on
# dateutil, which no optional-dep group declares.

inflect_engine = None
nlp = None  # Spacy language model, loaded lazily
ascii_emojies, unicode_emojies = None, None

# Declared for the API-stability snapshot (``py_ci_shared.meta_test_utils.capture_module_surface``):
# these four are lazily-populated caches, so whether one currently holds ``None`` or the real object
# depends on what ran earlier in the same process. Their captured kind is pinned, not observed.
__lazy_globals__ = frozenset({"inflect_engine", "nlp", "ascii_emojies", "unicode_emojies"})

punctuation, eos = string.punctuation, ("!", ".", "?")

# A line break as a tag, in any case and with attributes. Browsers take the slip `</br>` for one too.
_LINE_BREAK_TAG = re.compile(r"</?br(?![\w-])[^<>]*>", re.IGNORECASE)
# The parts of a page that a browser does not show.
_UNSEEN_TAGS = ["script", "style", "noscript", "template"]

# A comma with no space after it. One between two digits belongs to the number: 1,000
_COMMA_WITHOUT_SPACE = re.compile(r"(?<!\d),(?=[^ ,])|,(?=[^ ,\d])")

# Pieces of text without spaces in which a dot or a question mark is no end of a sentence: links, e-mail addresses, Windows paths, queries
_ADDRESS = re.compile(r"://|[@=\\]|^www\.", re.IGNORECASE)
# One or more marks that end a sentence, directly followed by a letter or a digit. Only the first mark of a run is tried, which keeps a long run cheap.
_MARK_WITHOUT_SPACE = re.compile(r"(?<![.!?])[.!?]+(?=[^\W_])")
# What follows a dot: the parts of a dotted name (a few are enough), or the first word of the next sentence
_DOTTED_NAME = re.compile(r"[\w-]+(?:\.[\w-]+){0,8}")
_CLOSING_MARKS = ")]}\"'\u00bb\u201d\u2019%"
# The usual ends of file names and of web addresses. Those that are English words too (.it, .in, .is, .so, .no, .to, .at, .be, .as, .my, .go, .do) are left
# out: there a sentence that lacks its space is likelier.
_NAME_ENDINGS = frozenset(
    """
    ai app aspx biz blog by ca cc ch cloud cn co com cz de dev dk edu es eu fi fm fr gg gov gr hu ie il info int io jp jsp kr kz ly me mil net nl nz org pl
    pt ro ru se sk tech tr tv ua uk us xyz
    7z apk avi bak bin bmp bz2 cfg cmd conf cpp cs css csv dat db dll dmg doc docx eps exe flac gif gz h5 hpp htm html ico ini ipynb iso java jpeg jpg js
    json jsonl jsx kt lock log md mkv mov mp3 mp4 msi npy odt ogg parquet pdf php pkl png ppt pptx ps1 psd py pyc pyd rar rb rs rst rtf sh sql sqlite svg
    swift tar tex tgz tif tiff tmp toml ts tsv tsx ttf txt wav webm webp whl woff woff2 xls xlsx xml yaml yml zip
    """.split()
)


def spacy_sent_tokenize(text: str) -> list:
    """Split ``text`` into sentences using spaCy's English small model (loaded lazily, cached globally)."""
    global nlp
    if nlp is None:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    return list(nlp(text).sents)


def remove_videos(text: str, token: Optional[str] = "[[VIDEOID:", token2: Optional[str] = "]]") -> str:  # nosec B107 - "[[VIDEOID:" is a text placeholder marker delimiting embedded video references, not a credential
    """Strip every ``token...token2`` embedded video-reference span (e.g. ``[[VIDEOID:...]]``) out of ``text``."""
    if text:
        token = token if token is not None else "[[VIDEOID:"
        token2 = token2 if token2 is not None else "]]"
        p = 0
        while True:
            p = text.find(token, p)
            if p < 0:
                break
            p2 = text.find(token2, p + len(token))
            if p2 < 0:
                logger.error("Could not find video tag closing in %s" % text)
                break
            else:
                text = text[:p] + text[p2 + len(token2) :]
            p = 0
    # Unconditional: falling off the `if text:` branch returned None for ""/None, which the
    # clean_description chain then dereferenced as a string.
    return text


def fix_duplicate_tokens(text: str) -> str:
    """Collapse repeated whitespace/comma/dash runs to a single occurrence, and 4+ repeated "!.?" runs to 3."""
    if text:
        for token in string.whitespace + ",-":
            while token + token in text:
                text = text.replace(token + token, token)
        for token in "!.?":
            while token * 4 in text:
                text = text.replace(token * 4, token * 3)
    return text


def unescape_html(text: str) -> str:
    """Decode HTML/XML entities (e.g. ``&amp;`` -> ``&``) in ``text``."""
    # html.unescape covers the full HTML5 named + numeric entity set; xml.sax.saxutils.unescape
    # knew only &amp;/&lt;/&gt;, leaving &#39;, &quot;, &nbsp; and &eacute; -- among the most
    # frequent entities in scraped web text, which is this module's entire subject -- untouched.
    import html as _html

    return _html.unescape(text)


def fix_html(text: Optional[str], common_linebreak: Optional[str] = "\n") -> Optional[str]:
    """Replace every ``<br>`` tag, in any case and with any attributes, with ``common_linebreak`` and strip surrounding whitespace."""
    # replaces all kinds of brs with simple line break
    if not text:
        return text
    linebreak = common_linebreak if common_linebreak is not None else "\n"
    return _LINE_BREAK_TAG.sub(lambda _: linebreak, text).strip()


def parse_html(text: str, sep: str = ". ") -> str:
    """Strip HTML markup from ``text``, joining the extracted text nodes with ``sep``. Returns "" for null input.

    Scripts, styles, comments and the other parts that a browser does not show are left out, and so are the blanks between two tags.
    """
    from bs4 import BeautifulSoup
    from bs4.element import Comment, Declaration, Doctype, ProcessingInstruction

    import pandas as pd

    if pd.isnull(text):
        return ""
    page = BeautifulSoup(text, "html.parser")
    for tag in page.find_all(_UNSEEN_TAGS):
        tag.extract()
    unseen = (Comment, Declaration, Doctype, ProcessingInstruction)
    # `find_all` rather than the `findAll` alias: the installed stubs declare `string=` on the former only,
    # so the alias reads as an unexpected keyword. Both are the same bs4 method.
    return sep.join(node for node in page.find_all(string=True) if node.strip() and not isinstance(node, unseen))


def fix_quotations(text: Optional[str], common_quotation: Optional[str] = "'") -> Optional[str]:
    """Replace every kind of quotation mark (double, backtick, acute, curly single/double) with ``common_quotation``."""
    # replaces all kinds of quotations with simple APOSTROPHE
    if not text:
        return text
    common_quotation = common_quotation if common_quotation is not None else "'"
    if text:
        for q in ("\u0022", "\u0060", "\u00b4", "\u2018", "\u2019", "\u201c", "\u201d"):
            if q in text:
                text = text.replace(q, common_quotation)
    return text


def fix_spaces(text: Optional[str], tokens: Optional[list] = None) -> Optional[str]:
    """
    Removes the spaces before every comma and full stop, or before each of ``tokens``. A dot that begins a word (.NET, .5) keeps them.
    """
    if not text:
        return text
    if tokens is None:
        tokens = [",", "."]
    for token in tokens:
        not_a_word = r"(?!\w)" if token == "." else ""
        # Only the first space of a run is tried, which keeps a long run cheap.
        text = re.sub(rf"(?<! ) +(?={re.escape(token)}{not_a_word})", "", text)
    return text


def _previous_non_whitespace(text: str, p: int, whitespaces: list) -> int:
    """Return the index of the last non-whitespace character before position ``p``, or -1 when there is none."""
    # p == 0 leaves no previous character at all: i = -1 used to
    # index from the END of the string and walk backwards from there.
    i = p - 1 if p > 0 else -1
    while i > 0:
        if text[i] not in whitespaces:
            break
        i = i - 1
    return i


def _instead_of_break_before_space(text: str, p: int, j: int, whitespaces: list, eos: tuple) -> Optional[str]:
    """What belongs in place of a linebreak at ``p`` that a space follows: a period before a capital or number when no sentence end precedes it."""
    # followed by a capital or number
    if j + 1 >= len(text) or not (text[j + 1].isnumeric() or text[j + 1].isupper()):
        return None
    i = _previous_non_whitespace(text, p, whitespaces)
    # but previous symbol is not the end of a sentence (not in (!,.,?)+whitespace)
    return "." if i >= 0 and text[i] not in eos else None


def _instead_of_break_before_word(text: str, p: int, whitespaces: list, eos: tuple) -> Optional[str]:
    """What belongs in place of a linebreak at ``p`` directly followed by a capital or number: a period, a space or nothing."""
    i = _previous_non_whitespace(text, p, whitespaces)
    if i < 0:
        return None
    if text[i] == " ":
        return "" if i >= 1 and text[i - 1] in eos else None
    return " " if text[i] in eos else ". "


def _instead_of_break_before_alpha(text: str, p: int, whitespaces: list, punctuation: str) -> Optional[str]:
    """What belongs in place of a linebreak at ``p`` directly followed by a letter: a space after a non-punctuation word."""
    #'I Love My Mom - Over 50 Cute Animal Babies with Their Mothers: A Celebration of Motherhood Kindle Edition\nby Bob Frothingham.'
    i = _previous_non_whitespace(text, p, whitespaces)
    if i < 0 or text[i] in punctuation or text[i] in string.whitespace:
        return None
    return " "


def _instead_of_break(text: str, p: int, j: int, whitespaces: list, eos: tuple, punctuation: str) -> Optional[str]:
    """What belongs in place of the linebreak that stands from ``p`` to ``j``, or None when it stays."""
    next_symbol = text[j : j + 1]
    if next_symbol == " ":
        return _instead_of_break_before_space(text, p, j, whitespaces, eos)
    if next_symbol.isnumeric() or next_symbol.isupper():
        return _instead_of_break_before_word(text, p, whitespaces, eos)
    if next_symbol.isalpha():
        return _instead_of_break_before_alpha(text, p, whitespaces, punctuation)
    return None


def _repair_token_occurrences(text: str, token: str, whitespaces: list, eos: tuple, punctuation: str) -> str:
    """Return ``text`` with what belongs there in place of every occurrence of linebreak ``token`` that breaks a sentence or replaces a period."""
    pieces: List[str] = []
    s = 0
    p = text.find(token)
    while p >= 0:
        j = p + len(token)
        instead = _instead_of_break(text, p, j, whitespaces, eos, punctuation)
        if instead is not None:
            pieces += (text[s:p], instead)
            s = j
        p = text.find(token, j)
    return "".join((*pieces, text[s:]))


def _fix_linebreak_token(text: str, token: str, whitespaces: list, eos: tuple, punctuation: str) -> str:
    """Apply the sentence-boundary repairs for one whitespace token, then append a period if the text ends on a letter."""
    if token != " ":  # nosec B105 - comparison against a literal space character used as a whitespace-token delimiter in text scanning, not a credential
        # fixes cases where there is a newline in text, next symbol is a capital or number,
        # but previous symbol is not the end of a sentence (not in (!,.,?)+whitespace). If such case is found, a dot (+opt whitespace)
        # is inserted instead of newline.
        text = _repair_token_occurrences(text, token, whitespaces, eos, punctuation)
    # also if last symbol is not eos mark but letter, add a dot.
    if len(text) > 0:
        if text[-1] not in eos:
            if text[-1].isalpha():
                text = text + "."
    return text


def fix_broken_sentences(text: Optional[str], token: Optional[str] = None) -> Optional[str]:
    """Heuristically repair sentences broken by stray linebreaks/whitespace.

    Scans for whitespace runs (newlines etc.) that split what looks like one sentence into two
    (e.g. a linebreak followed by a capitalized word or digit with no preceding end-of-sentence
    mark) and inserts a period and/or space as appropriate, or removes a spurious linebreak that
    follows a genuine sentence end. Also appends a trailing period if the text ends on a letter.

    ``token`` limits the repair to one kind of break: "\\n" to line ends of any kind, "\\t" to tabs, or a mark of the caller's like "|".
    By default every whitespace character except the space counts as one.
    """
    if not text:
        return text
    punctuation, eos = string.punctuation, ("!", ".", "?")
    whitespaces = list(string.whitespace)
    whitespaces.remove(" ")
    whitespaces = ["\r\n", *whitespaces]
    tokens = whitespaces
    if token:
        tokens = ["\r\n", "\n"] if token == "\n" else [token]
    for each in tokens:
        text = _fix_linebreak_token(text, each, whitespaces, eos, punctuation)
    return text


def _begins_a_sentence(text: str, start: int, end: int) -> bool:
    """Whether a new sentence begins at ``end``, after the marks that stand from ``start`` on, or the number, the abbreviation or the name goes on."""
    before, last, following = text[max(start - 2, 0) : max(start - 1, 0)], text[max(start - 1, 0) : start], text[end]
    if last.isdigit() and following.isdigit():
        return False  # 2.50, 192.168.0.1
    if text[start:end] != ".":
        return True
    if last and last in _CLOSING_MARKS:
        return before != "" and following.isupper()
    if not last.isalnum() or (last.isalpha() and not before.isalnum()):
        return False  # .NET, .5, U.S.Army, e.g.this
    parts = _DOTTED_NAME.match(text, end)[0].split(".")  # type: ignore[index]  # a letter or a digit stands at `end`, so there is a match
    if any(part.lower() in _NAME_ENDINGS for part in parts):
        return False  # node.js, docs.python.org
    if following.isupper():
        return len(parts[0]) > 1 or not following.isascii() or following in "AI"  # not in Ph.D
    return last.isalpha()


def _space_sentences_apart(piece: "re.Match[str]") -> str:
    """The piece of text without spaces that was found, with a space wherever one of its sentences ends and the next one begins."""
    text = piece[0]
    if _ADDRESS.search(text):
        return text
    return _MARK_WITHOUT_SPACE.sub(lambda marks: marks[0] + " " if _begins_a_sentence(text, marks.start(), marks.end()) else marks[0], text)


def fix_missed_space_between_sentences(text: str) -> str:
    """Insert a space after an end-of-sentence punctuation mark when the next sentence follows directly.

    Example: "Hello.World" -> "Hello. World".

    A dot inside a number (2.50), an abbreviation (U.S.Army, e.g.this), a file name (node.js), a web or e-mail address is none.
    """
    return re.sub(r"\S+", _space_sentences_apart, text)


def merge_punctuation_signs(sent: List[str]) -> List[str]:
    """Merge consecutive end-of-sentence punctuation tokens (e.g. ["...", "!"]) into one.

    ``sent`` is a list of word/punctuation tokens (e.g. ``nltk.word_tokenize()`` output),
    not a raw string -- the original ``str -> str`` annotation was stale/incorrect.
    """
    merged: List[str] = []
    for i, word in enumerate(sent):
        if i > 0:
            if word in eos:
                if merged[-1] in eos:
                    merged[-1] += word
                else:
                    merged.append(word)
            else:
                merged.append(word)
        else:
            merged.append(word)
    return merged


def ensure_space_after_comma(text: str) -> str:
    """
    >>> ensure_space_after_comma('Awesome. In love with this,really great coverage and stays on perfectly.')
    'Awesome. In love with this, really great coverage and stays on perfectly.'

    >>> ensure_space_after_comma("They are just a tiny bit fatter than standard but will fit in most devices,.")
    'They are just a tiny bit fatter than standard but will fit in most devices.'

    >>> ensure_space_after_comma("It costs 1,000 dollars,not more")
    'It costs 1,000 dollars, not more'

    also eliminates comma if after it goes not a space not a letter/a number
    """
    for comb in ",.|, .".split("|"):
        if comb in text:
            text = text.replace(comb, ".")
    return _COMMA_WITHOUT_SPACE.sub(", ", text)


def clean_description(text: str, newlines: Optional[str] = None) -> str:
    """Run the full webtext normalization pipeline: newline unification, HTML tag and entity decoding, "&"->"and", quote/space
    fixes, video-tag removal, broken-sentence repair, and comma spacing."""
    if newlines:
        text = text.replace(newlines, "\n")

    # Tags first: `&lt;br&gt;` is a text about a tag. For all that follows a no-break space, the most frequent entity, is a space.
    text = unescape_html(fix_html(text)).replace("\xa0", " ").strip()  # type: ignore[arg-type]  # see below
    text = text.replace("&", "and")

    return ensure_space_after_comma(sentencize_text(fix_broken_sentences(remove_videos(fix_quotations(fix_spaces(fix_duplicate_tokens(text)))))))  # type: ignore[arg-type]  # text is a required non-Optional str here, so every step in this chain returns a real str (each helper's Optional only covers explicit None input, which can't occur on this call path)


# ----------------------------------------------------------------------------------------------------------------------------
# Emojies
# ----------------------------------------------------------------------------------------------------------------------------


def _emoji_records():
    """The emoji records of the ``emoji_data_python`` package (its ``char`` and ``text`` fields), read once per call."""
    import emoji_data_python

    return emoji_data_python.emoji_data


def get_ascii_emojies() -> dict:
    """
    >>> get_ascii_emojies()
    {'</3': '💔',
     '<3': '❤️',
     ':D': '😀',
     ':)': '😊',
     ':-)': '😊',
     ';)': '😉',
     ';-)': '😉',
     ':(': '😞',
     ':-(': '😞',
     ':p': '😛',
     ';p': '😜',
     ":'(": '😭'}
    """

    res = dict()
    for emoji in _emoji_records():
        if emoji.text:
            res[emoji.text] = emoji.char
            if len(emoji.text) == 2:
                if "(" in emoji.text or ")" in emoji.text:
                    res[emoji.text[0] + "-" + emoji.text[1]] = emoji.char
    return res


def get_unicode_emojies() -> dict:
    """Build a mapping from unicode emoji character to its ASCII text name (inverse of get_ascii_emojies)."""

    import emoji_data_python

    return {emoji.char: emoji.text for emoji in emoji_data_python.emoji_data}


def _strip_tilda_bullets(text: str) -> str:
    """Drop a leading ``~ `` / ``- `` and a trailing `` ~`` / `` -`` marker from *text*."""
    # Also handle tildas!!!
    for tilda in ["~", "-"]:
        if tilda in text:
            # Slice, don't `replace`: an uncounted replace also removed every INTERIOR occurrence,
            # so "- Great product - really" lost its internal clause separator too.
            if text.startswith(tilda + " "):
                text = text[len(tilda) + 1 :]
            if text.endswith(" " + tilda):
                text = text[: -(len(tilda) + 1)]
    return text


def sentencize_text(text: str, desc: Optional[str] = None, verbose: Optional[bool] = False) -> str:
    """
    >>> sentencize_text("Not sure what to make of the included love note, it did make me smile though :)")
    'Not sure what to make of the included love note, it did make me smile though :)'
    """

    global ascii_emojies, unicode_emojies

    # Empty/whitespace-only input is routine for scraped text (fix_html strips some rows to ""),
    # and text[-1] below raises IndexError on it.
    if not text or not text.strip():
        return text

    text = _strip_tilda_bullets(text)
    if not text:  # nothing but the bullet
        return text

    last_char = text[-1]
    last_2chars = text[-2:]
    last_3chars = text[-3:]

    was_processed = False

    if ascii_emojies is None:
        ascii_emojies = get_ascii_emojies()
    if unicode_emojies is None:
        unicode_emojies = get_unicode_emojies()

    if last_char not in eos and last_2chars not in ascii_emojies and last_3chars not in ascii_emojies and last_char not in unicode_emojies:
        was_processed = True
        res = text + "."
    else:
        res = text
    first_char = res[0]
    if not first_char.isupper() and first_char.isalpha():
        was_processed = True
        res = first_char.upper() + res[1:]
    if was_processed:
        if verbose:
            print(f"{desc} sentencized: {text}")  # noqa: T201 -- verbose=True is an explicit stdout-display contract, matching pyutilz's other verbose= flags (see nullify_standard_values, finalize_function_log)
    return res


def suffixize(noun: str, qty: int) -> str:
    """Puts a word into correct singular/plural form according to the qty.

    >>> suffixize('job',2)
    'jobs'
    """
    global inflect_engine

    if inflect_engine is None:
        import inflect

        inflect_engine = inflect.engine()

    return str(inflect_engine.plural(noun, qty))
