"""Behaviour of ``pyutilz.text.strings.webtext``: removal of embedded video markers, HTML tags and entities, the spaces before
and after punctuation marks, sentences that lack a space or are broken by a line end, the whole cleaning of a description,
and the plural suffix helper. Expected values were checked against the functions' own output."""

from __future__ import annotations

import pytest

from pyutilz.text.strings.webtext import (
    clean_description,
    ensure_space_after_comma,
    fix_broken_sentences,
    fix_html,
    fix_missed_space_between_sentences,
    fix_spaces,
    parse_html,
    remove_videos,
    sentencize_text,
    suffixize,
    unescape_html,
)
from tests.timing_support import best_seconds


class TestRemoveVideos:
    def test_a_video_marker_is_removed_with_its_delimiters(self):
        assert remove_videos("a [[VIDEOID:x]] b") == "a  b"

    def test_text_without_markers_is_unchanged(self):
        assert remove_videos("plain text") == "plain text"


class TestUnescapeHtml:
    def test_named_entities_become_characters(self):
        assert unescape_html("a &amp; b &lt;") == "a & b <"


class TestEnsureSpaceAfterComma:
    def test_a_space_is_inserted_after_a_bare_comma(self):
        assert ensure_space_after_comma("a,b") == "a, b"

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("costs 1,000 dollars, ok", "costs 1,000 dollars, ok"),
            ("1,234,567 rows,2 files", "1,234,567 rows, 2 files"),
            ("3,5 Kilo", "3,5 Kilo"),
            ("in 2020,then", "in 2020, then"),
            ("a,1", "a, 1"),
            ("a,,b", "a,, b"),
        ],
    )
    def test_a_comma_between_two_digits_belongs_to_the_number(self, text, expected):
        assert ensure_space_after_comma(text) == expected


class TestFixHtml:
    @pytest.mark.parametrize("tag", ["<br>", "<br/>", "<br />", "<BR>", "<Br\t/>", "<br clear='all'>", '<br\nclass="x" />', "</br>"])
    def test_every_form_of_the_tag_is_a_line_break(self, tag):
        assert fix_html(f"a{tag}b") == "a\nb"

    @pytest.mark.parametrize("text", ["a<br-line>b", "a<brand>b", "a <br b", "a < br > b"])
    def test_other_tags_and_texts_are_left_alone(self, text):
        assert fix_html(text) == text

    def test_the_line_break_of_the_caller_is_taken_literally(self):
        assert fix_html("a<br>b", common_linebreak="\\1") == "a\\1b"


class TestParseHtml:
    def test_only_what_a_browser_shows_is_text(self):
        pytest.importorskip("bs4")
        page = '''
<!DOCTYPE html>
<html><head><title>Title</title><style>p {color: red}</style><?xml-stylesheet href="x"?></head>
<body><!-- note --><p>Hello</p><script>var x=1;</script><noscript><p>Enable <b>scripts</b></p><script>y</script></noscript>
<template><p>later</p></template><p>World</p></body></html>
'''
        assert parse_html(page) == "Title. Hello. World"

    def test_blanks_between_two_tags_are_no_text(self):
        pytest.importorskip("bs4")
        assert parse_html("<ul>\n  <li>one</li>\n  <li>two</li>\n</ul>", sep="|") == "one|two"

    @pytest.mark.parametrize("missing", [None, float("nan")], ids=["None", "nan"])
    def test_no_text_gives_an_empty_one(self, missing):
        pytest.importorskip("bs4")
        assert parse_html(missing) == ""


class TestFixSpaces:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("I use .NET here", "I use .NET here"),
            ("version .5 , and .6 .", "version .5, and .6."),
            ("wait ... what", "wait... what"),
            ("one   , two   .", "one, two."),
            (" ,a", ",a"),
        ],
    )
    def test_a_dot_that_begins_a_word_keeps_its_space(self, text, expected):
        assert fix_spaces(text) == expected

    def test_a_token_is_no_pattern(self):
        assert fix_spaces("a * b +", tokens=["*", "+"]) == "a* b+"


class TestFixMissedSpaceBetweenSentences:
    @pytest.mark.parametrize(
        "text",
        [
            "Go to http://x.io/a.b?c=1",
            "Mail a@b.co",
            "www.Example.Org",
            "docs.python.org",
            "index.php?id=5",
            "C:\\dir\\file.name",  # audit-exempt: hardcoded_absolute_path_in_test -- a literal of the input, never opened
            "node.js",
            "archive.tar.gz",
            "README.TXT",
            "The U.S.Army",
            "e.g.this",
            "Ph.D student",
            "a .NET job",
            "from .5 to 1.x",
            "192.168.0.1",
        ],
    )
    def test_other_dots_and_question_marks_are_left_alone(self, text):
        assert fix_missed_space_between_sentences(text) == text

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("It is node.js.Then we met", "It is node.js. Then we met"),
            ("See http://x.io/a.b first.Then mail a@b.co", "See http://x.io/a.b first. Then mail a@b.co"),
            ("all good.would buy again", "all good. would buy again"),
            ("so good.I like it", "so good. I like it"),
            ('he said "yes".Next', 'he said "yes". Next'),
            ("(see above).Next", "(see above). Next"),
            ("Chapter 3.The end", "Chapter 3. The end"),
            ("wait...What", "wait... What"),
            ("Really?!Yes", "Really?! Yes"),
            ("\u043a\u043e\u043d\u0435\u0446.\u042f \u0440\u0430\u0434", "\u043a\u043e\u043d\u0435\u0446. \u042f \u0440\u0430\u0434"),
        ],
    )
    def test_a_real_end_of_a_sentence_gets_its_space(self, text, expected):
        assert fix_missed_space_between_sentences(text) == expected


class TestFixBrokenSentences:
    TEXT = "one\r\nTwo\tThree|Four\nFive"

    def test_every_kind_of_break_is_repaired_by_default(self):
        assert fix_broken_sentences(self.TEXT) == "one. Two. Three|Four. Five."

    @pytest.mark.parametrize(
        "token,expected",
        [
            ("\n", "one. Two\tThree|Four. Five."),
            ("\t", "one\r\nTwo. Three|Four\nFive."),
            ("|", "one\r\nTwo\tThree. Four\nFive."),
        ],
        ids=["line ends", "tabs", "bars"],
    )
    def test_only_the_break_that_was_asked_for_is_repaired(self, token, expected):
        assert fix_broken_sentences(self.TEXT, token=token) == expected

    def test_an_empty_break_is_none(self):
        assert fix_broken_sentences(self.TEXT, token="") == fix_broken_sentences(self.TEXT)


class TestLongTexts:
    @pytest.mark.parametrize(
        "clean,unit",
        [
            (fix_missed_space_between_sentences, "Some words here.Another one follows "),
            (fix_missed_space_between_sentences, "Sentence."),
            (fix_missed_space_between_sentences, "."),
            (fix_broken_sentences, "word\nNext "),
            (fix_spaces, " "),
            (fix_html, "<br"),
        ],
        ids=["sentences", "one long word", "dots", "line ends", "spaces", "open tags"],
    )
    def test_the_time_grows_with_the_length_and_not_with_its_square(self, clean, unit):
        short, long = unit * (20_000 // len(unit)), unit * (320_000 // len(unit))
        # 16 times the length; a square would take 256 times as long
        assert best_seconds(lambda: clean(long)) < 90 * max(best_seconds(lambda: clean(short)), 1e-4)


class TestSentencizeText:
    @pytest.mark.parametrize("text", ["~ ", "- "])
    def test_a_bullet_without_a_text_is_empty(self, text):
        assert sentencize_text(text) == ""


class TestCleanDescription:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Don&#39;t pay 1,000 dollars &amp; more", "Don't pay 1,000 dollars and more."),
            ("a &quot;good&quot; caf&eacute;&nbsp;", "A 'good' caf\u00e9."),
            ("one&nbsp;&nbsp;two", "One two."),
            ("first line<BR clear='all'>Second line", "First line. Second line."),
            ("about the &lt;br&gt; tag", "About the <br> tag."),
            ("I use .NET, C# &amp; SQL", "I use .NET, C# and SQL."),
        ],
    )
    def test_entities_and_numbers_survive(self, text, expected):
        pytest.importorskip("emoji_data_python")
        assert clean_description(text) == expected


class TestSuffixize:
    @pytest.mark.parametrize("qty,expected", [(1, "apple"), (2, "apples")])
    def test_the_noun_takes_a_plural_suffix_for_more_than_one(self, qty, expected):
        assert suffixize("apple", qty) == expected
