"""Tests for pyutilz.text.humanizer."""

import random
import re

import pytest

from pyutilz.text.humanizer import (
    strip_ai_patterns,
    fix_dashes,
    strip_emojis,
    introduce_typos,
    humanize,
    _get_adjacent,
)
from tests.timing_support import best_seconds

# ── strip_ai_patterns ──────────────────────────────────────────────────────


class TestStripAIPatterns:
    def test_delve_into(self):
        assert "look into" in strip_ai_patterns("Let's delve into this topic.")

    def test_leverage(self):
        assert strip_ai_patterns("We leverage Python here.") == "We use Python here."

    def test_utilize(self):
        assert strip_ai_patterns("We utilize Docker.") == "We use Docker."

    def test_furthermore(self):
        result = strip_ai_patterns("Furthermore, this is important.")
        assert result.startswith("Also,")
        assert "Furthermore" not in result

    def test_moreover(self):
        assert "Moreover" not in strip_ai_patterns("Moreover, it works.")

    def test_additionally(self):
        assert "Additionally" not in strip_ai_patterns("Additionally, we added tests.")

    def test_in_conclusion(self):
        assert "In conclusion" not in strip_ai_patterns("In conclusion, it works well.")

    def test_ensure(self):
        assert "make sure" in strip_ai_patterns("We need to ensure quality.")

    def test_ensure_that(self):
        assert "make sure" in strip_ai_patterns("We ensure that tests pass.")

    def test_comprehensive(self):
        assert "thorough" in strip_ai_patterns("A comprehensive review.")

    def test_streamline(self):
        assert "simplify" in strip_ai_patterns("We streamline the process.")

    def test_facilitate(self):
        result = strip_ai_patterns("This will facilitate communication.")
        assert "help with" in result

    def test_thrilled(self):
        result = strip_ai_patterns("I'm thrilled to announce this.")
        assert "glad" in result
        assert "thrilled" not in result

    def test_excited(self):
        result = strip_ai_patterns("I'm excited to join the team.")
        assert "glad" in result

    def test_love_to(self):
        result = strip_ai_patterns("I'd love to help with this project.")
        assert "like to" in result

    def test_bring_years(self):
        result = strip_ai_patterns("I bring 10 years of experience.")
        assert "I have 10 years of" in result

    def test_vital_role(self):
        result = strip_ai_patterns("It plays a vital role in testing.")
        assert "important" in result

    def test_crucial_role(self):
        result = strip_ai_patterns("It plays a crucial role.")
        assert "important" in result

    def test_testament(self):
        result = strip_ai_patterns("It stands as a testament to quality.")
        assert "testament" not in result

    def test_worth_noting(self):
        result = strip_ai_patterns("It's worth noting that Python is great.")
        assert "worth noting" not in result

    def test_important_to_note(self):
        result = strip_ai_patterns("It is important to note that this works.")
        assert "important to note" not in result

    def test_pivotal(self):
        assert "key" in strip_ai_patterns("This is a pivotal moment.")

    def test_seamless(self):
        assert "smooth" in strip_ai_patterns("A seamless integration.")

    def test_robust(self):
        assert "solid" in strip_ai_patterns("A robust solution.")

    def test_meticulous(self):
        assert "careful" in strip_ai_patterns("A meticulous approach.")

    def test_innovative(self):
        assert "new" in strip_ai_patterns("An innovative approach.")

    def test_cutting_edge(self):
        """Asserted whole rather than as a substring: the downgrade replaces the FIRST word, so
        the sentence's capital is part of the correct result. This read
        `assert "modern" in ...`, which passed against the lowercase `"modern technology."` the
        capital-restore guard used to ship (see TestTheFirstCharacterKeepsItsCapital)."""
        assert strip_ai_patterns("Cutting-edge technology.") == "Modern technology."

    def test_consequently(self):
        result = strip_ai_patterns("Consequently, we decided to proceed.")
        assert result.startswith("So,")

    def test_nevertheless(self):
        result = strip_ai_patterns("Nevertheless, it was successful.")
        assert result.startswith("Still,")

    def test_as_an_ai(self):
        result = strip_ai_patterns("As an AI language model, I cannot do that.")
        assert "As an AI" not in result

    def test_no_double_spaces(self):
        result = strip_ai_patterns("It's worth noting that  this works.")
        assert "  " not in result

    def test_sentence_recase_after_removal(self):
        result = strip_ai_patterns("Yes. In conclusion, this works.")
        # After "In conclusion," is removed, next word should be capitalized.
        assert "yes" not in result.lower().split(". ")[0] or result[0] == "Y"

    def test_preserves_normal_text(self):
        normal = "The quick brown fox jumps over the lazy dog."
        assert strip_ai_patterns(normal) == normal

    def test_case_insensitive(self):
        assert "use" in strip_ai_patterns("We LEVERAGE this tool.")


# ── fix_dashes ──────────────────────────────────────────────────────────────


class TestFixDashes:
    def test_em_dash(self):
        assert fix_dashes("hello\u2014world") == "hello - world"

    def test_en_dash(self):
        assert fix_dashes("2020\u20132025") == "2020 - 2025"

    def test_smart_double_quotes(self):
        result = fix_dashes("\u201cHello\u201d")
        assert result == '"Hello"'

    def test_smart_single_quotes(self):
        result = fix_dashes("\u2018it\u2019s\u2019")
        assert result == "'it's'"

    def test_no_double_spaces(self):
        result = fix_dashes("a \u2014 b")
        assert "  " not in result

    def test_preserves_normal(self):
        assert fix_dashes("hello - world") == "hello - world"


# ── strip_emojis ───────────────────────────────────────────────────────────


class TestStripEmojis:
    def test_removes_smiley(self):
        assert strip_emojis("Hello \U0001f600 world") == "Hello  world"

    def test_removes_rocket(self):
        assert strip_emojis("Launch \U0001f680!") == "Launch !"

    def test_removes_star(self):
        assert "⭐" not in strip_emojis("Great ⭐ job")

    def test_preserves_text(self):
        assert strip_emojis("No emojis here.") == "No emojis here."

    def test_preserves_regular_unicode(self):
        assert strip_emojis("Привет мир") == "Привет мир"

    def test_preserves_smiley_emoticon(self):
        # ;-) is ASCII, not emoji — must be preserved.
        assert strip_emojis("Hello ;-)") == "Hello ;-)"


# ── QWERTY adjacency ──────────────────────────────────────────────────────


class TestQwertyAdjacency:
    def test_english_key(self):
        adj = _get_adjacent("e")
        assert adj is not None
        assert "w" in adj and "r" in adj

    def test_russian_key(self):
        adj = _get_adjacent("к")
        assert adj is not None
        assert "у" in adj

    def test_uppercase_preserves_case(self):
        adj = _get_adjacent("E")
        assert adj is not None
        assert "W" in adj

    def test_unsupported_returns_none(self):
        assert _get_adjacent("7") is None
        assert _get_adjacent("@") is None

    def test_chinese_returns_none(self):
        assert _get_adjacent("中") is None


# ── introduce_typos ────────────────────────────────────────────────────────


class TestIntroduceTypos:
    def test_one_typo_changes_text(self):
        text = "The developer quickly debugged the application."
        rng = random.Random(42)
        result = introduce_typos(text, count=1, rng=rng)
        assert result != text

    def test_zero_typos_preserves_text(self):
        text = "The developer quickly debugged the application."
        assert introduce_typos(text, count=0, rng=random.Random(42)) == text

    def test_reproducible_with_seed(self):
        text = "The developer quickly debugged the application."
        r1 = introduce_typos(text, count=2, rng=random.Random(123))
        r2 = introduce_typos(text, count=2, rng=random.Random(123))
        assert r1 == r2

    def test_protected_spans_untouched(self):
        text = "ABRACADABRA ;-) I am a skilled developer with experience."
        # Protect "ABRACADABRA ;-)" (first 15 chars).
        protected = [(0, 15)]
        rng = random.Random(42)
        for _ in range(20):
            result = introduce_typos(text, count=2, rng=rng, protected_spans=protected)
            assert result[:15] == text[:15], f"Protected span was modified: {result[:15]}"

    def test_multiple_typos(self):
        text = "The experienced developer quickly debugged the complex application code."
        rng = random.Random(42)
        result = introduce_typos(text, count=5, rng=rng)
        assert result != text

    def test_short_text_survives(self):
        text = "Hi."
        result = introduce_typos(text, count=1, rng=random.Random(42))
        # May or may not change — but shouldn't crash.
        assert isinstance(result, str)

    def test_adjacent_key_typo_is_nearby(self):
        # Force adjacent_key typo by seeding until we get one.
        text = "The developer quickly debugged the application."
        rng = random.Random(42)
        # Run many times; at least one should produce a char-level change.
        changed = False
        for seed in range(100):
            rng = random.Random(seed)
            result = introduce_typos(text, count=1, rng=rng)
            if result != text and len(result) == len(text):
                changed = True
                break
        assert changed, "No adjacent_key typo produced in 100 seeds"

    def test_extra_space_typo(self):
        text = "The developer quickly debugged the application."
        found = False
        for seed in range(200):
            result = introduce_typos(text, count=1, rng=random.Random(seed))
            if "  " in result:
                found = True
                break
        assert found, "No extra_space typo produced in 200 seeds"

    def test_missing_space_after_comma(self):
        text = "Yes, I can do that, and it works, perfectly fine."
        found = False
        for seed in range(200):
            result = introduce_typos(text, count=1, rng=random.Random(seed))
            # Check if any ", " became ","<non-space>
            if ",I" in result or ",a" in result or ",p" in result:
                found = True
                break
        assert found, "No missing_space_comma typo in 200 seeds"


# ── humanize (full pipeline) ──────────────────────────────────────────────


class TestHumanize:
    def test_full_pipeline(self):
        text = (
            "I'm thrilled to delve into this comprehensive project. "
            "Furthermore, I leverage cutting-edge technology\u2014"
            "ensuring seamless integration. \U0001f680"
        )
        result = humanize(text, typo_count=0)
        assert "thrilled" not in result
        assert "delve" not in result
        assert "comprehensive" not in result
        assert "Furthermore" not in result
        assert "leverage" not in result
        assert "cutting-edge" not in result
        assert "\u2014" not in result
        assert "\U0001f680" not in result

    def test_protected_spans_through_pipeline(self):
        text = "ABRACADABRA ;-) I am a skilled developer."
        result = humanize(text, typo_count=3, rng=random.Random(42), protected_spans=[(0, 15)])
        assert result.startswith("ABRACADABRA ;-)")

    def test_a_repeated_protected_term_is_protected_at_every_occurrence(self):
        """2026-08-26 regression. Remapping used an unanchored `text.find(snippet)`, which returns
        the FIRST occurrence every time -- so two spans holding the same substring both landed on
        occurrence one, leaving occurrence two unprotected and corruptible.

        Found as a ~10%-flaky test in a caller that generates client-facing text: the second
        "PostgreSQL" came back as "PostgreAQL". Swept over seeds rather than pinned to one, because
        a single lucky seed is exactly how the bug survived in the first place.
        """
        text = "I use PostgreSQL daily. My PostgreSQL expertise spans 5 years."
        spans = [(m.start(), m.end()) for m in re.finditer("PostgreSQL", text)]
        assert len(spans) == 2
        for seed in range(200):
            result = humanize(text, typo_count=3, rng=random.Random(seed), protected_spans=spans)
            assert result.count("PostgreSQL") == 2, f"seed {seed} corrupted an occurrence: {result!r}"

    def test_spans_are_remapped_in_positional_order_not_argument_order(self):
        """The caller's spans need not arrive sorted, and the forward-only cursor would otherwise
        claim the wrong occurrence for an out-of-order pair."""
        text = "alpha KEEPME beta KEEPME gamma delta epsilon zeta eta theta"
        spans = [(m.start(), m.end()) for m in re.finditer("KEEPME", text)]
        for seed in range(50):
            result = humanize(text, typo_count=3, rng=random.Random(seed), protected_spans=list(reversed(spans)))
            assert result.count("KEEPME") == 2, f"seed {seed}: {result!r}"

    def test_a_span_lost_to_cleaning_does_not_cost_the_spans_after_it(self):
        """A cleaning stage that DELETES an earlier protected span must not push the cursor past a
        later one that is still present."""
        text = "Let's leverage KEEPME to deliver KEEPME results for the whole team here."
        spans = [(text.index("leverage"), text.index("leverage") + len("leverage"))]
        spans += [(m.start(), m.end()) for m in re.finditer("KEEPME", text)]
        for seed in range(50):
            result = humanize(text, typo_count=3, rng=random.Random(seed), protected_spans=spans)
            assert result.count("KEEPME") == 2, f"seed {seed}: {result!r}"

    def test_no_typos_mode(self):
        text = "A simple test sentence with nothing special."
        result = humanize(text, typo_count=0)
        assert result == text

    def test_russian_text_preserved(self):
        text = "Привет, я разработчик с опытом работы."
        result = humanize(text, typo_count=0)
        assert result == text

    def test_russian_typos_use_ycuken(self):
        text = "Привет я опытный разработчик программного обеспечения."
        changed = False
        for seed in range(100):
            result = introduce_typos(text, count=1, rng=random.Random(seed))
            if result != text:
                changed = True
                break
        assert changed, "Russian text should get typos too"


# ── filler adverbs: positional, not unconditional ──────────────────────────


class TestFillerAdverbsAreOnlyStrippedAsOpeners:
    r"""2026-09-03. `specifically` and `essentially` were deleted wherever they appeared.

    They were in `_AI_PATTERNS` as `(r"\bspecifically,?\s*", "")`, which is right for an opener and
    destructive anywhere else. Measured on the Upwork proposal generator that consumes this module:
    7 of its 19 stored cover letters had the word removed mid-sentence, where it is the thing
    carrying the meaning. Its own system prompt requires it -- "State a gap as a matter of degree,
    not as a categorical absence, and scope it to the specific tool" -- so a letter reading

        "I haven't worked much with PostHog specifically, but ..."

    reached a paying client as "I haven't worked much with PostHog", a flat denial, in a document
    written to win the work.
    """

    def test_a_mid_sentence_specifically_survives(self):
        text = "I haven't worked much with PostHog specifically, but I've built similar systems."
        assert strip_ai_patterns(text) == text

    def test_the_real_letter_that_was_damaged(self):
        """Verbatim from the live run that exposed this, job 2094985405745334085."""
        text = "I haven't built real estate waterfalls specifically, but I have the mechanics."
        assert "specifically" in strip_ai_patterns(text)

    def test_a_mid_sentence_essentially_survives(self):
        text = "The core issue is essentially unchanged."
        assert strip_ai_patterns(text) == text

    def test_an_opening_specifically_is_still_stripped(self):
        """The case the rule was written for stays fixed -- this is filler."""
        assert strip_ai_patterns("Specifically, we need someone who can audit the model.") == ("We need someone who can audit the model.")

    def test_an_opening_essentially_is_still_stripped(self):
        assert strip_ai_patterns("Essentially, the pipeline is three stages.") == "The pipeline is three stages."

    def test_stripping_an_opener_restores_the_capital(self):
        """The removal promotes the next clause to first position, so its count has to be folded
        into `opener_removals`. Without that, "Specifically, we need X" shipped as "we need X"."""
        assert strip_ai_patterns("Specifically, this matters.").startswith("This")

    def test_a_deliberately_lowercase_input_stays_lowercase(self):
        """The counterweight: recapitalising unconditionally would rewrite text the author wrote
        lowercase on purpose."""
        assert strip_ai_patterns("specifically, a lowercase input stays lowercase.").startswith("a ")

    def test_an_opener_after_a_sentence_end_is_stripped_too(self):
        assert "Specifically" not in strip_ai_patterns("We looked at it. Specifically, the totals.")


class TestRemovalsDoNotStrandASpaceBeforePunctuation:
    """2026-09-03. The double-space collapse only caught `  +`, so a rule that deleted the last
    word of a clause left a SINGLE orphaned space -- and `"SaaS implementations specifically."`
    reached a client as `"SaaS implementations ."`.
    """

    def test_a_space_before_a_full_stop_is_closed(self):
        assert strip_ai_patterns("We reviewed the implementations . Done.") == ("We reviewed the implementations. Done.")

    def test_a_space_before_a_comma_is_closed(self):
        assert strip_ai_patterns("First , second.") == "First, second."

    def test_a_space_before_a_colon_is_left_alone(self):
        """Scoped to `.` and `,` on purpose: French typography puts a space before `;` `:` `!` `?`,
        and this module runs on non-English text elsewhere."""
        text = "The question is this : who pays?"
        assert strip_ai_patterns(text) == text


class TestTheFirstCharacterKeepsItsCapital:
    """Removing an opener promotes the next clause to first position, so the capital has to come
    back -- whichever rule did the removing.

    The guard used to also require `opener_removals`, which counts only the two opener-shaped
    regexes. Four entries in `_AI_PATTERNS` remove an opener too and are not counted, so a
    sentence could ship starting lowercase. That is the same defect the module already records for
    `_FILLER_ADVERB_OPENER_RE` ("Counting only the hedging removals shipped 'Specifically, we need
    X' as 'we need X'"): the counter has to be updated for every new rule, and forgetting is silent.
    """

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("It is worth noting that we shipped it in three weeks.", "We shipped it in three weeks."),
            ("It's worth noting that we shipped it in three weeks.", "We shipped it in three weeks."),
            ("In conclusion, the approach works.", "The approach works."),
            ("To summarize, the approach works.", "The approach works."),
        ],
    )
    def test_an_uncounted_opener_removal_still_restores_the_capital(self, text, expected):
        assert strip_ai_patterns(text) == expected

    def test_a_counted_opener_removal_still_works(self):
        """The rule that always worked, asserted alongside so a future refactor cannot fix one and
        break the other."""
        assert strip_ai_patterns("Certainly! I can help with that.") == "I can help with that."

    def test_a_vocabulary_downgrade_at_the_start_is_recapitalised(self):
        """A behaviour CHANGE, and a deliberate one. The old comment listed this as something the
        `opener_removals` condition existed to prevent, but "solid pipelines matter." is the same
        defect as any other lowercase opening -- restoring the capital is the fix, not a regression.
        """
        assert strip_ai_patterns("Robust pipelines matter.") == "Solid pipelines matter."

    def test_a_deliberately_lowercase_input_is_left_alone(self):
        """The counterweight, and the reason the guard keeps `started_capitalised`: this module runs
        on text that is lowercase on purpose, and capitalising it would be an edit nobody asked for.
        """
        text = "we already write lowercase on purpose here."
        assert strip_ai_patterns(text) == text

    def test_an_untouched_sentence_is_returned_unchanged(self):
        text = "Normal sentence, nothing to strip."
        assert strip_ai_patterns(text) == text


class _Script:
    """A stand-in for random.Random that returns the values a test queues, in order, and checks each choice is legal."""

    def __init__(self, *values):
        self._values = list(values)

    def _next(self):
        return self._values.pop(0)

    def choice(self, seq):
        value = self._next()
        assert value in seq, (value, seq)
        return value

    def randint(self, lo, hi):
        value = self._next()
        assert lo <= value <= hi, (value, lo, hi)
        return value

    def choices(self, population, weights=None, k=1):
        return [self._next()]


_AI_PATTERN_REPLACEMENTS = [
    ("We think it's worth noting that tests pass.", "We think tests pass."),
    ("We think it is important to note that tests pass.", "We think tests pass."),
    ("We have, in conclusion, tests.", "We have, tests."),
    ("We did, to summarize, the tests.", "We did, the tests."),
    ("This stands as a testament to care.", "This shows to care."),
    ("This underscores its importance here.", "This matters here."),
    ("We, as an AI, ship it.", "We, ship it."),
    ("We delve into data.", "We look into data."),
    ("We delve deeper.", "We dig deeper."),
    ("We leverage tools.", "We use tools."),
    ("We utilize tools.", "We use tools."),
    ("We facilitate work.", "We help with work."),
    ("We streamline work.", "We simplify work."),
    ("We need comprehensive tests.", "We need thorough tests."),
    ("We ensure that tests pass.", "We make sure tests pass."),
    ("We ensure tests pass.", "We make sure tests pass."),
    ("A pivotal change.", "A key change."),
    ("A seamless flow.", "A smooth flow."),
    ("A robust design.", "A solid design."),
    ("A meticulous review.", "A careful review."),
    ("This innovative idea.", "This new idea."),
    ("A cutting-edge tool.", "A modern tool."),
    ("A cutting edge tool.", "A modern tool."),
    ("Tests pass. Furthermore, we ship.", "Tests pass. Also, we ship."),
    ("Tests pass. Moreover, we ship.", "Tests pass. Also, we ship."),
    ("Tests pass. Additionally we ship.", "Tests pass. Also, we ship."),
    ("Tests pass. Consequently we ship.", "Tests pass. So, we ship."),
    ("Tests pass. Nevertheless we ship.", "Tests pass. Still, we ship."),
    ("I'm thrilled to help.", "I'm glad to help."),
    ("I'd love to help.", "I'd like to help."),
    ("I bring 10 years of experience.", "I have 10 years of experience."),
    ("This plays a vital role here.", "This is important here."),
]


_GLUED_NEGATIVES = [
    "xIt is important to note that tests stay.",
    "xIn conclusion, tests stay.",
    "xTo summarize, tests stay.",
    "xstands as a testament to care.",
    "This underscores itsimportance here.",
    "xdelve into data stay.",
    "xdelve deeper and stay.",
    "xleverage tools and stay.",
    "xutilize tools and stay.",
    "xfacilitate work and stay.",
    "xstreamline work and stay.",
    "xcomprehensive tests stay.",
    "xensure that tests stay.",
    "xensure tests stay.",
    "xpivotal change stays.",
    "xseamless flow stays.",
    "xmeticulous review stays.",
    "xcutting edge tool stays.",
    "We xFurthermore, we stay.",
    "xI'm thrilled to help and stay.",
    "xI'd love to help and stay.",
    "xI bring 10 years of work and stay.",
    "This plays avital role here.",
    "xplays a vital role here and stay.",
]


class _Recorder(_Script):
    """_Script that also records the bounds of every randint call and the candidate list of every choice call."""

    def __init__(self, *values):
        super().__init__(*values)
        self.ranges: list = []
        self.seqs: list = []

    def randint(self, lo, hi):
        self.ranges.append((lo, hi))
        return super().randint(lo, hi)

    def choice(self, seq):
        self.seqs.append(list(seq))
        return super().choice(seq)


# ── meaning, grammar and layout ────────────────────────────────────────────


class TestWordsThatBelongToTheSentenceStay:
    """The openers and phrases were removed wherever their words appeared, which reversed or destroyed sentences: "No
    problem was found in the log." arrived as "Was found in the log."."""

    @pytest.mark.parametrize(
        "text",
        [
            "No problem was found in the log.",
            "I'd be happy to help you migrate the database.",
            "I'd be happy to help, but I am booked.",
            "Good questions matter.",
            "Surely this works. Done.",
            "Sure enough, it works.",
            "Definitely not done.",
            "Of course the build failed.",
            "Fundamentally different designs exist.",
            "Essentially unchanged since 2019.",
            "The model is able to summarize long texts.",
            "To summarize the results, we wrote a script.",
            "In conclusion of the talks, we left.",
            "As an AI engineer, I built it.",
            "I work as an AI consultant.",
            "We don't think it's worth noting that tests pass.",
            "Did you test it? Absolutely.",
            "Can you do it? Sure, but not today.",
            "No problem, however small, was ignored.",
        ],
    )
    def test_a_sentence_keeps_its_words(self, text):
        assert strip_ai_patterns(text) == text

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Sure \u2014 here is the code.", "Here is the code."),
            ("Certainly\nHere is the code.", "Here is the code."),
            ("- Certainly! Restart it.", "- Restart it."),
            ("One.\n\nIn conclusion, this works.", "One.\n\nThis works."),
            ("Really? In conclusion, this works.", "Really? This works."),
            ("It works.\nCertainly!\nRun it.", "It works.\n\nRun it."),
            ("Trained to translate, to summarize, and to classify.", "Trained to translate, to summarize, and to classify."),
        ],
    )
    def test_an_opener_that_is_one_still_goes(self, text, expected):
        assert strip_ai_patterns(text) == expected

    @pytest.mark.parametrize("text", ["Certainly!", "Sure.", "Great question!"])
    def test_an_answer_that_is_all_there_is_stays(self, text):
        assert strip_ai_patterns(text) == text


class TestReplacementsKeepTheGrammar:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("The system utilizes Postgres.", "The system uses Postgres."),
            ("We utilized Kafka.", "We used Kafka."),
            ("It leverages Redis and ensures that jobs finish.", "It uses Redis and makes sure jobs finish."),
            ("We leveraged it.", "We used it."),
            ("He delved into the logs.", "He looked into the logs."),
            ("It facilitated reviews and streamlines releases.", "It helped with reviews and simplifies releases."),
            ("It ran seamlessly and was checked meticulously.", "It ran smoothly and was checked carefully."),
            ("It ensured they run on time.", "It made sure they run on time."),
            ("We ensure data is not lost.", "We make sure data is not lost."),
            ("The report ensures compliance.", "The report makes sure of compliance."),
            ("It stood as a testament to quality.", "It showed quality."),
            ("This underscores the importance of tests.", "This shows the importance of tests."),
            ("An innovative approach.", "A new approach."),
            ("They play a key role.", "They are important."),
            ("It will play a vital role.", "It will be important."),
            ("I bring 1 year of work.", "I have 1 year of work."),
            ("It was nevertheless successful.", "It was still successful."),
            ("We moreover support Redis.", "We also support Redis."),
        ],
    )
    def test_the_form_of_the_word_is_kept(self, text, expected):
        assert strip_ai_patterns(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "This gives us leverage over them.",
            "A leveraged buyout of the firm.",
            "Research at the cutting edge of the field.",
            "A more innovative plan.",
            "It is slow and consequently expensive.",
            "Does it play a vital role?",
            "I play a key role here.",
            "We ensure high availability and that jobs run.",
        ],
    )
    def test_a_word_that_is_another_part_of_speech_stays(self, text):
        assert strip_ai_patterns(text) == text


class TestNamesAndLayoutStay:
    @pytest.mark.parametrize(
        "text",
        [
            "See https://example.com/robust-etl for the code.",
            "Run it with --robust or set robust=True.",
            "Call ensure() from sklearn.utils and read src/robust/leverage.py.",
            "Use `df.utilize()` and:\n```\n# leverage  the   cache -- here\n```",
            "Mail me@robust.io today.",
            "I use .NET Core and put keys in a .env file.",
            "Pick any lib, e.g. pandas, vs. polars.",
            "def f():\n    return 1\n\nname      qty\nbolt        5",
            "Items:\n    - a\n    - b\nvalue   -5",
        ],
    )
    def test_nothing_changes(self, text):
        assert humanize(text, typo_count=0) == text

    def test_a_dash_keeps_the_indentation_of_its_line(self):
        assert fix_dashes("Items:\n    \u2014 one\nand \u2014\ntwo") == "Items:\n    - one\nand -\ntwo"

    def test_a_double_hyphen_that_opens_a_line_is_left_alone(self):
        assert fix_dashes("-- a comment\nSELECT 1") == "-- a comment\nSELECT 1"

    def test_the_tag_characters_of_a_flag_go_with_the_flag(self):
        flag = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
        assert strip_emojis(f"Flag {flag} done") == "Flag  done"

    def test_a_long_run_of_blanks_takes_no_quadratic_time(self):
        text = "a" + " " * 200_000 + "b"
        assert best_seconds(lambda: (strip_ai_patterns(text), fix_dashes(text))) < 2.0


class TestTheTypoCountIsKept:
    @pytest.mark.parametrize("text", ["the developer quickly debugged the application", "We can do it for you in a day or two"])
    def test_a_kind_without_a_place_gives_way_to_another(self, text):
        for seed in range(200):
            assert introduce_typos(text, count=1, rng=random.Random(seed)) != text, seed

    def test_a_text_with_no_place_for_a_typo_is_returned_with_a_note(self, caplog):
        with caplog.at_level("DEBUG", logger="pyutilz.text.humanizer"):
            assert introduce_typos("Hi", count=3, rng=random.Random(0)) == "Hi"
        assert [record.getMessage() for record in caplog.records] == ["introduce_typos(): the text has no place for another typo"]


class TestTheProtectedCopyIsTheOneThatWasAskedFor:
    def test_only_the_second_of_two_equal_words_is_protected(self):
        """The first copy was guarded instead, and the second could be misspelled without a warning."""
        text = "see the abcde now and keep abcde please today"
        second = text.rindex("abcde")
        for seed in range(200):
            out = humanize(text, typo_count=6, rng=random.Random(seed), protected_spans=[(second, second + 5)])
            assert re.search(r"keep +abcde +\S+ +today$", out), (seed, out)

    def test_a_removed_copy_is_reported(self, caplog):
        text = "In conclusion, we ship. We said: In conclusion of it."
        with caplog.at_level("WARNING", logger="pyutilz.text.humanizer"):
            out = humanize(text, typo_count=0, protected_spans=[(0, 13)])
        assert out == "We ship. We said: In conclusion of it."
        assert "cleaning removed a copy of 1 protected span(s)" in caplog.text
