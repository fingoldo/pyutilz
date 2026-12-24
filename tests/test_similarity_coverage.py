"""The coverage gate of the sentence similarity, stop words, abbreviations and composed forms (``pyutilz.text.similarity``)."""

import unicodedata

import pytest

pytest.importorskip("jellyfish")  # transitively imported by pyutilz.text.similarity
from pyutilz.text.similarity import _common as similarity_common
from pyutilz.text.similarity import (
    sentences_similarity,
    sentences_similarity_numba,
    SentenceSimilarityIndex,
    normalize_sentence,
)

# ══════════════════════════════════════════════════════════════════════
# Coverage gate: min_word_similarity / required_coverage / required_matched_words / coverage_side /
# stop_words - opt-in (default off, zero overhead), covered across every implementation that
# supports it: sentences_similarity (pure Python), sentences_similarity_numba, SentenceSimilarityIndex.
# (sentences_similarity_numba_batch/_packed do not support these params - out of scope, see the
# similarity.py docstrings for the with-matches numba cores this gate is built on.)
# ══════════════════════════════════════════════════════════════════════


def _cov_python(a, b, **kw):
    return sentences_similarity(a, b, **kw)


def _cov_numba(a, b, **kw):
    return sentences_similarity_numba(a, b, **kw)


def _cov_index(a, b, **kw):
    idx = SentenceSimilarityIndex([b], parallel=False, **kw)
    return idx.query(a)[0]


COVERAGE_IMPLS = [
    pytest.param(_cov_python, id="python"),
    pytest.param(_cov_numba, id="numba"),
    pytest.param(_cov_index, id="index"),
]


class TestCoverageGate:
    """Coverage gate found and built after `TestAsymmetricLengthNormalization` above: fixing the
    w_max normalization was not sufficient on its own for a QUERY-contains-CANDIDATE shape (rather
    than two independent sentences) - a 1-word candidate fully contained in a longer query still
    "wins" by construction (100% of the CANDIDATE's own words matched), even though a real, distinct
    word in the QUERY was left completely unaccounted for. Measured live in autopsia's RU symptom
    resolver, 2026-08-12: "опущение века" (eyelid ptosis) matched bare "опущение" (a real entry for
    an unrelated concept, Pelvic organ prolapse) via exactly this shape - the dropped word "века"
    (eyelid) is what actually determined the correct answer. English stand-in used here to keep the
    fixture readable without requiring Cyrillic stemming context."""

    QUERY = ["EYELID", "DROOPING"]
    CANDIDATE_PARTIAL = ["DROOPING"]  # only 1 of 2 query words covered - the bug shape
    CANDIDATE_FULL = ["EYELID", "DROOPING"]  # both query words covered

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_default_is_off_identical_score_to_no_coverage_args(self, sim_fn):
        """Not passing required_coverage/required_matched_words must reproduce the exact pre-existing
        score - the gate is additive, never a behavior change for existing callers."""
        with_defaults = sim_fn(self.QUERY, self.CANDIDATE_PARTIAL)
        plain = sentences_similarity(self.QUERY, self.CANDIDATE_PARTIAL)
        assert with_defaults == pytest.approx(plain, abs=1e-10)

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_full_coverage_required_refuses_a_partially_covered_query(self, sim_fn):
        """The exact ptosis-shaped bug: a candidate contained in a longer query, leaving a real query
        word unaccounted for, must be REFUSED (None) under required_coverage=1.0 against the query."""
        result = sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_coverage=1.0, coverage_side="max")
        assert result is None

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_full_coverage_required_accepts_a_fully_covered_query(self, sim_fn):
        result = sim_fn(self.QUERY, self.CANDIDATE_FULL, required_coverage=1.0, coverage_side="max")
        assert result is not None
        assert result == pytest.approx(1.0, abs=1e-10)

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_coverage_side_min_checks_the_shorter_side_not_the_longer(self, sim_fn):
        """coverage_side="min" asks "is most of the CANDIDATE covered", not "is most of the QUERY
        covered" - the 1-word candidate is trivially 100% covered by itself, so this must ACCEPT the
        exact case that coverage_side="max" refuses above. Demonstrates the two are genuinely
        different guarantees, not interchangeable synonyms of "some coverage requirement"."""
        result = sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_coverage=1.0, coverage_side="min")
        # Pinned to the actual score, not merely `is not None`: a bare not-None check also passes
        # if the gate degenerates into "accept everything", which is precisely the confusion this
        # test exists to rule out. 0.5 = one of the query's two words matched, no coverage penalty
        # applied (coverage_side="max" refuses this same pair -- see the test above).
        assert result == pytest.approx(0.5, abs=1e-10)

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_coverage_side_both_refuses_if_either_side_fails(self, sim_fn):
        result = sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_coverage=1.0, coverage_side="both")
        assert result is None  # max-side check still fails

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_required_matched_words_absolute_count(self, sim_fn):
        """2 non-stopword query words, only 1 achieves an above-floor match - requiring 2 must refuse,
        requiring 1 must accept."""
        assert sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_matched_words=2, coverage_side="max") is None
        assert sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_matched_words=1, coverage_side="max") is not None

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_stop_words_exempt_a_word_from_the_coverage_requirement(self, sim_fn):
        """"EYELID" is the query word that fails to match CANDIDATE_PARTIAL. Declaring it a stop word
        removes it from the coverage denominator entirely, so full coverage of the one REMAINING
        content word ("DROOPING", which does match) must now pass."""
        refused = sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_coverage=1.0, coverage_side="max")
        assert refused is None
        accepted = sim_fn(self.QUERY, self.CANDIDATE_PARTIAL, required_coverage=1.0, coverage_side="max", stop_words=["EYELID"])
        assert accepted is not None

    @pytest.mark.parametrize("sim_fn", COVERAGE_IMPLS)
    def test_min_word_similarity_floor_rejects_a_weak_greedy_pairing(self, sim_fn):
        """A greedy pick is still made even between two unrelated words (it is the "least bad"
        available pair) - min_word_similarity must refuse to count that as covering the word."""
        query = ["ZEBRA", "DROOPING"]
        candidate = ["QUXQUX", "DROOPING"]  # "ZEBRA" vs "QUXQUX" greedily pair with near-zero similarity
        # A very high floor: even a weak pairing scoring above 0 but below the floor doesn't count.
        result = sim_fn(query, candidate, required_coverage=1.0, coverage_side="max", min_word_similarity=0.99)
        assert result is None

    def test_all_stopwords_query_trivially_passes(self):
        """A sentence made entirely of stopwords has nothing to require coverage of - must not refuse
        (there is no content word left unaccounted for, by definition)."""
        result = sentences_similarity(["THE", "A"], ["THE"], required_coverage=1.0, coverage_side="max", stop_words=["THE", "A"])
        # A real, positive score -- not just "not refused". `_strip_stop_words` declines to empty
        # the sentence, so the unfiltered words are scored and the shared "THE" carries the match.
        assert result == pytest.approx(0.5, abs=1e-10)

    def test_invalid_coverage_side_raises(self):
        with pytest.raises(ValueError):
            sentences_similarity(["A"], ["A"], required_coverage=1.0, coverage_side="bogus")
        with pytest.raises(ValueError):
            sentences_similarity_numba(["A"], ["A"], required_coverage=1.0, coverage_side="bogus")
        with pytest.raises(ValueError):
            SentenceSimilarityIndex([["A"]], required_coverage=1.0, coverage_side="bogus")

    def test_numba_and_python_paths_agree_on_a_larger_random_case(self):
        """Differential check: the numba with-matches core (_sentences_similarity_core_with_matches)
        must reach the identical accept/refuse verdict and score as the pure-Python path."""
        import random

        rng = random.Random("coverage-gate-differential")
        words = [f"W{i}" for i in range(12)]
        for _ in range(20):
            n_a = rng.randint(2, 8)
            n_b = rng.randint(2, 8)
            a = rng.choices(words, k=n_a)
            b = rng.choices(words, k=n_b)
            for req_cov in (0.5, 1.0):
                py = sentences_similarity(a, b, required_coverage=req_cov, coverage_side="max")
                nb = sentences_similarity_numba(a, b, required_coverage=req_cov, coverage_side="max")
                # Unconditional: the accept/refuse verdict itself must agree, checked before the score.
                assert (nb is None) == (py is None), f"verdict disagreement at required_coverage={req_cov}: python={py!r}, numba={nb!r}"
                if py is None:
                    assert nb is None
                else:
                    assert nb is not None
                    assert nb == pytest.approx(py, abs=1e-10)

    def test_index_agrees_with_pairwise_calls_across_multiple_candidates(self):
        """SentenceSimilarityIndex's coverage-active loop must reproduce per-candidate
        sentences_similarity_numba results exactly, not just for a single candidate."""
        query = ["EYELID", "DROOPING", "SEVERE"]
        candidates = [
            ["DROOPING"],
            ["EYELID", "DROOPING"],
            ["EYELID", "DROOPING", "SEVERE"],
            ["UNRELATED", "WORDS", "ENTIRELY"],
        ]
        idx = SentenceSimilarityIndex(candidates, required_coverage=0.66, coverage_side="max")
        indexed = idx.query(query)
        direct = [sentences_similarity_numba(query, c, required_coverage=0.66, coverage_side="max") for c in candidates]
        # Unconditional: `zip` below would silently compare nothing if the index returned a short list.
        assert len(indexed) == len(candidates), f"index returned {len(indexed)} results for {len(candidates)} candidates"
        assert len(indexed) == len(direct) == len(candidates) > 0
        for i, (got, expected) in enumerate(zip(indexed, direct)):
            if expected is None:
                assert got is None, f"candidate {i}"
            else:
                assert got == pytest.approx(expected, abs=1e-10), f"candidate {i}"


# ══════════════════════════════════════════════════════════════════════
# `stop_words` also strips the BASE (non-coverage) w_max-normalized score, 2026-08-16
# ══════════════════════════════════════════════════════════════════════
# The w_max length-normalization fix (2026-08-12) correctly stopped a short candidate label from
# out-scoring a longer one on one lucky word - but it also means a connective word ordinary phrasing
# carries ("some", "I", "have") counts as query length the candidate can never explain, dragging a
# genuinely correct single-word match below any reasonable threshold. Found live in autopsia's complaint
# parser: "some nausea" against "Nausea" scored 0.0 (used to score 1.0 pre-w_max-fix). `stop_words` was
# already threaded through every function below for the opt-in coverage gate - these tests pin that it
# now ALSO strips before the base score is computed, not only inside the gate.


class TestStopWordsAffectBaseScore:
    _STOP = {"I", "HAVE", "A", "MY", "SOME"}

    def test_pure_python_recovers_the_exact_match_once_the_connective_word_is_stripped(self):
        assert sentences_similarity(["SOME", "NAUSEA"], ["NAUSEA"], stop_words=self._STOP) == 1.0
        # Without stop_words, the connective word still drags the score down (regression guard for the
        # guard itself - proves the fixture actually exercises the defect, not a no-op).
        assert sentences_similarity(["SOME", "NAUSEA"], ["NAUSEA"]) < 1.0

    def test_numba_agrees_with_pure_python(self):
        py = sentences_similarity(["I", "HAVE", "NAUSEA"], ["NAUSEA"], stop_words=self._STOP)
        nb = sentences_similarity_numba(["I", "HAVE", "NAUSEA"], ["NAUSEA"], stop_words=self._STOP)
        assert py == 1.0
        assert nb == pytest.approx(py, abs=1e-10)

    def test_index_recovers_the_exact_match_and_stays_index_pairwise_consistent(self):
        candidates = [["NAUSEA"], ["ABDOMINAL", "PAIN"]]
        idx = SentenceSimilarityIndex(candidates, stop_words=self._STOP)
        indexed = idx.query(["SOME", "NAUSEA"])
        assert indexed[0] == 1.0
        direct = [sentences_similarity_numba(["SOME", "NAUSEA"], c, stop_words=self._STOP) for c in candidates]
        assert len(indexed) == len(direct) == len(candidates) > 0
        for got, expected in zip(indexed, direct):
            assert got == pytest.approx(expected, abs=1e-10)

    def test_a_query_of_only_stop_words_falls_back_to_the_unfiltered_query_rather_than_scoring_nothing(self):
        """`_strip_stop_words` refuses to empty a sentence entirely - a query that is ALL stop words keeps
        its original words so the caller still gets a real (if low) score, never a crash on an empty list."""
        result = sentences_similarity(["I", "HAVE"], ["NAUSEA"], stop_words=self._STOP)
        # A real (low) score from the UNFILTERED query, pinned exactly: `is not None` alone would
        # also pass if the fallback started returning a meaningless 1.0 or 0.0 sentinel.
        assert result == pytest.approx(0.14583333333333334, abs=1e-10)
        assert 0.0 < result < 0.5

    def test_no_stop_words_argument_is_a_true_no_op(self):
        """Zero behavior change on the default (stop_words=None) path - the same invariant this file's
        other coverage-gate tests already pin for required_coverage/min_word_similarity."""
        a, b = ["SOME", "NAUSEA"], ["NAUSEA"]
        assert sentences_similarity(a, b) == sentences_similarity(a, b, stop_words=None)
        assert sentences_similarity_numba(a, b) == sentences_similarity_numba(a, b, stop_words=None)


class TestAbbreviationsAreWrittenLikeTheSentence:
    """Terms were looked up as typed in a sentence that no longer had dots, hyphens or lower case, so "F.C." never matched."""

    @pytest.mark.parametrize(
        "sentence, terms, expected",
        [
            ("F.C. BAYERN", ["F.C."], ["BAYERN"]),
            ("AL-NASSR CLUB", ["AL-"], ["NASSR", "CLUB"]),
            ("BAYERN FC", ["fc"], ["BAYERN"]),
            ("FC BAYERN FC", ["FC"], ["BAYERN"]),
            ("FC FC", ["FC"], ["FC"]),
            ("BAYERN", ["", "."], ["BAYERN"]),
        ],
    )
    def test_the_term_is_removed(self, sentence, terms, expected):
        assert normalize_sentence(sentence, abbreviations=terms) == expected


class TestCodePointsAndComposedForms:
    """The pure Python path and the numba kernel give one score, and a stop word is found in either Unicode form."""

    @pytest.mark.parametrize(
        "first, second",
        [
            (["\u0e01\u0e34\u0e19\u0e01\u0e34"], ["\u0e01\u0e34\u0e19\u0e19\u0e38"]),
            (["\u0928\u092e\u0938\u094d\u0924\u0947"], ["\u0928\u092e\u0915"]),
            (["\U0001f468\u200d\U0001f469\u200d\U0001f467"], ["\U0001f468\u200d\U0001f467"]),
        ],
    )
    def test_the_two_paths_agree_on_marks_and_sequences(self, first, second):
        assert sentences_similarity(first, second) == pytest.approx(sentences_similarity_numba(first, second))

    @pytest.mark.parametrize("first, second, distance", [("kitten", "sitting", 3), ("", "abc", 3), ("\u0e01\u0e34", "\u0e01", 1), ("ab", "ab", 0)])
    def test_the_distance_counts_code_points_with_and_without_jellyfish(self, monkeypatch, first, second, distance):
        assert similarity_common.levenshtein_distance(first, second) == distance
        monkeypatch.setattr(similarity_common, "_jellyfish_distance", None)
        assert similarity_common.levenshtein_distance(first, second) == distance
        assert similarity_common.levenshtein_distance(second, first) == distance

    @pytest.mark.parametrize("stop_word", ["\u043a\u043e\u0442\u043e\u0440\u044b\u0438\u0306", "cafe\u0301"])
    def test_a_decomposed_stop_word_is_removed_by_every_path(self, stop_word):
        composed = unicodedata.normalize("NFC", stop_word)
        query, candidate = [stop_word, "house"], ["house"]
        index = SentenceSimilarityIndex([candidate], stop_words=[composed])
        assert sentences_similarity(query, candidate, stop_words=[composed]) == 1.0
        assert sentences_similarity_numba(query, candidate, stop_words=[composed]) == 1.0
        assert index.query(query) == [1.0]
