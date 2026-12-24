"""Morpheme/word-frequency tokenizer built on spacy/nltk, with helpers to build its stats from a DB-backed corpus and persist them."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import importlib
import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


# psycopg2 + pyutilz.database are deferred to call site (tokenize_db_reviews() below) -
# tokenizers.py is loaded by mlframe via the pyutilz.text re-export chain; not every consumer
# needs the database stack just to use string utilities below. Was previously a plain top-level
# `from pyutilz.database import db` here -- the opposite of deferred, since
# pyutilz.database.db.__init__ unconditionally imports sqlalchemy/psycopg2/pymysql regardless
# of this file's own deferred psycopg2.extras import a few lines below (fixed 2026-07-21 audit:
# broke `pip install pyutilz[nlp]` alone, since [nlp] doesn't declare the [database] stack).
from typing import Any, List, Optional

from pyutilz.text.strings import (
    merge_punctuation_signs,
    fix_broken_sentences,
    remove_videos,
    fix_quotations,
    fix_spaces,
    fix_duplicate_tokens,
    fix_html,
    sentencize_text,
    ensure_space_after_comma,
)
from collections import defaultdict

# spacy and nltk are optional (the [nlp] extra) and heavy: spacy pulls in thinc and torch, about 12 s at import time. They are
# imported on first use, so importing pyutilz.text.tokenizers (reached through pyutilz.text's re-export chain) costs nothing,
# and a caller that never touches AdvancedTokenizer does not need either package. The Python 3.14 Pydantic issue spacy once had is
# also why its import stays deferred.
nlp = None

# See webtext.py: pinned for the API-stability snapshot because ``nlp`` is bound lazily, so its
# observed kind depends on whether spaCy is installed and on what ran earlier in the process.
__lazy_globals__ = frozenset({"nlp"})


def _optional_module(name: str) -> Any:
    """Import an optional dependency on first use; None when it is absent or incompatible."""
    try:
        return importlib.import_module(name)
    except Exception as e:  # nosec B110 - optional dependency probe: the caller raises a clear ImportError when it needs this module
        logger.debug("%s unavailable or incompatible: %s", name, e)
        return None


def __getattr__(name: str) -> Any:
    """Expose ``spacy`` and ``nltk`` as module attributes, imported on first access (PEP 562)."""
    if name in ("spacy", "nltk"):
        return _optional_module(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
vars = "NUM_AS_SEPARATE_WORD,NUM_OCCS,NUM_FIRSTLETTER_CAPITAL,NUM_ALLLETTERS_CAPITAL,INWORD_ABSOLUTE_POSITION,INWORD_RELATIVE_POSITION,NUM_FIRSTWORD_INSENTENCE,NUM_LASTWORD_INSENTENCE,INSENTENCE_ABSOLUTE_POSITION,INSENTENCE_RELATIVE_POSITION,NUM_PREV_WORDS,NUM_PREV_SENTENCE_WORDS".split(  # noqa: A001 -- public API (pyutilz.__init__ alias), signature tracked by tests/test_meta/test_api_stability.py
    ","
)

def _review_to_sentences(review: Any, newlines: Any) -> str:
    """Clean a review's title and body and join their sentencized text with single spaces."""
    res = ""
    for text in (review.title, review.body):
        if not text:
            continue
        if newlines:
            text = text.replace(newlines, "\n")

        text = fix_broken_sentences(remove_videos(fix_quotations(fix_spaces(fix_duplicate_tokens(fix_html(text))))))  # type: ignore[arg-type]  # text is guaranteed non-empty here (guarded above), so every step in this chain returns a real str
        if text is not None and len(text) > 1:
            res += ("" if len(res) == 0 else " ") + sentencize_text(text)
    return res


class AdvancedTokenizer:
    """
    Builds morpheme/word-level frequency and positional statistics (capitalization, in-word/in-sentence
    position, preceding-word co-occurrence) over a text corpus, for use as embedding features. Requires
    spacy's language model to be loadable (only the associated nlp global's loading is spacy-gated; nltk
    is used directly for sentence/word tokenization).
    """

    MIN_MORPHEME_LENGTH = 1
    MAX_MORPHEME_LENGTH = 8
    """Per-word morpheme substring length bounds for tokenize()'s (i, j) enumeration. Regression
    fix (2026-07-21 audit round 2, HIGH): tokenize() used to enumerate EVERY substring of every
    word with no cap, an O(word_len**3) blowup (O(word_len**2) substrings, each up to O(word_len)
    to slice/hash) -- reachable on ordinary scraped-web text (a long URL, a base64/JS blob that
    survives fix_html, any unbroken run with no whitespace), not just adversarial input.
    Verified: n=800 chars took ~1.4s for ONE word. Bounding morpheme length makes per-word cost
    linear in word_len instead of cubic."""

    MAX_WORD_LENGTH = 40
    """Words longer than this are skipped entirely from morpheme extraction (not genuine
    language content at this length) -- see MAX_MORPHEME_LENGTH's docstring for why."""

    def __init__(self, language_model="en_core_web_sm"):
        global nlp

        if nlp is None:
            try:
                import spacy
            except Exception as e:  # nosec B110 - re-raised below with a message naming the extra
                raise ImportError("AdvancedTokenizer requires spacy (the [nlp] extra), which could not be imported") from e
            nlp = spacy.load(language_model)

        self.NUM_AS_SEPARATE_WORD = defaultdict(int)
        self.NUM_OCCS = defaultdict(int)
        self.NUM_FIRSTLETTER_CAPITAL = defaultdict(int)
        self.NUM_ALLLETTERS_CAPITAL = defaultdict(int)
        self.INWORD_ABSOLUTE_POSITION = defaultdict(int)
        self.INWORD_RELATIVE_POSITION = defaultdict(int)
        self.NUM_FIRSTWORD_INSENTENCE = defaultdict(int)
        self.NUM_LASTWORD_INSENTENCE = defaultdict(int)
        self.INSENTENCE_ABSOLUTE_POSITION = defaultdict(int)
        self.INSENTENCE_RELATIVE_POSITION = defaultdict(int)

        self.NUM_PREV_WORDS = dict()  # defaultdict(lambda: defaultdict(int))
        self.NUM_PREV_SENTENCE_WORDS = dict()  # defaultdict(lambda: defaultdict(int))

    def _count_morpheme_occurrence(
        self,
        base_morpheme: str,
        i: int,
        w: int,
        k: int,
        word_len: int,
        first_letter_capital: bool,
        all_letters_capital: bool,
    ) -> None:
        """Count one occurrence of ``base_morpheme`` starting at offset ``i`` of word ``w`` (of ``k`` words) in its sentence."""
        # stats
        if w == 0:
            self.NUM_FIRSTWORD_INSENTENCE[base_morpheme] += 1
        # Independent `if`, not `elif`: in a ONE-word sentence w == 0 == k - 1, and
        # the elif made every such word first-word-only, so NUM_LASTWORD_INSENTENCE
        # stayed at zero for a corpus of headlines/titles.
        if w == k - 1:
            self.NUM_LASTWORD_INSENTENCE[base_morpheme] += 1

        if first_letter_capital:
            self.NUM_FIRSTLETTER_CAPITAL[base_morpheme] += 1
        if all_letters_capital:
            self.NUM_ALLLETTERS_CAPITAL[base_morpheme] += 1

        self.INWORD_ABSOLUTE_POSITION[base_morpheme] += i + 1
        self.INWORD_RELATIVE_POSITION[base_morpheme] += (i + 1) / word_len

        self.INSENTENCE_ABSOLUTE_POSITION[base_morpheme] += w + 1
        self.INSENTENCE_RELATIVE_POSITION[base_morpheme] += (w + 1) / k

        self.NUM_OCCS[base_morpheme] += 1

    def _count_separate_word(self, base_morpheme: str, last_word: Optional[str]) -> str:
        """Count ``base_morpheme`` as a standalone word, link it to ``last_word``, and return it as the new previous word."""
        self.NUM_AS_SEPARATE_WORD[base_morpheme] += 1
        if last_word:
            if base_morpheme not in self.NUM_PREV_WORDS:
                self.NUM_PREV_WORDS[base_morpheme] = defaultdict(int)
            self.NUM_PREV_WORDS[base_morpheme][last_word] += 1
        return base_morpheme

    def _tokenize_word(self, word: str, w: int, k: int, last_word: Optional[str]) -> Optional[str]:
        """Accumulate the morpheme statistics of one genuine word and return the updated previous-word link."""
        word_len = len(word)
        # Both flags describe the WORD, computed once, which is what their names say and
        # what the counters below are meant to measure. Recomputing them per (i, j) offset
        # made a camelCase-ish token like "aBCDE" contribute to both counters, and left
        # them entirely unassigned (NameError on the first word) whenever
        # MIN_MORPHEME_LENGTH > 1 skipped the j == 1 branch that used to define them.
        first_letter_capital = word[0].isupper()
        all_letters_capital = word.isupper()
        for i in range(word_len):
            max_j = min(word_len - i, self.MAX_MORPHEME_LENGTH)
            for j in range(self.MIN_MORPHEME_LENGTH, max_j + 1):
                base_morpheme = word[i : i + j].lower()
                self._count_morpheme_occurrence(base_morpheme, i, w, k, word_len, first_letter_capital, all_letters_capital)
                if i == 0 and j == word_len:
                    last_word = self._count_separate_word(base_morpheme, last_word)
        if self.MAX_MORPHEME_LENGTH < word_len <= self.MAX_WORD_LENGTH:
            # The capped loop above never reaches i=0, j=word_len for a word longer than
            # MAX_MORPHEME_LENGTH, so the whole-word statistics that iteration would have
            # recorded (NUM_AS_SEPARATE_WORD / the NUM_PREV_WORDS chain) are recorded here
            # instead -- reusing first_letter_capital/all_letters_capital, already computed
            # from the i=0, j=MIN_MORPHEME_LENGTH iteration above.
            base_morpheme = word.lower()
            self._count_morpheme_occurrence(base_morpheme, 0, w, k, word_len, first_letter_capital, all_letters_capital)
            last_word = self._count_separate_word(base_morpheme, last_word)
        return last_word

    def _link_sentence_first_word(self, last_word: Optional[str], last_sentence_word: Optional[str]) -> None:
        """Count the (first word of this sentence, last word of the previous sentence) pair."""
        if last_sentence_word:
            if last_word not in self.NUM_PREV_SENTENCE_WORDS:
                self.NUM_PREV_SENTENCE_WORDS[last_word] = defaultdict(int)
            self.NUM_PREV_SENTENCE_WORDS[last_word][last_sentence_word] += 1

    def tokenize(self, text):
        """
        Sentence- and word-tokenizes text (via nltk) and accumulates per-morpheme statistics (occurrence
        counts, capitalization, in-word/in-sentence positions, first/last-word-in-sentence counts, and
        preceding-word/preceding-sentence-word co-occurrence) into this instance's stat dicts.
        """
        try:
            import nltk
        except Exception as e:  # nosec B110 - re-raised below with a message naming the extra
            raise ImportError("AdvancedTokenizer.tokenize requires nltk (the [nlp] extra), which could not be imported") from e
        # --------------------------------------------------------------------------------------------------------------------------------------------------------------------
        # --------------------------------------------------------------------------------------------------------------------------------------------------------------------
        # 1) get full list of unique genuine words along with their frequencies. we know that genuine words should not contain punctuation (except -)
        #    and are usually separated by space, comma, semicolon, hyphen (with spaces on each side)

        # Also count how many times each word starts with a capital being not a first word in the sentence, and how many times it's used with all capitals.
        # 2) for every genuine word with number of occurrences>1, count its consecutive symbols of length MIN_MORPHEME_LENGTH=2 to MAX_MORPHEME_LENGTH
        # 3) after aggregating morpheme occurrences over all words in corpus (irrelevant of frequencies of words themselves! just freqs of morphemes
        #    in the list of unique words!),
        # create morphemes as most long stable letters sequences occurring in different words. With such approach, morphemes must be capturing
        #   some meaning, like -ed in verbs for example... or ha[d],ha[s],ha[ve]

        # edge cases: word is the same as some of letters (i), morpheme is the same as some of words or letters

        # 4) after all each letter, morpheme, and word gets its own embedding

        cur_sentences = nltk.sent_tokenize(text)
        last_sentence_word = None
        for sent in cur_sentences:
            words = merge_punctuation_signs(nltk.word_tokenize(sent.strip()))
            last_sentence_word = self._tokenize_sentence(words, last_sentence_word)

    def _tokenize_sentence(self, words: List[str], last_sentence_word: Optional[str]) -> Optional[str]:
        """Accumulate the morpheme statistics of one sentence's words and return the last genuine word seen (for the next sentence's link)."""
        k = len(words)
        last_word = None
        for w, word in enumerate(words):
            word_len = len(word)
            if word_len == 0:
                continue
            if word_len > self.MAX_WORD_LENGTH:
                # Not genuine language content at this length (a long URL, a base64/JS blob
                # that survived fix_html, an unbroken run of scraped text) -- skip entirely
                # rather than pay the substring-enumeration cost below. Breaks the
                # prev-word chain across the skipped word rather than linking across it.
                logger.debug("Skipping %d-char word in morpheme extraction (exceeds MAX_WORD_LENGTH=%d)", word_len, self.MAX_WORD_LENGTH)
                last_word = None
                continue
            last_word = self._tokenize_word(word, w, k, last_word)
            if w == 0:
                self._link_sentence_first_word(last_word, last_sentence_word)
            if last_word is not None and (last_word.isalpha() or last_word.isnumeric()):
                last_sentence_word = last_word
        return last_sentence_word

    def tokenize_db_reviews(self, sql: str, tokens: dict, save_as: Optional[str] = None, chunk_size: int = 1000, exp_length: int = 10000, newlines=None):  # unused-ok: Legacy signature, now documented in the docstring as ignored: corpus statistics accumulate onto this instance's own coun
        """
        Streams review rows (title, body) from the database via sql in chunks of chunk_size, cleans and
        sentencizes each review's text, and feeds it to tokenize() to accumulate corpus statistics.
        Progress is shown against exp_length via a tqdm bar; if save_as is given, save_tokens_to_file()
        is called at the end. newlines, if given, is replaced with an actual newline before processing.

        tokens is accepted and ignored: corpus statistics accumulate onto this instance's own counters
        (that is what tokenize() writes to), never into a caller-supplied dict. Kept in the signature so
        existing positional callers keep working.
        """
        # psycopg2 + pyutilz.database.db are the actual DB backend - imported lazily here so the
        # module itself can be loaded without the [database] extra installed (only this
        # DB-reading method is gated on it). tqdm was previously a module-level `try: from
        # tqdm.notebook import tqdm except Exception: from tqdm import tqdm` -- the except only
        # guarded the notebook-vs-plain variant choice, not tqdm being entirely absent, so it was
        # really an unconditional import; moved here since it's only ever used in this one method
        # (found 2026-07-21 audit: `pip install pyutilz[nlp]` alone could not import
        # pyutilz.text.tokenizers, since tqdm isn't part of the nlp extras group).
        import psycopg2.extras
        from pyutilz.database import db
        try:
            from tqdm.notebook import tqdm
        except Exception:
            from tqdm import tqdm
        nchunks = 0
        nitems = 0
        cur = db.safe_execute(sql, cursor_factory=psycopg2.extras.NamedTupleCursor, cursor_name="test", return_cursor=True)
        if isinstance(cur, list):
            logger.warning("%s", cur)
        else:
            pbar = tqdm(total=exp_length)
            try:
                while True:
                    chunk = cur.fetchmany(size=chunk_size)
                    chunksize = len(chunk)
                    if chunksize == 0:
                        break

                    for review in chunk:
                        res = _review_to_sentences(review, newlines)
                        if len(res) > 0:
                            res = ensure_space_after_comma(res)
                            self.tokenize(res)

                    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------
                    # Update stats
                    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------

                    nitems = nitems + chunksize
                    # pbar.update(n) ADDS n to the current position -- it is not "set position to
                    # n". Passing the cumulative total here doubled/tripled the displayed progress
                    # every chunk; the per-chunk increment (chunksize) is what's actually new.
                    pbar.update(chunksize)
                    if nitems > exp_length:
                        pbar.total = nitems * 1.1
                        pbar.refresh()
                    nchunks = nchunks + 1
                    logger.info("nchunks=%s,nitems=%s", nchunks, nitems)
                pbar.total = nitems
                pbar.refresh()
            finally:
                pbar.close()
                cur.close()

            if save_as:
                self.save_tokens_to_file(file_name=save_as)

    def save_tokens_to_file(self, file_name: str, desired_vars: Optional[list] = None):
        """
        Pickles the named stat attributes (desired_vars, or all of module-level vars by default) of this
        instance into a gzip-compressed "{file_name}.pickle" file.
        """
        # --------------------------------------------------------------------------------------------------------------------------------------------------------------------
        # Save computed data
        # --------------------------------------------------------------------------------------------------------------------------------------------------------------------
        import io, pickle, gzip  # nosec B403 - pickle is only used below to serialize this class's own in-memory stats dict to a local file; no untrusted data is ever unpickled here
        from pyutilz.core.atomic_write import replace_content

        whole = dict()

        if desired_vars is None:
            vars_to_use = vars
        else:
            vars_to_use = desired_vars

        for var in vars_to_use:
            whole[var] = getattr(self, var)

        packed = io.BytesIO()
        with gzip.open(packed, "wb") as handle:
            pickle.dump(whole, handle, protocol=pickle.HIGHEST_PROTOCOL)
        replace_content(f"{file_name}.pickle", packed.getvalue())
        # X-06: record a sha256 sidecar so load_tokens(..., verify_sidecar=True) can detect a swapped file.
        from pyutilz.core.safe_pickle import write_sidecar

        write_sidecar(f"{file_name}.pickle")

    def load_tokens(self, name: str, tokens: dict, verify_sidecar: bool = False):
        """
        Loads stat variables previously saved by save_tokens_to_file() from "{name}.pickle" and copies
        each present module-level var into the given tokens dict.

        ``verify_sidecar`` (default False, unchanged behaviour for existing callers) makes the load refuse
        a file whose ``.sha256`` sidecar is missing or does not match (``PickleVerificationError``). Pass True
        whenever the file lives in a directory another user or process can write. The default is False because
        dumps written before save_tokens_to_file() started writing sidecars have none.
        """
        import io, pickle, gzip  # nosec B403 - pickle is only used below to load back this class's own dump_tokens() output; the actual pickle.load() call at line 243 already carries a nosec B301 justification for the same trust assumption

        path = f"{name}.pickle"
        # Read ONCE; verify those bytes and unpickle those same bytes, so a file replaced between check and load is never trusted.
        with open(path, "rb") as raw_handle:
            payload = raw_handle.read()
        if verify_sidecar:
            from pyutilz.core.safe_pickle import PickleVerificationError, _verify_sidecar

            if not _verify_sidecar(path, payload=payload):
                raise PickleVerificationError(f"load_tokens: refusing to unpickle {path!r}; sha256 sidecar missing or mismatch.")

        with gzip.open(io.BytesIO(payload), "rb") as handle:
            whole = pickle.load(handle)  # deserialize-ok: reads back this class's own save_tokens_to_file() output at a caller-named path; the file is unverified unless verify_sidecar=True  # nosec B301 - round-trip of this class's own save_tokens_to_file() output; name is caller-supplied, see verify_sidecar

        for var in vars:
            if var in whole:
                tokens[var] = whole[var]
