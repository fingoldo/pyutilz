"""Text entropy utilities: tokenizers and Markov-model-based entropy/entropy-rate computations."""

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

import re
import math
from typing import Any, Callable, Dict, Iterator, Tuple
import numpy as np
from collections import defaultdict, deque, Counter

# Pre-compiled at module level: this pattern is applied per-source in tokenize_to_words (hot path).
# timeit micro-benchmark (1M iters, "The quick brown fox's tale."): re.findall(r"[a-zA-Z']+", s) ~1.74us/call
# vs _WORD_TOKEN_RE.findall(s) ~1.22us/call -> ~1.42x faster by avoiding the per-call pattern-cache lookup.
# Letters of every alphabet: with [a-zA-Z] a Russian word vanished and an accented one broke into pieces.
_WORD_TOKEN_RE = re.compile(r"(?:[^\W\d_]+|')+")


def tokenize_text(source: str, tokenizer: Callable, lowercase: bool = True, strip: bool = True) -> Iterator[str]:
    """
    Optionally strips and lowercases source, then delegates tokenization to the given tokenizer callable.
    """
    if strip:
        source = source.strip()
    if lowercase:
        source = source.lower()
    yield from tokenizer(source)


def tokenize_source(source: str, tokenizer: Callable, is_file: bool = False, lowercase: bool = True, strip: bool = True) -> Iterator[str]:
    """
    source can be a filename or a string, depending on is_file flag
    """
    if is_file:
        with open(source, encoding="utf-8") as file:
            for line in file:
                yield from tokenize_text(source=line, tokenizer=tokenizer, lowercase=lowercase, strip=strip)
    else:
        yield from tokenize_text(source=source, tokenizer=tokenizer, lowercase=lowercase, strip=strip)


def tokenize_to_chars(source: str, is_file: bool = False) -> Iterator[str]:
    """
    Tokenizes source into individual characters (appending a trailing space per line when is_file).
    """
    if is_file:
        return tokenize_source(source, lambda s: s + " ", is_file=True)
    else:
        return tokenize_source(source, lambda s: s, is_file=False)


def tokenize_to_words(source: Any, is_file: bool = False) -> Iterator[str]:
    """
    Tokenizes source into words (sequences of letters and apostrophes) using the module's pre-compiled regex.
    """
    return tokenize_source(source, lambda s: _WORD_TOKEN_RE.findall(s), is_file=is_file)


def get_entropy_stats(stream: Any, model_order: int = 2) -> Tuple[Dict[Any, Counter], Counter]:
    """
    Computes markov_model entropy stats of text

    Args:
        stream: Iterable of tokens (e.g. characters) to model.
        model_order: Length of the prefix (n-1) used by the Markov model.

    Returns:
        conditional_stats is a dictionary mapping (n−1)-character prefixes to a Counter; that Counter maps each possible nth character to the number of times this character followed the (n−1)-character prefix.
        stats is a Counter that matches each key in model to its total number of occurrences
    """
    conditional_stats: Dict[Any, Counter] = defaultdict(Counter)
    stats: Counter = Counter()
    circular_buffer: Any = deque(maxlen=model_order)

    for token in stream:
        prefix = tuple(circular_buffer)
        circular_buffer.append(token)
        if len(prefix) == model_order:
            stats[prefix] += 1
            conditional_stats[prefix][token] += 1

    return conditional_stats, stats


def entropy(stats: Counter, normalization_factor: float = 1.0) -> float:
    """
    Computes Shannon entropy (in bits) of the counts in stats, normalizing each count by normalization_factor before treating it as a probability.
    Entries that are zero (or negative) contribute nothing, as ``0 * log(0)`` is 0 by convention.
    """
    # abs(), not a bare negation: a single-symbol distribution has p == 1.0 and log2(1) == 0.0, so
    # the negation produced -0.0 for a quantity documented as non-negative (it serializes as the
    # literal "-0.0" in JSON/CSV and fails naive repr/string comparisons downstream).
    # Zero counts (a Counter can hold explicit zeros) are skipped: log2(0) raises a math domain error.
    return abs(sum(proba / normalization_factor * math.log2(proba / normalization_factor) for proba in stats.values() if proba > 0))


def entropy_rate(conditional_stats: Dict[Any, Counter], stats: Counter) -> float:
    """
    Computes the conditional (Markov) entropy rate: the prefix-count-weighted average of entropy(conditional_stats[prefix]) over all prefixes in stats.
    """
    return float(sum(stats[prefix] * entropy(conditional_stats[prefix], stats[prefix]) for prefix in stats) / sum(stats.values()))  # float(): stats is unannotated, so the division is Any


def compute_entropy_stats(text: str, order: int = 0) -> tuple:
    """
    Tokenizes text into characters and computes an order-th order Markov model's raw entropy and entropy rate.

    Args:
        text: Input text to analyse.
        order: Markov model order (length of the conditioning prefix). With order 0 there is no prefix, and the raw entropy
            is that of the characters themselves, the same number as the rate.

    Returns:
        (sample_raw_entropy, sample_entropy_rate), or (None, None) if no stats could be gathered.
    """
    conditional_stats, stats = get_entropy_stats(tokenize_to_chars(text), order)
    if len(stats) == 0:
        return None, None
    sample_entropy_rate = entropy_rate(conditional_stats, stats)
    if order == 0:
        # The entropy of the prefixes is 0.0 for every text when the only prefix is the empty one.
        return sample_entropy_rate, sample_entropy_rate
    # Normalize by the TOTAL observation count, not the number of distinct prefixes: len(stats)
    # makes each "probability" larger than 1, so the log2 term flips sign and the function
    # returned a large negative value for what is by definition a non-negative quantity.
    sample_raw_entropy = entropy(stats, sum(stats.values()))
    return sample_raw_entropy, sample_entropy_rate


def naive_entropy_rate(a: str) -> float:
    """
    Computes zeroth-order (character-frequency-based) Shannon entropy of the string a, ignoring any sequential/conditional structure.

    Returns 0.0 for an empty string ("entropy of nothing" is undefined; 0.0 is the deliberate,
    documented sentinel rather than the -0.0 numpy's empty-array division would otherwise produce
    silently).
    """
    if not a:
        return 0.0
    _, cnt = np.unique(np.array(list(a)), return_counts=True)
    # print(_)  # unique chars themselves, unused: only their counts matter for entropy
    # print(cnt)
    p = cnt / np.sum(cnt)

    # abs() for the same -0.0 reason as `entropy` above -- this function's own docstring says
    # avoiding -0.0 is the point of its empty-string branch.
    return abs(float(np.sum(p * np.log2(p))))

def stringify_dict(the_dict:dict,sep:str=",")->str:
    """
    Renders a dict as a "key=value" string, joining entries with sep.
    """
    return sep.join([f"{key}={value}" for key, value in the_dict.items()])
