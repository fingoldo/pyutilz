"""Functions that have a second implementation, or a library as their reference, compared on input that tells the two apart.

The other tests of these pairs use friendly input (plain letters, normal samples, small numbers), on which both sides agree by construction.
"""

from __future__ import annotations

import datetime as dt
import random
import uuid

import numpy as np
import pytest

from pyutilz.core import jsonlib

stats = pytest.importorskip("scipy.stats")

_RNG = np.random.default_rng(0)
_SAMPLES = {
    "two values": np.repeat([0.0, 1.0], [501, 499]),  # not the even split: scipy replaces a skewness of exactly zero by one
    "two peaks": np.concatenate([_RNG.normal(-5, 1, 500), _RNG.normal(5, 1, 500)]),
    "arcsine": _RNG.beta(0.5, 0.5, 1000),
    "one far value": np.append(_RNG.normal(0, 1, 999), 1e6),
    "large offset": _RNG.normal(1e9, 1, 1000),
}


def _centred(data: np.ndarray) -> np.ndarray:
    """The sample moved next to zero, without rounding: scipy rounds the mean of values around 1e9 and is off in the sixth digit, in another way on every processor."""
    offset = float(np.round(data[0])) if abs(data[0]) > 1e6 else 0.0
    return data - offset


@pytest.mark.parametrize("sample", sorted(_SAMPLES))
def test_dagostino_k2_agrees_with_scipy(sample):
    from pyutilz.stats.normality import dagostino_k2

    data = _SAMPLES[sample]
    expected = stats.normaltest(_centred(data))
    found = dagostino_k2(data)
    assert found[0] == pytest.approx(expected.statistic, rel=1e-6)
    assert found[1] == pytest.approx(expected.pvalue, abs=1e-9)


@pytest.mark.parametrize("sample", sorted(_SAMPLES))
def test_anderson_darling_statistic_agrees_with_scipy(sample):
    from pyutilz.stats.normality import anderson_darling_normal

    data = _SAMPLES[sample]
    n = len(data)
    plain = stats.anderson(_centred(data), dist="norm").statistic
    assert anderson_darling_normal(data)[0] == pytest.approx(plain * (1 + 0.75 / n + 2.25 / n**2), rel=1e-6)


_JSON_VALUES = [2**63, -(2**63) - 1, 2**64 + 1, {"a": 10**30}, {10: 1, 9: 2}, dt.date(2026, 1, 2), uuid.UUID(int=1), float("nan"), [1e308, -0.0], "\U0001f600"]


@pytest.mark.parametrize("value", _JSON_VALUES, ids=repr)
def test_json_text_does_not_depend_on_the_backend(value):
    # non_str_keys is what orjson needs for number keys; the other backends take them without it.
    written = jsonlib.dumps(value, default=str, sort_keys=True, non_str_keys=True)
    assert written.replace("e+", "e") == jsonlib._stdlib_dumps(value, str, True, False).replace("e+", "e")  # two spellings of one exponent


_ALPHABETS = {
    "thai": "กขคงจฉชซญดตถทธนบปผพฟมยรลวสหอ่้๊๋ัิีึืุู",
    "devanagari": "कखगघचछजझटठडढणतथदधनपफबभमयरलवशसह्ािीुूेैोौं",
    "emoji": "\U0001f600\U0001f601\U0001f602\U0001f603\U0001f604\U0001f468\u200d\U0001f469",
    "loose accents": "aeiou\u0301\u0300\u0308\u0302",
    "cyrillic with breve": "абвгийе\u0306\u0308",
}


@pytest.mark.parametrize("alphabet", sorted(_ALPHABETS))
def test_word_similarity_of_numba_and_python_agree(alphabet):
    pytest.importorskip("jellyfish")
    from pyutilz.text.similarity import sentences_similarity, sentences_similarity_numba

    letters = _ALPHABETS[alphabet]
    pick = random.Random(0)
    differing = []
    for _ in range(40):
        a, b = ([" ".join("".join(pick.choice(letters) for _ in range(pick.randint(2, 7))) for _ in range(2))] for _ in range(2))
        first, second = a[0], b[0]
        plain, compiled = sentences_similarity(first, second), sentences_similarity_numba(first, second)
        if plain != pytest.approx(compiled, abs=1e-9):
            differing.append((first, second, plain, compiled))
    assert not differing, differing[:3]
