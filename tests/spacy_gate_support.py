"""Skip a test that needs a working spaCy model where the installed numpy makes spaCy's tokenizer raise ``OverflowError`` on load."""

from __future__ import annotations

from types import ModuleType

import pytest

#: spaCy 3.8's tokenizer raises OverflowError while loading ``en_core_web_sm`` under numpy 2.4 and later; ``requirements-dev.txt`` holds numpy below that for the legs that run these tests.
_NUMPY_BREAKING_SPACY = (2, 4)


def importorskip_working_spacy() -> ModuleType:
    """``spacy``, or a skip when it is missing or the installed numpy is one its tokenizer cannot load a model under."""
    spacy = pytest.importorskip("spacy")
    import numpy

    major_minor = tuple(int(part) for part in numpy.__version__.split(".")[:2])
    if major_minor >= _NUMPY_BREAKING_SPACY:
        pytest.skip(f"spaCy 3.8's tokenizer raises OverflowError while loading a model under numpy {numpy.__version__} (needs numpy < 2.4)")
    return spacy
