"""Precondition of the tests that need the English model of spaCy."""

from __future__ import annotations

import pytest


def require_spacy_model(name: str = "en_core_web_sm") -> None:
    """Skip the test when spaCy or this model of it is not installed; pip does not bring the models, they are a download of their own.

    ``is_package`` only looks whether the model is there. Loading it here and skipping on an error would report a model that does not load as missing.
    """
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package(name):
        pytest.skip(f"spaCy model {name!r} is not downloaded on this host")
