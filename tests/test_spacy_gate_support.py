"""The spaCy test gate skips under the numpy versions spaCy 3.8's tokenizer cannot load a model with, and passes the module through below them."""

from __future__ import annotations

import numpy
import pytest

from tests.spacy_gate_support import importorskip_working_spacy


@pytest.mark.parametrize("version", ["2.4.0", "2.5.1", "3.0.0"])
def test_a_numpy_the_tokenizer_cannot_load_a_model_under_is_a_skip(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    pytest.importorskip("spacy")
    monkeypatch.setattr(numpy, "__version__", version)
    with pytest.raises(pytest.skip.Exception, match=r"needs numpy < 2\.4"):
        importorskip_working_spacy()


def test_a_numpy_below_the_breaking_one_returns_spacy(monkeypatch: pytest.MonkeyPatch) -> None:
    spacy = pytest.importorskip("spacy")
    monkeypatch.setattr(numpy, "__version__", "2.3.5")
    assert importorskip_working_spacy() is spacy
