"""The names that a subpackage promises to hand on are the names that it lists."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("package", ["core", "data", "database", "dev", "llm", "system", "text"])
def test_every_name_handed_on_is_listed(package: str) -> None:
    """``from pyutilz.llm import *`` left out seven names of the speech client that ``from pyutilz.llm import OpenRouterSpeech`` finds."""
    module = importlib.import_module(f"pyutilz.{package}")

    assert module._REEXPORTS, "nothing to compare"
    assert sorted(set(module._REEXPORTS) - set(module.__all__)) == []
