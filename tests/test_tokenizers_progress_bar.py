"""A failed query leaves no progress bar open."""

from __future__ import annotations

import sys
import types

from pyutilz.text.tokenizers import AdvancedTokenizer


def test_no_progress_bar_is_opened_for_a_query_that_failed(monkeypatch):
    opened: list = []
    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm = lambda **kwargs: opened.append(kwargs)
    database = types.ModuleType("pyutilz.database")
    database.db = types.SimpleNamespace(safe_execute=lambda *args, **kwargs: ["error"])
    extras = types.ModuleType("psycopg2.extras")
    extras.NamedTupleCursor = object
    psycopg2 = types.ModuleType("psycopg2")
    psycopg2.extras = extras
    for name, module in (("tqdm", tqdm), ("pyutilz.database", database), ("psycopg2", psycopg2), ("psycopg2.extras", extras)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "tqdm.notebook", None)

    AdvancedTokenizer.tokenize_db_reviews(object.__new__(AdvancedTokenizer), "select 1", {})

    assert not opened
