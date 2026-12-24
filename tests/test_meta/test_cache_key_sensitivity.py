"""Every input that changes an answer changes the key under which the answer is stored.

The hash functions take one value of any type, so they get a table of pairs per type; the functions with named inputs go through the shared gate, which also
fails on a parameter that nobody has declared. The route key of the providers has its own test (tests/llm/test_route_fingerprint.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("py_ci_shared.cache_key_sensitivity")

from py_ci_shared.cache_key_sensitivity import assert_key_sensitive

from pyutilz.core.disk_cache import compose_key, hash_array_summary, hash_object
from pyutilz.llm.openrouter_batch import BatchRequest, request_hash
from pyutilz.web.cached_client import CachedHttpClient


def _changed_row(values: Any) -> Any:
    out = values.copy()
    out[500] += 1
    return out


def _array_pairs() -> dict[str, tuple[Any, Any]]:
    plain = np.arange(1000.0)
    long_objects = np.empty(2, dtype=object)
    long_objects[0], long_objects[1] = np.arange(2000), np.arange(3)
    other_objects = long_objects.copy()
    other_objects[0] = _changed_row(long_objects[0])
    record = np.zeros(3, dtype=[("price", "f8")])
    renamed = np.zeros(3, dtype=[("volume", "f8")])
    return {
        "one value": (plain, _changed_row(plain)),
        "shape": (plain, plain.reshape(10, 100)),
        "dtype": (plain, plain.astype(np.float32)),
        "large arrays inside an object array": (long_objects, other_objects),
        "field names": (record, renamed),
        "mask": (np.ma.array([1, 2, 3], mask=[0, 1, 0]), np.ma.array([1, 2, 3], mask=[0, 0, 1])),
    }


def _table_pairs() -> dict[str, tuple[Any, Any]]:
    values = np.arange(1000)
    pairs: dict[str, tuple[Any, Any]] = {}
    try:
        import pandas as pd
    except ImportError:
        pass
    else:
        frame = pd.DataFrame({"a": values})
        pairs["pandas row"] = (frame, pd.DataFrame({"a": _changed_row(values)}))
        pairs["pandas index"] = (frame["a"], frame["a"].set_axis(values + 1))
        pairs["pandas name"] = (frame["a"], frame["a"].rename("b"))
    try:
        import polars as pl
    except ImportError:
        pass
    else:
        pairs["polars row"] = (pl.DataFrame({"a": values}), pl.DataFrame({"a": _changed_row(values)}))
        pairs["polars name"] = (pl.Series("a", values), pl.Series("b", values))
    return pairs


PAIRS = {**_array_pairs(), **_table_pairs()}


@pytest.mark.parametrize("key_fn", [hash_object, hash_array_summary, compose_key], ids=lambda fn: str(fn.__name__))
@pytest.mark.parametrize("case", sorted(PAIRS))
def test_data_that_differs_has_another_key(key_fn: Any, case: str) -> None:
    first, second = PAIRS[case]

    assert key_fn(first) == key_fn(first)
    assert key_fn(first) != key_fn(second)


def test_every_input_of_a_batch_is_in_its_hash() -> None:
    def requests(text: str) -> list[BatchRequest]:
        return [BatchRequest("a", {"messages": [{"role": "user", "content": text}]})]

    assert_key_sensitive(
        request_hash,
        base={"model": "m", "requests": requests("one"), "endpoint": "/api/v1/chat/completions", "provider_only": None},
        sensitive={"model": "other", "requests": requests("two"), "endpoint": "/api/v1/embeddings", "provider_only": ["x"]},
    )


def test_every_input_of_a_cached_page_is_in_its_path(tmp_path: Path) -> None:
    client = CachedHttpClient(tmp_path)

    def cache_path(url: str, tag: str, kind: str) -> Path:
        return client._cache_path(url, tag, kind)

    assert_key_sensitive(
        cache_path,
        base={"url": "https://example.com/a", "tag": "one", "kind": "json"},
        sensitive={"url": "https://example.com/b", "tag": "two", "kind": "text"},
    )
