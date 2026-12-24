"""A single-flight fetch reaches every caller that waits for it, and a hand-edited configuration file is read as it was meant."""

from __future__ import annotations

import asyncio

import pytest

from pyutilz.system.config import TomlLiveConfig
from pyutilz.system.single_flight_cache import SingleFlightCache
from pyutilz.web.cached_client import CachedHttpClient, _Answer


async def _let_others_run() -> None:
    """Give every task that is ready a few turns of the loop; none of them waits for time."""
    for _ in range(10):
        await asyncio.sleep(0)


class _Refusing(dict):
    def __setitem__(self, key, value):
        raise ValueError("value too large")


async def _shared(flight, store, interrupt=None):
    """One fetching and one waiting caller of one key; ``interrupt`` runs while the first fetch is in flight."""
    calls: list = []
    started, release = asyncio.Event(), asyncio.Event()

    async def fetch():
        calls.append(1)
        started.set()
        await release.wait()
        return len(calls)

    first = asyncio.ensure_future(flight.get_or_fetch(store, "k", fetch, default=-1))
    await started.wait()
    second = asyncio.ensure_future(flight.get_or_fetch(store, "k", fetch, default=-1))
    await _let_others_run()
    if interrupt:
        interrupt(flight, first)
        await _let_others_run()
    release.set()
    results = await asyncio.gather(first, second, return_exceptions=True)
    return results, len(calls)


def test_a_value_that_the_store_refuses_reaches_both_callers():
    assert asyncio.run(_shared(SingleFlightCache(), _Refusing())) == ([1, 1], 1)


def test_a_cancelled_fetch_is_taken_over_by_a_waiter():
    results, calls = asyncio.run(_shared(SingleFlightCache(), {}, lambda _flight, first: first.cancel()))
    assert isinstance(results[0], asyncio.CancelledError)
    assert (results[1], calls) == (2, 2)


def test_a_waiter_fetches_again_after_clear():
    results, calls = asyncio.run(_shared(SingleFlightCache(), {}, lambda flight, _first: flight.clear()))
    assert calls == 2
    assert results[1] == 2


def test_a_second_event_loop_may_use_the_instance():
    flight: SingleFlightCache = SingleFlightCache()
    store: dict = {}
    for _ in range(2):
        store.clear()
        assert asyncio.run(_shared(flight, store)) == ([1, 1], 1)


def _config(tmp_path, text: str, encoding: str = "utf-8") -> TomlLiveConfig:
    path = tmp_path / "c.toml"
    path.write_text(text, encoding=encoding)
    return TomlLiveConfig(path)


@pytest.mark.parametrize("word, meant", [('"false"', False), ('"True"', True), ('"off"', False), ('"perhaps"', None), ("false", False)])
def test_a_flag_written_as_a_string(tmp_path, word, meant):
    assert _config(tmp_path, f"[s]\nflag = {word}\n").get("s", "flag", type_=bool) is meant


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_a_number_that_is_no_integer_gives_the_fallback(tmp_path, value):
    assert _config(tmp_path, f"[s]\nx = {value}\n").get("s", "x", default=7) == 7


@pytest.mark.parametrize("text", ["limits = 5\n", "[[limits]]\na = 1\n"])
def test_a_section_that_is_no_table(tmp_path, text):
    config = _config(tmp_path, text)
    assert config.get("limits", "a", default=3) == 3
    assert config.get_section("limits") == {}


def test_a_byte_order_mark_changes_nothing(tmp_path):
    assert _config(tmp_path, "[s]\nx = 1\n", encoding="utf-8-sig").get("s", "x") == 1


@pytest.mark.parametrize("charset", [None, "utf-8"])
def test_a_document_that_begins_with_a_byte_order_mark_is_json(tmp_path, monkeypatch, charset):
    client = CachedHttpClient(tmp_path)
    answer = _Answer(body=b'\xef\xbb\xbf{"a": 1}', charset=charset, final=True)
    monkeypatch.setattr(client, "_fetch", lambda *args, **kwargs: answer)
    assert client.get_json("https://example.invalid/x", "t") == {"a": 1}
