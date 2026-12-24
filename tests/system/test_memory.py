"""Behaviour of ``pyutilz.system.system.memory``: the own-process memory reading is a non-negative number or None and follows a real drop, the Windows
trim is a no-op returning a bool on other platforms, the session-object listing returns a frame ranked by size, and a trace that the caller has started is
theirs. The trim and the listing are exercised only through their return shape."""

from __future__ import annotations

import logging
import sys
import tracemalloc
from types import SimpleNamespace

import pytest

from pyutilz.system.system import memory


def test_the_own_memory_reading_is_non_negative_or_unknown():
    reading = memory.get_own_memory_usage()
    assert reading is None or reading >= 0


def test_the_windows_trim_returns_a_bool():
    assert isinstance(memory.trim_windows_process_memory(), bool)


def test_on_other_platforms_the_trim_reports_no_work():
    if sys.platform.startswith("win"):
        return
    assert memory.trim_windows_process_memory() is False


def test_the_biggest_session_objects_are_a_frame_with_one_row_per_object():
    session = {"small": [1], "big": list(range(10_000)), "text": "x" * 5_000}
    frame = memory.show_biggest_session_objects(session, N=2, min_size_bytes=1)
    assert len(frame) == 2


def test_the_trim_returns_false_without_touching_windows_apis_on_linux(monkeypatch):
    monkeypatch.setattr(memory.platform, "system", lambda: "Linux")
    assert memory.trim_windows_process_memory() is False


@pytest.fixture
def reads(monkeypatch):
    """Let psutil give the next readings, in GB, and return what the function makes of each."""

    def run(*sizes):
        answers = iter(sizes)
        monkeypatch.setattr(memory, "psutil", SimpleNamespace(Process=lambda pid: SimpleNamespace(memory_info=lambda: _reading(next(answers)))))
        return [memory.get_own_memory_usage() for _ in sizes]

    monkeypatch.setattr(memory, "_LAST_OWN_MEMORY_USAGE_GB", 0.0)
    monkeypatch.setattr(memory, "_DROP_NOT_CONFIRMED", False)
    return run


def _reading(size_gb):
    return SimpleNamespace(rss=int(size_gb * 2**30), private=int(size_gb * 2**30))


class TestASuddenDrop:
    """From above 1 GB to below 0.1 GB. psutil has given such a value once by mistake, and a process that frees its data gives them all the time."""

    def test_a_single_low_reading_is_not_believed(self, reads, caplog):
        assert reads(4.0, 0.0625, 4.0) == [4.0, 4.0, 4.0]
        assert [record.levelno for record in caplog.records] == [logging.WARNING]

    def test_the_second_one_is(self, reads, caplog):
        """The old value was returned for ever after, so a process that had given everything back went on "using" 4 GB."""
        assert reads(4.0, 0.0625, 0.0625, 0.0625) == [4.0, 4.0, 0.0625, 0.0625]
        assert len(caplog.records) == 1

    def test_each_drop_needs_a_confirmation_of_its_own(self, reads):
        assert reads(4.0, 0.0625, 4.0, 0.0625, 0.0625) == [4.0, 4.0, 4.0, 4.0, 0.0625]

    def test_a_smaller_one_is_believed_at_once(self, reads, caplog):
        assert reads(4.0, 0.5) == [4.0, 0.5]
        assert caplog.records == []


class TestTheSnapshot:
    @pytest.fixture(autouse=True)
    def _not_tracing(self):
        """Neither before the test nor after it."""
        tracemalloc.stop()
        yield
        tracemalloc.stop()

    def test_a_trace_of_the_caller_goes_on(self):
        """It was stopped, and what had been recorded until then was lost with it."""
        tracemalloc.start()
        held = bytearray(3_000_000)
        snapshot = memory.show_tracemalloc_snapshot(N=1)
        assert tracemalloc.is_tracing()
        assert max(statistic.size for statistic in snapshot.statistics("lineno")) >= len(held)

    def test_without_one_the_snapshot_says_that_it_shows_nothing(self, caplog):
        memory.show_tracemalloc_snapshot(N=1)
        assert not tracemalloc.is_tracing()
        (warning,) = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert warning.startswith("tracemalloc was not running")
