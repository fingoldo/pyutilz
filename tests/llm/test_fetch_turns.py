"""Who asks a server for a listing when many want it at the same time, and when after a failure."""

from __future__ import annotations

import threading
from typing import Any, Callable

import pytest

from pyutilz.llm import _fetch_turns
from pyutilz.llm._fetch_turns import fetch_turn, forget_failures, note_failure

ADDRESS = "https://llm.example/models"


class _Clock:
    """The time by which a pause is measured. It moves only when a test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr("time.monotonic", clock)
    return clock


def _may_ask(address: str = ADDRESS, *, force: bool = False) -> bool:
    """Whether somebody who comes now is to ask, as one who finds no other in it."""
    with fetch_turn(address, wait=False, force=force) as mine:
        return mine


def _told(call: Callable[[], Any]) -> list[Any]:
    """What ``call`` returns, in a list; an empty one when it does not return at all, because a test that waited with it would hang."""
    answers: list[Any] = []
    thread = threading.Thread(target=lambda: answers.append(call()), daemon=True)
    thread.start()
    thread.join(10)
    return answers


def _fail(address: str = ADDRESS) -> float:
    """Take the turn and report that the request has failed. The pause that follows."""
    with fetch_turn(address, wait=False) as mine:
        assert mine
        return note_failure(address)


class TestManyAtOnce:
    def test_one_asks_and_the_others_get_what_it_found(self):
        asked, found, seen = [], [], []
        together = threading.Barrier(8)

        def want() -> None:
            together.wait(10)
            with fetch_turn(ADDRESS, wait=True) as mine:
                if mine and not found:
                    asked.append(threading.get_ident())
                    threading.Event().wait(0.05)  # as long as the request takes
                    found.append("listing")
            seen.append(list(found))

        threads = [threading.Thread(target=want) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert len(asked) == 1 and seen == [["listing"]] * 8

    def test_who_has_an_old_answer_goes_on_with_it(self):
        with fetch_turn(ADDRESS, wait=False) as mine:
            assert mine
            assert _told(_may_ask) == [False]
            assert _told(lambda: _may_ask("https://llm.example/another")) == [True], "another address has nothing to do with it"
        assert _may_ask()

    def test_a_request_that_raises_leaves_the_turn_to_the_next(self):
        with pytest.raises(KeyboardInterrupt), fetch_turn(ADDRESS, wait=True):
            raise KeyboardInterrupt
        assert _may_ask()

    def test_those_who_waited_do_not_repeat_a_request_that_failed(self):
        asked = []

        def want() -> None:
            with fetch_turn(ADDRESS, wait=True) as mine:
                if mine:
                    asked.append(1)
                    threading.Event().wait(0.05)
                    note_failure(ADDRESS)

        threads = [threading.Thread(target=want) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert asked == [1]


class TestAfterAFailure:
    def test_the_pause_grows_with_every_failure_in_a_row(self, clock):
        """A server that was away for a moment is asked again after five seconds, one that never answers costs a request per hour."""
        pauses = []
        for _ in range(12):
            pauses.append(_fail())
            clock.now += pauses[-1] - 1
            assert not _may_ask()
            clock.now += 1
        assert pauses == [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 3600.0, 3600.0]

    def test_an_answer_ends_the_row(self, clock):
        clock.now += _fail()
        clock.now += _fail()
        assert _may_ask()  # and nothing is reported, so there was an answer
        assert _fail() == 5.0

    def test_other_addresses_are_not_concerned(self, clock):
        _fail()
        assert _may_ask("https://llm.example/another")

    def test_who_wants_a_new_answer_in_any_case_may_ask_at_once(self, clock):
        _fail()
        assert not _may_ask()
        with fetch_turn(ADDRESS, wait=True, force=True) as mine:
            assert mine
            assert note_failure(ADDRESS) == 10.0

    def test_all_failures_can_be_forgotten(self, clock):
        _fail()
        forget_failures()
        assert _may_ask()

    def test_only_so_many_are_remembered(self, clock, monkeypatch):
        """The endpoints of every model have an address of their own."""
        monkeypatch.setattr(_fetch_turns, "_MOST_ADDRESSES", 3)
        addresses = [f"{ADDRESS}/{number}" for number in range(5)]
        for address in addresses:
            _fail(address)
        assert [_may_ask(address) for address in addresses] == [True, True, False, False, False]


def test_a_child_process_does_not_wait_for_the_threads_of_its_parent(monkeypatch):
    """After a fork nobody is left who could end their turns, or let go of the lock that one of them held."""
    monkeypatch.setattr(_fetch_turns, "_being_asked", {ADDRESS})
    monkeypatch.setattr(_fetch_turns, "_turn_over", held := threading.Condition())
    held.acquire()

    def in_the_child() -> bool:
        _fetch_turns._start_anew_in_child()
        with fetch_turn(ADDRESS, wait=True) as mine:
            return mine

    assert _told(in_the_child) == [True]
