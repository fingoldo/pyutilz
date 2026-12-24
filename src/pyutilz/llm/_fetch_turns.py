"""Who asks a server for a listing, and when: one thread at a time for each address, and nobody right after a failure.

Every call needs the listings of OpenRouter, so one that is missing or old is wanted by many threads at once. Without a rule each of them sends the same
request, and during an outage every call waits for a timeout of its own.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from typing import Iterator, NamedTuple

#: An address is left alone for this long after a request that failed, and twice as long after each further one in a row, up to the longest pause. A server that
#: was away for a moment is asked again soon, because limits and prices are unknown until then, and one that a firewall never lets through costs a request per hour.
FIRST_PAUSE_SECONDS = 5.0
LONGEST_PAUSE_SECONDS = 3600.0
#: How many addresses are remembered. The one that failed first goes when another one comes.
_MOST_ADDRESSES = 1024


class _Failure(NamedTuple):
    """What is known of the failed requests to one address."""

    until: float  # when the address may be asked again, by time.monotonic()
    pause: float  # the seconds that led to it


_turn_over = threading.Condition()
#: The addresses that a thread is asking at this moment.
_being_asked: set[str] = set()
#: The addresses whose last request failed.
_failures: dict[str, _Failure] = {}


@contextlib.contextmanager
def fetch_turn(address: str, *, wait: bool, force: bool = False) -> Iterator[bool]:
    """Whether the caller is to ask ``address`` now, for as long as the ``with`` block runs.

    It is not soon after a failure, nor while another thread is asking. Look into the cache once more before the request, because after a wait the other
    thread may have filled it. A request that fails has to be reported with :func:`note_failure`; without that the address counts as one that answers.

    Args:
        address: what is to be asked.
        wait: wait for the thread that is asking already. A caller that has an old answer goes on with that one instead.
        force: a new answer is wanted in any case, so an earlier failure does not count.
    """
    if not _take_turn(address, wait, force):
        yield False
        return
    before = _failures.get(address)
    try:
        yield True
    finally:
        with _turn_over:
            if _failures.get(address) is before:
                _failures.pop(address, None)
            _being_asked.discard(address)
            _turn_over.notify_all()


def _take_turn(address: str, wait: bool, force: bool) -> bool:
    """Take the turn for ``address`` and return True, or return False when it is not to be had."""
    with _turn_over:
        while True:
            failure = _failures.get(address)
            if failure is not None and not force and time.monotonic() < failure.until:
                return False
            if address not in _being_asked:
                _being_asked.add(address)
                return True
            if not wait:
                return False
            _turn_over.wait()


def note_failure(address: str) -> float:
    """Remember that the request to ``address`` has failed, and return the seconds for which nobody will repeat it."""
    with _turn_over:
        earlier = _failures.pop(address, None)
        pause = FIRST_PAUSE_SECONDS if earlier is None else min(2 * earlier.pause, LONGEST_PAUSE_SECONDS)
        while len(_failures) >= _MOST_ADDRESSES:
            _failures.pop(next(iter(_failures)))
        _failures[address] = _Failure(time.monotonic() + pause, pause)
    return pause


def forget_failures() -> None:
    """Let every address be asked again at once."""
    with _turn_over:
        _failures.clear()


def _start_anew_in_child() -> None:
    """After a fork: the threads that were asking exist in the parent only, so nobody would ever end their turns or let go of the lock."""
    global _turn_over
    _turn_over = threading.Condition()
    _being_asked.clear()


_register_at_fork = getattr(os, "register_at_fork", None)  # Windows has no fork
if _register_at_fork is not None:
    _register_at_fork(after_in_child=_start_anew_in_child)
