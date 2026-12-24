"""Quietening a log line that repeats: at most once per interval, once per process, or the first few times.

Belongs to core because the runtime packages need it; ``pyutilz.dev.logginglib`` offers the same names to callers.
"""

import logging
import threading
import time
from typing import Dict, Optional

# --- per-key log throttling ---------------------------------------------------------------------
#
# A hot loop that logs on every iteration turns a symptom into a second incident: the disk fills,
# the aggregator drops messages, and the one line that mattered is somewhere in fifty thousand
# copies of itself. The usual fix -- a timestamp dict beside the call site -- gets hand-rolled once
# per site, and each copy has its own lock bug.
#
# Lifted from the Upwork scrapers, where three sites had grown their own. The key is chosen by the
# caller so that independent sites never share a window: two different errors throttled together
# means the second one is invisible whenever the first is firing.
#
# `py_ci_shared.code_audit`'s `unthrottled_hot_loop_log` check looks for the call sites this exists
# to serve.

#: ``min_interval`` for a message that should appear once per process: ``log_throttle(key, ONCE)``.
ONCE = float("inf")

_log_throttle_lock = threading.Lock()
_log_throttle_last: Dict[str, float] = {}


def log_throttle(key: str, min_interval: float = 60.0) -> bool:
    """Return True at most once per ``min_interval`` seconds for a given ``key``.

    Intended as a guard on a log call inside a hot loop::

        if log_throttle(f"scan:gql_error:{label}"):
            log.warning("GQL error for %s: %s", cid, msg)
        else:
            log.debug("GQL error for %s: %s", cid, msg)

    The ``else`` branch matters: throttling should quieten a stream, not destroy it, and a debug
    line keeps the full history available to anyone who turns the level up.

    Take keys from a small set, such as a call site and the kind of failure: a key is remembered for the life of the process, since forgetting one
    would let a ``ONCE`` message appear again. A key made from an id or from user input adds an entry for every value.

    Monotonic rather than wall-clock, so a clock step cannot open the window early or hold it shut.
    Thread-safe; the whole check-and-stamp happens under one lock, because doing it in two steps is
    how a "once a minute" guard fires N times a minute under load.
    """
    with _log_throttle_lock:
        now = time.monotonic()
        # Absence, not 0.0, marks "never logged": time.monotonic() is time since boot on some
        # platforms, so on a freshly started machine `now - 0.0` is smaller than any sensible
        # interval and the FIRST call would be throttled - silently, and only there.
        last = _log_throttle_last.get(key)
        if last is None or now - last >= min_interval:
            _log_throttle_last[key] = now
            return True
        return False


_log_throttle_counts: Dict[str, int] = {}


def log_throttled(logger: logging.Logger, key: str, level: int, msg: str, *args: object, max_count: int = 5, exc_info: bool = False) -> None:
    """Log at most ``max_count`` times per distinct ``key``, then stay silent for that key (the last allowed line is followed by a suppression notice).

    The count-based sibling of :func:`log_throttle`, for a per-iteration ``logger.warning(...)`` in a hot loop whose first few occurrences carry the
    signal and whose rest is spam. ``key`` names the call site (and the failure shape), not the per-iteration payload: the count of a key is kept for
    the life of the process. Distinct keys count independently and share the lock and the reset of :func:`log_throttle`. ``exc_info=True`` keeps the
    traceback on the surfaced occurrences.
    """
    with _log_throttle_lock:
        n = _log_throttle_counts.get(key, 0)
        _log_throttle_counts[key] = n + 1
    if n < max_count:
        logger.log(level, msg, *args, exc_info=exc_info)
        if n == max_count - 1:
            logger.log(level, "%s: further occurrences suppressed (throttled)", key)


def log_throttle_count(key: str) -> int:
    """How many times :func:`log_throttled` has been called for ``key`` since the last reset (including the suppressed calls)."""
    with _log_throttle_lock:
        return _log_throttle_counts.get(key, 0)


def reset_log_throttles(key: Optional[str] = None) -> None:
    """Forget the throttle windows and counts of ``key``, or of every key when it is None. For tests, which must not inherit each other's state."""
    with _log_throttle_lock:
        if key is None:
            _log_throttle_last.clear()
            _log_throttle_counts.clear()
        else:
            _log_throttle_last.pop(key, None)
            _log_throttle_counts.pop(key, None)
