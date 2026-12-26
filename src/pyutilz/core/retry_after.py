"""One reader for the ``Retry-After`` header of a reply that says "not now".

The value comes from the other side, so nothing about it is taken for granted: text that is neither a number nor a date, a negative number and ``nan``
count as no header at all, and with ``max_seconds`` a broken or hostile server cannot park the caller for days. Standard library only, so that every
subpackage can import it.
"""

from __future__ import annotations

import datetime as dt
import email.utils
import math
import time
from typing import Optional

__all__ = ["retry_after_seconds"]


def retry_after_seconds(raw: object, *, max_seconds: Optional[float] = None, accept_http_date: bool = False, now: Optional[float] = None) -> Optional[float]:
    """Seconds that a ``Retry-After`` value asks to wait, or None when it is absent or of no use. The result is finite and never negative.

    Args:
        raw: the header value; None means that the reply had no such header.
        max_seconds: a longer wait is cut to this, an endless one (``inf``) too.
        accept_http_date: also read the form with a date, ``Wed, 21 Oct 2026 07:28:00 GMT``. Off by default, because the wait is then as long as the
            two clocks differ. A date that has passed gives 0.
        now: the current time as a Unix timestamp; by default the system clock.

    Returns:
        The seconds, or None.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    try:
        seconds = float(text)
    except ValueError:
        seconds = _seconds_until(text, now) if accept_http_date else math.nan
    if math.isnan(seconds) or seconds < 0:
        return None
    if max_seconds is not None:
        return min(seconds, max_seconds)
    return seconds if math.isfinite(seconds) else None


def _seconds_until(date: str, now: Optional[float]) -> float:
    """Seconds from ``now`` to an HTTP date, 0 when it has passed, ``nan`` when it cannot be read."""
    try:
        when = email.utils.parsedate_to_datetime(date)
        if when.tzinfo is None:  # "-0000" is parsed as naive; it means UTC, not the local time that timestamp() would assume
            when = when.replace(tzinfo=dt.timezone.utc)
        return max(0.0, when.timestamp() - (time.time() if now is None else now))
    except (TypeError, ValueError, OverflowError, OSError):  # best-effort: the caller falls back to its own pause
        return math.nan
