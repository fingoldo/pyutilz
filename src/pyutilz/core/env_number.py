"""Numbers that arrive as text: environment variables, headers, fields of a JSON reply.

``float("nan")`` and ``float("inf")`` raise nothing, and every comparison with ``nan`` is false, so a limit that is read with ``float()`` alone can switch
itself off without a word. And a typo in a variable that is read while a module is imported must not take the whole import down. The readers here warn and
return the default instead.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Optional

__all__ = ["env_int", "env_number", "finite_float"]

logger = logging.getLogger(__name__)


def finite_float(value: object) -> Optional[float]:
    """``value`` as a float, or None when it is not a finite number: other text, None, a bool, ``nan``, ``inf``, or too large for a float."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]  # anything may come in; what float() refuses is the answer None
    except (TypeError, ValueError, OverflowError):  # best-effort: "not a number" is the answer here; the callers warn
        return None
    return number if math.isfinite(number) else None


def env_number(name: str, default: float, *, minimum: float = 0.0) -> float:
    """The number in environment variable ``name``.

    Args:
        name: the variable.
        default: the answer when the variable is unset or empty, and, with a warning, when it holds no finite number or one below ``minimum``.
        minimum: the smallest number that makes sense.

    Returns:
        The number, or ``default``.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = finite_float(raw)
    if value is None:
        logger.warning("%s=%r is not a number; falling back to %s.", name, raw, default)
        return default
    if value < minimum:
        logger.warning("%s=%s is below %s; falling back to %s.", name, raw, minimum, default)
        return default
    return value


def env_int(name: str, default: int, *, minimum: int = 0) -> int:
    """The whole number in environment variable ``name``; the rules of :func:`env_number`, and a number with a fraction is refused too."""
    value = env_number(name, default, minimum=minimum)
    if value != int(value):
        logger.warning("%s=%s is not a whole number; falling back to %s.", name, value, default)
        return default
    return int(value)
