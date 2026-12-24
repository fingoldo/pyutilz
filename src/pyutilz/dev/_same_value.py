"""Equality of two values as somebody who looks at them sees it, which is not always what ``==`` says."""

from __future__ import annotations

import logging
from typing import Any, Mapping

logger = logging.getLogger(__name__)


def same_value(a: Any, b: Any) -> bool:
    """Whether two values are the same: NaN is, a truth value and a number are not (``1 == True`` in Python), and that holds inside lists, tuples and dicts.

    Never raises: numpy arrays are compared by their elements, and what cannot be compared at all is the same only when it is the same object.
    """
    a, b = _plain(a), _plain(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return isinstance(a, list) == isinstance(b, list) and len(a) == len(b) and all(map(same_value, a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return len(a) == len(b) and all(key in b and same_value(value, b[key]) for key, value in a.items())
    try:
        return bool(a == b) or bool(a != a and b != b)
    except Exception as exc:
        logger.debug("two values of type %s cannot be compared, identity is used instead: %s: %s", type(a).__name__, type(exc).__name__, exc)
        return a is b


def _plain(value: Any) -> Any:
    """The Python value of a numpy scalar and the nested list of an array; anything else as it is."""
    return value.tolist() if type(value).__module__ == "numpy" and hasattr(value, "tolist") else value
