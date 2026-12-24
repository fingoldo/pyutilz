"""Operations on plain Python objects, dicts, sequences and their ordering.

Split out of the historical flat ``pyutilz.core.pythonlib`` module; re-exported from the
package ``__init__`` to preserve the public import surface.
"""

# pylint: disable=unidiomatic-typecheck

import operator
import math
from typing import Callable, Dict, Iterator, List

import numbers
from typing import Any, Iterable, Optional, Sequence, Set, Union
from collections.abc import Mapping as MappingABC
from ._common import logger
from .numerics import is_float, to_float

# ----------------------------------------------------------------------------------------------------------------------------
# Operations on objects
# ----------------------------------------------------------------------------------------------------------------------------


def show_methods(obj: object, uppercased: bool = False) -> List[str]:
    """Lists non-dunder attribute names of `obj`.

    If `uppercased` is True, only names starting with an uppercase letter are kept.
    """
    # Dunder means leading AND trailing double underscore; a substring test also dropped
    # name-mangled attributes and ordinary names spelled with an inner "__".
    return [a for a in dir(obj) if not (a.startswith("__") and a.endswith("__")) and (uppercased is False or a[0].isupper())]


# ----------------------------------------------------------------------------------------------------------------------------
# Operations on dicts
# ----------------------------------------------------------------------------------------------------------------------------


def prefix_dict_elems(obj: dict, prefix: str) -> dict:
    """Keys of dict assumed to be string"""
    return {(prefix + key): value for key, value in obj.items()}


def populate_object_from_dict(obj: object, dct: Dict[str, Any]) -> None:
    """Populates a class/object with properties from a dictionary."""
    for key in dct:
        setattr(obj, key, dct[key])


def flatten_keys_to_dict(obj: object) -> dict:
    """Recursively walks content of the object, bringing all the key-value keys to the top level dict."""
    res = dict()
    if isinstance(obj, list):
        for subobj in obj:
            res.update(flatten_keys_to_dict(subobj))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, dict) or (isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value)):
                res.update(flatten_keys_to_dict(value))
            else:
                res[key] = value
    return res


def flatten_keys_to_set(
    obj: object,
    dict_merge_symbol: str = ":",
    stringify: bool = False,
    verbose: bool = False,
    max_chars: int = 10,
) -> Set[Any]:
    """Recursively walks content of an object, bringing all the key-value keys to the top level set."""
    if isinstance(obj, dict):
        return _flatten_mapping(obj, dict_merge_symbol, stringify, verbose, max_chars)
    res: Set[Any] = set()
    if isinstance(obj, (str, bytes)):  # bytes are one value, not the numbers that make them up
        res.add(obj)
    elif isinstance(obj, numbers.Number):
        if stringify:
            res.add(str(obj))
        else:
            res.add(obj)
    elif isinstance(obj, Iterable):
        for subobj in obj:
            res.update(
                flatten_keys_to_set(
                    subobj,
                    dict_merge_symbol=dict_merge_symbol,
                    stringify=stringify,
                    verbose=verbose,
                    max_chars=max_chars,
                )
            )
    else:
        res.update(_opaque_object_keys(obj, stringify, verbose, max_chars))
    return res


def _flatten_mapping(obj: dict, dict_merge_symbol: str, stringify: bool, verbose: bool, max_chars: int) -> Set[Any]:
    """Keys of a mapping: each key-value pair becomes ``key<symbol>value``, nested containers recurse."""
    res: Set[Any] = set()
    for key, value in obj.items():
        if isinstance(value, (list, tuple, set, frozenset)):
            # an item keeps the name of its list: {"a": ["x"]} and {"b": ["x"]} differ
            for item in value:
                if isinstance(item, (str, bytes, numbers.Number)):
                    res.update(_flatten_mapping({key: item}, dict_merge_symbol, stringify, verbose, max_chars))
                else:
                    res.update(flatten_keys_to_set(item, dict_merge_symbol=dict_merge_symbol, stringify=stringify, verbose=verbose, max_chars=max_chars))
        elif isinstance(value, (dict, Iterable)) and not isinstance(value, (str, bytes)):
            # str/bytes are Iterable, so a string VALUE used to recurse and reach the
            # ``res.add(obj)`` branch below -- dropping its KEY entirely ({"a": "b"} -> {'b'}),
            # which made two configs differing only in key name compare equal.
            res.update(
                flatten_keys_to_set(
                    value,
                    dict_merge_symbol=dict_merge_symbol,
                    stringify=stringify,
                    verbose=verbose,
                    max_chars=max_chars,
                )
            )
        elif dict_merge_symbol:
            res.add(str(key) + dict_merge_symbol + str(value))
        else:
            res.add(str(key))
            res.add(str(value))
    return res


def _opaque_object_keys(obj: object, stringify: bool, verbose: bool, max_chars: int) -> Set[Any]:
    """Keys of an object that is neither a mapping, a string, a number nor iterable: its ``str`` or nothing."""
    res: Set[Any] = set()
    if stringify:
        if verbose:
            tmp_str = str(obj)
            logger.info("Processing object of type %s, size %s as a string.", type(obj), len(tmp_str))
        res.add(str(obj))
    elif verbose:
        tmp_str = str(obj)
        logger.info("Skipping object of type %s, size %s: %s .", type(obj), len(tmp_str), tmp_str[:max_chars])
    return res


def ensure_dict_elem(obj: dict, name: str, value: Any) -> None:
    """
    Make sure certain key exists in the dict
    """
    if name not in obj:
        obj[name] = value


def _is_unwanted(value: Any, unwanted: Any) -> bool:
    """Whether :func:`get_attr` must not hand out ``value``. ``==`` of an array gives an array: such a value is never the unwanted one."""
    if unwanted is None:
        return value is None
    if value is unwanted:
        return True
    try:
        return bool(value == unwanted)
    except (TypeError, ValueError):
        return False


_GET_ATTR_UNSET = object()  # sentinel distinguishing "no default_value passed" from "caller passed default_value=None"


def get_attr(obj: Optional[dict], attr_name: str, default_value: object = _GET_ATTR_UNSET, unwanted_value: Any = None, *, _unset: object = _GET_ATTR_UNSET) -> Any:
    """
    If no default_value is supplied, missing/unwanted values fall back to [] (to prevent
    TypeError: 'NoneType' object is not iterable downstream). Passing default_value=None
    explicitly is honored and returned as None.

    ``obj`` is Optional because the ``unwanted_value`` guard below exists to catch exactly the
    ``obj is None`` case; a bare ``dict`` annotation said that guard could never fire. The return
    is ``Any``, not ``object``: the value comes straight out of the caller's own dict, and
    ``object`` supports no indexing, iteration or ``len()``, so it forced a cast at every
    annotated call site for a helper whose documented fallback is a list.
    """
    # Compare against `_unset` (a second default bound to the SAME sentinel object at this
    # function's own def-time), not a bare `_GET_ATTR_UNSET` global lookup: `importlib.reload`
    # of this module rebinds the module-level `_GET_ATTR_UNSET` name to a NEW object while an
    # already-imported `get_attr` (from before the reload) keeps its OLD default baked into
    # `__defaults__` -- a bare-global comparison would then always be False for that stale
    # function object. Both `default_value` and `_unset` are captured from the same name at
    # the same time, so they stay in sync for the lifetime of any single function object.
    if default_value is _unset:
        default_value = []
    # ``is`` when the sentinel is None: ``==`` against a numpy array/Series value raises
    # "truth value of an array ... is ambiguous", so any results dict holding a feature vector
    # used to crash on plain lookup.
    if _is_unwanted(obj, unwanted_value):
        return default_value
    if obj is None:
        # Only reachable when a non-None unwanted_value was passed, so the guard above did not
        # catch it; .get() on None would raise AttributeError from inside a fallback helper.
        return default_value
    res = obj.get(attr_name, default_value)
    if _is_unwanted(res, unwanted_value):
        return default_value
    else:
        return res


def _changed_by(before: float, now: float, min_change_percent: float) -> bool:
    """Whether a metric moved by ``min_change_percent`` or more, left zero, or became NaN (or stopped being one)."""
    if math.isnan(before) or math.isnan(now):
        return math.isnan(before) != math.isnan(now)
    if before == 0.0:
        return now != 0.0
    return abs(now - before) * 100 / abs(before) >= min_change_percent


def keys_changed_enough(obj: dict, prev_obj: dict, min_change_percent: float = 10.0, key_contains: Optional[str] = None) -> bool:
    """Signals if numerical keys (optionally containing some value) of a dict-like object have changed by at least some percent.
    >>> keys_changed_enough(obj={"a": 100, "b": 180, "c": 300}, prev_obj={"a": 100, "b": 200, "c": 300}, min_change_percent=10.0, key_contains="b")
    True

    >>> keys_changed_enough(obj={"a": 100, "b": 181, "c": 300}, prev_obj={"a": 100, "b": 200, "c": 300}, min_change_percent=10.0, key_contains="b")
    False

    >>> keys_changed_enough(obj={"a": 100, "b": 220, "c": 300}, prev_obj={"a": 100, "b": 200, "c": 300}, min_change_percent=10.0, key_contains="b")
    True

    >>> keys_changed_enough(obj={"a": 100, "b": 221, "c": 300}, prev_obj={"a": 100, "b": 200, "c": 300}, min_change_percent=10.0, key_contains="b")
    True

    """
    _ABSENT = object()
    for key, prev_value in prev_obj.items():
        if key_contains is None or key_contains in key:
            if is_float(prev_value):
                new_value = obj.get(key, _ABSENT)
                if new_value is _ABSENT:
                    # A metric that VANISHED is the largest change there is; reporting "no change"
                    # meant a change-triggered alert never fired for a disappearing key.
                    logger.debug("keys_changed_enough: key %r present in prev_obj but absent from obj -- counting as a change.", key)
                    return True
                if is_float(new_value) and _changed_by(to_float(prev_value), to_float(new_value), min_change_percent):
                    return True

    return False


# ----------------------------------------------------------------------------------------------------------------------------
# Operations on sequences
# ----------------------------------------------------------------------------------------------------------------------------


def unpack_counter(cntr: list) -> list:
    """
    Makes plain list of tokens out of Counter() result (which is a list of tuples:
    [('surgery', 252),('operating_room', 251),('operating_theatre', 251),)...
    """
    res = [item[0] for item in cntr]
    return res


def ensure_list_set_tuple(obj: Any) -> Any:
    """Returns `obj` unchanged if it's already a list/set/frozenset/tuple, else wraps it in a single-element list."""
    if isinstance(obj, (list, set, frozenset, tuple)):  # a named tuple is one too
        return obj
    else:
        return [obj]


def anyof_elements_in_string(elems: Sequence, target: str) -> bool:
    """
    Check if any of list elements are part of target string
    """
    res = False
    if elems:
        for sign in elems:
            if sign in target:
                res = True
                break
    return res


def filter_elements_by_type(obj: Union[dict, Sequence], allowed_types: tuple = (numbers.Number, str)) -> Union[dict, Sequence]:
    """
    Only leaves
    >>> filter_elements_by_type(obj=dict(a="test", b=3), allowed_types=(str,))
    {'a': 'test'}

    >>> sorted(filter_elements_by_type(obj={"a", 1, "test"}, allowed_types=(str,)))
    ['a', 'test']
    """
    if isinstance(obj, MappingABC):
        # Covers plain dict as well as Mapping-but-not-dict types such as
        # FrameLocalsProxy (Python 3.13+'s frame.f_locals type per PEP 667) --
        # isinstance(obj, dict) alone silently missed those and fell through
        # to the list-of-keys branch below.
        return {key: value for key, value in obj.items() if isinstance(value, allowed_types)}
    else:
        return [value for value in obj if isinstance(value, allowed_types)]


def batch(iterable: Sequence[Any], n: int = 1) -> Iterator[Sequence[Any]]:
    """
    Batches a sequence

    >for x in batch(list(range(0, 10)), 3):print(x)
    [0, 1, 2]
    [3, 4, 5]
    [6, 7, 8]
    [9]

    Args:
        iterable: sequence to split into consecutive slices.
        n: maximum length of each batch.

    Yields:
        Sequence[Any]: consecutive slices of ``iterable``, each of length ``n`` except possibly the last.

    Raises:
        ValueError: ``n < 1`` (a negative ``n`` used to yield nothing at all), the same contract as
            ``pyutilz.system.parallel.split_list_into_chunks``.
    """
    if n < 1:
        raise ValueError(f"batch: n must be >= 1, got {n}")
    length = len(iterable)
    for ndx in range(0, length, n):
        yield iterable[ndx : min(ndx + n, length)]


# ----------------------------------------------------------------------------------------------------------------------------
# Sorting
# ----------------------------------------------------------------------------------------------------------------------------


def _every_adjacent_pair(lst: Sequence, pair_ok: Callable[[Any, Any], bool]) -> bool:
    """True when ``pair_ok(lst[i], lst[i + 1])`` holds for every neighbouring pair (vacuously True below two items)."""
    return all(pair_ok(lst[i], lst[i + 1]) for i in range(len(lst) - 1))


def list_is_non_increasing(lst: Sequence) -> bool:
    """Checks if a list is sorted."""
    return _every_adjacent_pair(lst, operator.ge)


def list_is_non_decreasing(lst: Sequence) -> bool:
    """Checks if a list is sorted."""
    return _every_adjacent_pair(lst, operator.le)


#: Below this many items the Python sort is as fast as the array sort (the array setup is not paid back).
_SORT_BY_VALUE_ARRAY_MIN_ITEMS = 2048


def sort_dict_by_value(dct: dict, reverse: bool = False) -> dict:
    """Returns a new dict with `dct`'s items sorted by value (a stable sort: equal values keep their insertion order, also with ``reverse``).

    A large dict of float values (Python or numpy floats, no NaN) is ordered by a stable numpy argsort of the values instead of a Python sort with a key function: the same
    order and the same value objects, 0.56 -> 0.45 s at 500000 float values and 5.0 -> 0.46 s when Python and numpy floats are mixed (each comparison of the two is slow).
    """
    if len(dct) >= _SORT_BY_VALUE_ARRAY_MIN_ITEMS:
        order = _float_value_order(dct, reverse)
        if order is not None:
            items = list(dct.items())
            return dict(operator.itemgetter(*order)(items))
    return {k: v for k, v in sorted(dct.items(), key=lambda item: item[1], reverse=reverse)}


def _float_value_order(dct: dict, reverse: bool) -> "Optional[list]":
    """Positions of ``dct``'s items in the order a stable sort by value gives, or ``None`` when a value is not a float or is NaN (the Python sort then decides)."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a dependency of the package; the Python sort is the answer without it
        return None
    # the set of value types answers what isinstance per value did (isinstance(v, T) is issubclass(type(v), T)) at a fifth of the cost: 22 against 114 ms at 500000 values
    types = set(map(type, dct.values()))
    if not all(issubclass(t, np.floating) or issubclass(t, float) for t in types):
        return None  # integers past 2**53, decimals, mixed objects: a float array could reorder them
    if not all(issubclass(t, float) for t in types) and (len(types) > 1 or np.dtype(next(iter(types))).itemsize > 8):
        # float and np.float64 convert to float64 exactly. A narrower numpy float next to another type is compared by Python at the NARROWER width
        # (np.float32(0.01) == 0.01 holds under NEP 50) while the float64 array keeps them apart, so the orders differ; a float wider than float64 loses bits in the cast
        return None
    vals = np.fromiter(dct.values(), dtype=np.float64, count=len(dct))
    if np.isnan(vals).any():
        return None  # the Python sort places NaN by its comparisons; the array sort would put it last
    order: list = np.argsort(-vals if reverse else vals, kind="stable").tolist()
    return order


def sort_dict_by_key(dct: dict, reverse: bool = False) -> dict:
    """Returns a new dict with `dct`'s items sorted by key."""
    return dict(sorted(dct.items(), reverse=reverse))
