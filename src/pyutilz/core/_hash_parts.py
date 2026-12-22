"""Objects taken apart for a content hash: into arrays, text and numbers that together say all of an object.

``pyutilz.core.disk_cache.hash_object`` hashes plain values, containers and arrays itself. Anything else comes here first, because its ``repr`` may leave
out the middle of a table or show a memory address, and then two different objects get one key.
"""

from __future__ import annotations

import copyreg
import datetime
import decimal
import fractions
import sys
import uuid
from functools import lru_cache
from pathlib import PurePath
from typing import Any, Callable, Collection, Iterable, List, Optional, Tuple

import numpy as np

# Types whose repr shows the whole value. Exact types only: a subclass can hold more than it prints.
_NUMBERS_AND_TEXT = (type(None), bool, int, float, complex, str, bytes, type, decimal.Decimal, fractions.Fraction, uuid.UUID)
_TIMES = (datetime.date, datetime.datetime, datetime.time, datetime.timedelta, datetime.timezone)
_PRINTED_IN_FULL = frozenset((*_NUMBERS_AND_TEXT, *_TIMES))

# polars types stored as one plain number per row; the others are read as Python values.
_POLARS_NUMBERS = frozenset(
    ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float32", "Float64", "Boolean", "Date", "Datetime", "Duration", "Time")
)


# Makes the digest of every column of a table: what to take from a column, the columns, and the number of rows.
DigestColumns = Callable[[Callable[[Any], Any], Iterable[Any], int], List[str]]


@lru_cache(maxsize=256)
def _type_prints_in_full(kind: type) -> bool:
    """True when the ``repr`` of any value of exactly this type shows all of it."""
    if kind in _PRINTED_IN_FULL or issubclass(kind, (np.dtype, PurePath)):
        return True
    pandas = sys.modules.get("pandas")
    return pandas is not None and kind in (pandas.Timestamp, pandas.Timedelta, pandas.Period, pandas.Interval, type(pandas.NaT), type(pandas.NA))


def prints_in_full(*values: Any) -> bool:
    """True when the ``repr`` of every value shows all of it, at any depth of lists, tuples and dicts."""
    kinds = set(map(type, values))
    nested = kinds & {list, tuple, dict}
    if not all(map(_type_prints_in_full, kinds - nested)):
        return False
    return not nested or all(prints_in_full(*value, *(value.values() if isinstance(value, dict) else ())) for value in values if type(value) in nested)


def table_types() -> Tuple[type, ...]:
    """The classes of pandas and polars that hold columns of data; those of a library that is not loaded are left out."""
    pandas, polars = sys.modules.get("pandas"), sys.modules.get("polars")
    found: Tuple[type, ...] = ()
    if pandas is not None:
        found += (pandas.DataFrame, pandas.Series, pandas.Index)
    if polars is not None:
        found += (polars.DataFrame, polars.Series, polars.LazyFrame)
    return found


def _listed(values: Collection[Any]) -> Any:
    """Python values as one text when that shows them in full, which is many times faster to hash than value by value."""
    return repr(values) if prints_in_full(*values) else values


def _pandas_values(column: Any) -> Any:
    """The type and the values of a Series or of an Index with one level."""
    dtype = column.dtype
    if isinstance(dtype, np.dtype):
        return column.to_numpy()
    if isinstance(dtype, sys.modules["pandas"].CategoricalDtype):
        return "category", bool(dtype.ordered), _pandas_index(dtype.categories), np.asarray(column.array.codes)
    if isinstance(dtype, sys.modules["pandas"].DatetimeTZDtype):
        return str(dtype), column.to_numpy(dtype=f"M8[{dtype.unit}]")
    return str(dtype), column.to_numpy(dtype=object)


def _pandas_index(index: Any) -> Any:
    """The names and the values of an Index, the same for an index of numbers and for a range of them."""
    if index.nlevels == 1:
        return index.name, _pandas_values(index)
    unnamed = index.set_names([None] * index.nlevels)  # a level is looked up by its name first, and a name may be a number
    return list(index.names), [_pandas_values(unnamed.get_level_values(level)) for level in range(index.nlevels)]


def _polars_values(column: Any) -> Any:
    """The type and the values of a polars Series."""
    dtype = column.dtype
    if dtype.base_type().__name__ in _POLARS_NUMBERS:
        numbers, missing = column.to_physical(), None
        if column.null_count():
            missing = column.is_null().to_numpy()
            numbers = numbers.fill_null(False if numbers.dtype.base_type().__name__ == "Boolean" else 0)
        return repr(dtype), missing, numbers.to_numpy()
    values = _listed(column.to_list())
    # A nested time is cut to microseconds as a Python value, a nested category to a code as a physical one.
    return repr(dtype), values, _listed(column.to_physical().to_list()) if dtype.is_nested() else None


def _qualified_name(obj: Any) -> str:
    """``module.name`` of a class or function."""
    return f"{getattr(obj, '__module__', None)}.{getattr(obj, '__qualname__', None) or type(obj).__qualname__}"


def array_parts(arr: np.ndarray) -> Optional[Tuple[Any, ...]]:
    """The parts that make up an array which neither its bytes nor the ``repr`` of its values describe in full; None for any other array."""
    if isinstance(arr, np.ma.MaskedArray):
        return "masked", arr.filled(), np.ma.getmaskarray(arr)
    if type(arr).__module__.partition(".")[0] != "numpy" and getattr(arr, "__dict__", None):
        return _qualified_name(type(arr)), np.asarray(arr), arr.__dict__  # a subclass that adds a unit or a sampling rate
    arr = np.asarray(arr)
    if arr.dtype.hasobject or arr.dtype.kind == "T":  # the texts of a numpy StringDType lie outside of its buffer
        values = arr.reshape(-1).tolist()
        return None if arr.dtype.kind == "O" and prints_in_full(*values) else (repr(arr.dtype), arr.shape, values)
    if arr.dtype.names:
        return repr(arr.dtype), arr.view(f"V{arr.dtype.itemsize}")
    return None


def _pickled_parts(obj: Any) -> Any:
    """What pickle would store: how the object is made again and the state it is given."""
    reduce = copyreg.dispatch_table.get(type(obj))
    try:
        reduced = reduce(obj) if reduce else obj.__reduce_ex__(4)
    except Exception as exc:  # any class can raise anything here
        raise TypeError(f"a {type(obj).__qualname__} has no content that can be hashed ({exc}); hash its name or a version of it instead") from exc
    if isinstance(reduced, str):
        return "name", f"{getattr(obj, '__module__', None)}.{reduced}"
    rebuild, args, state, items, pairs = (*reduced, None, None, None)[:5]
    return "object", _qualified_name(rebuild), args, state, None if items is None else list(items), None if pairs is None else list(pairs)


def _pandas_parts(obj: Any, pandas: Any, digest_columns: DigestColumns) -> Any:
    """The parts of a table, a column, an index or an array of pandas; None for any other object."""
    if type(obj) is pandas.DataFrame:
        columns = digest_columns(_pandas_values, (column for _, column in obj.items()), len(obj))
        return "pandas.DataFrame", _pandas_index(obj.columns), _pandas_index(obj.index), columns
    if type(obj) is pandas.Series:
        return "pandas.Series", obj.name, _pandas_index(obj.index), _pandas_values(obj)
    if isinstance(obj, pandas.Index):
        return "pandas.Index", _pandas_index(obj)
    if isinstance(obj, pandas.api.extensions.ExtensionArray):
        return "pandas array", _pandas_values(pandas.Series(obj))
    return _pickled_parts(obj) if isinstance(obj, (pandas.DataFrame, pandas.Series)) else None  # a subclass has attributes of its own


def _polars_parts(obj: Any, polars: Any, digest_columns: DigestColumns) -> Any:
    """The parts of a table or a column of polars; None for any other object."""
    if type(obj) is polars.DataFrame:
        return "polars.DataFrame", obj.columns, digest_columns(_polars_values, obj.get_columns(), obj.height)
    if type(obj) is polars.Series:
        return "polars.Series", obj.name, _polars_values(obj)
    if isinstance(obj, polars.LazyFrame):
        raise TypeError("a LazyFrame has no rows to hash until it is run: collect() it first")
    return None


def parts_of(obj: Any, digest_columns: DigestColumns) -> Any:
    """Tuples, lists, dicts, arrays, text and numbers that together hold the whole content of ``obj``.

    Equal tables give equal parts whatever their memory layout. An object of another class gives its state, not the code of the class. Raises TypeError for
    what has no content to read: a function, an open file, a lock, a query that has not been run.
    """
    for library, parts_from in (("pandas", _pandas_parts), ("polars", _polars_parts)):
        module = sys.modules.get(library)
        parts = None if module is None else parts_from(obj, module, digest_columns)
        if parts is not None:
            return parts
    if isinstance(obj, type):
        return "class", _qualified_name(obj)
    if hasattr(obj, "tolist") and hasattr(obj, "dtype"):  # a tensor or an array of another library
        return _qualified_name(type(obj)), str(obj.dtype), str(getattr(obj, "shape", None)), _listed([obj.tolist()])
    return _pickled_parts(obj)
