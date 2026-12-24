"""Dtype classification, dtype optimization and memory-consumption helpers.

Split out of the historical flat ``pyutilz.data.pandaslib`` module; re-exported
from the package ``__init__`` to preserve the public import surface.
"""

from __future__ import annotations  # the annotations name polars, which is an optional package

import math
from typing import Callable, Iterator, List

import numpy as np
import pandas as pd
from typing import Any, Dict, Union, Optional, Sequence
from collections import defaultdict
from ._common import pl, tqdmu, logger

_LOWEST_POWER = -323  # the smallest power of ten that is not zero as float64
_POWERS_OF_TEN = np.array([float(f"1e{power}") for power in range(_LOWEST_POWER, 309)])


def _has_identifier_like_text(values: Sequence[Any], numbers: Sequence[Any]) -> bool:
    """True if ``numbers``, cast from ``values`` and all written in one style, would not give every text among the values back.

    Such a column is an identifier or a label that happens to be spelled with digits (zip code, phone number, 20-digit id, version 1.10), not a quantity: casting
    it to a number is a lossy rewrite of the data, not the storage optimization :func:`optimize_dtypes` promises.

    The styles are whole numbers, the shortest form of a float with or without its ``.0``, 17 significant digits, and a fixed count of decimals (prices).
    """
    first = next((value for value in values if isinstance(value, str)), None)
    if first is None:
        return False
    styles: List[Callable[[Any], str]] = [str]
    if isinstance(numbers[0], float):
        if not all(map(math.isfinite, numbers)):
            return True  # the words "nan" and "inf"
        decimals = len(first.lower().partition("e")[0].partition(".")[2])
        styles.append(lambda number: str(int(number)) if number.is_integer() else str(number))
        styles += [("{:" + spec + "}").format for spec in (".17g", f".{decimals}f", f".{decimals}e", f".{decimals}E")]
    return not any(all(style(number) == value for value, number in zip(values, numbers) if isinstance(value, str)) for style in styles)


def _refuse_changed_values(series: pd.Series, numbers: pd.Series, col: Any, reason: str) -> None:
    """Raise ValueError when ``numbers``, cast from the object column ``series``, do not say what the column said; nulls are not compared.

    A fraction may lose the digits a float64 does not have (``Decimal("0.1")``); a whole number, which may be an id, must stay as it is.
    """
    known = series.notna() & ~series.duplicated()
    before, after = series[known].tolist(), numbers[known].tolist()
    if _has_identifier_like_text(before, after):
        raise ValueError(f"Column {col} holds identifier-like text; casting it to a number would lose formatting")
    if any(value != number and (isinstance(number, int) or value % 1 == 0) for value, number in zip(before, after) if not isinstance(value, str)):
        raise ValueError(f"Column {col} {reason}")


def set_df_columns_types(df: pd.DataFrame, types_dict: dict) -> None:
    """Cast ``df`` columns to the dtypes given in ``types_dict`` (mapping dtype -> list of column names), in place.

    Columns listed under a dtype that are not present in ``df`` are silently skipped.
    """
    df_columns = set(df.columns)
    for the_type in types_dict.keys():
        for column in types_dict[the_type]:
            if column in df_columns:
                df[column] = df[column].astype(the_type)


def get_categorical_columns_indices(df: pd.DataFrame) -> tuple:
    """Split ``df`` columns into categorical vs non-categorical, by positional index.

    Returns
    -------
    tuple
        ``(non_categorical_features_indices, categorical_features_indices, unique_categorical_values)``
        where the first two are lists of column positions and the third maps each
        categorical column's name to the list of its unique category values.
    """
    categorical_features_indices = []
    non_categorical_features_indices = []
    unique_categorical_values = dict()
    for i, (col, thetype) in enumerate(df.dtypes.items()):
        if isinstance(thetype, pd.CategoricalDtype):
            categorical_features_indices.append(i)
            unique_categorical_values[col] = list(df[col].cat.categories.values)
        else:
            non_categorical_features_indices.append(i)
    return non_categorical_features_indices, categorical_features_indices, unique_categorical_values


def get_columns_of_type(df: pd.DataFrame, type_names: Sequence) -> list:
    """Return names of ``df`` columns whose dtype string contains any of ``type_names`` as a substring."""
    res = []
    for col, type_name in df.dtypes.to_dict().items():
        # str(type_name) is loop-invariant across type_names; hoisting it avoids recomputing the dtype repr once per probed type.
        type_name_str = str(type_name)
        # pandas>=3 reports text columns as 'str'/'string' rather than 'object'; a request for 'object' must still find them.
        if any(the_type in type_name_str for the_type in type_names) or ("object" in type_names and type_name_str in ("str", "string")):
            res.append(col)
    return res


def _promote_object_columns(
    df: pd.DataFrame,
    old_dtypes: dict,
    new_dtypes: dict,
    int_fields: list,
    float_fields: list,
    skip_columns: Sequence,
    max_categories: int,
    inplace: bool,
    verbose: bool,
) -> None:
    """Retype every object/string column of ``df`` in place: bool, else int64, else float64, else category.

    Mutates ``old_dtypes``/``int_fields``/``float_fields`` for a numeric promotion (the size
    reduction pass downstream reads them back) and ``new_dtypes`` for a category one. Columns with
    more than ``max_categories`` distinct values, and anything the casts reject, are left alone.
    So are the columns of a frame without rows: nothing in them shows what they hold.
    """
    if not len(df):
        return
    # Iterate a snapshot: the promotions below overwrite the current column's entry, and a snapshot makes that explicit.
    for col, the_type in list(old_dtypes.items()):
        if "object" in the_type or "str" in the_type or "string" in the_type:
            if col in skip_columns:
                continue

            known = df[col].notna()
            booleans = pd.api.types.infer_dtype(df[col], skipna=True) == "boolean"
            if booleans and known.all():
                df[col] = df[col].astype(bool)
                old_dtypes[col] = "bool"
                continue
            if booleans or not known.any():  # a number would print True as 1.0, and would make a text column out of nothing
                _promote_column_to_category(df, col, the_type, new_dtypes, max_categories, inplace, verbose)
                continue

            # first try to int64, then to float64, then to category
            try:
                _promote_column_to_int64(df, col, old_dtypes, int_fields)
            except Exception:
                try:
                    _promote_column_to_float64(df, col, old_dtypes, float_fields)
                except Exception:
                    _promote_column_to_category(df, col, the_type, new_dtypes, max_categories, inplace, verbose)


def _promote_column_to_int64(df: pd.DataFrame, col: Any, old_dtypes: dict, int_fields: list) -> None:
    """Cast an object column to int64 in place, raising if it is fractional or identifier-like text."""
    candidate = df[col].astype(np.int64)
    # np.int64 cast silently truncates fractional floats (3.5 -> 3) instead of raising, so the result has to be compared with the original values.
    _refuse_changed_values(df[col], candidate, col, "contains fractional values; cannot be int64")
    df[col] = candidate
    old_dtypes[col] = "int64"
    int_fields.append(col)


def _promote_column_to_float64(df: pd.DataFrame, col: Any, old_dtypes: dict, float_fields: list) -> None:
    """Cast an object column to float64 in place, raising if it is identifier-like text or holds a whole number that float64 rounds."""
    as_float = df[col].astype(np.float64)
    _refuse_changed_values(df[col], as_float, col, "contains whole numbers beyond float64 precision; cannot be float64")
    df[col] = as_float
    old_dtypes[col] = "float64"
    float_fields.append(col)


def _promote_column_to_category(
    df: pd.DataFrame,
    col: Any,
    the_type: str,
    new_dtypes: dict,
    max_categories: int,
    inplace: bool,
    verbose: bool,
) -> None:
    """Mark an object column as category when it has few enough distinct values; failures are logged and skipped.

    With ``inplace`` true the column of ``df`` is converted in place (the caller's frame changes); otherwise only ``new_dtypes`` is filled.
    """
    try:
        n = df[col].nunique()
        if n <= max_categories:
            if verbose:
                logger.info("%s %s->category", col, the_type)

            new_dtypes[col] = "category"
            if inplace:
                df[col] = df[col].astype(new_dtypes[col])

    except Exception as e3:
        # Unconditional: the column keeps its original dtype, so the memory optimisation was skipped and the caller must be able to see it.
        logger.warning(f"Could not convert to category column {col}, leaving its dtype unchanged: {e3}")  # e.g. lists like [1] are unhashable


def _bucket_fields(df: pd.DataFrame, skip_columns: Sequence, old_dtypes: Dict[Any, str]) -> tuple:
    """Record each non-skipped column's dtype name and return ``(int_fields, float_fields)``, the columns of plain numpy numbers.

    An extension dtype is not among them, whatever its name contains: ``interval``, ``Sparse[int64, 0]``, ``int64[pyarrow]``.
    """
    int_fields: list = []
    float_fields: list = []
    for field, the_type in df.dtypes.to_dict().items():
        if field not in skip_columns:
            old_dtypes[field] = the_type.name
            kind = the_type.kind if isinstance(the_type, np.dtype) else ""
            if kind in ("i", "u"):
                int_fields.append(field)
            elif kind == "f":
                float_fields.append(field)
    return int_fields, float_fields


def _find_possibly_integer_floats(df: pd.DataFrame, float_fields: list) -> list:
    """Return the float columns that have no NaNs and no fractional digits, so they can be made ints."""
    # -----------------------------------------------------------------------------------------------------------------------------------------------------
    # Checks for each float if it has no fractional digits and NaNs, and, therefore, can be made an int
    # ----------------------------------------------------------------------------------------------------------------------------------------------------
    possibly_integer = []
    for col in tqdmu(float_fields, desc="checking float2int", leave=False):
        if not df[col].isna().any():  # NAs can't be converted to int
            fract_part, _ = np.modf(df[col])
            if (fract_part == 0.0).all():
                possibly_integer.append(col)
    return possibly_integer


def _build_conversions(
    df: pd.DataFrame,
    int_fields: list,
    float_fields: list,
    use_uint: bool,
    float_to_int: bool,
    float_to_float: bool,
) -> list:
    """Return the ordered ``(fields, type_name)`` candidate conversions for the size-reduction pass."""
    if use_uint:
        conversions = [
            (int_fields, "uint"),
            (int_fields, "int"),
        ]
    else:
        conversions = [
            (int_fields, "int"),
        ]
    if float_to_int:
        possibly_integer = _find_possibly_integer_floats(df, float_fields)
        if possibly_integer:
            if use_uint:
                conversions.append((possibly_integer, "uint"))
            conversions.append((possibly_integer, "int"))
    if float_to_float:
        conversions.append((float_fields, "float"))
    return conversions


def _value_blocks(values: np.ndarray, size: int = 1 << 16) -> Iterator[np.ndarray]:
    """The non-null values, a cache-sized block at a time, so a check that fails early costs nothing on a long column."""
    for start in range(0, len(values), size):
        block = values[start : start + size]
        yield block[~np.isnan(block)]


def _is_exact_as_float(values: np.ndarray, p: int) -> bool:
    """True when every value comes back unchanged from float``p``."""
    with np.errstate(over="ignore"):
        return all(np.array_equal(block.astype(f"float{p}"), block) for block in _value_blocks(values))


def _is_decimal_as_float(values: np.ndarray, p: int) -> bool:
    """True when the column cast to float``p`` and rounded to one count of significant digits is the column again, so no two values become one.

    The counts tried are those a float``p`` can carry, 6 to 8 for float32. A difference past the 13th digit is the noise of float64 arithmetic
    (0.1 + 0.2) and does not count; a float32 column has its noise from the 6th.
    """
    noise = 12 if values.dtype.itemsize >= 8 else 5
    carried = np.finfo(f"float{p}").precision
    decimals = [carried - 1, carried, carried + 1]  # after the point of a mantissa, which has one digit before it
    for block in _value_blocks(values):
        block = block[block != 0]
        with np.errstate(over="ignore"):
            cast = block.astype(f"float{p}").astype(np.float64)
        power = np.floor(np.log10(np.abs(block))).astype(np.int64)
        scale = _POWERS_OF_TEN[np.maximum(power, _LOWEST_POWER) - _LOWEST_POWER]
        mantissa, cast_mantissa = block / scale, cast / scale
        decimals = [count for count in decimals if not np.round(np.abs(np.round(cast_mantissa, count) - mantissa), noise).any()]
        if not decimals:
            return False
    return True


def _float_precision_ok(
    df: pd.DataFrame,
    col: Any,
    p: int,
    verbose: bool,
    exact_float_roundtrip: bool,
) -> bool:
    """Return True when float column ``col`` survives a downcast to float``p`` without losing precision."""
    values = df[col].to_numpy()
    if _is_exact_as_float(values, p):
        return True
    if exact_float_roundtrip:
        if verbose:
            logger.info("Column %s can't be converted to float%s: float64 round-trip is not exact.", col, p)
        return False
    # Whole numbers beside a missing value are ids, dates like 20240115, counts: a rounded one is another id.
    if any((block != np.rint(block)).any() for block in _value_blocks(values)) and _is_decimal_as_float(values, p):
        return True
    if verbose:
        logger.info("Column %s can't be converted to float%s due to precision loss.", col, p)
    return False


def _select_target_power(
    df: pd.DataFrame,
    col: Any,
    r: Any,
    type_name: str,
    powers: Sequence[int],
    topvals: Any,
    cur_power: int,
    float_fields: list,
    ensure_float64_precision: bool,
    exact_float_roundtrip: bool,
    verbose: bool,
) -> Optional[int]:
    """Return the smallest power whose type holds column ``col``'s observed range safely, or None when no such power exists."""
    for j, p in enumerate(powers):
        if p >= cur_power and not (col in float_fields and type_name != "float"):
            break
        if r.max <= topvals[j].max and r.min >= topvals[j].min:
            if ensure_float64_precision and type_name == "float" and not _float_precision_ok(df, col, p, verbose, exact_float_roundtrip):
                continue  # float32 may do where float16 does not
            return p
    return None


def _record_conversion(
    df: pd.DataFrame,
    col: Any,
    type_name: str,
    p: int,
    old_dtypes: Dict[Any, str],
    new_dtypes: Dict[Any, str],
    uint_fields: list,
    verbose: bool,
    inplace: bool,
) -> None:
    """Record the chosen dtype for ``col`` and, when ``inplace``, cast the column to it right away."""
    if type_name in ("uint", "int"):
        uint_fields.append(col)  # successfully converted, so won't need to consider anymore
    if verbose:
        logger.info("%s [%s]->[%s%s]", col, old_dtypes[col], type_name, p)
    new_dtypes[col] = type_name + str(p)
    if inplace:
        df[col] = df[col].astype(new_dtypes[col])


def _reduce_group(
    df: pd.DataFrame,
    fields: list,
    type_name: str,
    old_dtypes: Dict[Any, str],
    new_dtypes: Dict[Any, str],
    float_fields: list,
    uint_fields: list,
    skip_halffloat: bool,
    ensure_float64_precision: bool,
    exact_float_roundtrip: bool,
    verbose: bool,
    inplace: bool,
) -> None:
    """Downcast each column of one conversion group to the smallest type that holds its range without loss."""
    # Compute min and max in single pass for efficiency
    stats = df[fields].agg(["min", "max"])
    min_vals = stats.loc["min"]
    max_vals = stats.loc["max"]

    topvals: Any
    if type_name in ("int", "uint"):
        powers = [8, 16, 32, 64]
        topvals = [np.iinfo(type_name + str(p)) for p in powers]
    elif type_name == "float":
        powers = [32, 64] if skip_halffloat else [16, 32, 64]  # no float8
        topvals = [np.finfo(type_name + str(p)) for p in powers]

    min_max = pd.concat([min_vals, max_vals], axis=1)
    min_max.columns = ["min", "max"]

    for r in min_max.itertuples():
        col = r.Index
        cur_power = int(old_dtypes[col].replace("uint", "").replace("int", "").replace("float", ""))
        p = _select_target_power(
            df,
            col,
            r,
            type_name,
            powers,
            topvals,
            cur_power,
            float_fields,
            ensure_float64_precision,
            exact_float_roundtrip,
            verbose,
        )
        if p is not None:
            _record_conversion(df, col, type_name, p, old_dtypes, new_dtypes, uint_fields, verbose, inplace)


def optimize_dtypes(
    df: pd.DataFrame,
    max_categories: Optional[int] = 100,
    reduce_size: bool = True,
    float_to_int: bool = True,
    float_to_float: bool = True,
    skip_columns: Sequence = (),
    use_uint: bool = True,  # might want to turn this off when using sqlalchemy (Unsigned 64 bit integer datatype is not supported)
    verbose: bool = False,
    inplace: bool = True,
    skip_halffloat: bool = True,
    ensure_float64_precision: bool = True,
    exact_float_roundtrip: bool = False,
) -> pd.DataFrame:
    """Compress datatypes in a pandas dataframe to save space while keeping precision.
    Optionally attempts converting floats to ints where feasible.
    Optionally converts object fields with nuniques less than max_categories to categorical.

    With ``inplace=False`` the caller's frame is never touched: the object->int64/float64 probing
    below has to materialize its candidate columns (the size-reduction pass reads them back), so
    it runs on a copy rather than writing through to the original as it used to.

    ``ensure_float64_precision`` keeps a float column as it is unless the smaller type holds every value
    exactly or, in a column with fractions, as a decimal: the cast column rounded to 6, 7 or 8 significant
    digits is the old one. So 0.1 and 99999.99 go to float32, 999999.99 does not, and a whole number (an id,
    or a date such as 20240115 beside a missing value) never changes. This is decimal fidelity, NOT
    bit-exactness: float64 values differing only past the 13th digit count as one and can be collapsed.
    Pass ``exact_float_roundtrip=True`` to require a bit-exact float32->float64 round-trip of every value
    (much stricter -- it also rejects ordinary decimals like 0.1).

    A text column becomes a number only when the numbers, written in one style, give every text back:
    versions (1.9, 1.10), 20-digit ids and "1e5" stay text or become a category.
    """

    # -----------------------------------------------------------------------------------------------------------------------------------------------------
    # Inits
    # -----------------------------------------------------------------------------------------------------------------------------------------------------

    if not inplace:
        df = df.copy()

    labels = df.columns
    if not labels.is_unique:
        # A repeated label selects all its columns at once, and one dtype cannot fit them all: work under positions, then put the labels back.
        df.columns = pd.RangeIndex(len(labels))
        try:
            return optimize_dtypes(
                df,
                max_categories=max_categories,
                reduce_size=reduce_size,
                float_to_int=float_to_int,
                float_to_float=float_to_float,
                skip_columns=[position for position, label in enumerate(labels) if label in skip_columns],
                use_uint=use_uint,
                verbose=verbose,
                inplace=True,
                skip_halffloat=skip_halffloat,
                ensure_float64_precision=ensure_float64_precision,
                exact_float_roundtrip=exact_float_roundtrip,
            )
        finally:
            df.columns = labels

    old_dtypes: Dict[Any, str] = {}
    new_dtypes: Dict[Any, str] = {}
    int_fields, float_fields = _bucket_fields(df, skip_columns, old_dtypes)

    # -----------------------------------------------------------------------------------------------------------------------------------------------------
    # Every object var with too few categories must become a Category
    # -----------------------------------------------------------------------------------------------------------------------------------------------------

    if max_categories is not None:
        _promote_object_columns(df, old_dtypes, new_dtypes, int_fields, float_fields, skip_columns, max_categories, inplace, verbose)

    # -----------------------------------------------------------------------------------------------------------------------------------------------------
    # Finds minimal size suitable to hold each variable of interest without loss of coverage
    # -----------------------------------------------------------------------------------------------------------------------------------------------------

    if reduce_size:
        uint_fields: list = []
        conversions = _build_conversions(df, int_fields, float_fields, use_uint, float_to_int, float_to_float)
        for fields, type_name in tqdmu(conversions, desc="size reduction", leave=False):
            fields = [el for el in fields if el not in uint_fields]
            if len(fields) > 0:
                _reduce_group(
                    df,
                    fields,
                    type_name,
                    old_dtypes,
                    new_dtypes,
                    float_fields,
                    uint_fields,
                    skip_halffloat,
                    ensure_float64_precision,
                    exact_float_roundtrip,
                    verbose,
                    inplace,
                )

    # -----------------------------------------------------------------------------------------------------------------------------------------------------
    # Actual converting & reporting.
    # -----------------------------------------------------------------------------------------------------------------------------------------------------

    if len(new_dtypes) > 0 and not inplace:
        if verbose:
            logger.info("Going to use the following new dtypes: %s", new_dtypes)
        return df.astype(new_dtypes)
    else:
        return df


def group_columns_by_dtype(df: pd.DataFrame) -> dict:
    """Group ``df`` column names by their dtype name, returning a dict mapping dtype name -> set of column names."""
    groups = defaultdict(set)
    for var_name, var_type in df.dtypes.items():
        groups[var_type.name].add(var_name)

    return groups


def classify_column_types(df: Optional[pd.DataFrame] = None, col: Optional[str] = None, dtype: Any = None) -> tuple:
    """Return bunch of booleans: whether certain column is of particular dtype."""
    if dtype is None:
        assert (df is not None) and (col)  # nosec B101 - internal API-misuse guard: caller must supply either an explicit dtype or both df+col; not a security boundary
        # df[col].dtype reads the single column's dtype directly; df.dtypes[col] rebuilds the
        # whole-frame dtypes Series on every call, which is O(ncols) per call (O(ncols**2) per
        # per-column scan) and dominates the cost on wide frames.
        dtype = df[col].dtype
    type_name = dtype.name
    col_is_boolean = "bool" in type_name
    # pandas >=3.0 / future.infer_string reports string columns as 'str'/'string' (not 'object'); treat them as object-like so they are not misclassified as numeric downstream.
    col_is_object = "object" in type_name or "str" in type_name
    col_is_datetime = "datetime" in type_name
    col_is_categorical = "category" in type_name
    # Positive test, not "everything that isn't bool/object/datetime/category": by exclusion,
    # period[D], interval, timedelta64 and Sparse all fell through to "numeric" and a caller
    # routing them into .mean()/corr()/a scaler got a pandas TypeError (or an unrequested densification).
    col_is_numeric = bool(pd.api.types.is_numeric_dtype(dtype)) and not (col_is_boolean or col_is_object or col_is_datetime or col_is_categorical)

    return col_is_boolean, col_is_object, col_is_datetime, col_is_categorical, col_is_numeric


def get_df_memory_consumption(df: Any, max_cols: int = 0, deep: bool = True) -> float:  # unused-ok: Deprecated public parameter, documented in the docstring as kept for backward compatibility and ignored; removing it wou
    """
    Returns RAM occupied by a pandas or polars dataframe in bytes.

    Works for:
      - pandas.DataFrame: via df.memory_usage(deep=deep).sum()
      - polars.DataFrame: via estimated_size()

    Parameters
    ----------
    df : pandas.DataFrame | polars.DataFrame
        DataFrame to measure.
    max_cols : int, optional
        Deprecated parameter, kept for backward compatibility (ignored).
    deep : bool, default True
        pandas-only. Default True uses ``df.memory_usage(deep=True)`` --
        byte-precise accounting that recursively sizes every element of
        object columns. On frames with million-unique strings this is
        O(rows * avg_str_len) and can take minutes; callers using this
        only for coarse heuristics (GPU-RAM fit checks, capacity
        planning) should pass ``deep=False`` explicitly -- that yields
        pointer-size accounting (8 B per object-column cell), O(cols),
        milliseconds. The polars branch ignores this flag --
        ``.estimated_size()`` is already O(cols).

    Returns
    -------
    float
        Memory consumption in bytes.
    """
    if pl is not None and isinstance(df, pl.DataFrame):
        # polars provides direct method
        return float(df.estimated_size())

    elif isinstance(df, pd.DataFrame):
        # Use direct API instead of text parsing for better performance and reliability
        return float(df.memory_usage(deep=deep).sum())

    else:
        raise TypeError(f"Unsupported dataframe type: {type(df)}")


#: Float32 keeps a 24-bit mantissa, so every integer with magnitude up to 2**24 is exact and larger ones may not be.
FLOAT32_EXACT_INT_LIMIT = 2**24


def _int_cols_beyond_float32_mantissa(df: pd.DataFrame, cols: Sequence[Any]) -> list:
    """Return the integer columns in ``cols`` whose non-null values exceed ``FLOAT32_EXACT_INT_LIMIT`` in magnitude."""
    lossy: list = []
    for col, series in df.items():
        if col not in cols:
            continue
        hi, lo = series.max(), series.min()
        if pd.notna(hi) and pd.notna(lo) and (int(hi) > FLOAT32_EXACT_INT_LIMIT or int(lo) < -FLOAT32_EXACT_INT_LIMIT):
            lossy.append(col)
    return lossy


def _warn_lossy_float32_int_columns(df: pd.DataFrame, cols: Sequence[Any]) -> None:
    """WARNING naming the integer columns in ``cols`` whose values a float32 cast would not represent exactly."""
    lossy = _int_cols_beyond_float32_mantissa(df, cols)
    if lossy:
        logger.warning("ensure_dataframe_float32_convertability: integer column(s) %s have values beyond 2**24 -- Float32 cast will lose exact-integer precision.", lossy)


def _arrow_type(dtype: object) -> object:
    """The pyarrow type behind a pandas ArrowDtype, or None for any other dtype.

    Read from the Arrow type rather than with pandas.api.types.is_integer_dtype/is_float_dtype: on pandas 1.5 those return
    False for ``int64[pyarrow]``, so an Arrow column was skipped and never converted (the pandas-1.5 CI leg).
    """
    return getattr(dtype, "pyarrow_dtype", None)


def _arrow_type_matches(dtype: object, predicate: Callable[[Any], bool]) -> bool:
    """True when ``dtype`` is a pandas ArrowDtype whose pyarrow type satisfies ``predicate``."""
    arrow_type = _arrow_type(dtype)
    return arrow_type is not None and predicate(arrow_type)


def _arrow_is_integer(dtype: object) -> bool:
    """True for a pandas ArrowDtype whose pyarrow type is an integer type."""
    import pyarrow as pa

    return _arrow_type_matches(dtype, pa.types.is_integer)


def _arrow_is_float(dtype: object) -> bool:
    """True for a pandas ArrowDtype whose pyarrow type is a floating-point type."""
    import pyarrow as pa

    return _arrow_type_matches(dtype, pa.types.is_floating)


def _arrow_to_numpy_float32(column: pd.Series) -> np.ndarray:
    """The PyArrow-backed numbers of ``column`` as NumPy float32, with NaN for a null.

    PyArrow does the cast itself, with ``safe=False``: ``astype`` of a pandas below 3 raises ArrowInvalid for an integer beyond 2**24.
    """
    import pyarrow as pa

    values: np.ndarray = column.array.__arrow_array__().cast(pa.float32(), safe=False).to_numpy()
    return values if values.flags.writeable else values.copy()


def ensure_dataframe_float32_convertability(
    df: Union[pd.DataFrame, pl.DataFrame],
    verbose: bool = False,
) -> Union[pd.DataFrame, pl.DataFrame]:
    """
    Ensures numeric columns are convertible to float32 for compatibility with LightGBM and
    rational memory usage.

    LightGBM uses np.result_type(*df_dtypes) when inferring array dtype from Pandas input,
    which often upcasts int32/int64/float64 to float64. To prevent this and save memory,
    convert numeric columns to float32 beforehand.

    Supports both Pandas (NumPy or PyArrow backend) and Polars DataFrames. Always returns a NEW
    object and never mutates the input in place, for either backend -- the caller must capture
    the return value regardless of which backend it passed in.

    PyArrow-backed numbers of any width come back as NumPy float32, with NaN for a null: LightGBM refuses a frame with an Arrow dtype
    ("pandas dtypes must be int, float or bool"), and it looks at the scalar type, which for ``float32[pyarrow]`` is Python's ``float``.

    Lossy contract: integer columns (int32/int64/uint32/uint64, NumPy or PyArrow backed) are cast to float32 too,
    which is exact only up to 2**24 in magnitude. Integer columns with larger values are still converted, but a
    WARNING names them, so an id column such as 16777217 does not silently become 16777216.0.
    """

    if pl is not None and isinstance(df, pl.DataFrame):
        # Imported here rather than at module scope: pandaslib must stay usable without paying
        # polarslib's import-time setup, and this is the only polars-specific branch in the file.
        # cast_f64_to_f32 is the polars mirror of this function and carries the same 2**24 warning.
        from pyutilz.data.polarslib.columns import cast_f64_to_f32

        df = cast_f64_to_f32(df)

    elif isinstance(df, pd.DataFrame):
        df = df.copy()

        # --- PyArrow-backed dtypes ---
        # First, because pandas 3 counts them among the numeric dtypes selected below and older releases do not.
        arrow = [(pos, dtype) for pos, dtype in enumerate(df.dtypes) if _arrow_type(dtype) is not None and (_arrow_is_integer(dtype) or _arrow_is_float(dtype))]
        integers = [pos for pos, dtype in arrow if _arrow_is_integer(dtype)]
        _warn_lossy_float32_int_columns(df.iloc[:, integers], df.columns[integers])
        for pos, dtype in arrow:
            if verbose:
                logger.info("Converting PyArrow column '%s' (%s) -> float32", df.columns[pos], dtype)
            df.isetitem(pos, _arrow_to_numpy_float32(df.iloc[:, pos]))

        # --- Regular (NumPy-backed) dtypes ---
        # Consolidate into single select_dtypes call for efficiency
        numeric_cols = df.select_dtypes(include=["uint32", "int32", "int64", "uint64", "float64"]).columns
        if len(numeric_cols) > 0:
            if verbose:
                logger.info("Converting %s numeric columns to float32", len(numeric_cols))
            _warn_lossy_float32_int_columns(df, df.select_dtypes(include=["uint32", "int32", "int64", "uint64"]).columns)
            df = df.astype(dict.fromkeys(numeric_cols, np.float32))

    return df


def convert_float64_to_float32(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert float64 columns to float32.

    Note: Consider using ensure_dataframe_float32_convertability() instead,
    which handles more numeric types comprehensively.

    Returns a NEW frame and never mutates the input, matching that sibling's documented contract
    -- it used to downcast the caller's own columns in place while presenting a return-value API,
    so a frame kept as the float64 reference silently lost its float64 originals.

    Lossy by design: float32 rounds to about 7 significant digits and overflows beyond ~3.4e38. Integer columns are not
    touched here; use ensure_dataframe_float32_convertability for that, which warns about integers beyond 2**24.
    """
    return df.astype(dict.fromkeys(df.select_dtypes(include=["float64"]).columns, np.float32))
