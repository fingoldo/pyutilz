"""Column/row/frame manipulation helpers (renaming, value showcasing, sharing,
constant/stale column removal, feature naming).

Split out of the historical flat ``pyutilz.data.pandaslib`` module; re-exported
from the package ``__init__`` to preserve the public import surface.
"""

from __future__ import annotations  # the annotations name polars, which is an optional package

import warnings
from multiprocessing import RawArray

import numpy as np
import pandas as pd
import ctypes
from typing import Any, Dict, Optional, Sequence, Tuple, Union
from ._common import pl, tqdmu, logger

# PROJECT IDIOM for a re-export package's submodules (see also pyutilz/text/strings/_logproxy.py,
# which applies the same rule through a dedicated proxy object):
#   `import <parent> as _facade`   -- ALLOWED, and load-bearing.
#   `from <parent> import <name>`  -- FORBIDDEN at module top level.
# A re-export package's __init__ imports its submodules, so a submodule importing the parent back is
# a genuine cycle. Plain `import x` binds the PARTIALLY-INITIALISED sys.modules entry and defers every
# attribute lookup to call time, so it survives; `from x import name` needs the name to exist at import
# time and raises "cannot import name ... (most likely due to a circular import)". Deferring the lookup
# is also what makes the name patchable: a test setting `pyutilz.data.pandaslib.HAS_IPYTHON` is seen here,
# where a from-import would have snapshotted the original value. tests/test_meta/test_reexport_package_idiom.py
# enforces this mechanically.
import pyutilz.data.pandaslib as _facade  # patchable-name indirection for HAS_IPYTHON/display/Markdown


def nullify_standard_values(
    df: pd.DataFrame,
    field: str,
    min_records: int = 300,
    persons_field: Optional[str] = None,
    min_persons: int = 0,
    placeholder: Any = np.nan,
    verbose: bool = False,
) -> None:
    """
    Replaces (inplace) all standard responses with NaN to indicate it's not custom
    """
    tmp = df[field].value_counts(dropna=False)
    standard_values = tmp[tmp > min_records].index.values
    if persons_field:
        # Use groupby for O(N) instead of O(N × M) performance
        person_counts = df[df[field].isin(standard_values)].groupby(field)[persons_field].nunique()
        top_values = person_counts[person_counts > min_persons].index.tolist()

        if verbose and top_values:
            print(f"Field {field}")  # noqa: T201 -- verbose=True is an explicit stdout-display contract (see test_verbose_output), not a log-volume toggle
            for val in top_values:
                qty = person_counts[val]
                print(f"\t: value {val} is not custom, as used by {qty} persons")  # noqa: T201 -- same verbose=True stdout contract
    else:
        top_values = standard_values
    df.loc[df[field].isin(top_values), field] = placeholder


def prefixize_columns(
    df: pd.DataFrame, prefix: str, special_prefixes: Optional[dict] = None, sep: str = "_", exclusions: Optional[Sequence] = None, inplace: bool = True
) -> "tuple[pd.DataFrame, dict]":
    """
    Prefix every column of a pandas dataframe (except clearly formulated exclusions) with some arbitrary prefix string - to identify variable's source.

    Returns ``(df, columns)`` -- the (possibly in-place-mutated) dataframe and the
    ``{old_col: new_col}`` rename mapping -- regardless of ``inplace``, so the return shape
    doesn't silently flip between a ``dict`` and a ``DataFrame`` depending on that flag.
    """
    if special_prefixes is None:
        special_prefixes = {}
    if exclusions is None:
        exclusions = ()
    # Build column mapping once instead of duplicating 3 times
    columns = {col: special_prefixes.get(col, prefix) + sep + col if col not in exclusions else col for col in df.columns}
    if inplace:
        df.columns = [columns[col] for col in df.columns]
    else:
        df = df.rename(columns=columns)
    return df, columns


def _rare_and_uninformative_from_lists(vals: list, counts: list, max_unique_percent: float) -> "Tuple[list, Optional[float]]":
    """``(rare values, uninformative fraction)`` for one column, from parallel value/count lists.

    A value is rare when its share of the column's OWN value_counts total is at most
    ``max_unique_percent``. The denominator is that per-column total, not the frame height: with
    ``dropna=True`` the counts exclude nulls, so dividing by the full height mixes two populations
    and reports the same "uninformative" fraction for both dropna modes.

    The second element is the fraction of non-dominant rows when exactly ONE distinct value
    survives the rare filter (the column carries almost no information), else ``None``. It is 0 for a
    column with a single value. When every value is rare, no value dominates: such a column varies.
    """
    col_total = sum(counts)
    rare_threshold = max_unique_percent * col_total
    col_rare = [v for v, c in zip(vals, counts) if c <= rare_threshold]
    non_rare = [c for c in counts if c > rare_threshold]
    return col_rare, 1 - non_rare[0] / col_total if len(non_rare) == 1 else None


def _rare_and_uninformative_from_value_counts(stats, max_unique_percent: float) -> "Tuple[list, Optional[float]]":
    """``_rare_and_uninformative_from_lists`` for a pandas ``value_counts()`` Series.

    Kept as a separate entry point rather than converting the Series to python lists: the pandas
    branch never needs the lists for anything else, so the vectorised mask is strictly cheaper.
    ``stats`` is the FULL value_counts result -- the ``.head(max_vars)`` above only affects what
    gets printed and never truncates it.
    """
    col_total = int(stats.sum())
    rare_threshold = max_unique_percent * col_total
    col_rare = stats[stats <= rare_threshold].index.tolist()
    non_rare = stats[stats > rare_threshold]
    return col_rare, 1 - int(non_rare.iloc[0]) / col_total if len(non_rare) == 1 else None


def _print_polars_value_counts(var: str, height: int, vals: list, counts: list, max_vars: "Optional[int]") -> None:
    """Print one polars column's value counts, honouring ``max_vars`` (0 prints a blank line, >0 truncates)."""
    if max_vars is not None and max_vars == 0:
        print("")  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above
    elif height == 0:
        stats = pd.Series([], name="count", dtype="int64")
        stats.index.name = var
        print(stats)  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above
    else:
        stats = pd.Series(counts, index=vals, name="count")
        stats.index.name = var
        if max_vars is not None and max_vars > 0:
            print(stats.head(max_vars))  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above
        else:
            print(stats)  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above


def _record_rare_and_uninformative(
    var: str,
    vals: list,
    counts: list,
    max_unique_percent: float,
    rare_categories: Dict[Any, Any],
    uninformative_features: Dict[Any, Any],
) -> None:
    """Record ``var``'s rare values, and its uninformative fraction when only one value survives them."""
    col_rare, uninformative = _rare_and_uninformative_from_lists(vals, counts, max_unique_percent)
    if col_rare:
        rare_categories[var] = col_rare
    if uninformative is not None:
        uninformative_features[var] = uninformative


def _showcase_polars_columns(
    df: "pl.DataFrame",
    target_cols: list,
    dropna: bool,
    use_markdown: bool,
    should_print: bool,
    max_vars: "Optional[int]",
    max_cat_uniq_qty: int,
    max_unique_percent: float,
) -> tuple:
    """The polars half of ``showcase_df_columns``: print each column's value counts and collect
    its rare / uninformative verdict. Returns ``(rare_categories, uninformative_features)``."""
    rare_categories: Dict[Any, Any] = {}
    uninformative_features: Dict[Any, Any] = {}
    # Build lazy value_counts queries for all columns, collect in parallel
    lazy_queries = []
    for var in target_cols:
        lq = df.lazy().select(pl.col(var).alias("value"))  # a name of its own: the column may be called "count"
        if dropna:
            lq = lq.drop_nulls()
        lq = lq.group_by("value").agg(pl.len().alias("count")).sort("count", descending=True)
        lazy_queries.append(lq)

    # pl.collect_all runs all queries in parallel via the Polars thread pool
    vc_results = pl.collect_all(lazy_queries)

    for var, vc in zip(target_cols, vc_results):
        dtype = df.schema[var]
        if use_markdown and _facade.HAS_IPYTHON:
            _facade.display(_facade.Markdown(f"**{var}** {dtype}"))
        if should_print:
            print(f"{var.upper()} {dtype}")  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above

        # Rare/uninformative analysis reads exactly the same two columns the display block
        # does, so convert each Arrow column to python ONCE and share it. Both blocks used to
        # call ``.to_list()`` independently -- two full Arrow-to-python conversions of the same
        # unchanged frame per column. `vc` is grouped under the same dropna treatment as
        # n_unique would be (drop_nulls() before group_by when dropna=True, null counted as
        # its own group otherwise), so vc.height already IS n_unique -- no second full-column
        # scan needed.
        n_unique = vc.height
        wants_display = n_unique > 0 and not (max_vars is not None and max_vars == 0)
        wants_rare = 0 < n_unique <= max_cat_uniq_qty
        vals: list = []
        counts: list = []
        if wants_display or wants_rare:
            vals = vc.get_column("value").to_list()
            counts = vc.get_column("count").to_list()

        if should_print:
            _print_polars_value_counts(var, vc.height, vals, counts, max_vars)

        # bench-attempt-rejected (2026-09-02): doing the rare filter in polars
        # (vc.filter(pl.col("count") <= threshold)) instead of over the python lists. Rejected on
        # reading, not timing: the display block above needs the FULL lists whenever max_vars != 0,
        # so a polars filter would ADD a pass over the frame rather than remove one. The measured
        # win here came from sharing the single conversion (16.9/17.7/13.4 ms of a 250/315/265 ms
        # call, 40 cols x 5000 uniques), which the shared vals/counts above already banks.
        if wants_rare:
            _record_rare_and_uninformative(var, vals, counts, max_unique_percent, rare_categories, uninformative_features)
    return rare_categories, uninformative_features


def _print_value_counts(stats: Any, should_print: bool, max_vars: "Optional[int]") -> None:
    """Print one column's value counts, honouring ``should_print`` and the ``max_vars`` row cap."""
    if not should_print:
        return
    if max_vars is None:
        print(stats)  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above
    elif max_vars > 0:
        print(stats.head(max_vars))  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above
    else:
        print("")  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above


def _showcase_pandas_columns(
    df: "pd.DataFrame",
    target_cols: list,
    dropna: bool,
    use_markdown: bool,
    should_print: bool,
    max_vars: "Optional[int]",
    max_cat_uniq_qty: int,
    max_unique_percent: float,
) -> tuple:
    """The pandas half of ``showcase_df_columns``: print each column's value counts and collect
    its rare / uninformative verdict. Returns ``(rare_categories, uninformative_features)``."""
    rare_categories: Dict[Any, Any] = {}
    uninformative_features: Dict[Any, Any] = {}
    for var in target_cols:
        if use_markdown and _facade.HAS_IPYTHON:
            _facade.display(_facade.Markdown(f"**{var}** {df[var].dtype}"))
        if should_print:
            print(f"{var.upper()} {df[var].dtype}")  # noqa: T201 -- use_print is an explicit stdout-display contract, doctest-verified above
        stats = df[var].value_counts(dropna=dropna)
        if max_vars is not None:
            if max_vars < 0:  # display-row-count parameter, only used to slice a printed head(); not a security boundary
                raise AssertionError(f"max_vars must be >= 0, got {max_vars}")
        _print_value_counts(stats, should_print, max_vars)

        # Rare/uninformative analysis -- gate respects `dropna` (matches the value_counts
        # computed above), so a column that's within max_cat_uniq_qty distinct non-null
        # values isn't silently skipped just because it also has nulls the caller asked to ignore.
        # `stats` already IS the full value_counts(dropna=dropna) result (`.head(max_vars)`
        # above only affects what gets printed, never truncates `stats` itself), so both
        # `len(stats)` and re-running value_counts() are redundant full-column rescans of a
        # value already on hand.
        n_unique = len(stats)
        if n_unique <= max_cat_uniq_qty and n_unique > 0:
            col_rare, uninformative = _rare_and_uninformative_from_value_counts(stats, max_unique_percent)
            if col_rare:
                rare_categories[var] = col_rare
            if uninformative is not None:
                uninformative_features[var] = uninformative
    return rare_categories, uninformative_features


def showcase_df_columns(
    df: Union[pd.DataFrame, pl.DataFrame],
    cols: Optional[list] = None,
    excluded_cols: Optional[list] = None,
    max_vars: Optional[int] = None,
    dropna: bool = False,
    use_markdown: bool = True,
    use_print: bool = True,
    max_cat_uniq_qty: int = 50,
    max_unique_percent: float = 0.001,
) -> tuple:
    """
    Show distribution of values for each dataframe column. Works with both pandas and polars DataFrames.

    Also detects low-variability features useful for ML feature selection:
    - rare_categories: for columns with <= max_cat_uniq_qty unique values, any value whose
      share of total rows is <= max_unique_percent is flagged as rare.
    - uninformative_features: columns where, after dropping all rare values, only 1 unique
      value remains. The dict value is the fraction of non-dominant rows (i.e. 1 - dominant_count/total),
      so it is 0 for a constant column.

    Args:
        df: pandas or polars DataFrame to describe.
        cols: columns to describe. If None or empty, all columns of ``df`` are used.
        excluded_cols: column names to skip.
        max_vars: maximum number of value-count rows printed per column.
        dropna: whether null values are excluded from the value counts.
        use_markdown: whether the value counts are rendered as markdown tables.
        use_print: whether the output is printed; an explicit False suppresses all stdout.
        max_cat_uniq_qty: only columns with at most this many unique values are checked for rare categories.
        max_unique_percent: share of total rows at or below which a value is flagged as rare.

    Returns:
        (rare_categories, uninformative_features) -- both dicts keyed by column name.

    >>> import pandas as pd
    >>> df = pd.DataFrame({"a": [1, 1, 1, 2, 2, 3], "b": ["x", "x", "x", "y", "y", None]})
    >>> showcase_df_columns(df, use_markdown=False, use_print=True, dropna=True)  # doctest: +ELLIPSIS +NORMALIZE_WHITESPACE
    A int64
    a
    1    3
    2    2
    3    1
    Name: count, dtype: int64
    B ...
    b
    x    3
    y    2
    Name: count, dtype: int64
    ({}, {})

    >>> showcase_df_columns(df, cols=["a"], max_vars=1, use_markdown=False, use_print=True)
    A int64
    a
    1    3
    Name: count, dtype: int64
    ({}, {})

    >>> showcase_df_columns(df, cols=["a"], max_vars=0, use_markdown=False, use_print=True)
    A int64
    <BLANKLINE>
    ({}, {})

    >>> import polars as pl
    >>> dfp = pl.DataFrame({"a": [1, 1, 1, 2, 2, 3], "b": ["x", "x", "x", "y", "y", None]})
    >>> showcase_df_columns(dfp, use_markdown=False, use_print=True, dropna=True)
    A Int64
    a
    1    3
    2    2
    3    1
    Name: count, dtype: int64
    B String
    b
    x    3
    y    2
    Name: count, dtype: int64
    ({}, {})

    >>> showcase_df_columns(dfp, cols=["a"], max_vars=1, use_markdown=False, use_print=True)
    A Int64
    a
    1    3
    Name: count, dtype: int64
    ({}, {})

    >>> showcase_df_columns(dfp, cols=["a"], max_vars=0, use_markdown=False, use_print=True)
    A Int64
    <BLANKLINE>
    ({}, {})

    >>> showcase_df_columns(dfp, use_markdown=False, use_print=True, dropna=False)  # doctest: +ELLIPSIS +NORMALIZE_WHITESPACE
    A Int64
    a
    1    3
    2    2
    3    1
    Name: count, dtype: int64
    B String
    b
    x       3
    y       2
    ...    1
    Name: count, dtype: int64
    ({}, {})

    Rare/uninformative detection (max_unique_percent=0.34 means values with <=34% share are rare):

    >>> df2 = pd.DataFrame({"x": ["a"]*100 + ["b"]*2 + ["c"]*1})
    >>> r, u = showcase_df_columns(df2, use_markdown=False, use_print=True, max_unique_percent=0.05)  # doctest: +ELLIPSIS +NORMALIZE_WHITESPACE
    X ...
    x
    a    100
    b      2
    c      1
    Name: count, dtype: int64
    >>> sorted(r["x"])
    ['b', 'c']
    >>> "x" in u and u["x"] == 1 - 100/103
    True

    >>> dfp2 = pl.DataFrame({"x": ["a"]*100 + ["b"]*2 + ["c"]*1})
    >>> r, u = showcase_df_columns(dfp2, use_markdown=False, use_print=True, max_unique_percent=0.05)
    X String
    x
    a    100
    b      2
    c      1
    Name: count, dtype: int64
    >>> sorted(r["x"])
    ['b', 'c']
    >>> "x" in u and u["x"] == 1 - 100/103
    True
    """
    if excluded_cols is None:
        excluded_cols = []

    _is_polars = pl is not None and isinstance(df, pl.DataFrame)

    # Whether ANY of this function's stdout output happens. `use_print` used to gate only the one-line
    # dtype header, so a caller after nothing but the returned dicts (a feature-selection loop over
    # hundreds of columns) still got every value-count table -- and, with IPython present, got those
    # tables stripped of the headers that said which column each belonged to.
    # `use_print` defaults to True, so an explicit False is a deliberate "be quiet" request and must
    # win even where IPython is absent. The old `or not HAS_IPYTHON` fallback re-enabled every table
    # on a plain terminal, which is exactly the caller this flag exists for.
    should_print = use_print

    if cols is None or len(cols) == 0:
        cols = df.columns

    excluded_set = set(excluded_cols)
    target_cols = [c for c in cols if c not in excluded_set]

    rare_categories: Dict[Any, Any] = {}
    uninformative_features: Dict[Any, Any] = {}

    if not target_cols:
        return rare_categories, uninformative_features

    # Denominators are taken per column from the value_counts total actually in play, NOT from the
    # frame height: with dropna=True the counts exclude nulls, so dividing by the full height mixed
    # two populations and reported the same "uninformative" fraction for both dropna modes.

    if _is_polars:
        rare_categories, uninformative_features = _showcase_polars_columns(
            df, target_cols, dropna, use_markdown, should_print, max_vars, max_cat_uniq_qty, max_unique_percent
        )
    else:
        if not isinstance(df, pd.DataFrame):  # the polars branch above is the only other DataFrame flavour this function accepts
            raise AssertionError(f"expected pandas DataFrame, got {type(df).__name__}")
        rare_categories, uninformative_features = _showcase_pandas_columns(
            df, target_cols, dropna, use_markdown, should_print, max_vars, max_cat_uniq_qty, max_unique_percent
        )

    return rare_categories, uninformative_features


class FeatureNamer:
    """
    Used to save RAM when building dataframes from dicts with big feature names, by renaming them to small consecutive numbers
    >>> fname = FeatureNamer()
    >>> fname('abc'), fname('abcd'), fname('abc'), fname.rev(0)
    (0, 1, 0, 'abc')
    """

    def __init__(self, initial_values: Optional[Sequence] = None):
        self.fnames_index = 0
        self.fnames: Dict[Any, Any] = {}
        self.revfnames: Dict[Any, Any] = {}
        if initial_values is None:
            initial_values = []
        for name in initial_values:
            self(name)

    def __call__(self, name: str):
        if name not in self.fnames:
            self.fnames[name] = self.fnames_index
            self.revfnames[self.fnames_index] = name
            self.fnames_index += 1
        return self.fnames[name]

    def rev(self, key: int):
        """Return the original feature name previously mapped to the numeric ``key``, or None if unknown."""
        return self.revfnames.get(key)


def share_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``df`` whose columns lie in shared memory, so that worker processes started by ``fork`` read the same bytes instead of copies of their own.

    Keep the result in a global variable and start the workers afterwards; more workers then take no more memory for the data. What one process writes
    into the columns the others see, without any locking. The copy takes as much memory as the frame itself, column after column.

    A frame that is sent to a worker is pickled, and so copied. That is the only way where processes are spawned (Windows and macOS), so the function
    saves nothing there.

    Every column needs a plain numpy dtype: numbers, booleans, dates without a time zone.

    Args:
        df: The frame to copy.

    Returns:
        The copy in shared memory.

    Raises:
        TypeError: a column holds Python objects or has a dtype of pandas' own (text, categories, nullable numbers, dates with a time zone). Such values
            do not lie in one flat buffer; convert the column (to category codes, for example) or leave it out.
    """
    unsupported = [str(label) for label, dtype in zip(df.columns, df.dtypes) if not isinstance(dtype, np.dtype) or dtype.hasobject]
    if unsupported:
        raise TypeError(f"share_dataframe needs plain numpy columns; these cannot lie in shared memory: {', '.join(unsupported)}")

    columns: Dict[int, np.ndarray] = {}
    for position, dtype in enumerate(df.dtypes):
        # Each view keeps its buffer alive. The size is at least one byte, because an empty block cannot be allocated.
        buffer = RawArray(ctypes.c_byte, max(1, len(df) * dtype.itemsize))
        view = np.frombuffer(buffer, dtype=dtype, count=len(df))  # type: ignore[call-overload]  # a ctypes array is a buffer; numpy's stubs do not list it
        view[:] = df.iloc[:, position].to_numpy()
        columns[position] = view

    # Numbered first and named afterwards: labels may repeat. Without copy=False pandas would put the values into private memory again.
    shared = pd.DataFrame(columns, index=df.index, copy=False)
    shared.columns = df.columns
    return shared


def _has_one_value(column: pd.Series) -> Optional[bool]:
    """Whether ``column`` holds at most one distinct value, or None when its values cannot be counted.

    A null counts as a value of its own (``dropna=False``): a column with one observation and nulls (a rare-event indicator) varies, one of nulls only
    does not. ``df != df.iloc[0]`` would never call the latter constant, because NaN differs from NaN.
    """
    try:
        return bool(column.nunique(dropna=False) <= 1)
    except (TypeError, NotImplementedError):  # lists and dicts cannot be hashed, and pyarrow does not count nested values
        return None


def _constant_mask(df: pd.DataFrame, caller: str) -> np.ndarray:
    """For each column of ``df``, by position because labels may repeat: whether it holds at most one distinct value.

    Columns whose values cannot be counted are taken as not constant and are named in one warning.
    """
    verdicts = [(label, _has_one_value(column)) for label, column in df.items()]
    unknown = [label for label, verdict in verdicts if verdict is None]
    if unknown:
        # A caller reads a column that is not reported as "not constant": say so, once.
        logger.warning("%s: could not check %d column(s) (unhashable values), so they count as not constant: %s", caller, len(unknown), unknown)
    return np.array([verdict is True for _, verdict in verdicts], dtype=bool)


def _labels_where(df: pd.DataFrame, mask: np.ndarray) -> list:
    """The labels of the columns that ``mask`` selects by position, each label once.

    Args:
        df: The frame whose columns are labelled.
        mask: One boolean per column.

    Returns:
        The labels of the selected columns.

    Raises:
        ValueError: a label belongs to a selected column and to one that is not, so it cannot stand for the first alone.
    """
    labels = list(dict.fromkeys(df.columns[mask].tolist()))
    if not df.columns.is_unique:
        others = set(df.columns[~mask].tolist())
        ambiguous = [label for label in labels if label in others]
        if ambiguous:
            raise ValueError(
                f"the label(s) {ambiguous} belong to a constant and to a varying column, so a list of labels cannot tell them apart; "
                "rename the columns or use without_constant_columns(), which goes by position"
            )
    return labels


def get_non_stale_columns(df: pd.DataFrame) -> list:
    """
    Returns the names of ``df`` columns whose values DO change (i.e. every column except the
    stale/constant ones). Does NOT mutate ``df`` -- unlike its sibling ``remove_constant_columns``;
    the caller must apply the returned column list itself (``df = df[get_non_stale_columns(df)]``).

    A frame of 0 or 1 rows carries no evidence of staleness, so ALL columns are returned for both.
    A column of unhashable values (lists, dicts) cannot be checked; it is returned, and named in a warning.

    A label shared by several columns is returned once, which selects all of them. If one of them is stale and another is not, the function
    raises ValueError, because no list of labels leaves out only the stale one; :func:`without_constant_columns` can.
    """
    stale = np.zeros(df.shape[1], dtype=bool) if len(df) <= 1 else _constant_mask(df, "get_non_stale_columns")
    kept = _labels_where(df, ~stale)
    if stale.any():
        logger.warning("Found %d stale columns: %s", int(stale.sum()), ",".join(map(str, df.columns[stale])))
    return kept


def remove_stale_columns(df: pd.DataFrame) -> list:
    """Deprecated alias for :func:`get_non_stale_columns` -- kept for backward compatibility.

    Despite the name (mirroring ``remove_constant_columns``, which genuinely mutates its input
    in place), this does NOT remove anything from the caller's DataFrame; it only returns the
    list of non-stale column names. Prefer :func:`get_non_stale_columns`, whose name reflects
    the actual (non-mutating) contract.
    """
    warnings.warn(
        "remove_stale_columns is deprecated and will be removed in a future release; use get_non_stale_columns instead (same non-mutating behavior, name reflects it).",
        DeprecationWarning,
        stacklevel=2,
    )
    return get_non_stale_columns(df)


def get_suspiciously_constant_columns(df: pd.DataFrame) -> list:
    """
    Return names of columns in ``df`` that have at most one distinct value (constant or all-NaN).
    A column of unhashable values (lists, dicts) cannot be checked; it is left out of the result, and named in a warning.

    Counts NaN as a value of its own, like the sibling ``get_non_stale_columns``: a column holding one real
    observation plus nulls (a rare-event indicator) is not constant.

    In a frame of 0 or 1 rows every column has at most one value, which says nothing about the data, so none is returned.

    A label shared by several columns is returned once. If one of them is constant and another is not, the function raises ValueError, because
    dropping the label would take the informative column too; :func:`without_constant_columns` goes by position.
    """
    if len(df) <= 1:
        return []
    return _labels_where(df, _constant_mask(df, "get_suspiciously_constant_columns"))


def _constant_columns_to_drop(df: pd.DataFrame, verbose: bool, prewarm_size: int) -> np.ndarray:
    """For each column of ``df``, by position, whether it is constant (one single value) and has to go, logging the removal when *verbose*.

    For large dataframes (more rows than ``prewarm_size``), constancy is first screened on a ``prewarm_size``-row
    head sample for speed, then any false positives are rejected by checking the full column before dropping.

    Nothing is dropped from a frame of 0 or 1 rows: there every column has one value at most, whatever it means.
    """
    if len(df) <= 1:
        return np.zeros(df.shape[1], dtype=bool)
    constant = _constant_mask(df.head(prewarm_size) if len(df) > prewarm_size else df, "constant columns")
    if len(df) > prewarm_size:
        for position in tqdmu(np.flatnonzero(constant).tolist(), desc="cnst col", leave=False):
            constant[position] = _has_one_value(df.iloc[:, position]) is True

    if constant.any() and verbose:
        labels = df.columns[constant].tolist()
        if len(labels) > 20:
            logger.warning(f"Removing {len(labels):_} constant columns")
        else:
            logger.warning("Removing constant columns %s", labels)
    return constant


def remove_constant_columns(df: pd.DataFrame, verbose: bool = False, prewarm_size: int = 10_000) -> None:
    """
    Drop constant (single-unique-value) columns from ``df`` in place. A frame of 0 or 1 rows keeps all of them.

    For large dataframes (more rows than ``prewarm_size``), constancy is first screened on a ``prewarm_size``-row
    head sample for speed, then any false positives are rejected by checking the full column before dropping.
    Each in-place deletion costs time proportional to the frame's width (about 17 ms per column at 1000 columns on pandas 3.1), so a wide
    frame is cheaper through :func:`without_constant_columns`, which drops every column in one call and returns the frame.
    """
    positions = np.flatnonzero(_constant_columns_to_drop(df, verbose, prewarm_size))
    if not len(positions):
        return
    # pandas deletes by label, and a label may belong to an informative column too, so the columns are numbered while the constant ones are deleted.
    labels = df.columns
    df.columns = pd.RangeIndex(len(labels))
    try:
        for position in positions.tolist():
            del df[position]
    finally:
        df.columns = labels.take(df.columns.to_numpy())  # what is left keeps its label, also after an interruption


def without_constant_columns(df: pd.DataFrame, verbose: bool = False, prewarm_size: int = 10_000) -> pd.DataFrame:
    """``df`` without its constant (single-unique-value) columns, dropped in one call; ``df`` itself is left as it is.

    The same detection as :func:`remove_constant_columns` (including the ``prewarm_size`` head-sample screen and the ``verbose`` log line).
    Dropping 1000 constant columns takes about 0.02 s here against about 17 s for the in-place form.
    """
    return df.take(np.flatnonzero(~_constant_columns_to_drop(df, verbose, prewarm_size)), axis=1)
