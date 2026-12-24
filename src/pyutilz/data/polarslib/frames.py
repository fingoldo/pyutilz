"""Whole-frame polars helpers: constant-column dropping and a pandas-``.info()``-style summary.

Split out of the historical flat ``pyutilz.data.polarslib`` module; re-exported
from the package ``__init__`` to preserve the public import surface.
"""

import textwrap
from collections import Counter
from ._common import cs, logger, pl


def drop_constant_columns(df: pl.DataFrame, max_log_text_width: int = 300, verbose: bool = False) -> pl.DataFrame:
    """Drop numeric columns that hold the same in every row: one number, or nothing at all (null, NaN).

    A missing value counts as a value of its own, as in the pandas function: one observation among nulls is a rare event and stays. In a frame of zero or
    one row nothing can vary, so it is returned as it is.

    Unlike ``pandaslib.frames.remove_constant_columns`` (the conceptually equivalent pandas
    function, which mutates its input DataFrame in place and returns None), polars frames are
    immutable -- this function returns a NEW DataFrame and does NOT touch the caller's ``df``.
    You must capture the return value (``df = drop_constant_columns(df)``); porting a
    `remove_constant_columns(df)`-style call-and-discard from the pandas idiom silently leaves
    the constant columns in place with no error or warning.

    Also importable as :func:`remove_constant_columns` (a plain alias, same function) for
    grep/discoverability against its pandas sibling's name.
    """
    # ----------------------------------------------------------------------------------------------------------------------------
    # Inits
    # ----------------------------------------------------------------------------------------------------------------------------

    all_num_cols = cs.numeric()

    # ----------------------------------------------------------------------------------------------------------------------------
    # Stats
    # ----------------------------------------------------------------------------------------------------------------------------

    stats_expr = [
        all_num_cols.min().name.suffix("_min"),
        all_num_cols.max().name.suffix("_max"),
        all_num_cols.len().name.suffix("_rows"),
        all_num_cols.null_count().name.suffix("_nulls"),
        cs.float().is_nan().sum().name.suffix("_nans"),
    ]

    # A column of nothing but nulls that polars could not give a type is as empty as a numeric one.
    untyped = [name for name, dtype in df.lazy().collect_schema().items() if dtype == pl.Null]
    if untyped and df.lazy().select(pl.len()).collect().item() > 1:
        if verbose:
            logger.warning("Dropping %s columns without any value: %s", len(untyped), textwrap.shorten(", ".join(untyped), width=max_log_text_width))
        df = df.drop(untyped)

    stats_df = df.lazy().select(stats_expr).collect()
    if stats_df.width == 0:
        # No numeric column at all (an all-string/categorical staging frame is an ordinary input): the
        # collected stats frame is 0x0 and .row(0) would raise a raw polars OutOfBoundsError. There is
        # nothing constant to drop, so the frame passes through unchanged.
        return df
    stats = stats_df.row(0, named=True)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Deciding
    # ----------------------------------------------------------------------------------------------------------------------------

    dead_columns = []
    for col in cs.expand_selector(df.head(), all_num_cols):
        rows, missing = stats[f"{col}_rows"], stats[f"{col}_nulls"] + (stats.get(f"{col}_nans") or 0)
        # Exact equality, NOT np.allclose: allclose is a RELATIVE test (rtol=1e-5), so it declared
        # "constant" any column whose spread is under 1e-5 of its own magnitude -- large monotone
        # ids, epoch-microsecond timestamps and prices around 1e9 were silently dropped.
        if rows > 1 and (missing == rows or (missing == 0 and stats[f"{col}_min"] == stats[f"{col}_max"])):
            dead_columns.append(col)
    if dead_columns:
        if verbose:
            logger.warning(
                "Dropping %s columns with no change: %s",
                format(len(dead_columns), "_"),
                textwrap.shorten(", ".join(dead_columns), width=max_log_text_width),
            )
        df = df.drop(dead_columns)

    return df


remove_constant_columns = drop_constant_columns  # discoverability alias, see drop_constant_columns's own docstring


def polars_df_info(df: pl.DataFrame) -> str:
    """Build a pandas-``.info()``-style multi-line summary string for a polars DataFrame (shape, columns, dtype counts, estimated memory usage)."""
    lines = []
    lines.append(f"{type(df)}")
    # "Rows:", not pandas' "RangeIndex: N entries, 0 to N-1": polars has no index at all, so borrowing
    # that line described a structure the frame does not have and invited readers to reason about
    # index alignment / reindexing semantics that simply do not exist here.
    lines.append(f"Rows: {df.height}")
    if df.width > 0:
        first_col = df.columns[0]
        last_col = df.columns[-1]
        lines.append(f"Columns: {df.width} entries, {first_col} to {last_col}")
    else:
        lines.append("Columns: 0 entries")
    dtype_counts = Counter(str(dtype) for dtype in df.dtypes)
    dtype_str = ", ".join(f"{dtype}({count})" for dtype, count in sorted(dtype_counts.items()))
    lines.append(f"dtypes: {dtype_str}")
    # Auto-scale like pandas' .info() does: a hardcoded "GB" reported "0.0+ GB" for every frame
    # under ~50 MB, i.e. for essentially all interactive use.
    size = float(df.estimated_size(unit="b"))
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            break
        size /= 1024.0
    lines.append(f"memory usage: {size:.1f}+ {unit}")
    return "\n".join(lines)
