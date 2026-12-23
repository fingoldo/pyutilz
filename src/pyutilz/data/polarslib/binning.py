"""Discretization and information-theoretic feature scoring in polars: uniform binning with
Tukey-fence outlier clipping, Shannon entropy and mutual information over binned columns.

Split out of the historical flat ``pyutilz.data.polarslib`` module; re-exported
from the package ``__init__`` to preserve the public import surface.
"""

import math

from ._common import (
    Any,
    Dict,
    Optional,
    Tuple,
    cs,
    logger,
    np,
    pl,
    textwrap,
    concat_horizontal_ragged,
)
from .columns import clean_numeric

# PROJECT IDIOM for a re-export package's submodules (see also pyutilz/data/pandaslib/frames.py and
# pyutilz/text/strings/_logproxy.py, which apply the same rule):
#   `import <parent> as _facade`   -- ALLOWED, and load-bearing.
#   `from <parent> import <name>`  -- FORBIDDEN at module top level.
# A re-export package's __init__ imports its submodules, so a submodule importing the parent back is
# a genuine cycle. Plain `import x` binds the PARTIALLY-INITIALISED sys.modules entry and defers every
# attribute lookup to call time, so it survives; `from x import name` needs the name to exist at import
# time and raises "cannot import name ... (most likely due to a circular import)". Deferring the lookup
# is also what makes the name patchable: a test patching `pyutilz.data.polarslib.clean_ram` is seen here,
# where a from-import would have snapshotted the original function.
import pyutilz.data.polarslib as _facade  # patchable-name indirection for clean_ram/is_cuda_available/check_cpu_flag

# Decimal is a comparatively late addition to polars, and the oldest release installable on the 3.8 floor
# predates it; read via getattr so this module keeps importing where the dtype does not exist (there being
# no Decimal column to special-case in that case).
_DECIMAL_DTYPE = getattr(pl, "Decimal", None)

# ----------------------------------------------------------------------------------------------------------------------------
# FS in polars
# ----------------------------------------------------------------------------------------------------------------------------


def _group_freqs(bins: pl.DataFrame, cols, drop_nulls: bool = False) -> Any:
    """Empirical frequency array (sums to 1) for a group-by of ``cols`` (a column name or a list
    of column names) over ``bins``.

    2026-08-02 near-duplicate-function-body finding: entropy_for_column and mi_for_column
    independently duplicated this group_by-then-normalize step (single-column for the marginal,
    two-column for the joint); extracted alongside ``_shannon_entropy`` below.

    With ``drop_nulls=False`` (the default, preserving historical behavior) polars ``group_by``
    emits null as its own group, so missingness contributes real probability mass to the entropy.
    Pass ``drop_nulls=True`` to restrict the estimate to fully-observed rows instead.
    """
    # Under names of our own: the column with the counts must not meet one of the caller's with the same name.
    bins = bins.select(pl.col(col).alias(f"key{i}") for i, col in enumerate([cols] if isinstance(cols, str) else cols))
    if drop_nulls:
        bins = bins.drop_nulls()
    if len(bins) == 0:
        return np.empty(0, dtype=np.float64)
    return bins.group_by(bins.columns).agg(rows=pl.len())["rows"].to_numpy() / len(bins)


def _shannon_entropy(freqs: Any) -> float:
    """Shannon entropy (in nats) of a discrete frequency distribution that sums to 1."""
    return float(-np.sum(freqs * np.log(freqs)))  # float(): np.sum over an Any operand returns np.floating, not the declared float


def entropy_for_column(bins: pl.DataFrame, col: str, drop_nulls: bool = False) -> float:
    """Compute the Shannon entropy (in nats) of the discrete (already-binned) values in ``bins[col]``.

    By default null is counted as its own bin category and so adds probability mass of its own
    (``bin_numerical_columns`` only guarantees null-free bins when ``fill_nulls=True``); pass
    ``drop_nulls=True`` to measure the observed values only.
    """
    return _shannon_entropy(_group_freqs(bins, col, drop_nulls=drop_nulls))


def mi_for_column(bins: pl.DataFrame, entropies: dict, col: str, target_col: str, drop_nulls: bool = False) -> float:
    """Compute the mutual information between binned columns ``col`` and ``target_col``, using precomputed marginal entropies
    from ``entropies`` and the joint entropy of the two columns (mi = H(col) + H(target) - H(col, target)).

    ``drop_nulls`` mirrors :func:`entropy_for_column`: with the default False, missingness is a
    category of its own and a feature whose only signal is its null pattern scores as informative.
    Pass True to score observed rows only -- note that in that mode the precomputed ``entropies``
    are IGNORED and both marginals are recomputed locally, because the identity
    ``mi = H(x) + H(y) - H(x, y)`` only holds when all three terms come from the same sample.
    Per-column marginals dropped nulls per column, so H(x), H(y) and H(x, y) were estimated on
    three different row populations and the result could exceed min(H(x), H(y)) -- impossible for
    a mutual information, and it ranked columns with complementary missingness highest.
    """
    if drop_nulls:
        complete = bins.drop_nulls(subset=[col, target_col])
        h_col = _shannon_entropy(_group_freqs(complete, col))
        h_target = _shannon_entropy(_group_freqs(complete, target_col))
        joint_entropy = _shannon_entropy(_group_freqs(complete, [col, target_col]))
    else:
        h_col, h_target = float(entropies[col]), float(entropies[target_col])
        joint_entropy = _shannon_entropy(_group_freqs(bins, [col, target_col]))
    return h_target + h_col - joint_entropy


_BIN_DTYPE_MAX: Dict[Any, int] = {
    pl.Int8: 127,
    pl.Int16: 32767,
    pl.Int32: 2147483647,
    pl.Int64: 9223372036854775807,
    pl.UInt8: 255,
    pl.UInt16: 65535,
    pl.UInt32: 4294967295,
    pl.UInt64: 18446744073709551615,
}


def _decimal_columns(df: pl.DataFrame) -> set:
    """Names of ``df``'s Decimal columns (empty where the installed polars has no Decimal dtype)."""
    if _DECIMAL_DTYPE is None:
        return set()
    return {name for name, dtype in df.collect_schema().items() if dtype == _DECIMAL_DTYPE}


def _float_binning_inputs(col_expr: pl.Expr, min_val: Any, max_val: Any, is_decimal: bool) -> Tuple[pl.Expr, Any, Any]:
    """The binning expression and its bounds, with a Decimal column cast to Float64.

    Same reason as the ``n_unique`` cast further up, one operation over: polars refuses ``.floor()`` on a
    Decimal column ("floor can only be used on numeric types") on the versions installable on the 3.8
    floor, and a SQL NUMERIC read via ``pl.read_database`` arrives as exactly that. The cast is
    value-preserving for these widths, so every step below (subtract the minimum, divide by the bin width,
    floor) takes the identical path a float column takes and a value lands in the same bin. The bounds are
    floated with it: they were read off the Decimal column, and a ``decimal.Decimal`` mixed into an
    expression over a Float64 column is what raises next. A non-Decimal column passes through untouched,
    keeping its own dtype rather than being widened by a blanket cast.
    """
    if not is_decimal:
        return col_expr, min_val, max_val
    return col_expr.cast(pl.Float64), float(min_val), float(max_val)


def _integer_binning_inputs(col_expr: pl.Expr, min_val: Any, max_val: Any) -> Tuple[pl.Expr, Any, Any]:
    """The binning expression of an integer column and its bounds, in a type where ``value - min_val`` cannot wrap around.

    In the column's own type it can: 100 - (-100) is -56 in Int8, which would put the largest values into the first bin.
    The 64-bit integers come first because they also keep apart ids of 19 digits that Float64 would merge. Float64 serves
    the spans that neither of them holds, and the fractional bounds of a clipped column.
    """
    if isinstance(min_val, int) and isinstance(max_val, int):
        if min_val >= 0 and max_val < 2**64:
            return col_expr.cast(pl.UInt64), min_val, max_val
        if min_val >= -(2**63) and max_val < 2**63 and max_val - min_val < 2**63:
            return col_expr.cast(pl.Int64), min_val, max_val
    return col_expr.cast(pl.Float64), float(min_val), float(max_val)


def _resolve_bin_dtype(bin_dtype: Any, num_bins: int, verbose: bool) -> Any:
    """Return ``bin_dtype``, widened to the smallest signed integer type that can hold ``num_bins - 1``."""
    needed_max = num_bins - 1
    if bin_dtype in _BIN_DTYPE_MAX and needed_max > _BIN_DTYPE_MAX[bin_dtype]:
        for candidate in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
            if needed_max <= _BIN_DTYPE_MAX[candidate]:
                if verbose:
                    logger.warning("bin_dtype=%s can't hold num_bins-1=%s; auto-widening to %s", bin_dtype, needed_max, candidate)
                return candidate
        raise ValueError(f"num_bins={num_bins} exceeds the range even of Int64 bin_dtype")
    return bin_dtype


def _log_progress(verbose: bool, message: str) -> None:
    """Log a progress message when verbosity is above 1."""
    if verbose > 1:
        logger.info(message)


def _select_binning_columns(
    df: pl.DataFrame,
    target_columns: list,
    exclude_columns: list,
    binned_targets: Optional[pl.DataFrame],
    verbose: bool,
) -> tuple:
    """Return ``(existing_target_columns, all_num_cols)``: the targets to bin and the selector of the numeric columns to bin."""
    # Get existing columns from dataframe schema (works for both DataFrame and LazyFrame)
    df_columns = set(df.collect_schema().names()) if hasattr(df, "collect_schema") else set(df.columns)

    # Keep the targets that exist in the dataframe and are not excluded from binning, each of them once
    existing_target_columns = [col for col in dict.fromkeys(target_columns) if col in df_columns and col not in exclude_columns]
    missing = set(target_columns) - set(existing_target_columns)
    if missing and verbose:
        logger.warning("Ignoring %s target columns that are excluded or not found in dataframe: %s", len(missing), missing)

    all_num_cols = cs.numeric()
    if exclude_columns:
        existing_exclude = [col for col in exclude_columns if col in df_columns]
        if existing_exclude:
            all_num_cols = all_num_cols - cs.by_name(existing_exclude)
    if binned_targets is not None and existing_target_columns:
        all_num_cols = all_num_cols - cs.by_name(existing_target_columns)
    return existing_target_columns, all_num_cols


def _warn_about_constant_targets(columns: list) -> None:
    """Say which targets have the same value everywhere: every score computed against them will be zero."""
    if columns:
        logger.warning("Target columns with no change, nothing can be learned about them: %s", ", ".join(columns))


def _encode_boolean_targets(df: pl.DataFrame, target_columns: list) -> pl.DataFrame:
    """Turn every Boolean target into 0 and 1, so that it is binned like a numeric target with these two values."""
    schema = df.collect_schema()
    boolean = [col for col in target_columns if schema[col] == pl.Boolean]
    return df.with_columns(pl.col(boolean).cast(pl.Int8)) if boolean else df


def _category_target_expressions(df: pl.DataFrame, target_columns: list, bin_dtype: Any, fill_nulls: bool, verbose: bool) -> dict:
    """Expression giving each class of a text or category target a bin id of its own, in the sorted order of the classes.

    Such a target is never merged into ``num_bins`` ranges, so the type of its ids is widened when there are many classes.
    With ``fill_nulls`` the missing values form one more class. A target of any other kind (a date, a list) raises ValueError.
    """
    schema = df.collect_schema()
    numeric = set(cs.expand_selector(df.head(), cs.numeric()))
    columns = [col for col in target_columns if col not in numeric]
    for col in columns:
        if schema[col] not in (pl.String, pl.Categorical, pl.Enum):
            raise ValueError(f"Cannot bin target column {col!r} of type {schema[col]}: convert it to a number, a Boolean or text first.")
    if not columns:
        return {}
    class_counts = df.lazy().select(pl.col(columns).n_unique()).collect().row(0, named=True)
    _warn_about_constant_targets([col for col in columns if class_counts[col] < 2])
    expressions = {}
    for col in columns:
        codes = pl.col(col).cast(pl.String).rank("dense") - 1
        if fill_nulls:
            codes = codes.fill_null(class_counts[col] - 1)  # n_unique counts null as a value, so this id follows the last class
        expressions[col] = codes.cast(_resolve_bin_dtype(bin_dtype, class_counts[col], verbose)).alias(col)
    return expressions


def _compute_binning_stats(
    df: pl.DataFrame,
    all_num_cols: Any,
    clean_features: bool,
    clean_targets: bool,
    binned_targets: Optional[pl.DataFrame],
    existing_target_columns: list,
) -> dict:
    """Collect min, max and (when clipping may apply) the Q1/Q3 quartiles of the selected columns in one pass.

    NaN takes no part in the quartiles. polars sorts it above every number, so in a column that is a quarter NaN the third
    quartile would be NaN, and no value would ever count as an outlier.
    """
    stats_expr = [
        all_num_cols.min().name.suffix("_min"),
        all_num_cols.max().name.suffix("_max"),
    ]
    if clean_features or (clean_targets and binned_targets is None and existing_target_columns):
        quantile_cols = all_num_cols if clean_features else all_num_cols & cs.by_name(existing_target_columns)
        exact_cols: Any = quantile_cols - cs.float()
        # polars 1.0 has no quantile for Decimal: the quartiles are read off a Float64 view when the frame has Decimal columns.
        if _decimal_columns(df):
            exact_cols = exact_cols.cast(pl.Float64)
        for cols in (exact_cols, (quantile_cols & cs.float()).fill_nan(None)):
            stats_expr.extend(
                [
                    cols.quantile(0.25).name.suffix("_q1"),
                    cols.quantile(0.75).name.suffix("_q3"),
                ]
            )
    stats_df = df.lazy().select(stats_expr).collect()

    stats: dict
    if len(stats_df) > 0:
        stats = stats_df.row(0, named=True)
    else:
        stats = {}
    return stats


def _find_no_change_columns(df: pl.DataFrame, all_num_cols: Any, stats: dict) -> list:
    """Columns whose min equals max, or that hold nothing but nulls or NaN, i.e. carry no information."""
    dead_columns = []
    for col in cs.expand_selector(df.head(), all_num_cols):
        min_val, max_val = stats.get(f"{col}_min"), stats.get(f"{col}_max")
        if (min_val is None or max_val is None) or min_val == max_val or (isinstance(min_val, float) and math.isnan(min_val)):
            dead_columns.append(col)
    return dead_columns


def _drop_no_change_columns(
    df: pl.DataFrame,
    dead_columns: list,
    columns_to_drop: list,
    verbose: bool,
    max_log_text_width: int,
    free_ram: bool,
) -> pl.DataFrame:
    """Report and drop the no-change columns (a no-op when there are none); ``free_ram`` also releases memory after the drop."""
    if not dead_columns:
        return df
    if verbose:
        logger.warning(
            "Dropping %s columns with no change: %s",
            format(len(dead_columns), "_"),
            textwrap.shorten(", ".join(dead_columns), width=max_log_text_width),
        )
    df = df.drop(dead_columns)
    columns_to_drop.extend(dead_columns)
    if free_ram:
        _facade.clean_ram()
    return df


def _finite_extremes(df: pl.DataFrame, columns: list, stats: dict) -> dict:
    """Smallest and largest finite value of every column of ``columns`` that also holds an infinite one, as ``{column: (low, high)}``.

    The quartiles of these columns in ``stats`` are replaced by those of their finite values, or a quarter of infinite values
    would make a quartile infinite and leave the column without usable fences.
    """
    infinite = [col for col in columns if any(isinstance(stats[f"{col}_{field}"], float) and math.isinf(stats[f"{col}_{field}"]) for field in ("min", "max"))]
    if not infinite:
        return {}
    expressions = []
    for col in infinite:
        finite = pl.col(col).filter(pl.col(col).is_finite())
        for field, value in (("min", finite.min()), ("max", finite.max()), ("q1", finite.quantile(0.25)), ("q3", finite.quantile(0.75))):
            expressions.append(value.alias(f"{col}_{field}"))
    found = df.lazy().select(expressions).collect().row(0, named=True)
    for col in infinite:
        stats[f"{col}_q1"], stats[f"{col}_q3"] = found[f"{col}_q1"], found[f"{col}_q3"]
    return {col: (found[f"{col}_min"], found[f"{col}_max"]) for col in infinite if found[f"{col}_min"] is not None}


def _clip_bounds(col: str, stats: dict, tukey_fences_multiplier: float, finite_extremes: Optional[tuple] = None) -> Optional[tuple]:
    """Tukey-fence bounds of ``col`` when it has outliers (updating ``stats`` to the fences), otherwise None.

    ``finite_extremes`` is given for a column with infinite values and bounds them when the fences cannot: in a column that is
    mostly one number both fences are that number, and clipping to them would erase every other value.
    """
    q1, q3 = stats.get(f"{col}_q1"), stats.get(f"{col}_q3")
    min_val, max_val = stats.get(f"{col}_min"), stats.get(f"{col}_max")
    if q1 is None and min_val is not None and math.isinf(min_val):
        return None  # -inf and +inf only: there is nothing finite to clip them to
    assert (
        q1 is not None and q3 is not None and min_val is not None and max_val is not None
    ), f"stats missing quantile/min/max entries for column {col!r} -- stats_expr and target_cols disagree"

    iqr = q3 - q1

    lower_fence = q1 - tukey_fences_multiplier * iqr
    upper_fence = q3 + tukey_fences_multiplier * iqr

    if not upper_fence > lower_fence:
        if finite_extremes is None:
            return None
        lower_fence, upper_fence = finite_extremes
    is_outlier = False
    lower_bound = min_val
    upper_bound = max_val
    if max_val > upper_fence:
        stats[f"{col}_max"] = upper_fence
        upper_bound = upper_fence
        is_outlier = True
    if min_val < lower_fence:
        stats[f"{col}_min"] = lower_fence
        lower_bound = lower_fence
        is_outlier = True
    return (lower_bound, upper_bound) if is_outlier else None


def _should_clip_column(col: str, clean_features: bool, clean_targets: bool, existing_target_columns: list) -> bool:
    """Whether ``col`` is in scope for outlier clipping given the feature/target cleaning flags."""
    if not clean_targets and col in existing_target_columns:
        return False
    if not clean_features and clean_targets and col not in existing_target_columns:
        return False
    return True


def _compute_clips(
    df: pl.DataFrame,
    all_num_cols: Any,
    stats: dict,
    clean_features: bool,
    clean_targets: bool,
    existing_target_columns: list,
    tukey_fences_multiplier: float,
) -> tuple:
    """Outlier clip expressions, their public bounds, and the finite extremes of the columns with infinite values.

    Covers every column in scope; ``stats`` is updated to the fences.
    """
    public_clips: dict = {}
    clips: dict = {}
    finite_extremes: dict = {}
    if clean_features or clean_targets:
        in_scope = [
            col for col in cs.expand_selector(df.head(), all_num_cols) if _should_clip_column(col, clean_features, clean_targets, existing_target_columns)
        ]
        finite_extremes = _finite_extremes(df, in_scope, stats)
        for col in in_scope:
            bounds = _clip_bounds(col, stats, tukey_fences_multiplier, finite_extremes.get(col))
            if bounds is not None:
                _set_clip(col, bounds, public_clips, clips)
    return public_clips, clips, finite_extremes


def _set_clip(col: str, bounds: tuple, public_clips: dict, clips: dict) -> None:
    """Record that ``col`` is clipped to ``bounds``."""
    lower_bound, upper_bound = bounds
    public_clips[col] = dict(lower_bound=lower_bound, upper_bound=upper_bound)
    clips[col] = pl.col(col).clip(lower_bound=lower_bound, upper_bound=upper_bound)


def _drop_low_nunique_clips(
    df: pl.DataFrame,
    clips: dict,
    public_clips: dict,
    stats: dict,
    orig_stats: dict,
    min_nuniques_to_clip: int,
    finite_extremes: dict,
) -> list:
    """Remove clips of columns with too few distinct values (restoring their original bounds); returns the skipped columns.

    Infinite values stay clipped even there, to the finite extremes: no bins can be made with an infinite bound.
    """
    skipped_clips: list = []
    if min_nuniques_to_clip:
        # do not apply clipping if # of unique values is too low (under 10)
        # Cast before counting: older polars refuses n_unique on Decimal, and the count is
        # identical either way because the cast is value-preserving for the widths used here.
        n_uniques_dict = df.lazy().select(pl.col(clips.keys()).cast(pl.Float64).n_unique()).collect().row(0, named=True)
        for col, nuniques in n_uniques_dict.items():
            if nuniques < min_nuniques_to_clip and col in finite_extremes:
                stats[f"{col}_min"], stats[f"{col}_max"] = finite_extremes[col]
                _set_clip(col, finite_extremes[col], public_clips, clips)
            elif nuniques < min_nuniques_to_clip:
                for field in "min max".split():
                    stats[f"{col}_{field}"] = orig_stats[f"{col}_{field}"]
                skipped_clips.append(col)
                del public_clips[col]
                del clips[col]
    return skipped_clips


def _report_clipping(clips: dict, skipped_clips: list, min_nuniques_to_clip: int, verbose: bool, max_log_text_width: int) -> None:
    """Log which columns are clipped and which were skipped for having too few unique values."""
    if not verbose:
        return
    if clips:
        logger.warning(
            "Clipping %s columns with outliers: %s",
            format(len(clips), "_"),
            textwrap.shorten(", ".join(clips.keys()), width=max_log_text_width),
        )
    if skipped_clips:
        logger.warning(
            "Clipping of %s columns skipped due to nuniques<%s: %s",
            format(len(skipped_clips), "_"),
            format(min_nuniques_to_clip, "_"),
            textwrap.shorten(", ".join(skipped_clips), width=max_log_text_width),
        )


def _bin_expression(
    col: str,
    clip_expr: pl.Expr,
    min_val: Any,
    max_val: Any,
    num_bins: int,
    bin_dtype: Any,
    fill_nulls: bool,
    fill_nans: bool,
    cols_with_nulls: list,
    cols_with_floats: list,
    cols_with_decimals: set,
) -> pl.Expr:
    """Expression mapping ``col`` onto ``num_bins`` uniform integer bin ids between ``min_val`` and ``max_val``."""
    if col in cols_with_floats or col in cols_with_decimals:
        col_expr, min_val, max_val = _float_binning_inputs(clip_expr, min_val, max_val, col in cols_with_decimals)
    else:
        col_expr, min_val, max_val = _integer_binning_inputs(clip_expr, min_val, max_val)
    # An infinite bound (a -inf/+inf observed value on a column that was not clipped) makes bin_width inf and
    # every (x - min) / bin_width a NaN, which then folds silently into bin 0. Refuse rather than bin garbage.
    if not (math.isfinite(float(min_val)) and math.isfinite(float(max_val))):
        raise ValueError(
            f"Cannot bin column {col!r}: its observed bounds [{min_val}, {max_val}] are not finite. "
            "Enable clean_features/clean_targets so Tukey clipping bounds the infinite values, or drop them first."
        )
    bin_width = (max_val - min_val) / num_bins
    if fill_nulls and (col in cols_with_nulls):
        col_expr = col_expr.fill_null(min_val)
    if fill_nans and (col in cols_with_floats):
        col_expr = clean_numeric(col_expr, nans_filler=min_val)

    binned_col = ((col_expr - min_val) / bin_width).floor()
    if col in cols_with_floats:
        # Bin 0 is where the column's true minimum lands, so folding NaN into it makes a missing
        # value indistinguishable from the smallest real observation -- and it used to happen even
        # with fill_nans=False, which is exactly what that flag asks not to happen. With filling on,
        # clean_numeric above has already mapped NaN to min_val (hence bin 0) so this is a no-op
        # agreeing with that path; with filling off, NaN becomes null, matching what fill_nulls=False
        # yields for a missing value and what .cast() needs to not raise on NaN.
        binned_col = binned_col.fill_nan(0 if fill_nans else None)
    return binned_col.clip(0, num_bins - 1).cast(bin_dtype)


def _one_bin_expression(col: str, bin_dtype: Any, fill_nulls: bool, fill_nans: bool, is_float: bool) -> pl.Expr:
    """Bin 0 for every row of a column that does not vary; a missing value stays missing unless it is to be filled."""
    bins = pl.col(col).is_null().cast(bin_dtype) * 0
    if not fill_nulls:
        bins = pl.when(pl.col(col).is_not_null()).then(bins)
    if is_float and not fill_nans:
        bins = pl.when(pl.col(col).is_nan().fill_null(False)).then(None).otherwise(bins)
    return bins.alias(col)


def _bin_expressions(
    df: pl.DataFrame,
    all_num_cols: Any,
    stats: dict,
    clips: dict,
    num_bins: int,
    bin_dtype: Any,
    fill_nulls: bool,
    fill_nans: bool,
    binned_targets: Optional[pl.DataFrame],
    existing_target_columns: list,
    cols_with_nulls: list,
    cols_with_floats: list,
    cols_with_decimals: set,
) -> tuple:
    """Binning expressions for every column that still varies, plus the features found to be constant.

    A target that clipping made constant keeps its place, with every value in bin 0.
    """
    bin_expressions: list = []
    dead_columns: list = []
    for col in cs.expand_selector(df.head(), all_num_cols):
        if binned_targets is not None and col in existing_target_columns:
            continue

        # Calculate bin edges based on min and max values
        min_val = stats.get(f"{col}_min")
        max_val = stats.get(f"{col}_max")
        assert min_val is not None and max_val is not None, f"stats missing min/max entries for column {col!r}"

        if min_val == max_val:
            if col in existing_target_columns:
                bin_expressions.append(_one_bin_expression(col, bin_dtype, fill_nulls, fill_nans, col in cols_with_floats))
            else:
                dead_columns.append(col)
            continue
        bin_expressions.append(
            _bin_expression(
                col,
                clips.get(col, pl.col(col)),
                min_val,
                max_val,
                num_bins,
                bin_dtype,
                fill_nulls,
                fill_nans,
                cols_with_nulls,
                cols_with_floats,
                cols_with_decimals,
            )
        )
    return bin_expressions, dead_columns


def bin_numerical_columns(
    df: pl.DataFrame,
    target_columns: list,
    binned_targets: Optional[pl.DataFrame] = None,
    clean_features: bool = True,
    clean_targets: bool = True,
    num_bins: int = 10,
    bin_dtype: Any = pl.Int8,
    exclude_columns: Optional[list] = None,
    min_nuniques_to_clip: int = 10,
    tukey_fences_multiplier: float = 3.0,
    fill_nulls: bool = True,
    fill_nans: bool = True,
    max_log_text_width: int = 300,
    verbose: bool = False,
) -> Tuple[pl.DataFrame, Optional[pl.DataFrame], dict, list, dict]:
    """Computes min, max, and quantiles of all numerical columns in one go.
    Decides which are outliers and adds clipping.
    Converts values into integer uniform bin ids.
    Suggest for dropping columns that do not change.

    Every target found in ``df`` is in the result, whatever its kind. A Boolean target is binned as 0 and 1. Each class of a
    text or category target gets a bin id of its own. A target that does not vary has all its values in bin 0, with a warning,
    and is not suggested for dropping. A target of another kind, such as a date, raises ValueError.

    Returns the bins of all columns, the bins of the targets, the bounds of the clipped columns, the columns to drop and the
    statistics used.
    """
    exclude_columns = [] if exclude_columns is None else exclude_columns
    bin_dtype = _resolve_bin_dtype(bin_dtype, num_bins, verbose)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Inits
    # ----------------------------------------------------------------------------------------------------------------------------

    columns_to_drop: list = []
    existing_target_columns, all_num_cols = _select_binning_columns(df, target_columns, exclude_columns, binned_targets, verbose)
    target_expressions: dict = {}  # of the targets that are not cut into ranges: one bin per class, or a single bin
    if binned_targets is None:
        df = _encode_boolean_targets(df, existing_target_columns)
        target_expressions = _category_target_expressions(df, existing_target_columns, bin_dtype, fill_nulls, verbose)
    numeric_targets = [col for col in existing_target_columns if col not in target_expressions]

    _facade.clean_ram()

    # ----------------------------------------------------------------------------------------------------------------------------
    # Compute stats for every column
    # ----------------------------------------------------------------------------------------------------------------------------

    _log_progress(verbose, "Computing Min/Max/Quantiles...")
    stats = _compute_binning_stats(df, all_num_cols, clean_features, clean_targets, binned_targets, numeric_targets)
    orig_stats = stats.copy()

    _facade.clean_ram()

    # ----------------------------------------------------------------------------------------------------------------------------
    # Features with no change (min==max) are reported & dropped.
    # ----------------------------------------------------------------------------------------------------------------------------

    dead_columns = _find_no_change_columns(df, all_num_cols, stats)
    constant_targets = [col for col in dead_columns if col in numeric_targets]
    if constant_targets:
        _warn_about_constant_targets(constant_targets)
        all_num_cols = all_num_cols - cs.by_name(constant_targets)
        dead_columns = [col for col in dead_columns if col not in constant_targets]
        float_columns = cs.expand_selector(df.head(), cs.float())
        for col in constant_targets:
            target_expressions[col] = _one_bin_expression(col, bin_dtype, fill_nulls, fill_nans, col in float_columns)
    df = _drop_no_change_columns(df, dead_columns, columns_to_drop, verbose, max_log_text_width, free_ram=True)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Outliers are clipped & reported.
    # ----------------------------------------------------------------------------------------------------------------------------

    public_clips, clips, finite_extremes = _compute_clips(df, all_num_cols, stats, clean_features, clean_targets, numeric_targets, tukey_fences_multiplier)
    if clips:
        skipped_clips = _drop_low_nunique_clips(df, clips, public_clips, stats, orig_stats, min_nuniques_to_clip, finite_extremes)
        _report_clipping(clips, skipped_clips, min_nuniques_to_clip, verbose, max_log_text_width)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Binning performed.
    # ----------------------------------------------------------------------------------------------------------------------------

    _log_progress(verbose, "Binning columns...")

    # collect_schema().len() rather than .width: on a LazyFrame the latter emits a PerformanceWarning
    # for resolving the schema it resolves anyway.
    if df.collect_schema().len() == 0:
        # Every column was constant (a 1-row frame is constant by construction) or the frame came in
        # empty. Nothing left to bin: the null_count/selector reads below would collect to a 0-row
        # 0-column frame and .row(0) would raise a raw polars OutOfBoundsError the caller can't
        # distinguish from a polars bug.
        return pl.DataFrame(), binned_targets, public_clips, columns_to_drop, stats

    # Needed whether or not fill_nans is set: only float columns can hold NaN at all, so they are also
    # the only ones the NaN handling below may touch. cs.numeric() includes Decimal, for which every
    # NaN predicate (is_nan/is_not_nan, and therefore fill_nan) raises InvalidOperationError -- a
    # Decimal column is what pl.read_database returns for a SQL NUMERIC, i.e. an entirely ordinary input.
    cols_with_nulls = [key for key, value in df.lazy().select(pl.all().null_count()).collect().row(0, named=True).items() if value > 0] if fill_nulls else []
    cols_with_floats = cs.expand_selector(df.head(), all_num_cols & cs.float())
    # Decimal is likewise unusable with `.floor()` below, and integers are not safe to subtract in their own type:
    # see `_float_binning_inputs` and `_integer_binning_inputs`.
    cols_with_decimals = _decimal_columns(df)

    bin_expressions, dead_columns = _bin_expressions(
        df,
        all_num_cols,
        stats,
        clips,
        num_bins,
        bin_dtype,
        fill_nulls,
        fill_nans,
        binned_targets,
        numeric_targets,
        cols_with_nulls,
        cols_with_floats,
        cols_with_decimals,
    )
    bin_expressions.extend(target_expressions.values())
    df = _drop_no_change_columns(df, dead_columns, columns_to_drop, verbose, max_log_text_width, free_ram=False)

    # Apply all binning expressions in parallel
    bins = df.lazy().select(bin_expressions).collect()
    _facade.clean_ram()

    if binned_targets is not None:
        bins = concat_horizontal_ragged([bins, binned_targets], rechunk=True)
    elif existing_target_columns:
        binned_targets = bins.select(cs.by_name(existing_target_columns)).clone()

    return bins, binned_targets, public_clips, columns_to_drop, stats
