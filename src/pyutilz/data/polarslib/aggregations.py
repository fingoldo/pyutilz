"""Polars aggregate feature engineering: concentrations, weighted and EWM aggregates, polars-ds statistics, and the builder
of the feature expressions that ``ts_features.create_ts_features_polars`` computes over time windows.

Split out of the historical flat ``pyutilz.data.polarslib`` module; re-exported
from the package ``__init__`` to preserve the public import surface.
"""

from ._common import (
    Any,
    Iterable,
    Optional,
    POLARS_DEFAULT_NUMAGGS,
    POLARS_DEFAULT_QUANTILES,
    cs,
    logger,
    pl,
    explode_keeping_empty_as_null,
    list_as_struct,
)
from typing import Callable, List, Tuple
from ._polars_ds_features import _corr_exprs, _linreg_exprs, _load_polars_ds, _pds_stat_exprs, _report_missing_polars_ds
from .columns import _as_float, apply_agg_func_safe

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


def compute_concentrations(
    groupby_object: Any,
    entity: str,
    entity_name: str,
    by: str,
    groupby_columns: tuple,
    top_n: int = 2,
    return_ids: bool = True,
    return_values: bool = True,
    sort_by_concentration: bool = True,
    add_mean_concentration: bool = True,
    dtype: Any = pl.Float64,
    fields_remap: Optional[dict] = None,
) -> pl.DataFrame:
    """Computes within a group_by (dynamic or rolling), for example, concentrations of customers by total volume of their sales.
    groupby_columns must include both group_byand index_column arguments passed to group_by_dynamic.

    Entities with equal shares are ordered by ``entity``, so that the same data give the same top entities.

    Ensuring sortedness after top_k_by is messy (requires zipping lists etc), so using sort+head instead."""

    assert return_ids or return_values  # nosec B101 - internal API-misuse guard: caller must request at least one output kind, not a security boundary

    if not fields_remap:
        fields_remap = {}

    label = f"{entity_name}-by-{fields_remap.get(by,by)}"

    columns_to_unnest = []
    unnest_rules = []

    exprs = []
    if return_ids:
        exprs.append(pl.col(entity_name).alias(f"{label}"))
        columns_to_unnest.append(list_as_struct(label, [f"{label}_top{i+1}" for i in range(top_n)]))
        unnest_rules.append(f"{label}")
    if return_values:
        exprs.append(pl.col("rel_total_by").alias(f"{label}_r{fields_remap.get(by,by)}"))

        if add_mean_concentration:
            columns_to_unnest.append(pl.col(f"{label}_r{fields_remap.get(by,by)}").list.mean().cast(dtype).alias(f"{label}_top{top_n}_avg_conc"))

        columns_to_unnest.append(list_as_struct(f"{label}_r{fields_remap.get(by,by)}", [f"{label}_top{i+1}_conc" for i in range(top_n)]))

        unnest_rules.append(f"{label}_r{fields_remap.get(by,by)}")

    df = (
        explode_keeping_empty_as_null(groupby_object.agg(entity, by), entity_name, by)
        .group_by(*groupby_columns, entity_name)
        .agg(total_by=_as_float(by).sum())
        # A zero or null group total has no share to rank (0/0 would be NaN), so its share is 0.0. A top_k_by group_by could replace the sort + head below; head() keeps the row order.
        .with_columns(rel_total_by=pl.when(pl.sum("total_by").over(groupby_columns) != 0).then(pl.col("total_by") / pl.sum("total_by").over(groupby_columns)).otherwise(0.0))
        .sort(
            *groupby_columns,
            *(["rel_total_by"] if sort_by_concentration else []),
            entity_name,
            descending=[*[False] * len(groupby_columns), *([True] if sort_by_concentration else []), False],
        )
        .group_by(groupby_columns, maintain_order=True)
        .head(top_n)
        .group_by(groupby_columns, maintain_order=True)
        .agg(exprs)
    )

    if columns_to_unnest:
        df = df.with_columns(columns_to_unnest).unnest(unnest_rules)

    return df  # type: ignore[no-any-return]  # polars: the group_by/agg/unnest chain above loses the concrete frame type through cs.* selectors


# ----------------------------------------------------------------------------------------------------------------------------
# FE in polars
# ----------------------------------------------------------------------------------------------------------------------------


def add_weighted_aggregates(
    columns_selector: "cs.Selector",  # quoted: older polars has no cs.Selector, and this annotation is evaluated at import
    weighting_columns: Iterable,
    fpref: str = "",
    fields_remap: Optional[dict] = None,
    nans_filler: float = 0.0,
    expr_filter: Optional[Callable[[Any], Any]] = None,
) -> List[pl.Expr]:
    """Computes weighted aggregates.

    A row whose value or weight is missing, NaN or infinite takes part in neither sum: its weight alone would pull the mean
    towards zero. A group whose weights sum to zero (hedged buy/sell volumes, net-zero flow, no usable row) has no weighted
    mean and gets ``nans_filler``.

    ``expr_filter``, when given, is applied to BOTH the weighted-value numerator and the weight
    denominator. ``fpref`` only names the result: a caller that restricts a subgroup by prefixing
    the alias but leaves the expression unfiltered gets the whole-group number under every
    subgroup's name, i.e. one constant column presented as several distinct features.
    """
    if not fields_remap:
        fields_remap = {}
    afilter: Callable[[Any], Any] = expr_filter if expr_filter is not None else (lambda expr: expr)
    wcols: List[pl.Expr] = []
    if weighting_columns:
        for wcol in weighting_columns:
            weight = _as_float(wcol)
            weighted_value = (columns_selector - cs.by_name(wcol)).cast(pl.Float64) * weight
            usable = weighted_value.is_finite()
            total = afilter(pl.when(usable).then(weighted_value)).sum()
            total_weight = afilter(pl.when(usable).then(weight)).sum()
            weighted_mean = pl.when(total_weight != 0).then(total / total_weight).otherwise(pl.lit(float(nans_filler)))
            wcols.append(weighted_mean.name.suffix(f"_{fpref}wmeanby_{fields_remap.get(wcol,wcol)}"))
            # A weighted standard deviation (square root of the weight-averaged squared deviation from weighted_mean, suffixed
            # _wstdby_<wcol>) is not emitted: the multi-column polars expression for it raised an error when it was tried.
    return wcols


def _or_default(value: Any, default: Any) -> Any:
    """Return ``value`` unless it is None, in which case return ``default``."""
    return default if value is None else value


def _expand_default_fields(
    df: pl.DataFrame,
    boolean_fields: Optional[list],
    ts_diff_fields: Optional[list],
    numerical_fields: Optional[list],
    categorical_fields: Optional[list],
) -> tuple:
    """Fill each unspecified field group with the columns of the matching dtype found in ``df``."""
    return (
        list(cs.expand_selector(df.head(), cs.by_dtype(pl.Boolean))) if boolean_fields is None else boolean_fields,
        list(cs.expand_selector(df.head(), cs.by_dtype(pl.Datetime))) if ts_diff_fields is None else ts_diff_fields,
        list(cs.expand_selector(df.head(), cs.numeric())) if numerical_fields is None else numerical_fields,
        list(cs.expand_selector(df.head(), cs.by_dtype(pl.Categorical, pl.Enum, pl.Utf8))) if categorical_fields is None else categorical_fields,
    )


def _subgroup_categoricals(orig_categorical_fields: list, filter_field: str) -> list:
    """Return a copy of the categorical fields without the subgroup's own filter field."""
    categorical_fields = orig_categorical_fields.copy()
    if filter_field in categorical_fields:
        categorical_fields.remove(filter_field)
    return categorical_fields


def _without(fields: Optional[list], excluded: list) -> Optional[list]:
    """Return ``fields`` minus ``excluded`` as a list, in the order of ``fields``; a falsy ``fields`` is returned unchanged.

    The order becomes the column order of the features, so it must not depend on the hash seed of the process.
    """
    skipped = set(excluded)
    return [field for field in fields if field not in skipped] if fields else fields


def _warn_if_cuda_unavailable(engine: str) -> None:
    """Warn when the GPU feature-engineering engine is requested but CUDA is not available."""
    if engine == "gpu" and not _facade.is_cuda_available():
        logger.warning("GPU FE path chosen, but CUDA seems to be unavailable on this system")


def _apply_exclusions(
    boolean_fields: Optional[list],
    ts_diff_fields: Optional[list],
    numerical_fields: Optional[list],
    categorical_fields: Optional[list],
    exclude_fields: Optional[list],
) -> tuple:
    """Drop the excluded fields from each field group; without exclusions the groups are returned unchanged."""
    if not exclude_fields:
        return boolean_fields, ts_diff_fields, numerical_fields, categorical_fields
    return (
        _without(boolean_fields, exclude_fields),
        _without(ts_diff_fields, exclude_fields),
        _without(numerical_fields, exclude_fields),
        _without(categorical_fields, exclude_fields),
    )


# Basic aggregations that are NaN for a group without spread.
_FRAGILE_NUMAGGS = ("skew", "kurtosis", "entropy")
# Basic aggregations that can leave the range of the column's own type.
_GROWING_NUMAGGS = ("sum", "product")
# Parts of a name by which a custom expression is recognised as one that can come out as NaN or infinite.
_FRAGILE_NAME_PARTS = ("_skew", "_kurtosis", "_entropy", "_c3_stats", "_cid_ce", "corr_", "_linreg", "_lempel_ziv", "_lziv")


def _fragile_custom_names(custom_expressions: Optional[list]) -> list:
    """Names of the custom expressions that look like one of the statistics that can come out as NaN or infinite."""
    names = [expr.meta.output_name(raise_if_undetermined=False) for expr in custom_expressions or []]
    return [name for name in names if name and any(part in name for part in _FRAGILE_NAME_PARTS)]


def _boolean_feature_exprs(af: Callable, fpref: str, boolean_fields: list, fields_remap: dict, dtype: Any, fragile: list, pds: Any) -> list:
    """Mean expressions for the boolean columns, plus their Lempel-Ziv ratio when ``pds``, the package polars_ds, is there."""
    exprs: list = []
    if boolean_fields:
        exprs.extend(
            [getattr(af(pl.col(field)), func)().alias(f"{fpref}{fields_remap.get(field,field)}_{func}") for field in boolean_fields for func in ["mean"]]
        )
        # +lziv
        if pds is not None:
            exprs.extend(
                [pds.query_lempel_ziv(af(pl.col(field)), as_ratio=True).cast(dtype).alias(f"{fpref}{fields_remap.get(field,field)}_lziv") for field in boolean_fields]
            )
            fragile.extend(f"{fpref}{fields_remap.get(field,field)}_lziv" for field in boolean_fields)
    return exprs


def _peak_feature_exprs(
    af: Callable, fpref: str, numerical_fields: list, decimal_fields: list, fields_remap: dict, dtype: Any, fragile: list, pds: Any
) -> list:
    """Mean of the peak-min/peak-max statistics, plus their Lempel-Ziv ratio when ``pds``, the package polars_ds, is there."""
    # The streaming engine of polars, the usual one from version 2 on, compares the last number in a chunk of a Decimal column with a wrong next one.
    peaks = {
        f"{fpref}{fields_remap.get(field,field)}_{func}": getattr(af(_as_float(field) if field in decimal_fields else pl.col(field)), func)()
        for field in numerical_fields
        for func in ["peak_min", "peak_max"]
    }
    # Means
    exprs = [peak.mean().cast(dtype).alias(f"{name}_mean") for name, peak in peaks.items()]
    # +lziv
    if pds is not None:
        exprs.extend([pds.query_lempel_ziv(peak, as_ratio=True).cast(dtype).alias(f"{name}_lziv") for name, peak in peaks.items()])
        fragile.extend(f"{name}_lziv" for name in peaks)
    return exprs


def _numagg_quantile_exprs(af: Callable, fpref: str, numerical_fields: list, numaggs: list, quantiles: list, fields_remap: dict, fragile: list) -> list:
    """Numerical aggregations and quantiles over the numerical columns."""
    # Numaggs over numerical columns
    exprs = [
        getattr(af(_as_float(field) if func in _GROWING_NUMAGGS else pl.col(field)), func)().alias(f"{fpref}{fields_remap.get(field,field)}_{func}")
        for field in numerical_fields
        for func in numaggs
    ]
    fragile.extend(f"{fpref}{fields_remap.get(field,field)}_{func}" for field in numerical_fields for func in numaggs if func in _FRAGILE_NUMAGGS)
    # Quantiles
    exprs.extend([af(pl.col(field)).quantile(q).alias(f"{fpref}{fields_remap.get(field,field)}_quantile_{q}") for field in numerical_fields for q in quantiles])
    return exprs


def _othersvals_exprs(
    af: Callable,
    fpref: str,
    numerical_fields: list,
    filter_field: Optional[str],
    exclude_fields: Optional[list],
    othersvals_basic_fields: Optional[list],
    othersvals_other_fields: Optional[list],
    othersvals_excluded_fields: Optional[list],
) -> list:
    """Values of the other columns at each numerical column's arg-max and arg-min."""
    exprs: list = []
    for col in numerical_fields:
        if not othersvals_basic_fields or col in othersvals_basic_fields:
            if othersvals_other_fields:
                other_columns = cs.by_name(othersvals_other_fields) - cs.by_name(col)
            else:
                other_columns = cs.all() - cs.by_name(col)

            if exclude_fields:
                other_columns = other_columns - cs.by_name(exclude_fields, require_all=False)

            if othersvals_excluded_fields:
                other_columns = other_columns - cs.by_name(othersvals_excluded_fields, require_all=False)

            if filter_field:
                other_columns = other_columns - cs.by_name(filter_field)

            # Both sides must be restricted to the active subgroup: an arg_max computed over
            # the whole group indexes a row the filtered `other_columns` no longer contains.
            exprs.append(af(other_columns).get(af(pl.col(col)).arg_max().alias("arg_max")).name.suffix(f"_{fpref}at_{col}_max"))
            exprs.append(af(other_columns).get(af(pl.col(col)).arg_min().alias("arg_min")).name.suffix(f"_{fpref}at_{col}_min"))
    return exprs


def _ewm_feature_exprs(
    af: Callable,
    fpref: str,
    numerical_fields: list,
    ewm_basic_funcs: list,
    ewm_spans: list,
    ewm_final_funcs: list,
    ewm_timestamp: Optional[str],
    ewm_time_half_lifes: list,
    fields_remap: dict,
) -> list:
    """Exponentially weighted mean/std over spans, plus time-weighted EWM when a timestamp and half-lives are given."""
    # Exponentially weighted mean/std
    exprs = [
        getattr(getattr(af(pl.col(field)), func)(span=span), agg_func)().alias(f"{fpref}{fields_remap.get(field,field)}_{func}_span={span}_{agg_func}")
        for field in numerical_fields
        for func in ewm_basic_funcs
        for span in ewm_spans
        for agg_func in ewm_final_funcs
    ]

    if ewm_timestamp and ewm_time_half_lifes:
        # The timestamps are restricted to the subgroup together with the values: polars refuses columns of different lengths.
        exprs.extend(
            [
                getattr(af(pl.col(field)).ewm_mean_by(by=af(pl.col(ewm_timestamp)), half_life=half_life), agg_func)().alias(
                    f"{fpref}{fields_remap.get(field,field)}_ewm_ts_hl={half_life}_{agg_func}"
                )
                for field in numerical_fields
                for half_life in ewm_time_half_lifes
                for agg_func in ewm_final_funcs
            ]
        )
    return exprs


def _nunique_exprs(af: Callable, fpref: str, categorical_fields: list, fields_remap: dict) -> list:
    """Number of distinct values of each categorical column."""
    return [af(pl.col(field)).n_unique().alias(f"{fpref}{fields_remap.get(field,field)}_nunique") for field in categorical_fields]


def _mode_exprs(af: Callable, fpref: str, numerical_fields: list, fields_remap: dict) -> list:
    """Min, max and mean of the mode of each numerical column."""
    # Modes require special treatment
    return [
        getattr(af(pl.col(field)).mode(), func)().alias(f"{fpref}{fields_remap.get(field,field)}_mode_{func}")
        for field in numerical_fields
        for func in ["min", "max", "mean"]
    ]


def _concentration_exprs(
    af: Callable,
    fpref: str,
    categorical_fields: list,
    fields_remap: dict,
    dtype: Any,
    concentration_top_n: int,
    concentrations_params: dict,
) -> tuple:
    """Top-N value proportions of each categorical column, with the unnest rules that split them into columns."""
    exprs: list = []
    columns_to_unnest: list = []
    unnest_rules: list = []
    if concentration_top_n > 0:
        for field in categorical_fields:
            field_concentration_top_n = concentrations_params.get(field, concentration_top_n)
            # Validate field_concentration_top_n
            if not isinstance(field_concentration_top_n, int) or field_concentration_top_n <= 0:
                logger.warning("Skipping field %s: invalid top_n=%s", field, field_concentration_top_n)  # audit-exempt: unthrottled_hot_loop_log -- per invalid field of a caller-supplied field list, bounded by its length
                continue
            alias = f"{fpref}{fields_remap.get(field,field)}_top{field_concentration_top_n}"
            exprs.append(af(pl.col(field)).value_counts(sort=True, normalize=True).head(field_concentration_top_n).struct.field("proportion").alias(alias))

            columns_to_unnest.extend(
                [
                    pl.col(alias).list.mean().cast(dtype).alias(f"{alias}_avg_conc"),
                    list_as_struct(alias, [f"{fpref}{fields_remap.get(field,field)}_top{i+1}_conc" for i in range(field_concentration_top_n)]),
                ]
            )
            unnest_rules.append(alias)
    return exprs, columns_to_unnest, unnest_rules


def _tsd_exprs(
    af: Callable,
    fpref: str,
    ts_diff_fields: list,
    ts_numaggs: list,
    nans_filler: float,
    dtype: Any,
    fields_remap: dict,
    tds_quantiles: list,
) -> list:
    """Aggregations and quantiles of the per-row time differences (in minutes) of each datetime column."""

    def _minutes(field: str) -> pl.Expr:
        """Minutes from one row to the next, with the fraction of a second, which ``total_seconds`` drops."""
        return af(pl.col(field)).diff().dt.total_microseconds() / 60_000_000

    # Time diffs: numaggs
    exprs = [
        apply_agg_func_safe(getattr(_minutes(field), func)(), func_name=func, nans_filler=nans_filler)
        .cast(dtype)
        .alias(f"{fpref}{fields_remap.get(field,field)}_tsd_{func}")
        for field in ts_diff_fields
        for func in ts_numaggs
    ]
    if tds_quantiles:
        # Time diffs: Quantiles
        exprs.extend(
            [_minutes(field).quantile(q).alias(f"{fpref}{fields_remap.get(field,field)}_tsd_quantile={q}") for field in ts_diff_fields for q in tds_quantiles]
        )
    return exprs


def _cpu_only_exprs(
    af: Callable,
    fpref: str,
    numerical_fields: list,
    categorical_fields: list,
    ts_diff_fields: list,
    pds_fields: list,
    linreg_fields: list,
    fields_remap: dict,
    dtype: Any,
    nans_filler: float,
    ts_numaggs: list,
    tds_quantiles: list,
    pds_numaggs: list,
    pds_params: dict,
    use_parametrized_pds_features: bool,
    corr_methods: list,
    corr_fields: Optional[dict],
    linreg_timestamp_field: Optional[str],
    concentration_top_n: int,
    concentrations_params: dict,
    fragile: list,
    pds: Any,
) -> tuple:
    """Features that are computed only on the CPU engine (modes, concentrations, time diffs, polars-ds stats)."""
    exprs = _mode_exprs(af, fpref, numerical_fields, fields_remap)
    conc_exprs, columns_to_unnest, unnest_rules = _concentration_exprs(
        af, fpref, categorical_fields, fields_remap, dtype, concentration_top_n, concentrations_params
    )
    exprs.extend(conc_exprs)
    exprs.extend(_tsd_exprs(af, fpref, ts_diff_fields, ts_numaggs, nans_filler, dtype, fields_remap, tds_quantiles))

    if pds is not None:
        pds_exprs, pds_unnest, pds_rules = _pds_stat_exprs(
            af, fpref, pds_fields, pds_numaggs, fields_remap, dtype, pds_params, use_parametrized_pds_features, fragile, pds
        )
        exprs.extend(pds_exprs)
        columns_to_unnest.extend(pds_unnest)
        unnest_rules.extend(pds_rules)
        exprs.extend(_corr_exprs(af, fpref, corr_fields, corr_methods, dtype, fragile, pds))
        lin_exprs, lin_unnest, lin_rules = _linreg_exprs(af, fpref, linreg_fields, fields_remap, linreg_timestamp_field, fragile, pds)
        exprs.extend(lin_exprs)
        columns_to_unnest.extend(lin_unnest)
        unnest_rules.extend(lin_rules)
    return exprs, columns_to_unnest, unnest_rules


def _ewm_defaults(
    ewm_spans: Optional[list], ewm_time_half_lifes: Optional[list], ewm_basic_funcs: Optional[list], ewm_final_funcs: Optional[list]
) -> Tuple[list, list, list, list]:
    """Replace each falsy EWM list argument with its default (empty spans/half-lifes, mean/std and mean funcs)."""
    if not ewm_spans:
        ewm_spans = []
    if not ewm_time_half_lifes:
        ewm_time_half_lifes = []
    if not ewm_basic_funcs:
        ewm_basic_funcs = "ewm_mean ewm_std".split()
    if not ewm_final_funcs:
        ewm_final_funcs = "mean".split()
    return ewm_spans, ewm_time_half_lifes, ewm_basic_funcs, ewm_final_funcs


def _filter_value_feature_exprs(
    *,
    af: Callable[[pl.Expr], pl.Expr],
    fpref: str,
    filter_field: str,
    boolean_fields: list,
    numerical_fields: list,
    decimal_fields: list,
    categorical_fields: list,
    ts_diff_fields: list,
    pds_fields: list,
    linreg_fields: list,
    pds_numaggs: list,
    pds_params: dict,
    numaggs: list,
    quantiles: list,
    ts_numaggs: list,
    tds_quantiles: list,
    fields_remap: dict,
    dtype: Any,
    nans_filler: float,
    engine: str,
    add_peaks_stats: bool,
    weighting_fields: Optional[list],
    exclude_fields: Optional[list],
    othersvals_at_extremums: bool,
    othersvals_basic_fields: Optional[list],
    othersvals_other_fields: Optional[list],
    othersvals_excluded_fields: Optional[list],
    ewm_spans: list,
    ewm_timestamp: Optional[str],
    ewm_time_half_lifes: list,
    ewm_basic_funcs: list,
    ewm_final_funcs: list,
    use_parametrized_pds_features: bool,
    corr_methods: list,
    corr_fields: Optional[dict],
    linreg_timestamp_field: Optional[str],
    concentration_top_n: int,
    concentrations_params: dict,
    fragile: list,
    pds: Any,
) -> Tuple[list, list, list]:
    """Feature expressions, unnest columns and unnest rules for one subgroup filter value (``af`` applies its filter).

    The names of the features that can come out as NaN or infinite are appended to ``fragile``. ``pds`` is the package polars_ds, or None to leave its
    features out.
    """
    exprs: list = []
    unnest: list = []
    rules: list = []
    exprs.append(af(cs.first()).len().alias(f"{fpref}nrecs"))
    exprs.extend(_boolean_feature_exprs(af, fpref, boolean_fields, fields_remap, dtype, fragile, pds))

    if add_peaks_stats:
        exprs.extend(_peak_feature_exprs(af, fpref, numerical_fields, decimal_fields, fields_remap, dtype, fragile, pds))

    exprs.extend(_numagg_quantile_exprs(af, fpref, numerical_fields, numaggs, quantiles, fields_remap, fragile))

    # Weighting
    if weighting_fields:
        wcols = add_weighted_aggregates(
            columns_selector=(cs.numeric() - cs.by_name(exclude_fields or [], require_all=False)),
            weighting_columns=weighting_fields,
            fpref=fpref,
            fields_remap=fields_remap,
            nans_filler=nans_filler,
            expr_filter=af,
        )
        exprs.extend(wcols)

    if othersvals_at_extremums:
        exprs.extend(
            _othersvals_exprs(
                af,
                fpref,
                numerical_fields,
                filter_field,
                exclude_fields,
                othersvals_basic_fields,
                othersvals_other_fields,
                othersvals_excluded_fields,
            )
        )

    exprs.extend(
        _ewm_feature_exprs(
            af,
            fpref,
            numerical_fields,
            ewm_basic_funcs,
            ewm_spans,
            ewm_final_funcs,
            ewm_timestamp,
            ewm_time_half_lifes,
            fields_remap,
        )
    )

    # Categorical stats. For gpu mode, categoricals need to be converted to String upfront.
    exprs.extend(_nunique_exprs(af, fpref, categorical_fields, fields_remap))

    if engine != "gpu":
        cpu_exprs, cpu_unnest, cpu_rules = _cpu_only_exprs(
            af,
            fpref,
            numerical_fields,
            categorical_fields,
            ts_diff_fields,
            pds_fields,
            linreg_fields,
            fields_remap,
            dtype,
            nans_filler,
            ts_numaggs,
            tds_quantiles,
            pds_numaggs,
            pds_params,
            use_parametrized_pds_features,
            corr_methods,
            corr_fields,
            linreg_timestamp_field,
            concentration_top_n,
            concentrations_params,
            fragile,
            pds,
        )
        exprs.extend(cpu_exprs)
        unnest.extend(cpu_unnest)
        rules.extend(cpu_rules)
    return exprs, unnest, rules


def build_aggregate_features_polars(
    df: pl.DataFrame,
    #
    boolean_fields: Optional[list] = None,
    numerical_fields: Optional[list] = None,
    categorical_fields: Optional[list] = None,
    ts_diff_fields: Optional[list] = None,
    exclude_fields: Optional[list] = None,
    weighting_fields: Optional[list] = None,
    #
    subgroups: Optional[dict] = None,
    numaggs: Optional[list] = None,
    quantiles: Optional[list] = None,
    tds_quantiles: Optional[list] = None,
    #
    engine: str = "cpu",
    dtype: Any = pl.Float64,
    fields_remap: Optional[dict] = None,
    nans_filler: float = 0.0,
    concentration_top_n: int = 3,
    concentrations_params: Optional[dict] = None,
    add_peaks_stats: bool = True,
    custom_expressions: Optional[list] = None,
    #
    othersvals_at_extremums: bool = False,
    othersvals_basic_fields: Optional[list] = None,
    othersvals_other_fields: Optional[list] = None,
    othersvals_excluded_fields: Optional[list] = None,
    #
    ewm_spans: Optional[list] = None,
    ewm_timestamp: Optional[str] = None,
    ewm_time_half_lifes: Optional[list] = None,
    ewm_basic_funcs: Optional[list] = None,
    ewm_final_funcs: Optional[list] = None,
    # polars-ds features (on x86 processors with AVX2 only!)
    pds_params: Optional[dict] = None,
    pds_numaggs: Optional[list] = None,
    corr_methods: Optional[list] = None,
    corr_fields: Optional[dict] = None,
    pds_fields: Optional[list] = None,
    linreg_fields: Optional[list] = None,
    linreg_timestamp_field: Optional[str] = None,
    use_parametrized_pds_features: bool = True,
    fragile_features: Optional[list] = None,
) -> tuple:
    """Build the list of polars aggregate-feature expressions used by ``create_ts_features_polars`` (numaggs, quantiles,
    weighted/EWM aggregates, categorical concentrations, peaks/lziv, polars-ds stats, correlations, linregs, etc.),
    optionally split by ``subgroups`` filters.

    Sums, products, correlations and the statistics of polars-ds are taken in Float64, whatever the type of the column, and so are the peaks of Decimal columns.

    The Lempel-Ziv ratios, the correlations, the regressions and ``pds_numaggs`` come from the package polars_ds, which needs AVX2 on an x86 processor.
    Without AVX2 these features are left out with a warning, and naming fields for them (``corr_fields``, ``pds_fields``, ``linreg_fields``) is an error.

    Args:
        df: Polars DataFrame the feature expressions are built against; used to expand default field lists.
        boolean_fields: Boolean columns to aggregate. None selects all Boolean columns.
        numerical_fields: Numeric columns for the numeric aggregates. None selects all numeric columns.
        categorical_fields: Categorical/string columns for n-unique and concentration features. None selects them by dtype.
        ts_diff_fields: Datetime columns whose successive time differences are aggregated. None selects all Datetime columns.
        exclude_fields: Columns removed from every field group, and from the othersvals and weighting selectors.
        weighting_fields: Columns used as weights for the weighted-mean aggregates.
        subgroups: Mapping of filter field to a list of values. One feature set is built per value, filtered to that value.
            An empty filter field means no filter.
        numaggs: Basic aggregations (for example mean, std) applied to each numerical field.
        quantiles: Quantiles computed for each numerical field.
        tds_quantiles: Quantiles of the time-difference fields.
        engine: ``"cpu"`` or ``"gpu"``. The GPU engine skips the CPU-only feature group.
        dtype: Dtype the aggregated values are cast to.
        fields_remap: Mapping that renames fields inside the generated column names.
        nans_filler: Value of a weighted or time-difference aggregate that is undefined for a group.
        concentration_top_n: Number of top categories for the concentration features. 0 disables them.
        concentrations_params: Per-field overrides of ``concentration_top_n``, keyed by field name.
        add_peaks_stats: Whether to add peak statistics for the numerical fields.
        custom_expressions: Extra polars expressions appended to the feature list.
        othersvals_at_extremums: Whether to add the values of other fields observed at each field's extremum.
        othersvals_basic_fields: Fields for which other-field values are taken. None means all.
        othersvals_other_fields: Fields whose values are taken at the extremums. None means all other columns.
        othersvals_excluded_fields: Fields never taken as other-field values.
        ewm_spans: Spans for the exponentially weighted aggregates.
        ewm_timestamp: Timestamp column for the time-weighted EWM. Used together with ``ewm_time_half_lifes``.
        ewm_time_half_lifes: Half-lives for the time-weighted EWM.
        ewm_basic_funcs: EWM statistics computed per span. Defaults to ``ewm_mean`` and ``ewm_std``.
        ewm_final_funcs: Aggregations applied to each EWM series. Defaults to ``mean``.
        pds_params: Parameters for the polars-ds statistics (``lag``, ``n_maxima``, ``n_lags``).
        pds_numaggs: polars-ds statistics computed per field.
        corr_methods: Correlation methods applied to each pair in ``corr_fields``.
        corr_fields: Mapping of x field name to y field name for pairwise correlations.
        pds_fields: Numerical fields for the polars-ds statistics. None means ``numerical_fields``.
        linreg_fields: Numerical fields for the linear-regression features. None means ``numerical_fields``.
        linreg_timestamp_field: Optional time column for time-based linear regression.
        use_parametrized_pds_features: Whether to add the parametrized polars-ds features.
        fragile_features: When a list is given, the names of the other features that can come out as NaN or infinite (skew,
            kurtosis, entropies, correlations, regressions, Lempel-Ziv ratios) are appended to it, for the caller to clean.

    Returns:
        A tuple ``(feature_expressions, columns_to_unnest, unnest_rules)`` to be passed to a ``group_by(...).agg(...)``
        call followed by ``.with_columns(columns_to_unnest).unnest(unnest_rules)``.
    """

    # ----------------------------------------------------------------------------------------------------------------------------
    # Checks
    # ----------------------------------------------------------------------------------------------------------------------------

    if engine not in ("cpu", "gpu"):  # developer-supplied engine-selection parameter; API-misuse guard, not a security boundary
        raise AssertionError(f"engine must be 'cpu' or 'gpu', got {engine!r}")

    _warn_if_cuda_unavailable(engine)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Inits
    # ----------------------------------------------------------------------------------------------------------------------------

    pds = _load_polars_ds()
    if pds is None:
        _report_missing_polars_ds({} if engine == "gpu" else {"corr_fields": corr_fields, "pds_fields": pds_fields, "linreg_fields": linreg_fields})

    # Params

    fields_remap = _or_default(fields_remap, {})
    concentrations_params = concentrations_params or {}
    numaggs = _or_default(numaggs, POLARS_DEFAULT_NUMAGGS)
    quantiles = _or_default(quantiles, POLARS_DEFAULT_QUANTILES)
    tds_quantiles = _or_default(tds_quantiles, POLARS_DEFAULT_QUANTILES)

    ewm_spans, ewm_time_half_lifes, ewm_basic_funcs, ewm_final_funcs = _ewm_defaults(ewm_spans, ewm_time_half_lifes, ewm_basic_funcs, ewm_final_funcs)

    pds_numaggs = _or_default(pds_numaggs, "hmean query_abs_energy query_cid_ce query_mean_abs_change".split())  # query_permute_entropy # query_first_digit_cnt
    corr_methods = _or_default(corr_methods, ["pearson", "spearman", "xi", "kendall", "bicor"])
    pds_params = _or_default(pds_params, dict(lag=1, n_maxima=1, n_lags=1))

    # Fields

    boolean_fields, ts_diff_fields, numerical_fields, categorical_fields = _expand_default_fields(
        df, boolean_fields, ts_diff_fields, numerical_fields, categorical_fields
    )

    boolean_fields, ts_diff_fields, numerical_fields, categorical_fields = _apply_exclusions(
        boolean_fields, ts_diff_fields, numerical_fields, categorical_fields, exclude_fields
    )

    decimal_fields = list(cs.expand_selector(df.head(), cs.decimal()))
    pds_fields = _or_default(pds_fields, numerical_fields)
    linreg_fields = _or_default(linreg_fields, numerical_fields)

    if not subgroups:
        subgroups = {"": [""]}  # {"action": ["buy", "sell"]}

    # Counters

    feature_expressions = list(custom_expressions) if custom_expressions else []
    fragile = _or_default(fragile_features, [])
    fragile.extend(_fragile_custom_names(custom_expressions))
    columns_to_unnest, unnest_rules = [], []

    ts_numaggs = [el for el in numaggs if el not in ("first",)]

    # ----------------------------------------------------------------------------------------------------------------------------
    # Actual building
    # ----------------------------------------------------------------------------------------------------------------------------

    num_no_filter: int = 0
    orig_categorical_fields = categorical_fields.copy()
    for filter_field, filter_values in subgroups.items():
        # mypy loses the None-narrowing established in the "Fields"/"Params" blocks above once
        # inside this loop; re-assert here (all are genuinely guaranteed non-None by that point).
        assert boolean_fields is not None and numerical_fields is not None and categorical_fields is not None and ts_diff_fields is not None
        assert numaggs is not None and quantiles is not None
        assert ewm_spans is not None and ewm_basic_funcs is not None and ewm_final_funcs is not None
        assert pds_fields is not None and pds_numaggs is not None and linreg_fields is not None

        if not isinstance(filter_values, list):  # shape of the caller-supplied subgroups dict values; not a security boundary
            raise AssertionError(f"subgroup filter values must be a list, got {type(filter_values).__name__}")

        if not filter_field:
            num_no_filter += 1
            if num_no_filter > 1:  # at most one "no filter" (falsy filter_field) subgroup entry is expected; not a security boundary
                raise AssertionError(f"at most one subgroup may have no filter field, found {num_no_filter}")
        categorical_fields = _subgroup_categoricals(orig_categorical_fields, filter_field)

        for filter_value in filter_values:

            def af(expr: pl.Expr, _filter_field=filter_field, _filter_value=filter_value) -> pl.Expr:
                """Wrap ``expr`` with a ``.filter(col == value)`` for the current subgroup, or leave it unfiltered if there is no active filter field."""
                return expr if not _filter_field else expr.filter(pl.col(_filter_field) == _filter_value)

            fpref = "" if not filter_field else f"{filter_field}_{filter_value}_"
            exprs, unnest, rules = _filter_value_feature_exprs(
                af=af,
                fpref=fpref,
                filter_field=filter_field,
                boolean_fields=boolean_fields,
                numerical_fields=numerical_fields,
                decimal_fields=decimal_fields,
                categorical_fields=categorical_fields,
                ts_diff_fields=ts_diff_fields,
                pds_fields=pds_fields,
                linreg_fields=linreg_fields,
                pds_numaggs=pds_numaggs,
                pds_params=pds_params,
                numaggs=numaggs,
                quantiles=quantiles,
                ts_numaggs=ts_numaggs,
                tds_quantiles=tds_quantiles,
                fields_remap=fields_remap,
                dtype=dtype,
                nans_filler=nans_filler,
                engine=engine,
                add_peaks_stats=add_peaks_stats,
                weighting_fields=weighting_fields,
                exclude_fields=exclude_fields,
                othersvals_at_extremums=othersvals_at_extremums,
                othersvals_basic_fields=othersvals_basic_fields,
                othersvals_other_fields=othersvals_other_fields,
                othersvals_excluded_fields=othersvals_excluded_fields,
                ewm_spans=ewm_spans,
                ewm_timestamp=ewm_timestamp,
                ewm_time_half_lifes=ewm_time_half_lifes,
                ewm_basic_funcs=ewm_basic_funcs,
                ewm_final_funcs=ewm_final_funcs,
                use_parametrized_pds_features=use_parametrized_pds_features,
                corr_methods=corr_methods,
                corr_fields=corr_fields,
                linreg_timestamp_field=linreg_timestamp_field,
                concentration_top_n=concentration_top_n,
                concentrations_params=concentrations_params,
                fragile=fragile,
                pds=pds,
            )
            feature_expressions.extend(exprs)
            columns_to_unnest.extend(unnest)
            unnest_rules.extend(rules)

    return feature_expressions, columns_to_unnest, unnest_rules
