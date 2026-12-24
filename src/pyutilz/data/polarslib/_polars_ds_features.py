"""Feature expressions that come from the optional package polars_ds: its statistics, the correlations and the linear regressions. ``aggregations``
builds the features and asks for them.
"""

import platform
from typing import Callable

from typing import Any, Optional
from ._common import list_as_struct, logger, pl
from .columns import _as_float

# Deferred lookup of the package's patchable names: see the note on this import in aggregations.py.
import pyutilz.data.polarslib as _facade


def _load_polars_ds() -> Any:
    """The package polars_ds, or None on an x86 processor without AVX2, which its x86 builds need. Those for other processors have no such condition."""
    if platform.machine().lower() in ("x86_64", "amd64", "x86", "i386", "i686") and not _facade.check_cpu_flag("avx2"):
        return None
    try:
        import polars_ds
    except ImportError as exc:
        raise ImportError('the Lempel-Ziv, correlation, regression and similar features need polars_ds: pip install "pyutilz[polars-ds]"') from exc
    return polars_ds


def _report_missing_polars_ds(requested: dict) -> None:
    """Say which features are left out for want of AVX2; raise when the caller has named fields for them (``requested``: argument name to its value)."""
    named = [name for name, fields in requested.items() if fields]
    if named:
        raise RuntimeError(f"the features of {', '.join(named)} cannot be built: polars_ds needs AVX2, and this processor does not report it")
    logger.warning(
        "This processor does not report AVX2, which polars_ds needs: the Lempel-Ziv ratios, the statistics of pds_numaggs and the linear regressions are left out"
    )


def _pds_stat_exprs(
    af: Callable,
    fpref: str,
    pds_fields: list,
    pds_numaggs: list,
    fields_remap: dict,
    dtype: Any,
    pds_params: dict,
    use_parametrized_pds_features: bool,
    fragile: list,
    pds: Any,
) -> tuple:
    """polars-ds simple stats per field and, when enabled, the parametrized stats; returns expressions and unnest rules."""
    exprs: list = []
    columns_to_unnest: list = []
    unnest_rules: list = []
    # simple stats with no params
    for field in pds_fields:
        exprs.extend(
            [getattr(pds, func)(af(_as_float(field))).alias(f"{fpref}{fields_remap.get(field,field)}_{func.replace('query_','')}") for func in pds_numaggs]
        )
        fragile.extend(f"{fpref}{fields_remap.get(field,field)}_{func.replace('query_','')}" for func in pds_numaggs if "entropy" in func or "cid_ce" in func)
        if "query_first_digit_cnt" in pds_numaggs:
            NDIGITS = 9
            alias = f"{fpref}{fields_remap.get(field,field)}_{'query_first_digit_cnt'.replace('query_','')}"
            columns_to_unnest.append(list_as_struct(alias, [f"{alias}_{i+1}" for i in range(NDIGITS)]))
            unnest_rules.append(alias)

    # stats with params
    if use_parametrized_pds_features:
        lag, n_maxima, n_lags = pds_params.get("lag", 1), pds_params.get("n_maxima", 1), pds_params.get("n_lags", 1)
        for field in pds_fields:
            exprs.extend(
                [
                    pds.query_c3_stats(af(_as_float(field)), lag=lag).cast(dtype).alias(f"{fpref}{fields_remap.get(field,field)}_c3_stats-{lag}"),
                    pds.query_mean_n_abs_max(af(_as_float(field)), n_maxima=n_maxima).alias(f"{fpref}{fields_remap.get(field,field)}_mean_n_abs_max-{n_maxima}"),
                    pds.query_time_reversal_asymmetry_stats(af(_as_float(field)), n_lags=n_lags).alias(f"{fpref}{fields_remap.get(field,field)}_tras-{n_lags}"),
                ]
            )
            fragile.append(f"{fpref}{fields_remap.get(field,field)}_c3_stats-{lag}")
    return exprs, columns_to_unnest, unnest_rules


# xi breaks ties in the first variable at random. With a fixed seed the same data give the same feature.
_XI_SEED = 0


def _corr_exprs(af: Callable, fpref: str, corr_fields: Optional[dict], corr_methods: list, dtype: Any, fragile: list, pds: Any) -> list:
    """Pairwise correlations between the configured field pairs, for every correlation method."""

    def _corr(corr_x: str, corr_y: str, corr_method: str) -> Any:
        """One correlation."""
        # Expressions, not bare column names: a name carries no filter, so the
        # correlation would be the whole-group one under a subgroup alias.
        x, y = af(_as_float(corr_x)), af(_as_float(corr_y))
        return pds.xi_corr(x, y, seed=_XI_SEED) if corr_method == "xi" else pds.corr(x, y, method=corr_method)

    fragile.extend(f"{fpref}corr_{corr_x}-{corr_y}-{corr_method}" for corr_x, corr_y in (corr_fields or {}).items() for corr_method in corr_methods)
    return [
        _corr(corr_x, corr_y, corr_method).cast(dtype).alias(f"{fpref}corr_{corr_x}-{corr_y}-{corr_method}")
        for corr_x, corr_y in (corr_fields or {}).items()
        for corr_method in corr_methods
    ]


def _linreg_exprs(
    af: Callable,
    fpref: str,
    linreg_fields: list,
    fields_remap: dict,
    linreg_timestamp_field: Optional[str],
    fragile: list,
    pds: Any,
) -> tuple:
    """Linear regressions of each field on its row index (and, optionally, on elapsed seconds of a timestamp field)."""
    exprs: list = []
    columns_to_unnest: list = []
    unnest_rules: list = []
    for field in linreg_fields:
        alias = f"{fpref}{fields_remap.get(field,field)}_linreg"
        # pl.len() and the target both have to see the subgroup only, otherwise the fit is
        # the whole-group one and gets emitted identically under every subgroup's alias.
        exprs.append(pds.simple_lin_reg(pl.int_range(af(pl.col(field)).len()), target=af(_as_float(field)), add_bias=True).alias(alias))
        columns_to_unnest.append(list_as_struct(alias, [f"{alias}_k", f"{alias}_b"]))
        unnest_rules.append(alias)
        fragile.extend([f"{alias}_k", f"{alias}_b"])
        if linreg_timestamp_field:
            alias = f"{fpref}{fields_remap.get(field,field)}_linregby_{linreg_timestamp_field}"
            exprs.append(
                pds.simple_lin_reg(
                    (af(pl.col(linreg_timestamp_field)) - af(pl.col(linreg_timestamp_field)).min()).dt.total_microseconds() / 1_000_000,
                    target=af(_as_float(field)),
                    add_bias=True,
                ).alias(alias)
            )
            columns_to_unnest.append(list_as_struct(alias, [f"{alias}_k", f"{alias}_b"]))
            unnest_rules.append(alias)
            fragile.extend([f"{alias}_k", f"{alias}_b"])
    return exprs, columns_to_unnest, unnest_rules
