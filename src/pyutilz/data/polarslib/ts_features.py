"""Features over time windows: runs the expressions of ``aggregations.build_aggregate_features_polars`` through
``group_by_dynamic`` or ``rolling``, splits the packed columns, and cleans the statistics that a group can leave undefined.
"""

from typing import Literal

from ._common import (
    Any,
    Optional,
    cs,
    logger,
    pl,
)
from .aggregations import build_aggregate_features_polars
from .columns import cast_f64_to_f32, clean_numeric

# Deferred lookup of the package's patchable names: see the note on this import in aggregations.py.
import pyutilz.data.polarslib as _facade


def _is_gpu_engine(engine: Any) -> bool:
    """True for ``"gpu"`` and for a configured ``pl.GPUEngine``; every other engine of polars runs on the CPU."""
    return engine == "gpu" if isinstance(engine, str) else type(engine).__name__ == "GPUEngine"


def create_ts_features_polars(
    df: pl.DataFrame,
    index_column: str,
    period: str,
    every: Optional[str] = None,
    offset: Optional[str] = None,
    closed: Optional[Literal["left", "right", "both", "none"]] = None,
    label: Literal["left", "right", "datapoint"] = "left",
    group_by: Optional[str] = None,
    rolling: bool = False,
    include_boundaries: bool = False,
    clean_memory: bool = True,
    dtype: Any = pl.Float64,
    engine: str = "cpu",
    **kwargs,
) -> pl.DataFrame:
    """Aggregate features of ``df`` over windows of ``period`` along ``index_column``, for each key of ``group_by``.

    The other keyword arguments go to ``build_aggregate_features_polars`` and choose the features. Its ``nans_filler``
    (0.0 by default) is the value of every feature that is undefined for a window: a skew without spread, a correlation with a
    constant, a weighted mean whose weights sum to zero. A missing value stays null.

    ``dtype`` is the type of the features only: the index, the group keys and the window boundaries keep theirs, or ids above
    2**24 would be merged by Float32. Decimal columns are taken as Float64. ``engine`` is given to ``collect``; with a GPU engine
    only the features that it can compute are built.

    Recipe for integer window rolling:
        create_rolling_features(df.with_columns(row_idx=pl.col("tokenAddress").cum_count().over("tokenAddress")),period="24i",index_column="row_idx",...).drop("row_idx")
    """
    if not closed:
        closed = "left" if not rolling else "right"

    if clean_memory:
        _facade.clean_ram()

    group_keys = [] if not group_by else [group_by] if isinstance(group_by, str) else list(group_by)
    if group_keys:
        kwargs["exclude_fields"] = list(kwargs.get("exclude_fields") or []) + group_keys

    named_keys = [key for key in group_keys if isinstance(key, str)]
    # Older releases of polars have no mode and no number of distinct values for Decimal, and their mean of a group is null.
    frame = df.lazy().with_columns((cs.decimal() - cs.by_name(named_keys, require_all=False)).cast(pl.Float64))

    fragile_features = kwargs.setdefault("fragile_features", [])
    expressions, columns_to_unnest, unnest_rules = build_aggregate_features_polars(
        frame, dtype=dtype, engine="gpu" if _is_gpu_engine(engine) else "cpu", **kwargs
    )

    if rolling:
        res = frame.rolling(index_column=index_column, period=period, offset=offset, closed=closed, group_by=group_by).agg(expressions)
    else:
        res = frame.group_by_dynamic(
            index_column=index_column,
            every=every if every is not None else period,
            period=period,
            offset=offset,
            closed=closed,
            label=label,
            group_by=group_by,
            include_boundaries=include_boundaries,
        ).agg(expressions)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Unnest remaining arrays in one go
    # ----------------------------------------------------------------------------------------------------------------------------

    if columns_to_unnest:
        res = res.with_columns(columns_to_unnest).unnest(unnest_rules)

    if fragile_features:
        res = res.with_columns(clean_numeric(pl.col(fragile_features).cast(dtype), nans_filler=kwargs.get("nans_filler", 0.0)))

    if dtype == pl.Float32:
        boundaries = ["_lower_boundary", "_upper_boundary"] if include_boundaries and not rolling else []
        res = cast_f64_to_f32(res, exclude=[index_column, *named_keys, *boundaries])

    if clean_memory:
        _facade.clean_ram()

    logger.info("create_ts_features_polars using %s engine, %s threads...", engine, pl.thread_pool_size())
    res = res.collect(engine=engine)  # type: ignore[call-overload]  # "cpu" (this function's own documented default) works at runtime but isn't in polars' EngineType Literal
    logger.info("Done.")

    return res  # type: ignore[no-any-return]  # polars: LazyFrame.collect() through the call-overload ignore above yields Any
