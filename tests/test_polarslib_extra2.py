"""The options of the polars helpers, each checked by what it changes in the result: ``compute_concentrations``, the feature builder
``build_aggregate_features_polars``, ``create_ts_features_polars`` and ``bin_numerical_columns``."""

import pytest
import polars as pl
from polars.testing import assert_frame_equal
from datetime import datetime, timedelta
from unittest.mock import patch

try:
    import polars_ds  # noqa: F401
    _has_polars_ds = True
except ImportError:
    _has_polars_ds = False

from pyutilz.data.polarslib import (
    compute_concentrations,
    build_aggregate_features_polars,
    create_ts_features_polars,
    bin_numerical_columns,
)

# ============================================================
# compute_concentrations (lines 98-154)
# ============================================================


class TestComputeConcentrations:
    """Tests for compute_concentrations covering lines 98-154."""

    def _make_groupby(self, df, index_col="ts", every="1h", period="2h"):
        return df.sort(index_col).group_by_dynamic(index_col, every=every, period=period)

    def _sample_df(self):
        base = datetime(2024, 1, 1)
        return pl.DataFrame({
            "ts": [base + timedelta(minutes=i * 10) for i in range(20)],
            "customer": [f"c{i % 4}" for i in range(20)],
            "amount": [float(i * 10 + 1) for i in range(20)],
        })

    def test_return_ids_and_values(self):
        # lines 98-154: both return_ids=True and return_values=True
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            return_ids=True,
            return_values=True,
        )
        assert isinstance(result, pl.DataFrame)
        assert result.height > 0
        # Should have unnested top1/top2 id columns
        cols = result.columns
        assert any("top1" in c for c in cols)
        assert any("top2" in c for c in cols)

    def test_return_ids_only(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            return_ids=True,
            return_values=False,
        )
        assert isinstance(result, pl.DataFrame)
        cols = result.columns
        assert any("top1" in c and "conc" not in c for c in cols)

    def test_return_values_only(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            return_ids=False,
            return_values=True,
        )
        assert isinstance(result, pl.DataFrame)
        cols = result.columns
        assert any("conc" in c for c in cols)

    def test_with_fields_remap(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            fields_remap={"amount": "amt"},
        )
        cols = result.columns
        assert any("amt" in c for c in cols)

    def test_no_mean_concentration(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            add_mean_concentration=False,
        )
        cols = result.columns
        assert not any("avg_conc" in c for c in cols)

    def test_sort_by_name(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            sort_by_concentration=False,
        )
        assert isinstance(result, pl.DataFrame)

    def test_assert_fails_no_return(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        with pytest.raises(AssertionError):
            compute_concentrations(
                groupby_object=gbo,
                entity="customer",
                entity_name="customer",
                by="amount",
                groupby_columns=("ts",),
                return_ids=False,
                return_values=False,
            )

    def test_top_n_3(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=3,
        )
        cols = result.columns
        assert any("top3" in c for c in cols)

    def test_dtype_float32(self):
        df = self._sample_df()
        gbo = self._make_groupby(df)
        result = compute_concentrations(
            groupby_object=gbo,
            entity="customer",
            entity_name="customer",
            by="amount",
            groupby_columns=("ts",),
            top_n=2,
            dtype=pl.Float32,
        )
        assert isinstance(result, pl.DataFrame)


# ============================================================
# build_aggregate_features_polars — advanced paths
# ============================================================


@pytest.mark.skipif(not _has_polars_ds, reason="polars_ds not installed")
@pytest.mark.slow  # >3s measured (pytest --durations, 2026-09-02)
class TestBuildAggregateFeaturesAdvanced:
    """What each option of the builder adds to the features or takes away from them."""

    @staticmethod
    def _built(df, **options):
        """One row with the features of the whole frame, which is a single group."""
        exprs, to_unnest, rules = build_aggregate_features_polars(df, engine="cpu", **options)
        out = df.lazy().group_by(group=pl.lit(1)).agg(exprs)
        return (out.with_columns(to_unnest).unnest(rules) if to_unnest else out).drop("group").collect()

    @staticmethod
    def _starting_with(prefix, df):
        """The columns of ``df`` whose names start with ``prefix``."""
        return [name for name in df.columns if name.startswith(prefix)]

    def test_filter_field_with_values(self):
        # One block of features per value, from the rows with that value, and none for the filter field itself.
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "cat": ["x", "x", "y", "y"]})
        out = self._built(df, subgroups={"cat": ["x", "y"]})
        assert out.select("cat_x_a_mean", "cat_y_a_mean").row(0) == (1.5, 3.5)
        assert "a_mean" not in out.columns
        assert "cat_x_cat_nunique" not in out.columns
    def test_filter_field_none_key(self):
        # An empty filter field asks for the features of all rows, here beside those of one value.
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "cat": ["x", "y", "y"]})
        out = self._built(df, subgroups={"": [""], "cat": ["y"]})
        assert out.select("a_mean", "cat_y_a_mean").row(0) == (2.0, 2.5)
    def test_weighting_fields(self):
        # An excluded field that the frame does not have is no error here either.
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "w": [0.5, 0.3, 0.2]})
        out = self._built(df, weighting_fields=["w"], exclude_fields=["placeholder_nonexistent"])
        assert out["a_wmeanby_w"].to_list() == [pytest.approx(1.7)]
    def test_othersvals_at_extremums(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 4.0, 3.0], "b": [10.0, 40.0, 20.0, 30.0]})
        out = self._built(df, othersvals_at_extremums=True)
        # Check the output columns: the expression's repr is polars-internal and differs between versions, the names do not.
        assert out.select("b_at_a_max", "b_at_a_min", "a_at_b_max", "a_at_b_min").row(0) == (20.0, 10.0, 2.0, 1.0)
    def test_othersvals_with_basic_and_other_fields(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0], "c": [5.0, 6.0, 7.0], "d": [0.0, 1.0, 2.0]})
        out = self._built(df, othersvals_at_extremums=True, othersvals_basic_fields=["a"], othersvals_other_fields=["b", "c"])
        assert {name for name in out.columns if "_at_" in name} == {"b_at_a_max", "c_at_a_max", "b_at_a_min", "c_at_a_min"}
    def test_othersvals_with_excluded_fields(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0], "c": [5.0, 6.0, 7.0]})
        out = self._built(df, othersvals_at_extremums=True, othersvals_excluded_fields=["c"])
        assert self._starting_with("c_at_", out) == []
        assert out["b_at_c_max"].to_list() == [30.0]
        # Not bit for bit: polars adds the values of a column in an order that differs between two runs.
        assert_frame_equal(self._built(df, othersvals_at_extremums=True, othersvals_excluded_fields=["c", "no_such_field"], exclude_fields=["nor_this_one"]), out)
    def test_othersvals_with_filter_field(self):
        # The extremum and the other value come from the rows of the subgroup, and the filter field is not among the others.
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0], "cat": ["x", "x", "y", "y"]})
        out = self._built(df, subgroups={"cat": ["x"]}, othersvals_at_extremums=True)
        assert out["b_cat_x_at_a_max"].to_list() == [20.0]
        assert self._starting_with("cat_cat_x_at_", out) == []
    def test_ewm_spans(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = self._built(df, ewm_spans=[3])
        assert [name for name in out.columns if "ewm" in name] == ["a_ewm_mean_span=3_mean", "a_ewm_std_span=3_mean"]
        assert out["a_ewm_mean_span=3_mean"].item() == pytest.approx(df["a"].ewm_mean(span=3).mean())
    def test_concentration_top_n(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "cat": ["x", "x", "y", "z"]})
        out = self._built(df, concentration_top_n=2)
        assert out.select("cat_top1_conc", "cat_top2_conc", "cat_top2_avg_conc").row(0) == (0.5, 0.25, 0.375)
        assert "cat_top3_conc" not in out.columns
    def test_boolean_fields(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "flag": [True, False, True]})
        assert self._built(df)["flag_mean"].item() == pytest.approx(2 / 3)
        assert self._starting_with("flag", self._built(df, exclude_fields=["flag"])) == []
    def test_ts_diff_fields_excluded(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "when": [datetime(2024, 1, 1, hour) for hour in (0, 1, 3)]})
        assert self._built(df)["when_tsd_mean"].to_list() == [90.0]
        assert self._starting_with("when", self._built(df, ts_diff_fields=["when"], exclude_fields=["when"])) == []
    def test_categorical_fields_excluded(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "cat": ["x", "y", "z"]})
        assert self._built(df)["cat_nunique"].to_list() == [3]
        assert self._starting_with("cat", self._built(df, exclude_fields=["cat"])) == []
    def test_gpu_engine_fallback(self, caplog):
        # Without CUDA the choice is reported, and the features that the GPU engine cannot compute are left out all the same.
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
        with patch("pyutilz.data.polarslib.is_cuda_available", return_value=False), caplog.at_level("WARNING"):
            exprs, _, _ = build_aggregate_features_polars(df, engine="gpu")
        assert any("CUDA seems to be unavailable" in record.getMessage() for record in caplog.records)
        names = df.select(exprs).columns
        assert "a_mean" in names
        assert "a_mode_min" not in names


# ============================================================
# create_ts_features_polars (lines 596-658)
# ============================================================


@pytest.mark.skipif(not _has_polars_ds, reason="polars_ds not installed")
@patch("pyutilz.data.polarslib.clean_ram")
@pytest.mark.slow  # >3s measured (pytest --durations, 2026-09-02)
class TestCreateTsFeaturesPolars:
    """The windows, the keys and the types of the result."""

    def _make_ts_df(self, n=50):
        base = datetime(2024, 1, 1)
        return pl.DataFrame({
            "ts": [base + timedelta(hours=i) for i in range(n)],
            "val": [float(i) for i in range(n)],
        }).lazy()

    def test_rolling_basic(self, mock_clean):
        result = create_ts_features_polars(self._make_ts_df(), index_column="ts", period="5h", rolling=True, numaggs=["mean", "std"], engine="cpu")
        assert result.height == 50
        # The last window holds the rows 45 to 49.
        assert result.sort("ts").select("nrecs", "val_mean", "val_std").row(-1) == (5, 47.0, pytest.approx(2.5**0.5))
    def test_group_by_dynamic_basic(self, mock_clean):
        result = create_ts_features_polars(self._make_ts_df(), index_column="ts", period="10h", every="5h", numaggs=["mean"], engine="cpu").sort("ts")
        steps = result["ts"].diff().drop_nulls().unique().to_list()
        assert steps == [timedelta(hours=5)]
        # From 03:00 to 12:00 of the first day.
        assert result.select("ts", "nrecs", "val_mean").row(1) == (datetime(2024, 1, 1, 3), 10, 7.5)
    def test_rolling_with_group_by(self, mock_clean):
        base = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "ts": [base + timedelta(hours=i) for i in range(40)],
            "grp": ["A", "B"] * 20,
            "val": [float(i) for i in range(40)],
        }).lazy()
        result = create_ts_features_polars(
            df, index_column="ts", period="10h", rolling=True,
            group_by="grp", numaggs=["mean"], engine="cpu",
        ).sort("ts")
        # Each window holds the rows of its own key only: 30, 32, ..., 38 and 31, 33, ..., 39.
        assert result.select("grp", "nrecs", "val_mean").rows()[-2:] == [("A", 5, 34.0), ("B", 5, 35.0)]
    def test_group_by_with_existing_exclude(self, mock_clean):
        # The key joins the fields that the caller has excluded, and does not replace them.
        base = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "ts": [base + timedelta(hours=i) for i in range(40)],
            "grp": ["A", "B"] * 20,
            "val": [float(i) for i in range(40)],
            "extra": [float(i) for i in range(40)],
        }).lazy()
        result = create_ts_features_polars(
            df, index_column="ts", period="10h", rolling=True,
            group_by="grp", exclude_fields=["extra"],
            numaggs=["mean"], engine="cpu",
        )
        assert "val_mean" in result.columns
        assert [name for name in result.columns if name.startswith(("extra", "grp"))] == ["grp"]
    def test_closed_default_rolling(self, mock_clean):
        # A rolling window ends with its own row, so it is closed on the right by default.
        df = self._make_ts_df()
        kwargs = dict(index_column="ts", period="5h", rolling=True, numaggs=["mean"], engine="cpu")
        default = create_ts_features_polars(df, **kwargs)
        assert default.equals(create_ts_features_polars(df, closed="right", **kwargs))
        assert default["val_mean"][-1] == 47.0
        assert create_ts_features_polars(df, closed="left", **kwargs)["val_mean"][-1] == 46.0
    def test_closed_default_dynamic(self, mock_clean):
        # line 597: closed defaults to "left" for non-rolling. Hourly rows 0..49 with 10h windows every 5h, labelled from
        # 2023-12-31 22:00. Left-closed, the first window [22:00, 08:00) holds rows 00:00..07:00 = 8 rows; a right-closed
        # default would take 00:00..08:00 = 9 rows. The assertion pins both the default and the boundary it implies.
        df = self._make_ts_df()
        kwargs = dict(index_column="ts", period="10h", every="5h", numaggs=["mean"], engine="cpu")
        default = create_ts_features_polars(df, **kwargs)
        explicit_left = create_ts_features_polars(df, closed="left", **kwargs)
        assert default.equals(explicit_left)
        first = default.sort("ts").row(0, named=True)
        assert first["ts"] == datetime(2023, 12, 31, 22, 0)
        assert first["nrecs"] == 8

    def test_dtype_float32(self, mock_clean):
        df = self._make_ts_df()
        result = create_ts_features_polars(
            df, index_column="ts", period="10h", every="5h",
            numaggs=["mean", "std"], dtype=pl.Float32, engine="cpu",
        )
        # Numeric cols should be Float32
        float_columns = [c for c in result.columns if result[c].dtype.is_float()]
        assert float_columns, "no float output columns to check the dtype of"
        for c in float_columns:
            assert result[c].dtype == pl.Float32

    def test_clean_memory_false(self, mock_clean):
        kwargs = dict(index_column="ts", period="10h", every="5h", numaggs=["mean"], engine="cpu")
        create_ts_features_polars(self._make_ts_df(), clean_memory=False, **kwargs)
        mock_clean.assert_not_called()
        create_ts_features_polars(self._make_ts_df(), **kwargs)
        mock_clean.assert_called()
    def test_include_boundaries(self, mock_clean):
        df = self._make_ts_df()
        result = create_ts_features_polars(
            df, index_column="ts", period="10h", every="5h",
            include_boundaries=True, numaggs=["mean"], engine="cpu",
        )
        width = result.select(width=pl.col("_upper_boundary") - pl.col("_lower_boundary"))["width"]
        assert width.unique().to_list() == [timedelta(hours=10)]
        assert result["_lower_boundary"].to_list() == result["ts"].to_list()
    def test_accepts_eager_dataframe_not_only_lazyframe(self, mock_clean):
        # Regression: df.rolling(...).agg(...) on a genuine eager pl.DataFrame
        # returns a DataFrame (not a LazyFrame), which has no .collect() method.
        # The function used to call res.collect(engine=...) unconditionally,
        # so passing an actual DataFrame (the type its own signature declares)
        # raised AttributeError on every call. Every other test in this class
        # passes a LazyFrame (via ._make_ts_df()'s .lazy()), which happened to
        # mask this because LazyFrame.rolling().agg() already returns a LazyFrame.
        df = self._make_ts_df().collect()
        assert isinstance(df, pl.DataFrame)
        result = create_ts_features_polars(
            df, index_column="ts", period="5h", rolling=True,
            numaggs=["mean"], engine="cpu",
        )
        assert isinstance(result, pl.DataFrame)
        assert result.height > 0


# ============================================================
# bin_numerical_columns — advanced paths (lines 714+)
# ============================================================


@patch("pyutilz.data.polarslib.clean_ram")
class TestBinNumericalColumnsAdvanced:
    """Which columns are dropped, which are clipped, and what is logged about it."""

    def test_verbose_warnings(self, mock_clean):
        df = pl.DataFrame({
            "a": [5] * 20,
            "b": list(range(20)),
        }).lazy()
        bins, _, _, dropped, _ = bin_numerical_columns(
            df, target_columns=[], verbose=2,
        )
        assert "a" in dropped

    def test_clean_features_clipping(self, mock_clean):
        # Two outliers stretch the range so far that the other hundred values share one bin; the fences bring them back.
        df = pl.DataFrame({"a": [float(v) for v in [*range(100), 10000, -10000]]}).lazy()
        bins, _, clips, _, _ = bin_numerical_columns(df, target_columns=[], clean_features=True, verbose=1)
        assert clips == {"a": {"lower_bound": -129.0, "upper_bound": 228.0}}
        assert bins["a"].n_unique() == 6
        bins, _, clips, _, _ = bin_numerical_columns(df, target_columns=[], clean_features=False)
        assert clips == {}
        assert bins["a"].n_unique() == 3
    def test_clean_targets_only(self, mock_clean):
        values = [float(v) for v in [*range(100), 10000]]
        df = pl.DataFrame({"feat": values, "tgt": values}).lazy()
        _, _, clips, _, _ = bin_numerical_columns(df, target_columns=["tgt"], clean_targets=True, clean_features=False, verbose=1)
        assert clips == {"tgt": {"lower_bound": 0.0, "upper_bound": 225.0}}
        _, _, clips, _, _ = bin_numerical_columns(df, target_columns=["tgt"], clean_targets=False, clean_features=True, verbose=1)
        assert list(clips) == ["feat"]
    def test_min_nuniques_to_clip(self, mock_clean):
        # Five different values and one outlier: they are clipped only when so few different values are allowed to be.
        df = pl.DataFrame({"a": [*map(float, range(5))] * 12 + [100000.0]}).lazy()
        for limit, clipped in ((2, ["a"]), (100, [])):
            _, _, clips, _, _ = bin_numerical_columns(df, target_columns=[], clean_features=True, min_nuniques_to_clip=limit, verbose=1)
            assert list(clips) == clipped
    def test_binned_targets_skip_target_cols(self, mock_clean):
        # Targets that are binned already are taken as they are, not binned again.
        df = pl.DataFrame({"feat": list(range(50)), "tgt": list(range(50))}).lazy()
        pre_binned = pl.DataFrame({"tgt": [i % 7 for i in range(50)]})
        bins, _, _, _, _ = bin_numerical_columns(df, target_columns=["tgt"], binned_targets=pre_binned, verbose=0)
        assert bins["tgt"].to_list() == pre_binned["tgt"].to_list()
    def test_dead_columns_in_binning_phase(self, mock_clean):
        df = pl.DataFrame({
            "a": [5.0] * 20,
            "b": [float(i) for i in range(20)],
        }).lazy()
        bins, _, _, dropped, _ = bin_numerical_columns(
            df, target_columns=[], verbose=1,
        )
        assert "a" in dropped

    def test_clean_targets_quantiles(self, mock_clean):
        # The quartiles are computed for the columns that may be clipped, here the target only.
        values = [float(v) for v in range(100)]
        df = pl.DataFrame({"feat": values, "tgt": values}).lazy()
        _, _, _, _, stats = bin_numerical_columns(df, target_columns=["tgt"], clean_targets=True, clean_features=False, verbose=0)
        assert sorted(stats) == ["feat_max", "feat_min", "tgt_max", "tgt_min", "tgt_q1", "tgt_q3"]
    def test_stats_empty_df(self, mock_clean):
        # A frame with no rows has no min/max, so every column is dead and nothing is left to bin.
        # This used to escape as a raw polars OutOfBoundsError from a .row(0) on a 0-column frame;
        # an empty-in/empty-out result is the contract a caller can actually act on.
        df = pl.DataFrame({"a": pl.Series([], dtype=pl.Float64)}).lazy()
        bins, binned_targets, public_clips, columns_to_drop, _ = bin_numerical_columns(df, target_columns=[], verbose=0)
        assert bins.width == 0
        assert columns_to_drop == ["a"]
        assert public_clips == {}
        assert binned_targets is None

    def test_verbose_level2(self, mock_clean, caplog):
        # Above level 1 the steps are logged as well.
        df = pl.DataFrame({"a": [float(i) for i in range(50)]}).lazy()
        with caplog.at_level("INFO"):
            bin_numerical_columns(df, target_columns=[], verbose=1)
            assert caplog.records == []
            bin_numerical_columns(df, target_columns=[], verbose=2)
        assert [record.getMessage() for record in caplog.records] == ["Computing Min/Max/Quantiles...", "Binning columns..."]
    def test_clipping_with_inf(self, mock_clean):
        # Infinite values are clipped to finite fences, which are those of the other values.
        values = [float("-inf"), *map(float, range(98)), float("inf")]
        df = pl.DataFrame({"a": values}).lazy()
        bins, _, clips, _, _ = bin_numerical_columns(df, target_columns=[], clean_features=True, verbose=1)
        assert clips == {"a": {"lower_bound": -123.0, "upper_bound": 220.0}}
        assert bins["a"].n_unique() == 6
