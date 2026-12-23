"""Behaviour of ``pyutilz.data.polarslib.aggregations``: a missing field group is filled from the frame's columns of the matching
dtype, a given group is kept as it is, a subgroup drops its own filter field from the categorical list, exclusions remove the
named fields from every group, and a default is used only for a None value. Frames are small polars frames built in memory."""

from __future__ import annotations

import platform
import sys
import types
from datetime import datetime, timedelta

import polars as pl
import polars.selectors as cs
import pytest

from pyutilz.data.polarslib import aggregations


def _frame():
    return pl.DataFrame(
        {
            "flag": [True, False],
            "amount": [1.5, 2.5],
            "count": [1, 2],
            "city": ["a", "b"],
            "when": [None, None],
        },
        schema_overrides={"when": pl.Datetime},
    )


class TestOrDefault:
    def test_none_takes_the_default(self):
        assert aggregations._or_default(None, 3) == 3

    def test_any_other_value_is_kept_even_when_falsy(self):
        assert aggregations._or_default(0, 3) == 0
        assert aggregations._or_default("", "x") == ""


class TestExpandDefaultFields:
    def test_missing_groups_are_filled_from_the_frame_by_dtype(self):
        booleans, timestamps, numerics, categoricals = aggregations._expand_default_fields(_frame(), None, None, None, None)
        assert booleans == ["flag"]
        assert timestamps == ["when"]
        assert set(numerics) == {"amount", "count"}
        assert categoricals == ["city"]

    def test_a_given_group_is_kept_as_it_is(self):
        booleans, _, numerics, _ = aggregations._expand_default_fields(_frame(), ["mine"], None, ["amount"], None)
        assert booleans == ["mine"]
        assert numerics == ["amount"]


class TestSubgroupCategoricals:
    def test_the_filter_field_is_removed_from_a_copy(self):
        original = ["city", "shop"]
        assert aggregations._subgroup_categoricals(original, "shop") == ["city"]
        assert original == ["city", "shop"]

    def test_a_filter_field_not_in_the_list_leaves_it_unchanged(self):
        assert aggregations._subgroup_categoricals(["city"], "shop") == ["city"]


class TestWithout:
    def test_the_excluded_names_are_removed(self):
        assert aggregations._without(["a", "b", "c"], ["b"]) == ["a", "c"]

    def test_the_order_of_the_fields_is_kept(self):
        """It becomes the column order of the features; a set gave another one in every process."""
        fields = ["zeta_fx", "alpha_px", "beta_vol", "gamma_qty", "delta_fee", "epsilon_tax"]
        assert aggregations._without(fields, ["zeta_fx"]) == fields[1:]

    def test_an_empty_or_missing_list_is_returned_unchanged(self):
        assert aggregations._without(None, ["a"]) is None
        assert aggregations._without([], ["a"]) == []


class TestApplyExclusions:
    def test_no_exclusions_return_every_group_unchanged(self):
        groups = (["f"], ["t"], ["n"], ["c"])
        assert aggregations._apply_exclusions(*groups, None) == groups

    def test_the_excluded_field_is_dropped_from_every_group(self):
        out = aggregations._apply_exclusions(["x", "y"], ["x"], ["x", "z"], ["x"], ["x"])
        assert [sorted(group) for group in out] == [["y"], [], ["z"], []]


class TestEngineChecks:
    def test_polars_ds_is_loaded_when_the_cpu_has_avx2(self, monkeypatch):
        seen, package = [], types.ModuleType("polars_ds")
        monkeypatch.setattr(platform, "machine", lambda: "AMD64")
        monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag: seen.append(flag) or True)
        monkeypatch.setitem(sys.modules, "polars_ds", package)
        assert aggregations._load_polars_ds() is package
        assert seen == ["avx2"]

    def test_polars_ds_is_not_loaded_without_avx2(self, monkeypatch):
        seen = []
        monkeypatch.setattr(platform, "machine", lambda: "AMD64")
        monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag: seen.append(flag) or False)
        monkeypatch.setitem(sys.modules, "polars_ds", None)  # loading it would raise
        assert aggregations._load_polars_ds() is None
        assert seen == ["avx2"]

    def test_a_gpu_engine_without_cuda_warns(self, monkeypatch, caplog):
        monkeypatch.setattr(aggregations._facade, "is_cuda_available", lambda: False)
        with caplog.at_level("WARNING"):
            aggregations._warn_if_cuda_unavailable("gpu")
        assert any("CUDA seems to be unavailable" in rec.getMessage() for rec in caplog.records)

    def test_a_gpu_engine_with_cuda_does_not_warn(self, monkeypatch, caplog):
        monkeypatch.setattr(aggregations._facade, "is_cuda_available", lambda: True)
        with caplog.at_level("WARNING"):
            aggregations._warn_if_cuda_unavailable("gpu")
        assert caplog.records == []

    def test_a_cpu_engine_never_warns_about_cuda(self, monkeypatch, caplog):
        monkeypatch.setattr(aggregations._facade, "is_cuda_available", lambda: False)
        with caplog.at_level("WARNING"):
            aggregations._warn_if_cuda_unavailable("cpu")
        assert caplog.records == []


NAN = float("nan")
INF = float("inf")


class TestWeightedMean:
    def weighted_mean(self, values, weights, **options):
        """Weighted mean of column ``x`` by column ``w``."""
        df = pl.DataFrame({"x": values, "w": weights})
        return df.select(aggregations.add_weighted_aggregates(cs.by_name("x"), ["w"], **options)).item()

    @pytest.mark.parametrize("missing", [None, NAN, INF, -INF])
    def test_the_weight_of_a_missing_value_is_not_counted(self, missing):
        assert self.weighted_mean([10.0, missing], [1.0, 3.0]) == 10.0

    def test_a_value_without_a_weight_is_not_counted(self):
        assert self.weighted_mean([10.0, 20.0, 70.0], [1.0, 1.0, None]) == 15.0

    def test_small_integers_do_not_wrap_around(self):
        """100 * 100 is 16 in Int8."""
        small = pl.Series([100, 100], dtype=pl.Int8)
        assert self.weighted_mean(small, small) == 100.0

    @pytest.mark.parametrize("values", [[1.0, 2.0], [None, None], [NAN, None]])
    def test_a_group_without_a_weighted_mean_gets_the_filler(self, values):
        weights = [1.0, -1.0]
        values = pl.Series(values, dtype=pl.Float64)
        assert self.weighted_mean(values, weights) == 0.0
        assert self.weighted_mean(values, weights, nans_filler=-1.0) == -1.0

    def test_a_subgroup_filter_sees_the_same_rows_in_both_sums(self):
        df = pl.DataFrame({"x": [10.0, None, 100.0, 300.0], "w": [1.0, 5.0, 1.0, 1.0], "side": ["buy", "buy", "sell", "sell"]})
        found = {
            side: df.select(aggregations.add_weighted_aggregates(cs.by_name("x"), ["w"], expr_filter=lambda e, side=side: e.filter(pl.col("side") == side))).item()
            for side in ("buy", "sell")
        }
        assert found == {"buy": 10.0, "sell": 200.0}


@pytest.fixture()
def no_simd(monkeypatch):
    """An x86 processor without AVX2: the polars-ds features are left out, so that the test does not need that optional package."""
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag="avx2": False)


def _aggregate(df, **options):
    """One row of features of the whole frame, with the packed columns split."""
    exprs, to_unnest, rules = aggregations.build_aggregate_features_polars(df, **options)
    out = df.lazy().select(exprs)
    return (out.with_columns(to_unnest).unnest(rules) if to_unnest else out).collect()


@pytest.mark.usefixtures("no_simd")
class TestSubgroups:
    FRAME = pl.DataFrame({"side": ["buy", "sell"] * 5, "shop": ["a", "b", "c", "a", "b"] * 2, "x": [float(i) for i in range(10)]})

    @pytest.mark.parametrize("subgroups", [{"side": ["buy"], "": [""]}, {"": [""], "side": ["buy"]}])
    def test_the_block_without_a_filter_has_every_category_whatever_the_order(self, subgroups):
        out = _aggregate(self.FRAME, subgroups=subgroups, categorical_fields=["side", "shop"], numerical_fields=["x"], numaggs=["mean"], concentration_top_n=0)
        assert out["side_nunique"].to_list() == [2]
        assert out["shop_nunique"].to_list() == [3]
        assert out["side_buy_shop_nunique"].to_list() == [3]
        assert "side_buy_side_nunique" not in out.columns

    def test_a_time_weighted_mean_sees_the_timestamps_of_the_subgroup(self):
        start = datetime(2026, 1, 1)
        df = self.FRAME.with_columns(ts=pl.Series([start + timedelta(hours=i) for i in range(10)]))
        options = dict(numerical_fields=["x"], categorical_fields=[], numaggs=["mean"], ewm_timestamp="ts", ewm_time_half_lifes=["2h"])
        both = _aggregate(df, subgroups={"side": ["buy", "sell"]}, **options)
        for side in ("buy", "sell"):
            alone = _aggregate(df.filter(pl.col("side") == side), **options)
            assert both[f"side_{side}_x_ewm_ts_hl=2h_mean"].item() == pytest.approx(alone["x_ewm_ts_hl=2h_mean"].item())


class TestUndefinedStatistics:
    CONSTANT = pl.DataFrame({"ts": [datetime(2026, 1, 1) + timedelta(hours=i) for i in range(6)], "x": [5.0] * 6, "price_skew": [float(i) for i in range(6)]})

    @pytest.mark.usefixtures("no_simd")
    def test_a_time_difference_without_spread_gets_the_filler(self):
        """Every step is one hour: the statistic is 0/0, although each of its inputs is an ordinary number."""
        out = _aggregate(self.CONSTANT, numerical_fields=["x"], numaggs=["mean", "skew", "kurtosis"], nans_filler=-1.0)
        assert out.select("ts_tsd_mean", "ts_tsd_skew", "ts_tsd_kurtosis").row(0) == (60.0, -1.0, -1.0)

    @pytest.mark.usefixtures("no_simd")
    def test_only_statistics_are_listed_and_not_the_fields_named_like_one(self):
        fragile = []
        custom = [pl.col("x").skew().alias("my_skew"), pl.col("x").sum().alias("total")]
        aggregations.build_aggregate_features_polars(
            self.CONSTANT, numerical_fields=["price_skew"], numaggs=["mean", "skew"], custom_expressions=custom, fragile_features=fragile
        )
        assert fragile == ["my_skew", "price_skew_skew"]

    def test_every_listed_feature_is_a_column_of_the_result(self):
        pytest.importorskip("polars_ds")
        if aggregations._load_polars_ds() is None:
            pytest.skip("polars_ds needs AVX2, which this processor does not have")
        fragile = []
        df = self.CONSTANT.with_columns(flag=pl.Series([True, False] * 3), y=pl.col("price_skew") * 2)
        out = _aggregate(
            df, numerical_fields=["x"], numaggs=["skew"], corr_fields={"x": "y"}, corr_methods=["pearson"], linreg_timestamp_field="ts", fragile_features=fragile
        )
        assert set(fragile) <= set(out.columns)
        expected = {"flag_lziv", "x_peak_max_lziv", "x_skew", "x_cid_ce", "x_c3_stats-1", "corr_x-y-pearson", "x_linreg_k", "x_linregby_ts_b"}
        assert expected <= set(fragile)
