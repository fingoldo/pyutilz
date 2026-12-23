"""Values of the features that ``pyutilz.data.polarslib`` builds: the same numbers give the same features in every numeric type, the same data give the
same features in every call, the steps of a timestamp keep fractions of a second, and features that the processor cannot compute are reported. Frames are
small polars frames built in memory."""

from __future__ import annotations

import math
import platform
import sys
import types
from datetime import datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from pyutilz.data.polarslib import aggregations, ts_features

START = datetime(2026, 1, 1)


@pytest.fixture(autouse=True)
def _keep_the_memory(monkeypatch):
    """Skip the release of memory, which is slow."""
    monkeypatch.setattr(ts_features._facade, "clean_ram", lambda: None)


@pytest.fixture()
def no_avx2(monkeypatch):
    """An x86 processor without AVX2, for which the features of polars_ds are left out. The tests then do not need that optional package."""
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag="avx2": False)


@pytest.fixture()
def polars_ds(monkeypatch):
    """The optional package. Its features are built whatever processor the tests run on, as long as the package can be imported there."""
    monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag="avx2": True)
    return pytest.importorskip("polars_ds")


def _features(df, **options):
    """One row with the features of the whole frame, which is a single group."""
    exprs, to_unnest, rules = aggregations.build_aggregate_features_polars(df, **options)
    out = df.lazy().group_by(group=pl.lit(1)).agg(exprs)
    return (out.with_columns(to_unnest).unnest(rules) if to_unnest else out).drop("group").collect()


def _same(left, right):
    """Whether two values are equal up to the rounding of a sum."""
    if isinstance(left, (int, float, Decimal)) and isinstance(right, (int, float, Decimal)):
        left, right = float(left), float(right)
        return (math.isnan(left) and math.isnan(right)) or math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)
    return left == right


def _different(left, right):
    """The names of the columns in which two frames of features differ, with the values."""
    assert left.columns == right.columns
    pairs = ((name, left[name].to_list(), right[name].to_list()) for name in left.columns)
    return {name: (ours, theirs) for name, ours, theirs in pairs if not all(map(_same, ours, theirs))}


class TestTypeOfTheColumn:
    """The features of one set of numbers, kept in Float64 and in a narrower type."""

    # Type, and the size of the numbers: near the end of its range, or beyond the integers whose square fits into 64 bits.
    TYPES = [
        ("Int8", 100),
        ("UInt8", 200),
        ("Int16", 30_000),
        ("UInt16", 60_000),
        ("Int32", 2_000_000_000),
        ("UInt32", 4_000_000_000),
        ("Int64", 9_000_000_000),
        ("UInt64", 9_000_000_000),
        ("Decimal", 2_000_000_000),
    ]

    @staticmethod
    def _frames(name, size):
        """The same 24 rows with the columns ``p`` and ``q`` in Float64 and in the type called ``name``."""
        signed = not name.startswith("U")
        df = pl.DataFrame(
            {
                "ts": [START + timedelta(seconds=3 * i) for i in range(24)],
                "p": [float(int(size * (0.35 + 0.65 * abs(math.sin(i * 1.7)))) * (-1 if signed and i % 5 == 0 else 1)) for i in range(24)],
                "q": [float(int(size * (0.30 + 0.70 * abs(math.cos(i * 1.3))))) for i in range(24)],
                "shop": ["a", "b", "c"] * 8,
            }
        )
        return df, df.with_columns(pl.col("p", "q").cast(pl.Decimal(14, 2) if name == "Decimal" else getattr(pl, name)))

    @pytest.mark.parametrize(("name", "size"), TYPES)
    def test_sums_products_and_weighted_means(self, name, size, no_avx2, monkeypatch):
        monkeypatch.setattr(aggregations._facade, "is_cuda_available", lambda: True)
        wide, narrow = self._frames(name, size)
        # The features of the GPU engine are those without the modes, which older releases of polars do not compute for Decimal columns.
        options = dict(engine="gpu", numaggs=["sum", "product"], quantiles=[], weighting_fields=["q"], add_peaks_stats=False)
        assert _different(_features(wide, **options), _features(narrow, **options)) == {}

    @pytest.mark.parametrize(("name", "size"), TYPES)
    def test_the_statistics_of_polars_ds(self, name, size, polars_ds):
        wide, narrow = self._frames(name, size)
        options = dict(
            numaggs=["mean"],
            corr_fields={"p": "q"},
            linreg_timestamp_field="ts",
            pds_numaggs=["hmean", "query_abs_energy", "query_cid_ce", "query_mean_abs_change", "query_permute_entropy", "query_first_digit_cnt"],
        )
        assert _different(_features(wide, **options), _features(narrow, **options)) == {}

    @pytest.mark.skipif(tuple(int(part) for part in pl.__version__.split(".")[:2]) < (1, 23), reason="polars has the engine since 1.23")
    def test_the_peaks_of_decimals_in_the_streaming_engine(self, no_avx2):
        """That engine took the last number in each chunk of a rising Decimal column for a peak."""
        df = pl.DataFrame({"p": [float(i) for i in range(50)]}).with_columns(pl.col("p").cast(pl.Decimal(14, 2)))
        exprs, _, _ = aggregations.build_aggregate_features_polars(df, numaggs=[], quantiles=[])
        with pl.Config() as config:
            config.set_streaming_chunk_size(7)
            out = df.lazy().select(exprs).collect(engine="streaming")
        assert out["p_peak_max_mean"].item() == pytest.approx(1 / 50)

    @pytest.mark.parametrize(("name", "size"), TYPES)
    def test_the_shares_of_the_largest_entities(self, name, size):
        amounts = pl.Series([float(size), float(size), float(size // 2), float(size // 2)]).cast(pl.Decimal(14, 2) if name == "Decimal" else getattr(pl, name))
        df = pl.DataFrame({"ts": [START] * 4, "shop": ["a", "a", "b", "c"], "amount": amounts})
        out = aggregations.compute_concentrations(df.group_by("ts"), entity="shop", entity_name="shop", by="amount", groupby_columns=("ts",))
        assert out.select("shop-by-amount_top1", "shop-by-amount_top2").row(0) == ("a", "b")
        assert out.select("shop-by-amount_top1_conc", "shop-by-amount_top2_conc").row(0) == pytest.approx((2 / 3, 1 / 6), rel=1e-6)

    def test_an_enum_column_has_the_features_of_a_text_column(self, no_avx2):
        """Only text and Categorical columns were taken for categorical ones by default."""
        text = pl.DataFrame({"shop": ["a", "b", "a", "a"], "x": [1.0, 2.0, 3.0, 4.0]})
        as_text = _features(text)
        assert as_text.select("shop_nunique", "shop_top1_conc").row(0) == (2, 0.75)
        for dtype in (pl.Categorical, pl.Enum(["a", "b"])):
            assert _different(as_text, _features(text.with_columns(pl.col("shop").cast(dtype)))) == {}


class TestTheSameDataTwice:
    def test_ties_give_the_same_correlations_every_time(self, polars_ds):
        """The method ``xi`` orders equal values of the first variable at random."""
        df = pl.DataFrame({"x": [i % 3 for i in range(60)], "y": [float(i * 7 % 23) for i in range(60)]})
        first, *others = [_features(df, numerical_fields=[], corr_fields={"x": "y"}) for _ in range(6)]
        assert [_different(first, other) for other in others] == [{}] * 5

    def test_the_entities_with_equal_shares_come_in_the_order_of_their_names(self):
        names = [f"c{i:03}" for i in range(300)]
        df = pl.DataFrame({"ts": [START] * 300, "customer": names[::-1], "amount": [2.0] * 300})
        out = aggregations.compute_concentrations(df.group_by("ts"), entity="customer", entity_name="customer", by="amount", groupby_columns=("ts",), top_n=3)
        assert out.select(f"customer-by-amount_top{i}" for i in (1, 2, 3)).row(0) == tuple(names[:3])

    def test_the_order_by_name_can_be_asked_for(self):
        df = pl.DataFrame({"ts": [START] * 3, "customer": ["c", "a", "b"], "amount": [3.0, 1.0, 2.0]})
        out = aggregations.compute_concentrations(
            df.group_by("ts"), entity="customer", entity_name="customer", by="amount", groupby_columns=("ts",), sort_by_concentration=False
        )
        assert out.select("customer-by-amount_top1", "customer-by-amount_top2").row(0) == ("a", "b")


class TestPackedColumns:
    """Features that polars computes as one list and that become columns of their own."""

    SHOPS = pl.DataFrame({"ts": [START + timedelta(hours=i) for i in (0, 1, 24, 25, 26)], "shop": ["a", "a", "a", "b", "c"]})

    @pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
    def test_a_window_with_fewer_values_than_columns_has_nulls_in_the_last_ones(self, dtype, no_avx2):
        """The first window, with a single shop, decided for all of them in older releases of polars."""
        out = ts_features.create_ts_features_polars(self.SHOPS, index_column="ts", period="1d", dtype=dtype)
        shares = out.select("shop_top1_conc", "shop_top2_conc", "shop_top3_conc")
        assert shares.dtypes == [dtype] * 3
        assert shares.rows() == [(1.0, None, None), (pytest.approx(1 / 3),) * 3]

    def test_the_largest_entities_of_a_group_with_few_of_them(self):
        df = self.SHOPS.with_columns(day=pl.col("ts").dt.day(), amount=pl.Series([1.0, 1.0, 3.0, 2.0, 1.0]))
        out = aggregations.compute_concentrations(
            df.group_by("day", maintain_order=True), entity="shop", entity_name="shop", by="amount", groupby_columns=("day",), top_n=3
        ).sort("day")
        assert out.select("shop-by-amount_top1", "shop-by-amount_top2", "shop-by-amount_top3").rows() == [("a", None, None), ("a", "b", "c")]

    def test_the_columns_can_be_used_before_the_query_runs(self, polars_ds):
        """The coefficients that a window leaves undefined are filled in the same query."""
        df = pl.DataFrame({"ts": [START + timedelta(hours=i) for i in (0, 24, 25, 26)], "x": [5.0, 1.0, 2.0, 3.0]})
        out = ts_features.create_ts_features_polars(df, index_column="ts", period="1d", nans_filler=-1.0, dtype=pl.Float32)
        assert out.schema["x_linreg_k"] == pl.Float32
        assert out["x_linreg_k"].to_list()[1] == pytest.approx(1.0)


class TestFractionsOfASecond:
    FRAME = pl.DataFrame({"ts": [START + timedelta(milliseconds=400 * i) for i in range(6)], "x": [0.8 * i for i in range(6)]})

    def test_a_step_shorter_than_a_second_is_not_zero(self, no_avx2):
        """Each of these steps counted as zero seconds."""
        out = _features(self.FRAME, numaggs=["mean", "max"], tds_quantiles=[0.5])
        assert out.select("ts_tsd_mean", "ts_tsd_max", "ts_tsd_quantile=0.5").row(0) == pytest.approx((0.4 / 60,) * 3)

    def test_a_regression_on_time_sees_them(self, polars_ds):
        out = _features(self.FRAME, linreg_timestamp_field="ts")
        assert out.select("x_linregby_ts_k", "x_linregby_ts_b").row(0) == pytest.approx((2.0, 0.0), abs=1e-6)


class TestAProcessorWithoutAvx2:
    FRAME = pl.DataFrame({"x": [1.0, 2.0, 4.0], "y": [3.0, 1.0, 2.0], "flag": [True, False, True]})

    def _warnings(self, caplog):
        """What was logged about it."""
        return [record.getMessage() for record in caplog.records if "AVX2" in record.getMessage()]

    def test_the_features_that_are_left_out_are_named_once(self, no_avx2, caplog):
        out = _features(self.FRAME, subgroups={"flag": [True, False]})
        assert not [name for name in out.columns if "lziv" in name or "linreg" in name]
        (message,) = self._warnings(caplog)
        assert "Lempel-Ziv" in message and "linear regressions" in message

    @pytest.mark.parametrize("asked", [{"corr_fields": {"x": "y"}}, {"pds_fields": ["x"]}, {"linreg_fields": ["x"]}])
    def test_fields_named_for_them_are_an_error(self, asked, no_avx2):
        with pytest.raises(RuntimeError, match=f"features of {next(iter(asked))} cannot be built"):
            _features(self.FRAME, **asked)

    def test_an_empty_choice_of_fields_is_no_error(self, no_avx2):
        assert _features(self.FRAME, corr_fields={}, pds_fields=[], linreg_fields=[])["x_mean"].to_list() == [pytest.approx(7 / 3)]

    def test_the_gpu_engine_never_builds_them(self, no_avx2, monkeypatch):
        monkeypatch.setattr(aggregations._facade, "is_cuda_available", lambda: True)
        assert "corr_x-y-pearson" not in _features(self.FRAME, engine="gpu", corr_fields={"x": "y"}).columns

    def test_a_processor_of_another_kind_needs_no_avx2(self, monkeypatch):
        package = types.ModuleType("polars_ds")
        monkeypatch.setattr(platform, "machine", lambda: "arm64")
        monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag="avx2": False)
        monkeypatch.setitem(sys.modules, "polars_ds", package)
        assert aggregations._load_polars_ds() is package

    def test_a_missing_package_is_named_with_the_way_to_get_it(self, monkeypatch):
        monkeypatch.setattr(aggregations._facade, "check_cpu_flag", lambda flag="avx2": True)
        monkeypatch.setitem(sys.modules, "polars_ds", None)
        with pytest.raises(ImportError, match=r'pip install "pyutilz\[polars-ds\]"'):
            _features(self.FRAME)
