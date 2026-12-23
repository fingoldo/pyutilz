"""Behaviour of ``pyutilz.data.polarslib.ts_features``: every feature that a window leaves undefined gets the caller's filler, the
index and the group keys keep their type and values whatever the type of the features, and the builder is told about the engine.
Frames are small polars frames built in memory."""

from __future__ import annotations

import platform
from datetime import datetime, timedelta

import polars as pl
import pytest

from pyutilz.data.polarslib import ts_features

START = datetime(2026, 1, 1)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Skip the memory release, which is slow, and the polars-ds features, which need an optional package."""
    monkeypatch.setattr(ts_features._facade, "clean_ram", lambda: None)
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(ts_features._facade, "check_cpu_flag", lambda flag="avx2": False)


def _frame(**columns):
    """Twelve hourly rows with the given columns."""
    return pl.DataFrame({"ts": [START + timedelta(hours=i) for i in range(12)], **columns})


class TestFiller:
    OPTIONS = dict(index_column="ts", period="12h", numerical_fields=["x"], numaggs=["mean", "skew", "kurtosis"], weighting_fields=["w"])

    @pytest.mark.parametrize("filler", [None, -1.0])
    def test_every_undefined_feature_gets_it(self, filler):
        df = _frame(x=[5.0] * 12, w=[0.0] * 12)
        out = ts_features.create_ts_features_polars(df, **self.OPTIONS, **({} if filler is None else {"nans_filler": filler}))
        undefined = ["x_skew", "x_kurtosis", "x_wmeanby_w", "ts_tsd_skew", "ts_tsd_kurtosis"]
        assert out.select(undefined).row(0) == (filler or 0.0,) * len(undefined)
        assert out["x_mean"].to_list() == [5.0]

    def test_a_key_named_like_a_statistic_is_left_alone(self):
        """The features to clean were found by a part of their name, and this key contains one of the parts."""
        df = _frame(x=[float(i) for i in range(12)], w=[1.0] * 12, corr_id=["k"] * 12)
        out = ts_features.create_ts_features_polars(df, group_by="corr_id", **self.OPTIONS)
        assert out["corr_id"].to_list() == ["k"]


class TestKeys:
    IDS = [2**24, 2**24 + 1]  # one Float32 number stands for both

    @pytest.mark.parametrize("group_by", ["key", ["key"]])
    def test_a_rolling_window_keeps_the_keys_and_the_index(self, group_by):
        df = pl.DataFrame({"idx": [2**24 + i for i in range(4)], "key": self.IDS * 2, "v": [1.0, 2.0, 3.0, 4.0]}).set_sorted("idx")
        out = ts_features.create_ts_features_polars(
            df, index_column="idx", period="10i", rolling=True, group_by=group_by, numerical_fields=["v"], numaggs=["mean"], dtype=pl.Float32
        ).sort("idx")
        assert out.select("idx", "key").to_dict(as_series=False) == {"idx": [2**24 + i for i in range(4)], "key": self.IDS * 2}
        assert out["v_mean"].dtype == pl.Float32

    def test_the_boundaries_of_a_window_are_kept(self):
        df = pl.DataFrame({"idx": [2**24 + i for i in range(1, 5)], "v": [1.0, 2.0, 3.0, 4.0]}).set_sorted("idx")
        out = ts_features.create_ts_features_polars(
            df, index_column="idx", period="1i", include_boundaries=True, numerical_fields=["v"], numaggs=["mean"], dtype=pl.Float32
        )
        assert out["_lower_boundary"].to_list() == [2**24 + i for i in range(1, 5)]
        assert out["_upper_boundary"].to_list() == [2**24 + i for i in range(2, 6)]


class TestDecimalColumns:
    def test_they_have_the_features_of_the_same_numbers_in_float64(self):
        """Some releases of polars raise for them, and others leave the mean null."""
        wide = _frame(x=[i % 5 + 0.25 for i in range(12)], w=[1.0, 2.0, 3.0] * 4)
        options = dict(index_column="ts", period="6h", weighting_fields=["w"], othersvals_at_extremums=True, ewm_spans=[3])
        expected = ts_features.create_ts_features_polars(wide, **options)
        decimals = wide.with_columns(pl.col("x", "w").cast(pl.Decimal(12, 2)))
        assert ts_features.create_ts_features_polars(decimals, **options).equals(expected)
        assert expected["x_mean"].null_count() == 0

    def test_a_decimal_key_keeps_its_type(self):
        df = _frame(x=[float(i) for i in range(12)], key=pl.Series([1.0, 2.0] * 6).cast(pl.Decimal(12, 2)))
        out = ts_features.create_ts_features_polars(df, index_column="ts", period="12h", group_by="key", numaggs=["mean"])
        assert out.schema["key"] == df.schema["key"]
        assert sorted(out["x_mean"].to_list()) == [5.0, 6.0]


class TestEngine:
    class GPUEngine:
        """Stands for ``polars.GPUEngine``, a configured engine object."""

    @pytest.mark.parametrize(("engine", "expected"), [("cpu", "cpu"), ("gpu", "gpu"), ("streaming", "cpu"), ("auto", "cpu"), (GPUEngine(), "gpu")])
    def test_the_builder_is_asked_for_features_that_the_engine_can_compute(self, engine, expected, monkeypatch):
        asked = []

        def builder(df, **options):
            asked.append(options["engine"])
            return [pl.len()], [], []

        class CollectedError(Exception):
            """Raised in place of running the query."""

        def collect(self, *args, **options):
            if "engine" not in options:  # older releases of polars run small queries of their own while the frame is built
                return real_collect(self, *args, **options)
            asked.append(options["engine"])
            raise CollectedError

        real_collect = pl.LazyFrame.collect
        monkeypatch.setattr(ts_features, "build_aggregate_features_polars", builder)
        monkeypatch.setattr(pl.LazyFrame, "collect", collect)
        with pytest.raises(CollectedError):
            ts_features.create_ts_features_polars(_frame(), index_column="ts", period="1h", engine=engine)
        assert asked == [expected, engine]
