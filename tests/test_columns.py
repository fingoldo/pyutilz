"""Behaviour of ``pyutilz.data.polarslib.columns``: the NaN and infinite column finders report only the columns that hold
such values, ``clean_numeric`` replaces non-finite floats while keeping nulls unless asked to fill them, the aggregate
guard cleans only the stats that go non-finite on near-constant data, and the f64 to f32 cast leaves other columns
alone. Polars is used directly on small in-memory frames."""

from __future__ import annotations

from decimal import Decimal

import polars as pl
import pytest

from pyutilz.data.polarslib import columns


class TestFinders:
    def test_only_the_column_with_a_nan_is_reported(self):
        df = pl.DataFrame({"a": [1.0, float("nan")], "b": [1.0, 2.0]})
        assert columns.find_nan_cols(df).columns == ["a"]

    def test_only_the_column_with_an_infinity_is_reported(self):
        df = pl.DataFrame({"a": [1.0, 2.0], "b": [1.0, float("inf")]})
        assert columns.find_infinite_cols(df).columns == ["b"]

    def test_a_clean_frame_has_no_nan_or_infinite_columns(self):
        df = pl.DataFrame({"a": [1.0, 2.0]})
        assert columns.find_nan_cols(df).columns == []
        assert columns.find_infinite_cols(df).columns == []


class TestCleanNumeric:
    def test_infinities_and_nans_are_replaced_with_the_filler(self):
        df = pl.DataFrame({"x": [1.0, float("inf"), float("-inf"), float("nan")]})
        out = df.select(columns.clean_numeric(pl.col("x"), nans_filler=-1.0)).to_series().to_list()
        assert out == [1.0, -1.0, -1.0, -1.0]

    def test_a_null_is_kept_as_null_by_default(self):
        df = pl.DataFrame({"x": [1.0, None]})
        assert df.select(columns.clean_numeric(pl.col("x"))).to_series().to_list() == [1.0, None]

    def test_fill_nulls_turns_a_null_into_the_filler_as_well(self):
        df = pl.DataFrame({"x": [1.0, None]})
        out = df.select(columns.clean_numeric(pl.col("x"), nans_filler=0.5, fill_nulls=True)).to_series().to_list()
        assert out == [1.0, 0.5]


class TestAggregateGuard:
    def test_skew_on_constant_data_is_cleaned_to_the_filler(self):
        df = pl.DataFrame({"k": [2.0, 2.0, 2.0]})
        raw = df.select(pl.col("k").skew()).to_series().to_list()[0]
        assert raw != raw  # NaN: the raw stat is non-finite
        assert df.select(columns.apply_agg_func_safe(pl.col("k").skew(), "skew")).to_series().to_list() == [0.0]

    def test_a_stat_not_prone_to_nan_passes_through_unchanged(self):
        df = pl.DataFrame({"k": [2.0, 2.0, 2.0]})
        assert df.select(columns.apply_agg_func_safe(pl.col("k").mean(), "mean")).to_series().to_list() == [2.0]


class TestCastAndDtypes:
    def test_float64_columns_become_float32(self):
        out = columns.cast_f64_to_f32(pl.DataFrame({"x": [1.5]}))
        assert out.schema["x"] == pl.Float32

    def test_integer_columns_are_cast_to_float32_too(self):
        out = columns.cast_f64_to_f32(pl.DataFrame({"x": [1.5], "y": [2]}))
        assert out.schema["y"] == pl.Float32

    @pytest.mark.parametrize("lazy", [False, True])
    def test_the_excluded_columns_keep_their_type_and_values(self, lazy, caplog):
        df = pl.DataFrame({"key": [2**24 + 1], "x": [1.5]})
        with caplog.at_level("WARNING"):
            out = columns.cast_f64_to_f32(df.lazy() if lazy else df, exclude=["key"]).lazy().collect()
        assert out.schema == {"key": pl.Int64, "x": pl.Float32}
        assert out["key"].to_list() == [2**24 + 1]
        assert caplog.records == []

    def test_non_numeric_columns_keep_their_dtype(self):
        out = columns.cast_f64_to_f32(pl.DataFrame({"x": [1.5], "s": ["a"]}))
        assert out.schema["s"] == pl.Utf8

    def test_an_integer_beyond_the_exact_float32_range_is_logged(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"big": [2**25]}))
        assert any("beyond 2**24" in rec.getMessage() for rec in caplog.records)

    def test_the_castable_integer_dtypes_include_the_common_ones(self):
        castable = columns.polars_castable_int_dtypes()
        assert pl.Int64 in castable and pl.UInt64 in castable
        assert pl.Float64 not in castable


class TestColumnBoundaries:
    def test_a_column_with_a_null_is_reported_by_the_nan_finder(self):
        df = pl.DataFrame({"a": [1.0, None], "b": [1.0, 2.0]})
        assert columns.find_nan_cols(df).columns == ["a"]

    def test_clean_numeric_defaults_to_a_zero_filler(self):
        df = pl.DataFrame({"x": [float("inf")]})
        assert df.select(columns.clean_numeric(pl.col("x"))).to_series().to_list() == [0.0]

    @pytest.mark.skipif(not hasattr(pl, "Int128"), reason="this polars has no Int128")
    def test_the_castable_integer_dtypes_include_int128_when_polars_has_it(self):
        assert pl.Int128 in columns.polars_castable_int_dtypes()

    def test_an_integer_exactly_at_the_float32_limit_is_not_flagged(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"x": [2**24, -(2**24)]}))
        assert not any("beyond 2**24" in rec.getMessage() for rec in caplog.records)

    def test_an_integer_one_past_the_float32_limit_is_flagged_by_name(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"x": [2**24 + 1]}))
        assert any("['x']" in rec.getMessage() for rec in caplog.records)

    def test_a_negative_integer_one_past_the_float32_limit_is_flagged(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"x": [-(2**24) - 1]}))
        assert any("beyond 2**24" in rec.getMessage() for rec in caplog.records)

    def test_kurtosis_on_constant_data_is_cleaned_to_the_filler(self):
        df = pl.DataFrame({"k": [2.0, 2.0, 2.0]})
        assert df.select(columns.apply_agg_func_safe(pl.col("k").kurtosis(), "kurtosis")).to_series().to_list() == [0.0]


class TestOverflowOnOneSideOnly:
    def test_a_large_positive_value_beside_a_small_one_is_logged(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"big": [1, 2**25]}))
        assert any("beyond 2**24" in rec.getMessage() and "big" in rec.getMessage() for rec in caplog.records)

    def test_a_large_negative_value_beside_a_small_one_is_logged(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"neg": [0, -(2**25)]}))
        assert any("beyond 2**24" in rec.getMessage() and "neg" in rec.getMessage() for rec in caplog.records)

    def test_a_column_with_only_small_values_is_not_logged(self, caplog):
        with caplog.at_level("WARNING"):
            columns.cast_f64_to_f32(pl.DataFrame({"small": [-5, 0, 5]}))
        assert not any("beyond 2**24" in rec.getMessage() for rec in caplog.records)


class TestValuesBeyondFloat32:
    INF = float("inf")

    def _messages(self, caplog, df):
        """The narrowed frame and what was logged about infinite values."""
        with caplog.at_level("WARNING"):
            out = columns.cast_f64_to_f32(df)
        return out, [record.getMessage() for record in caplog.records if "infinite" in record.getMessage()]

    def test_the_columns_with_values_that_become_infinite_are_named(self, caplog):
        out, messages = self._messages(caplog, pl.DataFrame({"big": [1e39, 1.5], "negative": [None, -1e39], "fine": [1.0, 3e38]}))
        assert out["big"].to_list() == [self.INF, 1.5]
        assert len(messages) == 1
        assert "['big', 'negative']" in messages[0]

    def test_a_value_that_was_infinite_before_is_no_loss(self, caplog):
        out, messages = self._messages(caplog, pl.DataFrame({"x": [self.INF, float("nan"), 1.0]}))
        assert out["x"].dtype == pl.Float32
        assert messages == []

    def test_a_column_that_is_not_narrowed_is_not_looked_at(self, caplog):
        df = pl.DataFrame({"key": [1e39], "x": [1.0]})
        with caplog.at_level("WARNING"):
            assert columns.cast_f64_to_f32(df, exclude=["key"])["key"].to_list() == [1e39]
        assert caplog.records == []


class TestDecimalColumns:
    def test_clean_numeric_keeps_the_numbers_of_a_decimal_column(self):
        """polars has no ``is_finite`` for this type, so the expression raised."""
        df = pl.DataFrame({"x": [Decimal("1.50"), None]}, schema={"x": pl.Decimal(10, 2)})
        kept = df.select(columns.clean_numeric(pl.col("x"), nans_filler=-1.0)).to_series().to_list()
        assert [None if value is None else float(value) for value in kept] == [1.5, None]
        filled = df.select(columns.clean_numeric(pl.col("x"), nans_filler=-1.0, fill_nulls=True)).to_series().to_list()
        assert [float(value) for value in filled] == [1.5, -1.0]


class TestSingleMatchingColumn:
    def test_a_frame_whose_only_column_matches_keeps_that_column(self):
        df = pl.DataFrame({"a": [1.0, float("inf")]})
        assert columns.find_infinite_cols(df).columns == ["a"]

    def test_a_single_column_frame_with_no_match_keeps_nothing(self):
        df = pl.DataFrame({"a": [1.0, 2.0]})
        assert columns.find_infinite_cols(df).columns == []
