"""Behaviour of ``pyutilz.data.polarslib.binning``: the Shannon entropy of binned values is measured in nats, nulls count as their
own bin unless asked to be dropped, a bin dtype is widened only when it cannot hold ``num_bins - 1``, and outlier clipping
follows the feature and target flags. Frames are small polars frames built in memory."""

from __future__ import annotations

import math

import polars as pl
import pytest

from pyutilz.data.polarslib import binning


class TestEntropy:
    def test_a_uniform_binary_column_has_one_bit_of_entropy_in_nats(self):
        df = pl.DataFrame({"x": [0, 0, 1, 1]})
        assert binning.entropy_for_column(df, "x") == pytest.approx(math.log(2))

    def test_a_constant_column_has_no_entropy(self):
        df = pl.DataFrame({"x": [7, 7, 7]})
        assert binning.entropy_for_column(df, "x") == pytest.approx(0.0)

    def test_a_null_counts_as_its_own_bin_by_default(self):
        df = pl.DataFrame({"x": pl.Series([0, 1, None, None], dtype=pl.Int32)})
        assert binning.entropy_for_column(df, "x") == pytest.approx(1.5 * math.log(2))

    def test_dropping_nulls_measures_the_observed_values_only(self):
        df = pl.DataFrame({"x": pl.Series([0, 1, None, None], dtype=pl.Int32)})
        assert binning.entropy_for_column(df, "x", drop_nulls=True) == pytest.approx(math.log(2))


class TestBinDtypeWidening:
    def test_a_dtype_that_holds_the_largest_bin_is_kept(self):
        assert binning._resolve_bin_dtype(pl.Int8, 128, False) == pl.Int8

    def test_a_dtype_too_small_for_the_largest_bin_is_widened(self):
        assert binning._resolve_bin_dtype(pl.Int8, 300, False) == pl.Int16

    def test_a_dtype_outside_the_table_is_returned_unchanged(self):
        assert binning._resolve_bin_dtype(None, 300, False) is None


class TestClipScope:
    def test_a_target_is_left_alone_when_targets_are_not_cleaned(self):
        assert binning._should_clip_column("y", True, False, ["y"]) is False

    def test_a_feature_is_left_alone_when_only_targets_are_cleaned(self):
        assert binning._should_clip_column("z", False, True, ["y"]) is False

    def test_a_target_is_clipped_when_only_targets_are_cleaned(self):
        assert binning._should_clip_column("y", False, True, ["y"]) is True

    def test_everything_is_in_scope_when_both_are_cleaned(self):
        assert binning._should_clip_column("z", True, True, ["y"]) is True


class TestBinDtypeBoundaries:
    def test_an_unsigned_dtype_that_holds_the_largest_bin_is_kept(self):
        assert binning._resolve_bin_dtype(pl.UInt16, 65536, False) == pl.UInt16

    def test_an_unsigned_dtype_one_bin_too_small_widens_to_int32(self):
        assert binning._resolve_bin_dtype(pl.UInt16, 65537, False) == pl.Int32

    def test_a_signed_dtype_holds_exactly_its_largest_bin(self):
        assert binning._resolve_bin_dtype(pl.Int16, 32768, False) == pl.Int16

    def test_a_signed_dtype_one_bin_too_small_widens(self):
        assert binning._resolve_bin_dtype(pl.Int16, 32769, False) == pl.Int32

    def test_an_int8_frame_widens_to_int16_past_127(self):
        assert binning._resolve_bin_dtype(pl.Int8, 129, False) == pl.Int16


class TestFrequenciesAndMutualInformation:
    def test_an_empty_frame_has_no_frequencies(self):
        assert binning._group_freqs(pl.DataFrame({"a": []}, schema={"a": pl.Int32}), "a").size == 0

    def test_each_of_four_equally_likely_pairs_has_a_quarter(self):
        df = pl.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
        assert list(binning._group_freqs(df, ["a", "b"])) == [0.25, 0.25, 0.25, 0.25]

    def test_an_identical_pair_shares_all_its_information(self):
        df = pl.DataFrame({"a": [0, 0, 1, 1], "b": [0, 0, 1, 1]})
        entropies = {"a": math.log(2), "b": math.log(2)}
        assert binning.mi_for_column(df, entropies, "a", "b") == pytest.approx(math.log(2))

    def test_dropping_nulls_ignores_the_precomputed_entropies(self):
        df = pl.DataFrame({"a": [0, 0, 1, 1], "b": [0, 0, 1, 1]})
        assert binning.mi_for_column(df, {}, "a", "b", drop_nulls=True) == pytest.approx(math.log(2))


class TestGroupFreqsDefaults:
    def test_nulls_are_their_own_group_by_default(self):
        assert binning._group_freqs(pl.DataFrame({"a": [0, 1, None]}), "a").size == 3

    def test_a_single_row_is_a_full_distribution(self):
        assert list(binning._group_freqs(pl.DataFrame({"a": [7]}), "a")) == [1.0]

    @pytest.mark.parametrize("name", ["len", "rows", "key0"])
    def test_a_column_may_be_called_like_a_column_of_the_computation(self, name):
        """The counts were kept under the name ``len``, which raised for a column of that name."""
        df = pl.DataFrame({name: [0, 0, 1, 1], "key1": [0, 0, 1, 1]})
        entropies = {column: binning.entropy_for_column(df, column) for column in df.columns}
        assert entropies == {name: pytest.approx(math.log(2)), "key1": pytest.approx(math.log(2))}
        assert binning.mi_for_column(df, entropies, "key1", name) == pytest.approx(math.log(2))


class TestMiDefaultsCountNulls:
    def test_default_mi_uses_the_precomputed_marginals_with_nulls_counted(self):
        df = pl.DataFrame({"a": [0, 1, None, None], "b": [0, 1, 0, 1]})
        entropies = {"a": binning.entropy_for_column(df, "a"), "b": binning.entropy_for_column(df, "b")}
        assert binning.mi_for_column(df, entropies, "a", "b") == pytest.approx(0.5 * math.log(2))


class TestUnsignedMaxima:
    def test_uint32_holds_exactly_its_largest_bin(self):
        assert binning._resolve_bin_dtype(pl.UInt32, 2**32, False) == pl.UInt32

    def test_uint32_one_bin_too_small_widens_to_int64(self):
        assert binning._resolve_bin_dtype(pl.UInt32, 2**32 + 1, False) == pl.Int64

    def test_uint64_holds_exactly_its_largest_bin(self):
        assert binning._resolve_bin_dtype(pl.UInt64, 2**64, False) == pl.UInt64

    def test_uint64_one_bin_too_small_names_the_bin_count(self):
        with pytest.raises(ValueError) as exc:
            binning._resolve_bin_dtype(pl.UInt64, 2**64 + 1, False)
        assert str(exc.value) == f"num_bins={2**64 + 1} exceeds the range even of Int64 bin_dtype"


class TestWideningBoundaries:
    def test_an_int16_dtype_widens_to_int32_at_exactly_the_int32_max(self):
        assert binning._resolve_bin_dtype(pl.Int16, 2**31, False) == pl.Int32

    def test_widening_is_logged_with_its_arguments_when_verbose(self, caplog):
        with caplog.at_level("WARNING"):
            binning._resolve_bin_dtype(pl.UInt8, 257, True)
        assert f"bin_dtype={pl.UInt8} can't hold num_bins-1=256; auto-widening to {pl.Int16}" in [rec.getMessage() for rec in caplog.records]

    def test_widening_is_silent_when_not_verbose(self, caplog):
        with caplog.at_level("WARNING"):
            binning._resolve_bin_dtype(pl.UInt8, 257, False)
        assert caplog.records == []


class TestFloatBinningInputs:
    def test_a_non_decimal_column_passes_through_untouched(self):
        expr = pl.col("x")
        out_expr, lo, hi = binning._float_binning_inputs(expr, 1, 5, False)
        assert out_expr is expr
        assert isinstance(lo, int) and isinstance(hi, int)

    def test_a_decimal_column_is_cast_and_its_bounds_floated(self):
        _out_expr, lo, hi = binning._float_binning_inputs(pl.col("x"), 1, 5, True)
        assert isinstance(lo, float) and lo == 1.0
        assert isinstance(hi, float) and hi == 5.0


class TestDecimalColumnDetection:
    def test_only_the_decimal_columns_are_reported(self):
        if binning._DECIMAL_DTYPE is None:
            pytest.skip("this polars build has no Decimal dtype")
        df = pl.DataFrame({"d": [1.5], "f": [2.5]}).with_columns(pl.col("d").cast(pl.Decimal(10, 2)))
        assert binning._decimal_columns(df) == {"d"}


NAN = float("nan")
INF = float("inf")


@pytest.fixture()
def no_memory_trim(monkeypatch):
    """Skip the memory release between the steps: it is slow and has no part in the result."""
    monkeypatch.setattr("pyutilz.data.polarslib.clean_ram", lambda: None)


@pytest.mark.usefixtures("no_memory_trim")
class TestIntegerColumns:
    @pytest.mark.parametrize("clean", [False, True])
    @pytest.mark.parametrize(
        ("dtype", "values", "expected"),
        [
            (pl.Int8, [-100, -50, 0, 50, 100], [0, 2, 5, 7, 9]),
            (pl.Int16, [-30000, 0, 30000], [0, 5, 9]),
            (pl.Int32, [-2 * 10**9, 0, 2 * 10**9], [0, 5, 9]),
            (pl.Int64, [-(2**63), 0, 2**63 - 1], [0, 5, 9]),
            (pl.UInt8, [0, 51, 102, 153, 204, 255], [0, 2, 4, 6, 8, 9]),
            (pl.UInt64, [0, 2**63, 2**64 - 1], [0, 5, 9]),
        ],
    )
    def test_a_span_wider_than_the_type_does_not_wrap_around(self, dtype, values, expected, clean):
        df = pl.DataFrame({"a": pl.Series(values, dtype=dtype)})
        bins, *_ = binning.bin_numerical_columns(df, target_columns=[], clean_features=clean, clean_targets=clean)
        assert bins["a"].to_list() == expected

    @pytest.mark.parametrize("start", [10**18, -(10**18), 2**64 - 10])
    def test_long_ids_a_unit_apart_get_different_bins(self, start):
        values = pl.Series([start + step for step in range(10)], dtype=pl.UInt64 if start >= 2**63 else pl.Int64)
        bins, *_ = binning.bin_numerical_columns(pl.DataFrame({"uid": values}), target_columns=[])
        assert bins["uid"].to_list() == list(range(10))

    def test_an_outlier_among_integers_is_still_clipped(self):
        df = pl.DataFrame({"a": pl.Series([*range(60), 30000], dtype=pl.Int16)})
        bins, _, clips, _, _ = binning.bin_numerical_columns(df, target_columns=[])
        assert clips["a"]["upper_bound"] < 200
        assert bins["a"].n_unique() > 3
        assert bins["a"].to_list() == sorted(bins["a"].to_list())


@pytest.mark.usefixtures("no_memory_trim")
class TestTargetsOfEveryKind:
    FEATURE = list(range(12))

    def bin_target(self, target, **options):
        """Bins of ``target`` next to one numeric feature, after checking that both results hold it."""
        df = pl.DataFrame({"x": self.FEATURE, "t": target})
        bins, binned_targets, _, columns_to_drop, _ = binning.bin_numerical_columns(df, target_columns=["t"], **options)
        assert set(bins.columns) == {"x", "t"}
        assert binned_targets.columns == ["t"]
        assert binned_targets["t"].to_list() == bins["t"].to_list()
        assert "t" not in columns_to_drop
        return bins["t"]

    @pytest.mark.parametrize("values", [[True, False] * 6, [True, False, None] * 4])
    @pytest.mark.parametrize("fill_nulls", [True, False])
    def test_a_boolean_target_is_binned_as_zero_and_one(self, values, fill_nulls):
        numbers = pl.Series([None if v is None else int(v) for v in values], dtype=pl.Int8)
        binned = self.bin_target(values, fill_nulls=fill_nulls)
        assert binned.to_list() == self.bin_target(numbers, fill_nulls=fill_nulls).to_list()
        assert binned.n_unique() == (3 if None in values and not fill_nulls else 2)

    @pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(["b", "a", "c"])])
    def test_each_class_of_a_text_target_gets_its_own_bin(self, dtype):
        target = pl.Series(["b", "a", "c", None] * 3, dtype=dtype)
        assert self.bin_target(target).to_list() == [1, 0, 2, 3] * 3
        assert self.bin_target(target, fill_nulls=False).to_list() == [1, 0, 2, None] * 3

    def test_classes_are_never_merged_into_ranges(self):
        df = pl.DataFrame({"t": [f"class {i:03d}" for i in range(300)]})
        bins, *_ = binning.bin_numerical_columns(df, target_columns=["t"], num_bins=4)
        assert bins["t"].to_list() == list(range(300))

    @pytest.mark.parametrize("target", [[3] * 12, [0.1] * 12, ["one"] * 12, [True] * 12, pl.Series([None] * 12, dtype=pl.Float64), [NAN] * 12])
    def test_a_target_that_does_not_vary_stays_in_one_bin_and_is_reported(self, target, caplog):
        with caplog.at_level("WARNING"):
            assert self.bin_target(target).to_list() == [0] * 12
        assert [rec.getMessage() for rec in caplog.records] == ["Target columns with no change, nothing can be learned about them: t"]

    def test_missing_values_of_a_constant_target_stay_missing_when_they_are_not_to_be_filled(self):
        target = [1.0, None, NAN] * 4
        assert self.bin_target(target, fill_nulls=False, fill_nans=False).to_list() == [0, None, None] * 4
        assert self.bin_target(target, fill_nulls=False).to_list() == [0, None, 0] * 4
        assert self.bin_target(target, fill_nans=False).to_list() == [0, 0, None] * 4

    def test_a_target_that_clipping_makes_constant_stays(self):
        assert self.bin_target([0.0] * 11 + [INF]).to_list() == [0] * 12

    def test_a_target_of_another_kind_is_refused_by_name(self):
        with pytest.raises(ValueError, match="target column 't' of type Date"):
            self.bin_target(pl.Series(self.FEATURE).cast(pl.Date))

    def test_an_excluded_target_is_left_out(self, caplog):
        df = pl.DataFrame({"x": self.FEATURE, "t": self.FEATURE})
        with caplog.at_level("WARNING"):
            bins, binned_targets, *_ = binning.bin_numerical_columns(df, target_columns=["t"], exclude_columns=["t"], verbose=True)
        assert bins.columns == ["x"]
        assert binned_targets is None
        assert "Ignoring 1 target columns that are excluded or not found in dataframe: {'t'}" in [rec.getMessage() for rec in caplog.records]

    def test_a_boolean_target_shares_all_its_information_with_its_copy(self):
        flags = [True, False, False] * 4
        df = pl.DataFrame({"x": [int(v) for v in flags], "t": flags})
        bins, *_ = binning.bin_numerical_columns(df, target_columns=["t"])
        entropies = {col: binning.entropy_for_column(bins, col) for col in bins.columns}
        assert binning.mi_for_column(bins, entropies, "x", "t") == pytest.approx(entropies["t"])

    def test_a_lazy_frame_works_too(self):
        df = pl.DataFrame({"x": self.FEATURE, "t": [True, False] * 6, "s": ["a", "b"] * 6}).lazy()
        bins, binned_targets, *_ = binning.bin_numerical_columns(df, target_columns=["t", "s"])
        assert bins["t"].to_list() == [9, 0] * 6
        assert bins["s"].to_list() == [0, 1] * 6
        assert set(binned_targets.columns) == {"t", "s"}


@pytest.mark.usefixtures("no_memory_trim")
class TestValuesThatAreNotFinite:
    ORDINARY = [float(i) for i in range(60)] + [1e9]

    @pytest.mark.parametrize("filler", [NAN, INF, -INF, None])
    def test_they_do_not_change_the_bins_of_the_others(self, filler):
        """More than a quarter of them used to spoil a quartile, and the outlier then took nine bins of the ten."""
        alone, _, clips, _, _ = binning.bin_numerical_columns(pl.DataFrame({"a": self.ORDINARY}), target_columns=[], clean_features=True)
        assert alone["a"].n_unique() > 3
        padded = pl.DataFrame({"a": pl.Series(self.ORDINARY + [filler] * 39, dtype=pl.Float64)})
        bins, _, padded_clips, _, _ = binning.bin_numerical_columns(padded, target_columns=[], clean_features=True)
        if filler == -INF:  # the lower fence is below the smallest value, and -inf is brought to it
            assert padded_clips["a"] == {"lower_bound": pytest.approx(-75.0, abs=5), "upper_bound": clips["a"]["upper_bound"]}
            assert bins["a"].to_list()[:61] == sorted(bins["a"].to_list()[:61])
        else:
            assert padded_clips == clips
            assert bins["a"].to_list()[:61] == alone["a"].to_list()

    def test_infinite_values_among_few_distinct_ones_are_clipped_to_the_finite_extremes(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, INF, -INF] * 5})
        bins, _, clips, _, _ = binning.bin_numerical_columns(df, target_columns=[])
        assert bins["a"].to_list()[:7] == [0, 2, 5, 7, 9, 9, 0]
        assert clips == {"a": {"lower_bound": 1.0, "upper_bound": 5.0}}

    def test_a_column_that_is_mostly_one_number_keeps_its_other_values(self):
        """Both fences are that number there, so clipping the infinite value to them left a constant column, which was dropped."""
        df = pl.DataFrame({"a": [0.0] * 80 + [float(i) for i in range(1, 15)] + [INF]})
        bins, _, _, columns_to_drop, _ = binning.bin_numerical_columns(df, target_columns=[])
        assert columns_to_drop == []
        assert bins["a"].n_unique() == 10

    def test_a_column_of_nan_only_is_dropped_like_a_column_of_nulls(self):
        df = pl.DataFrame({"empty": [NAN] * 5, "a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        bins, _, _, columns_to_drop, _ = binning.bin_numerical_columns(df, target_columns=[])
        assert bins.columns == ["a"]
        assert columns_to_drop == ["empty"]

    def test_a_column_of_both_infinities_is_refused(self):
        with pytest.raises(ValueError, match="not finite"):
            binning.bin_numerical_columns(pl.DataFrame({"a": [INF, -INF] * 5}), target_columns=[])
