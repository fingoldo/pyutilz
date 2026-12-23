"""
Test suite for numpylib.py
Tests cover numpy utility functions for array operations.
"""

import numpy as np
import pytest

from pyutilz.data.numpylib import get_topk_indices, smart_ratios


class TestGetTopKIndices:
    """Test get_topk_indices function"""

    def test_get_top1_highest(self):
        """Test getting top 1 highest value"""
        arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
        result = get_topk_indices(arr, k=1, highest=True)

        # Index 5 has value 9 (highest)
        assert result.shape == (1,)
        assert result[0] == 5

    def test_get_top1_lowest(self):
        """Test getting top 1 lowest value"""
        arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
        result = get_topk_indices(arr, k=1, highest=False)

        # Indices 1 or 3 have value 1 (lowest)
        assert result.shape == (1,)
        assert result[0] in [1, 3]

    def test_get_top3_highest(self):
        """Test getting top 3 highest values"""
        arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
        result = get_topk_indices(arr, k=3, highest=True)

        # Top 3: indices 5(9), 7(6), 4(5)
        assert result.shape == (3,)
        assert 5 in result  # value 9
        assert 7 in result  # value 6
        assert 4 in result  # value 5

    def test_get_top3_lowest(self):
        """Test getting top 3 lowest values"""
        arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
        result = get_topk_indices(arr, k=3, highest=False)

        # Top 3 lowest: indices with values 1, 1, 2
        assert result.shape == (3,)
        values = arr[result]
        assert sorted(values) == [1, 1, 2]

    def test_get_topk_2d_array_last_axis(self):
        """Regression: 2D top-k along the last axis must be axis-aware and correct.

        Pre-fix the source used bare arr[indices] + [::-1] which is only valid for 1D
        and produced wrong results / IndexError on 2D. This asserts exact indices.
        """
        arr = np.array([
            [3, 1, 4, 1],
            [9, 2, 6, 5],
        ])

        # Top-2 highest per row: row0 -> col2(4), col0(3); row1 -> col0(9), col2(6)
        res = get_topk_indices(arr, k=2, axis=-1, highest=True)
        assert res.shape == (2, 2)
        assert res[0].tolist() == [2, 0]
        assert res[1].tolist() == [0, 2]
        # Verify the gathered values are indeed sorted highest-first
        vals = np.take_along_axis(arr, res, axis=-1)
        assert vals[0].tolist() == [4, 3]
        assert vals[1].tolist() == [9, 6]

        # Lowest-first per row: row0 -> the two 1s; row1 -> col1(2), col3(5)
        res_low = get_topk_indices(arr, k=2, axis=-1, highest=False)
        vals_low = np.take_along_axis(arr, res_low, axis=-1)
        assert vals_low[0].tolist() == [1, 1]
        assert vals_low[1].tolist() == [2, 5]

    def test_get_topk_2d_array_first_axis(self):
        """2D top-k along axis 0 (down columns) returns correct per-column indices."""
        arr = np.array([
            [3, 1, 4],
            [1, 5, 9],
        ])

        # Top-1 highest down each column: col0 -> row0(3), col1 -> row1(5), col2 -> row1(9)
        result = get_topk_indices(arr, k=1, axis=0, highest=True)
        assert result.shape == (1, 3)
        assert result[0].tolist() == [0, 1, 1]

    def test_get_topk_all_elements(self):
        """Test getting k equal to array size"""
        arr = np.array([3, 1, 4, 1, 5])
        result = get_topk_indices(arr, k=5, highest=True)

        assert result.shape == (5,)
        assert len(result) == len(arr)

    def test_get_topk_single_element(self):
        """Test with single element array"""
        arr = np.array([42])
        result = get_topk_indices(arr, k=1, highest=True)

        assert result.shape == (1,)
        assert result[0] == 0

    def test_get_topk_1d_vs_2d_benchmark(self):
        """Informational timeit note comparing 1D vs axis-aware 2D top-k paths."""
        import timeit

        rng = np.random.default_rng(0)
        arr_1d = rng.random(100_000)
        arr_2d = rng.random((1000, 100))  # same total element count

        t1d = timeit.timeit(lambda: get_topk_indices(arr_1d, k=10, highest=True), number=50)
        t2d = timeit.timeit(lambda: get_topk_indices(arr_2d, k=10, axis=-1, highest=True), number=50)

        # Not an assertion on speed (hardware-dependent); just sanity that both run.
        print(f"\nget_topk_indices bench (50 iters): 1D(100k)={t1d*1e3:.2f}ms  2D(1000x100)={t2d*1e3:.2f}ms")
        assert t1d >= 0 and t2d >= 0

    def test_get_topk_zero_k(self):
        """Regression: k=0 used to pass kth=n to np.argpartition (out of valid 0..n-1 range)."""
        arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
        result = get_topk_indices(arr, k=0, highest=True)
        assert result.shape == (0,)

        result_low = get_topk_indices(arr, k=0, highest=False)
        assert result_low.shape == (0,)

    def test_get_topk_negative_values(self):
        """Test with negative values"""
        arr = np.array([-5, -2, -8, -1, -10])
        result = get_topk_indices(arr, k=2, highest=True)

        # Top 2: -1 (index 3) and -2 (index 1)
        assert result.shape == (2,)
        assert 3 in result
        assert 1 in result

    def test_get_topk_nan_never_picked_as_highest(self):
        """Regression: np.argpartition/np.argsort treat NaN as greater than every real number,
        so a single NaN used to be picked as the top-1 "highest" instead of the true max."""
        arr = np.array([5.0, np.nan, 3.0, 10.0, 1.0])
        assert get_topk_indices(arr, k=1, highest=True).tolist() == [3]
        top2 = get_topk_indices(arr, k=2, highest=True)
        assert 1 not in top2  # the NaN's index must not be among the top-2 real values
        assert set(top2.tolist()) == {3, 0}

    def test_get_topk_nan_not_excluded_from_lowest_when_needed(self):
        """NaN sorts as +inf, so it's correctly the LAST choice for `lowest`, not silently
        dropped when there aren't enough real values to fill k slots."""
        arr = np.array([5.0, np.nan, 3.0])
        result = get_topk_indices(arr, k=3, highest=False)
        assert result.tolist()[-1] == 1  # NaN's index ends up last (worst) among the lowest-k

    def test_get_topk_nan_non_float_dtype_unaffected(self):
        """Integer arrays can't hold NaN -- the NaN-substitution path must not raise on them."""
        arr = np.array([2, 0, 3], dtype=np.int64)
        assert get_topk_indices(arr, k=2, highest=True).tolist() == [2, 0]


class TestSmartRatios:
    """Test smart_ratios function - computes (a-b)/b"""

    def test_smart_ratios_basic(self):
        """Test basic ratio calculation - (a-b)/b"""
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([5.0, 10.0, 15.0])

        result = smart_ratios(a, b)

        # smart_ratios computes (a-b)/b, not a/b
        # (10-5)/5=1, (20-10)/10=1, (30-15)/15=1
        expected = np.array([1.0, 1.0, 1.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_smart_ratios_with_zeros(self):
        """Test ratio calculation with zeros in denominator"""
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([5.0, 0.0, 10.0])

        result = smart_ratios(a, b)

        # (a-b)/b format: (10-5)/5=1, (20-0)/0=NaN, (30-10)/10=2
        assert result[0] == 1.0
        assert np.isnan(result[1])
        assert result[2] == 2.0

    def test_smart_ratios_span_correction(self):
        """Test with span correction"""
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([5.0, 10.0, 15.0])

        # Formula: (a-b)/(b+span_correction)
        result = smart_ratios(a, b, span_correction=1.0)

        expected = np.array([(10 - 5) / 6.0, (20 - 10) / 11.0, (30 - 15) / 16.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_smart_ratios_na_fill(self):
        """Test custom NA fill value"""
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([5.0, 0.0, 10.0])

        # Fill NaN with 0
        result = smart_ratios(a, b, na_fill=0.0)

        # (a-b)/b: (10-5)/5=1, (20-0)/0=0 (filled), (30-10)/10=2
        assert result[0] == 1.0
        assert result[1] == 0.0  # NaN replaced with 0
        assert result[2] == 2.0

    def test_smart_ratios_negative_values(self):
        """Test with negative values"""
        a = np.array([10.0, -20.0, 30.0])
        b = np.array([5.0, 10.0, -15.0])

        result = smart_ratios(a, b)

        # (a-b)/b: (10-5)/5=1, (-20-10)/10=-3, (30-(-15))/(-15)=-3
        expected = np.array([1.0, -3.0, -3.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_smart_ratios_both_zero(self):
        """Test when both numerator and denominator are zero"""
        a = np.array([0.0, 10.0])
        b = np.array([0.0, 5.0])

        result = smart_ratios(a, b)

        # (0-0)/0=NaN, (10-5)/5=1
        assert np.isnan(result[0])
        assert result[1] == 1.0

    def test_smart_ratios_small_values(self):
        """Test with very small values"""
        a = np.array([2e-10, 3e-10, 4e-10])
        b = np.array([1e-10, 1e-10, 1e-10])

        result = smart_ratios(a, b)

        # (a-b)/b: (2e-10-1e-10)/1e-10=1, (3e-10-1e-10)/1e-10=2, (4e-10-1e-10)/1e-10=3
        expected = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_almost_equal(result, expected, decimal=5)

    def test_smart_ratios_large_values(self):
        """Test with large values"""
        a = np.array([2e10, 3e10, 4e10])
        b = np.array([1e10, 1e10, 1e10])

        result = smart_ratios(a, b)

        # (a-b)/b: (2e10-1e10)/1e10=1, etc.
        expected = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_smart_ratios_broadcasting(self):
        """Test with different shaped arrays (broadcasting)"""
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([2.0])  # Will broadcast

        result = smart_ratios(a, b)

        # (a-b)/b: (10-2)/2=4, (20-2)/2=9, (30-2)/2=14
        expected = np.array([4.0, 9.0, 14.0])
        np.testing.assert_array_almost_equal(result, expected)


class TestEdgeCases:
    """Test edge cases"""

    def test_get_topk_empty_array(self):
        """Test with empty array"""
        arr = np.array([])

        # Should handle empty array gracefully
        try:
            result = get_topk_indices(arr, k=0)
            assert len(result) == 0
        except (ValueError, IndexError):
            # Also acceptable to raise error
            pass

    def test_smart_ratios_all_nans(self):
        """Test when all values would be NaN"""
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([0.0, 0.0, 0.0])

        result = smart_ratios(a, b, na_fill=-999)

        # All should be filled with -999
        expected = np.array([-999.0, -999.0, -999.0])
        np.testing.assert_array_equal(result, expected)

    def test_smart_ratios_inf(self):
        """Test handling of infinity"""
        a = np.array([np.inf, 10.0, -np.inf])
        b = np.array([1.0, 2.0, 1.0])

        result = smart_ratios(a, b)

        # (inf-1)/1=nan (inf-finite=inf, but div by small number), (10-2)/2=4, (-inf-1)/1=-inf
        # Actually (inf-1)=inf, inf/1=inf, so first should be inf
        # But numpy might give nan due to inf-finite operations
        # Let's just check that it's not a normal number
        assert not np.isfinite(result[0]) or np.isnan(result[0])
        assert result[1] == 4.0  # (10-2)/2=4
        assert not np.isfinite(result[2]) or np.isnan(result[2])


# ---------------------------------------------------------------------------
# div0 -- previously never mentioned anywhere under tests/ (audit F20, 2026-09-02),
# despite smart_ratios() being built directly on top of it.
# ---------------------------------------------------------------------------


class TestDiv0:
    def test_ordinary_division_is_untouched(self):
        from pyutilz.data.numpylib import div0

        np.testing.assert_allclose(div0(np.array([1.0, 4.0, 9.0]), np.array([2.0, 4.0, 3.0])), [0.5, 1.0, 3.0])

    def test_zero_denominator_positions_get_the_fill(self):
        from pyutilz.data.numpylib import div0

        out = div0(np.array([-1.0, 0.0, 1.0]), np.array([0.0, 2.0, 0.0]))
        assert np.isnan(out[0]) and np.isnan(out[2])
        assert out[1] == 0.0

    def test_custom_na_fill_is_used_verbatim(self):
        from pyutilz.data.numpylib import div0

        out = div0(np.array([1.0, 1.0]), np.array([0.0, 4.0]), na_fill=-999.0)
        np.testing.assert_allclose(out, [-999.0, 0.25])

    def test_scalar_zero_denominator_returns_the_fill_itself(self):
        from pyutilz.data.numpylib import div0

        assert div0(1, 0, na_fill=np.inf) == np.inf
        assert np.isnan(div0(1, 0))

    def test_non_finite_denominators_are_also_filled(self):
        from pyutilz.data.numpylib import div0

        out = div0(np.array([1.0, 1.0, 1.0]), np.array([np.nan, np.inf, -np.inf]), na_fill=-1.0)
        np.testing.assert_allclose(out, [-1.0, -1.0, -1.0])

    def test_an_infinity_arriving_in_the_numerator_survives(self):
        """Only a bad DENOMINATOR triggers the fill. Masking on the quotient (the old behaviour)
        also rewrote legitimately-infinite results, turning "unbounded" into "missing" -- which
        downstream imputation treats completely differently."""
        from pyutilz.data.numpylib import div0

        out = div0(np.array([np.inf, 2.0]), np.array([2.0, 2.0]), na_fill=-1.0)
        assert out[0] == np.inf
        assert out[1] == 1.0

    def test_broadcast_scalar_denominator_fills_every_position(self):
        from pyutilz.data.numpylib import div0

        out = div0(np.array([-1.0, 0.0, 1.0]), 0)
        assert np.isnan(out).all()


class TestTopKBehaviourSurvivors:
    def test_k_defaults_to_one(self):
        out = get_topk_indices(np.array([3.0, 9.0, 1.0]))
        assert out.shape == (1,)
        assert out.tolist() == [1]

    def test_require_finite_defaults_to_off_so_nan_slots_keep_a_real_index(self):
        out = get_topk_indices(np.array([np.nan, np.nan, 1.0]), k=2, highest=True)
        assert -1 not in out.tolist()
        assert out[0] == 2
        assert out[1] in (0, 1)

    def test_k_larger_than_the_axis_reports_the_exact_message(self):
        with pytest.raises(ValueError) as info:
            get_topk_indices(np.array([1.0, 2.0, 3.0]), k=5, axis=0)
        assert str(info.value) == "k=5 exceeds array length 3 along axis 0"

    def test_integer_arrays_are_ranked_without_a_nan_scan(self):
        assert get_topk_indices(np.array([5, 1, 9, 3]), k=2, highest=True).tolist() == [2, 0]
        assert get_topk_indices(np.array([5, 1, 9, 3]), k=2, highest=False).tolist() == [1, 3]

    def test_lowest_with_a_nan_never_picks_the_nan(self):
        out = get_topk_indices(np.array([np.nan, 2.0, 1.0, 5.0]), k=2, highest=False)
        assert out.tolist() == [2, 1]

    def test_lowest_with_a_nan_and_k_three_orders_the_real_values_first(self):
        out = get_topk_indices(np.array([np.nan, 2.0, 1.0, 5.0]), k=3, highest=False)
        assert out.tolist()[:2] == [2, 1]
        assert out.tolist()[2] in (0, 3)

    def test_require_finite_marks_a_nan_pick_as_minus_one(self):
        out = get_topk_indices(np.array([np.nan, 1.0, 2.0]), k=3, highest=True, require_finite=True)
        assert out.tolist() == [2, 1, -1]

    def test_require_finite_keeps_real_picks_untouched(self):
        out = get_topk_indices(np.array([4.0, np.nan, 2.0]), k=2, highest=True, require_finite=True)
        assert out.tolist() == [0, 2]


class TestTopKLowestWholeAxis:
    def test_lowest_with_k_equal_to_the_axis_length_returns_every_index_sorted(self):
        out = get_topk_indices(np.array([3.0, 1.0, 2.0]), k=3, highest=False)
        assert out.tolist() == [1, 2, 0]


class TestTopKLowestWithNanAllK:
    @pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
    def test_lowest_k_with_nans_returns_the_k_smallest_real_values_in_ascending_order(self, k):
        arr = np.array([9.0, np.nan, 4.0, 7.0, np.nan, 1.0, 6.0, 3.0])
        real = sorted((i for i in range(len(arr)) if not np.isnan(arr[i])), key=lambda i: arr[i])
        out = get_topk_indices(arr, k=k, highest=False)
        assert out.tolist() == real[:k]


class TestTopKLowestOneWithNan:
    def test_lowest_one_on_a_long_descending_array_with_a_nan_finds_the_true_minimum(self):
        arr = np.concatenate([np.arange(257, 0, -1, dtype=float), [np.nan]])
        assert get_topk_indices(arr, k=1, highest=False).tolist() == [256]


class TestDivisionOfSeries:
    """The quotient of two pandas Series is a read-only view on pandas 3."""

    def test_series_are_divided(self):
        import pandas as pd

        from pyutilz.data.numpylib import div0

        a, b = pd.Series([1.0, 4.0, 9.0]), pd.Series([2.0, 0.0, 3.0])
        np.testing.assert_allclose(div0(a, b, na_fill=-1.0), [0.5, -1.0, 3.0])
        np.testing.assert_allclose(smart_ratios(a, b, na_fill=-1.0), [-0.5, -1.0, 2.0])
        assert a.tolist() == [1.0, 4.0, 9.0] and b.tolist() == [2.0, 0.0, 3.0]

    def test_values_are_paired_by_position_and_not_by_index(self):
        import pandas as pd

        from pyutilz.data.numpylib import div0

        a, b = pd.Series([1.0, 4.0], index=["x", "y"]), pd.Series([0.0, 2.0], index=["y", "x"])
        np.testing.assert_allclose(div0(a, b, na_fill=-1.0), [-1.0, 2.0])


class TestRatiosOfIntegers:
    @pytest.mark.parametrize("dtype", ["int64", "uint8", "uint16", "uint32", "uint64"])
    def test_a_decrease_is_negative_in_every_type(self, dtype):
        a, b = np.array([100, 5, 100], dtype=dtype), np.array([120, 10, 50], dtype=dtype)
        np.testing.assert_allclose(smart_ratios(a, b), [-1 / 6, -0.5, 1.0])

    def test_a_difference_beyond_a_narrow_type(self):
        a, b = np.array([100, 5, -100], dtype="int8"), np.array([-50, 10, 50], dtype="int8")
        np.testing.assert_allclose(smart_ratios(a, b), [-3.0, -0.5, -3.0])

    def test_the_correction_does_not_wrap_the_denominator_around(self):
        a, b = np.array([255], dtype="uint8"), np.array([255], dtype="uint8")
        np.testing.assert_allclose(smart_ratios(a, b, span_correction=1), [0.0])


class TestTopKWithInfinitiesAndNaN:
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_a_real_infinity_ranks_above_nan(self, dtype):
        low, high = np.array([-np.inf, np.nan, 5.0], dtype=dtype), np.array([np.nan, np.inf, -5.0], dtype=dtype)
        for require_finite in (False, True):
            assert get_topk_indices(low, k=2, highest=True, require_finite=require_finite).tolist() == [2, 0]
            assert get_topk_indices(high, k=2, highest=False, require_finite=require_finite).tolist() == [2, 1]
        assert get_topk_indices(low, k=3, highest=True, require_finite=True).tolist() == [2, 0, -1]

    @pytest.mark.parametrize("highest", [True, False])
    @pytest.mark.parametrize("axis", [0, 1])
    def test_every_order_of_the_values_gives_the_same_ranking(self, highest, axis):
        import itertools

        values = [-np.inf, np.nan, np.inf, 1.0]
        rows = np.array(list(itertools.permutations(values)))
        arr = rows if axis == 1 else rows.T
        picked = np.take_along_axis(arr, get_topk_indices(arr, k=3, axis=axis, highest=highest), axis=axis)
        best_first = [np.inf, 1.0, -np.inf] if highest else [-np.inf, 1.0, np.inf]
        np.testing.assert_array_equal(picked if axis == 1 else picked.T, [best_first] * len(rows))
