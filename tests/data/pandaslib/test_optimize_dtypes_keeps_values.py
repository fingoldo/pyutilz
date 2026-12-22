"""optimize_dtypes changes how values are stored, never what they are: a smaller type is used only when the column can be read back from it."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from pyutilz.data.pandaslib import dtypes as dt

NAN = float("nan")


def _optimized(values: Any, dtype: Any = None, **kwargs: Any) -> pd.Series:
    """One column after optimize_dtypes with default arguments."""
    return dt.optimize_dtypes(pd.DataFrame({"x": pd.Series(values, dtype=dtype)}), inplace=False, **kwargs)["x"]


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([20240115.0, 20240116.0, 20240117.0, NAN], id="dates"),
        pytest.param([999999.99, 999999.98, NAN], id="money"),
        pytest.param([9.0000001, 9.0000002, NAN], id="eight-digits"),
        pytest.param([8.589973e9, 8.589974e9, 0.5, NAN], id="seven-digits-that-collide"),
        pytest.param([123456700000.0, NAN], id="whole-with-few-digits"),
        pytest.param([1e-50, 1.5], id="tiny"),
        pytest.param([5e-324, 1.5], id="smallest-float"),
    ],
)
def test_a_float_column_that_float32_would_change_stays_as_it_is(values: List[float]) -> None:
    out = _optimized(values)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out.to_numpy(), values)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([1.5, 0.1, NAN], id="decimals"),
        pytest.param([99999.99, 0.01, NAN], id="seven-digit-money"),
        pytest.param([2.0**-13, 2.0**30, NAN], id="exact-powers-of-two"),
        pytest.param([0.1 + 0.2, 0.7, NAN], id="arithmetic-noise"),
        pytest.param([16777216.0, 20240116.0, NAN], id="whole-and-exact"),
        pytest.param([0.0, -0.25, NAN], id="zero"),
    ],
)
def test_a_float_column_that_float32_holds_is_still_reduced(values: List[float]) -> None:
    out = _optimized(values)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out.to_numpy(dtype=np.float64), values, rtol=6e-8)


def test_different_values_never_become_one() -> None:
    """Random decimals of 5 to 9 digits over the whole range of float32, a column at a time: a column that passes the check keeps its distinct values."""
    rng = np.random.default_rng(20261223)
    reduced = 0
    for digits in range(5, 10):
        for power in range(-30, 31, 3):
            low = 10 ** (digits - 1)
            whole = np.unique(rng.integers(low, 10 * low, size=40))
            near = np.unique(np.concatenate([whole, np.minimum(whole + 1, 10 * low - 1)]))
            column = np.array([float(f"{number}e{power - digits}") for number in near])
            if dt._float_precision_ok(pd.DataFrame({"x": column}), "x", 32, False, False):
                reduced += 1
                assert len(np.unique(column.astype(np.float32))) == len(column), (digits, power)
    assert 20 < reduced < 100, "the check accepts everything or nothing"


def test_a_column_that_half_precision_cannot_hold_still_goes_to_single() -> None:
    assert _optimized([2049.0, 2050.0, NAN], skip_halffloat=False).dtype == np.float32
    assert _optimized([0.5, 1.5, NAN], skip_halffloat=False).dtype == np.float16


@pytest.mark.parametrize(
    "texts",
    [
        pytest.param(["12345678901234567890", "12345678901234567891", "12345678901234567892"], id="twenty-digits"),
        pytest.param(["12345678901234567.0", "12345678901234568.0"], id="beyond-float64"),
        pytest.param(["1.1", "1.10"], id="trailing-zero"),
        pytest.param(["1.9", "1.10", "1.11"], id="versions"),
        pytest.param(["1_0", "10"], id="underscore"),
        pytest.param(["1e5", "2e10"], id="exponent"),
        pytest.param(["nan", "1"], id="the-word-nan"),
        pytest.param(["inf", "1"], id="the-word-inf"),
        pytest.param(["2", "2.0"], id="two-spellings"),
    ],
)
def test_text_that_a_number_would_not_give_back_stays_text(texts: List[str]) -> None:
    assert _optimized(texts).tolist() == texts
    assert _optimized(texts, max_categories=None).tolist() == texts
    assert _optimized([*texts, None]).tolist()[:-1] == texts


@pytest.mark.parametrize(
    ("texts", "numbers"),
    [
        pytest.param(["1.10", "2.50"], [1.1, 2.5], id="fixed-decimals"),
        pytest.param(["1.0", "2.5", "1e-05"], [1.0, 2.5, 1e-05], id="python-floats"),
        pytest.param(["1", "2.5"], [1.0, 2.5], id="short"),
        pytest.param(["1.000000e+00", "2.500000e-01"], [1.0, 0.25], id="scientific"),
        pytest.param(["1.50E+00", "2.50E-01"], [1.5, 0.25], id="scientific-capital"),
        pytest.param(["0.10000000000000001", "0.5"], [0.1, 0.5], id="seventeen-digits"),
        pytest.param(["1234567890123456789", "1"], [1234567890123456789, 1], id="int64"),
        pytest.param(["-5", "7"], [-5, 7], id="signed"),
    ],
)
def test_numbers_written_in_one_style_become_numbers(texts: List[str], numbers: List[float]) -> None:
    out = _optimized(texts)
    assert out.dtype.kind in "iuf"
    np.testing.assert_allclose(out.to_numpy(dtype=np.float64), numbers, rtol=6e-8)


def test_objects_that_are_numbers_keep_their_value() -> None:
    assert _optimized([12345678901234567, None], object).tolist()[0] == 12345678901234567
    ids = [Decimal("12345678901234567890"), Decimal("12345678901234567891")]
    assert _optimized(ids, object).tolist() == ids
    assert _optimized([Decimal("1.10"), Decimal("2.50"), None], object).dtype == np.float32
    assert _optimized([10, 20], object).dtype == np.uint8
    assert _optimized([b"12", b"13"], object).tolist() == [b"12", b"13"]


def test_booleans_stay_booleans() -> None:
    out = _optimized([True, False], object)
    assert out.dtype == bool
    assert out.tolist() == [True, False]
    assert [value is True for value in _optimized([True, None], object)] == [True, False]


def test_a_column_without_values_is_not_taken_for_numbers() -> None:
    assert _optimized([], object).dtype == object
    assert not pd.api.types.is_numeric_dtype(_optimized([None, None], object))


@pytest.mark.parametrize("kind", ["interval", "sparse", "pyarrow"])
def test_an_extension_column_does_not_stop_the_others(kind: str) -> None:
    if kind == "pyarrow":
        pytest.importorskip("pyarrow")
    column = {
        "interval": lambda: pd.Series(pd.cut([1, 2, 3], 2)).astype("interval"),
        "sparse": lambda: pd.Series(pd.arrays.SparseArray([0, 0, 1])),
        "pyarrow": lambda: pd.Series([1, 2, 3], dtype="int64[pyarrow]"),
    }[kind]()
    out = dt.optimize_dtypes(pd.DataFrame({"special": column, "n": [1, 2, 3]}), inplace=False)
    assert out["special"].dtype == column.dtype
    assert out["n"].dtype == np.uint8


class TestRepeatedLabels:
    @staticmethod
    def _frame() -> pd.DataFrame:
        """Two integer, one float and one text column, all but one called `a`."""
        df = pd.DataFrame({0: [1000, 2000], 1: [1, 2], 2: [20240115.0, NAN], 3: ["x", "y"], 4: [70000, 5]})
        df.columns = ["a", "a", "a", "a", "b"]
        return df

    def test_each_column_gets_the_type_it_needs(self) -> None:
        df = self._frame()
        out = dt.optimize_dtypes(df, inplace=False)
        assert [str(t) for t in out.dtypes] == ["uint16", "uint8", "float64", "category", "uint32"]
        assert list(out.columns) == list(df.columns) == ["a", "a", "a", "a", "b"]
        assert out.iloc[:, 0].tolist() == [1000, 2000]
        assert df.dtypes.iloc[0] == np.int64

    def test_in_place_the_callers_frame_keeps_its_labels(self) -> None:
        df = self._frame()
        assert dt.optimize_dtypes(df) is df
        assert list(df.columns) == ["a", "a", "a", "a", "b"]
        assert df.iloc[:, 0].tolist() == [1000, 2000]
        assert df.dtypes.iloc[0] == np.uint16

    def test_a_skipped_label_skips_every_column_that_has_it(self) -> None:
        out = dt.optimize_dtypes(self._frame(), inplace=False, skip_columns=["a"])
        assert [t.kind for t in out.dtypes.iloc[:3]] == ["i", "i", "f"]
        assert out.dtypes.iloc[0] == np.int64
        assert out.dtypes.iloc[4] == np.uint32

    def test_the_float32_helpers_convert_every_column(self) -> None:
        df = self._frame().iloc[:, :3]
        assert {str(t) for t in dt.ensure_dataframe_float32_convertability(df).dtypes} == {"float32"}
        out = dt.convert_float64_to_float32(pd.DataFrame([[1.5, 2.5]], columns=["a", "a"]))
        assert [str(t) for t in out.dtypes] == ["float32", "float32"]
