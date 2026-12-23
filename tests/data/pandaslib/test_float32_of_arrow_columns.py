"""``ensure_dataframe_float32_convertability`` turns PyArrow-backed numbers into NumPy float32, which is what LightGBM takes.

LightGBM accepts a column when the scalar type of its dtype is a NumPy number. That of ``float32[pyarrow]`` is Python's ``float``, so such a frame was
refused. pandas below 3 also raised ArrowInvalid for an integer beyond 2**24, although the function promises to round it and to warn.
"""

from __future__ import annotations

import logging
import math
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from pyutilz.data.pandaslib import dtypes as dt

pa = pytest.importorskip("pyarrow")

INTEGERS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]


def _arrow(values: List[Any], name: str) -> Any:
    return pd.array(values, dtype=f"{name}[pyarrow]")


def _is_taken_by_lightgbm(dtype: Any) -> bool:
    """The test that LightGBM 4 applies to every column (``basic._is_allowed_numpy_dtype``)."""
    return issubclass(dtype.type, (np.integer, np.floating, np.bool_))


@pytest.mark.parametrize("name", [*INTEGERS, "float", "double"])
def test_every_width_becomes_numpy_float32_with_nan_for_a_null(name: str) -> None:
    out = dt.ensure_dataframe_float32_convertability(pd.DataFrame({"x": _arrow([1, None, 3], name)}))
    assert out["x"].dtype == np.dtype("float32")
    assert _is_taken_by_lightgbm(out["x"].dtype)
    assert out["x"].iloc[[0, 2]].tolist() == [1.0, 3.0]
    assert math.isnan(out["x"].iloc[1])


@pytest.mark.parametrize("name, value", [("int64", 2**24 + 1), ("int64", -(2**62) - 1), ("uint64", 2**64 - 1), ("int32", 2**31 - 1)])
def test_an_integer_that_float32_cannot_hold_is_rounded_and_named_in_a_warning(name: str, value: int, caplog: pytest.LogCaptureFixture) -> None:
    df = pd.DataFrame({"id": _arrow([value, None], name), "n": [1.5, 2.5]})
    with caplog.at_level(logging.WARNING):
        out = dt.ensure_dataframe_float32_convertability(df)
    assert out["id"].iloc[0] == np.float32(value)
    assert [r.getMessage() for r in caplog.records if "2**24" in r.getMessage() and "['id']" in r.getMessage()], caplog.text


def test_the_new_column_can_be_written_to_and_the_input_stays(caplog: pytest.LogCaptureFixture) -> None:
    df = pd.DataFrame({"x": _arrow([1, 2], "uint64")})
    out = dt.ensure_dataframe_float32_convertability(df)
    out.loc[0, "x"] = 9.0
    assert out["x"].tolist() == [9.0, 2.0]
    assert str(df["x"].dtype) == "uint64[pyarrow]"
    assert df["x"].tolist() == [1, 2]
    assert not caplog.records


def test_two_columns_of_one_name_are_both_converted() -> None:
    df = pd.concat([pd.DataFrame({"a": _arrow([1, None], "int64")}), pd.DataFrame({"a": ["x", "y"]}), pd.DataFrame({"a": _arrow([0.5, 2.0], "double")})], axis=1)
    out = dt.ensure_dataframe_float32_convertability(df)
    assert list(out.columns) == ["a", "a", "a"]
    assert [str(dtype) for dtype in out.dtypes.iloc[[0, 2]]] == ["float32", "float32"]
    assert out.iloc[:, 1].tolist() == ["x", "y"]
    assert out.iloc[:, 2].tolist() == [0.5, 2.0]


def test_an_empty_frame_and_other_arrow_types_pass_through() -> None:
    df = pd.DataFrame({"n": _arrow([], "int64"), "s": _arrow([], "string"), "b": pd.array([], dtype="bool[pyarrow]")})
    out = dt.ensure_dataframe_float32_convertability(df)
    assert out["n"].dtype == np.dtype("float32")
    assert [str(dtype) for dtype in out.dtypes.iloc[1:]] == [str(dtype) for dtype in df.dtypes.iloc[1:]]
