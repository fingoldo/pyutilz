"""The helpers of ``pyutilz.data.pandaslib.frames`` that go over the columns of a frame: which ones count as constant (by position, because labels may
repeat), what ``share_dataframe`` puts into shared memory, and when a column is called uninformative."""

from __future__ import annotations

import gc
import logging
import multiprocessing
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pyutilz.data.pandaslib import frames


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


@pytest.fixture
def joined() -> pd.DataFrame:
    """Two sources joined side by side: both have a column ``flag``, and only the second one says anything."""
    return pd.DataFrame([[1, 0, 0, 7], [2, 0, 1, 8], [3, 0, 0, 9]], columns=["id", "flag", "flag", "v"])


class TestRepeatedLabels:
    @pytest.mark.parametrize("prewarm_size", [2, 10_000])
    def test_only_the_constant_one_of_two_columns_goes(self, joined: pd.DataFrame, prewarm_size: int) -> None:
        kept = frames.without_constant_columns(joined, prewarm_size=prewarm_size)
        assert list(joined.columns) == ["id", "flag", "flag", "v"]
        frames.remove_constant_columns(joined, prewarm_size=prewarm_size)
        for frame in (kept, joined):
            assert list(frame.columns) == ["id", "flag", "v"]
            assert frame["flag"].tolist() == [0, 1, 0]

    def test_two_constant_columns_of_one_name_both_go(self) -> None:
        df = pd.DataFrame([[1, 5, 6], [2, 5, 6]], columns=["id", "c", "c"])
        assert frames.get_suspiciously_constant_columns(df) == ["c"]
        assert frames.get_non_stale_columns(df) == ["id"]
        frames.remove_constant_columns(df)
        assert list(df.columns) == ["id"]

    def test_a_list_of_labels_that_would_take_the_wrong_column_is_refused(self, joined: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="flag"):
            frames.get_non_stale_columns(joined)
        with pytest.raises(ValueError, match="without_constant_columns"):
            frames.get_suspiciously_constant_columns(joined)

    def test_the_returned_labels_select_every_column_once(self) -> None:
        df = pd.DataFrame([[1, 5, 6], [2, 7, 8]], columns=["id", "v", "v"])
        kept = df[frames.get_non_stale_columns(df)]
        pd.testing.assert_frame_equal(kept, df)


class TestFewRows:
    @pytest.mark.parametrize("rows", [0, 1])
    def test_no_column_is_called_constant(self, rows: int) -> None:
        df = pd.DataFrame({"a": [1.0], "b": ["x"], "c": [None]}).head(rows)
        columns = ["a", "b", "c"]
        assert frames.get_suspiciously_constant_columns(df) == []
        assert frames.get_non_stale_columns(df) == columns
        assert list(frames.without_constant_columns(df).columns) == columns
        frames.remove_constant_columns(df)
        assert list(df.columns) == columns

    def test_a_head_sample_of_one_row_still_finds_the_constant_columns(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "c": [5, 5, 5]})
        assert list(frames.without_constant_columns(df, prewarm_size=1).columns) == ["a"]


class TestLabelsAndValuesOfAnyType:
    def test_columns_with_numbers_for_names(self, caplog: pytest.LogCaptureFixture) -> None:
        df = pd.DataFrame({0: [1, 1, 1], 1: [1, 2, 3], ("x", 2): [4, 4, 4]})
        with caplog.at_level(logging.WARNING, logger=frames.logger.name):
            assert frames.get_non_stale_columns(df) == [1]
        assert _messages(caplog) == ["Found 2 stale columns: 0,('x', 2)"]

    @pytest.mark.parametrize("values", [[[1], [2]], [{"a": 1}, {"a": 1}]])
    def test_a_column_that_cannot_be_checked_is_kept_and_named(self, caplog: pytest.LogCaptureFixture, values: list[Any]) -> None:
        df = pd.DataFrame({"nested": values, "c": [5, 5], "v": [1, 2]})
        with caplog.at_level(logging.WARNING, logger=frames.logger.name):
            assert frames.get_non_stale_columns(df) == ["nested", "v"]
        assert any("could not check 1 column(s)" in message and "nested" in message for message in _messages(caplog))
        assert list(frames.without_constant_columns(df).columns) == ["nested", "v"]

    def test_nested_values_of_pyarrow_are_kept_too(self) -> None:
        pa = pytest.importorskip("pyarrow")
        if not hasattr(pd, "ArrowDtype"):
            pytest.skip("pandas has had ArrowDtype since 1.5")
        nested = pd.Series([[1], [2]], dtype=pd.ArrowDtype(pa.list_(pa.int64())))
        df = pd.DataFrame({"nested": nested, "c": [5, 5]})
        assert frames.get_non_stale_columns(df) == ["nested"]


class TestRemovalInPlace:
    def test_the_name_and_the_levels_of_the_column_index_stay(self) -> None:
        columns = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)], names=["source", "number"])
        df = pd.DataFrame([[1, 5, 7], [2, 5, 8]], columns=columns)
        kept = frames.without_constant_columns(df)
        frames.remove_constant_columns(df)
        for frame in (kept, df):
            assert frame.columns.tolist() == [("a", 1), ("b", 1)]
            assert list(frame.columns.names) == ["source", "number"]

    def test_an_interruption_leaves_the_remaining_columns_with_their_labels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = pd.DataFrame({"c1": [5, 5], "a": [1, 2], "c2": [6, 6], "b": [3, 4]})
        delete = pd.DataFrame.__delitem__
        deleted: list[Any] = []

        def interrupted(self: pd.DataFrame, key: Any) -> None:
            if deleted:
                raise KeyboardInterrupt
            deleted.append(key)
            delete(self, key)

        monkeypatch.setattr(pd.DataFrame, "__delitem__", interrupted)
        with pytest.raises(KeyboardInterrupt):
            frames.remove_constant_columns(df)
        assert list(df.columns) == ["a", "c2", "b"]
        assert df["b"].tolist() == [3, 4]

    def test_the_new_frame_can_be_written_to_without_a_warning(self) -> None:
        """A frame made with ``df.loc[:, mask]`` counts as a slice on pandas before 3, and every assignment to it warns."""
        df = pd.DataFrame({"a": [1, 2], "c": [5, 5]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kept = frames.without_constant_columns(df)
            kept["new"] = [8, 9]
        assert list(kept.columns) == ["a", "new"]
        assert list(df.columns) == ["a", "c"]


class TestShareDataframe:
    @pytest.fixture
    def df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "f": [1.5, np.nan, -0.0],
                "f32": np.array([1, 2, 3], dtype="float32"),
                "i": np.array([1, 2, 2**62 + 1], dtype="int64"),
                "u": np.array([1, 2, 2**64 - 1], dtype="uint64"),
                "b": [True, False, True],
                "when": pd.date_range("2026-01-01", periods=3),
                "how_long": pd.to_timedelta([1, 2, 3], unit="s"),
                "z": [1j, 2, 3],
            },
            index=["x", "y", "z"],
        )

    def test_every_column_lies_in_shared_memory(self, df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
        buffers: list[Any] = []

        def recorded(*args: Any) -> Any:
            buffers.append(multiprocessing.RawArray(*args))
            return buffers[-1]

        monkeypatch.setattr(frames, "RawArray", recorded)
        shared = frames.share_dataframe(df)
        assert len(buffers) == len(df.columns)
        for position, buffer in enumerate(buffers):
            assert np.shares_memory(shared.iloc[:, position].to_numpy(), np.frombuffer(buffer, dtype="uint8")), df.columns[position]

    def test_values_types_and_labels_are_the_same(self, df: pd.DataFrame) -> None:
        shared = frames.share_dataframe(df)
        gc.collect()  # the buffers must outlive the function
        pd.testing.assert_frame_equal(shared, df)

    @pytest.mark.parametrize("shape", [(0, 2), (3, 0), (0, 0)])
    def test_an_empty_frame(self, shape: tuple[int, int]) -> None:
        df = pd.DataFrame(np.zeros(shape))
        assert frames.share_dataframe(df).shape == shape

    def test_repeated_labels(self) -> None:
        df = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
        pd.testing.assert_frame_equal(frames.share_dataframe(df), df)

    def test_columns_that_cannot_be_shared_are_named(self) -> None:
        df = pd.DataFrame(
            {
                "ok": [1.0, 2.0],
                "text": ["a", "b"],
                "mixed": pd.Series([1, "b"], dtype=object),
                "category": pd.Categorical(["a", "b"]),
                "zoned": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True),
            }
        )
        with pytest.raises(TypeError, match="text, mixed, category, zoned"):
            frames.share_dataframe(df)


class TestUninformativeColumns:
    @pytest.fixture(params=["pandas", "polars"])
    def make(self, request: pytest.FixtureRequest) -> Any:
        if request.param == "pandas":
            return pd.DataFrame
        return pytest.importorskip("polars").DataFrame

    def test_a_balanced_column_whose_values_are_all_rare_is_not_uninformative(self, make: Any) -> None:
        rare, uninformative = frames.showcase_df_columns(make({"x": ["a"] * 50 + ["b"] * 50}), use_markdown=False, use_print=False, max_unique_percent=0.5)
        assert sorted(rare["x"]) == ["a", "b"]
        assert uninformative == {}

    def test_a_column_with_one_common_value_is(self, make: Any) -> None:
        rare, uninformative = frames.showcase_df_columns(make({"x": ["a"] * 98 + ["b"] * 2}), use_markdown=False, use_print=False, max_unique_percent=0.05)
        assert rare == {"x": ["b"]}
        assert uninformative == {"x": pytest.approx(0.02)}

    @pytest.mark.parametrize("name", ["count", "value"])
    def test_a_column_may_be_called_like_the_columns_of_the_counting(self, make: Any, name: str, capsys: pytest.CaptureFixture[str]) -> None:
        rare, uninformative = frames.showcase_df_columns(make({name: [7] * 98 + [8] * 2}), use_markdown=False, max_unique_percent=0.05)
        assert rare == {name: [8]}
        assert uninformative == {name: pytest.approx(0.02)}
        assert "98" in capsys.readouterr().out
