"""hash_object tells apart objects that differ anywhere in their content, and gives one key to equal content."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import enum
import threading
from typing import Any

import numpy as np
import pytest

from pyutilz.core import disk_cache as dc
from pyutilz.core.disk_cache import DiskCache, compose_key, hash_array_summary, hash_object

pd = pytest.importorskip("pandas")


def _frame(rows: int = 1000) -> Any:
    """A table long enough for its repr to leave out the middle."""
    return pd.DataFrame({"n": np.arange(rows, dtype=np.int64), "x": np.arange(rows, dtype=np.float64), "t": [f"t{i}" for i in range(rows)]})


def _changed(frame: Any, row: int, column: str, value: Any) -> Any:
    """A copy with one cell changed."""
    frame = frame.copy()
    frame.loc[frame.index[row], column] = value
    return frame


class TestPandasTables:
    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda f: _changed(f, 500, "n", -1), id="number in a middle row"),
            pytest.param(lambda f: _changed(f, 500, "x", np.nan), id="missing number"),
            pytest.param(lambda f: _changed(f, 500, "t", "?"), id="text in a middle row"),
            pytest.param(lambda f: f.set_axis(np.arange(1, 1001)), id="index"),
            pytest.param(lambda f: f.rename_axis("row"), id="name of the index"),
            pytest.param(lambda f: f.astype({"n": "int32"}), id="type of a column"),
            pytest.param(lambda f: f.rename(columns={"n": "m"}), id="name of a column"),
            pytest.param(lambda f: f[["x", "n", "t"]], id="order of the columns"),
            pytest.param(lambda f: f.iloc[::-1], id="order of the rows"),
            pytest.param(lambda f: f.iloc[:-1], id="number of rows"),
        ],
    )
    def test_any_change_gives_another_key(self, change):
        frame = _frame()
        assert hash_object(change(frame)) != hash_object(frame)

    def test_a_result_for_other_data_is_not_returned(self, tmp_path):
        cache = DiskCache(tmp_path)
        first, second = _frame(), _changed(_frame(), 500, "x", 1.0)
        cache.put(compose_key("sum", hash_object(first)), first.x.sum())
        assert cache.get(compose_key("sum", hash_object(first))) == first.x.sum()
        assert cache.get(compose_key("sum", hash_object(second))) is None

    def test_equal_tables_have_one_key_whatever_their_memory_layout(self):
        values = np.arange(12, dtype=np.float64).reshape(4, 3)
        frames = [pd.DataFrame(values), pd.DataFrame(np.asfortranarray(values)), pd.DataFrame({i: values[:, i] for i in range(3)})]
        one_by_one = pd.DataFrame({0: values[:, 0]})
        for i in (1, 2):
            one_by_one[i] = values[:, i]
        assert len({hash_object(frame) for frame in [*frames, one_by_one, one_by_one.copy()]}) == 1

    def test_a_range_and_the_same_numbers_are_one_index(self):
        frame = pd.DataFrame({0: np.arange(3.0)})
        assert hash_object(frame) == hash_object(frame.set_axis(pd.Index(np.arange(3, dtype=np.int64))))

    def test_columns_with_one_name_are_all_hashed(self):
        frame = pd.DataFrame(np.arange(6).reshape(3, 2), columns=["a", "a"])
        swapped = frame.iloc[:, [1, 0]]
        assert hash_object(frame) == hash_object(frame.copy())
        assert hash_object(frame) != hash_object(swapped)

    def test_the_levels_of_an_index_are_told_apart_when_their_names_are_numbers(self):
        def frame(first, second):
            return pd.DataFrame({"x": [1, 2]}, index=pd.MultiIndex.from_arrays([first, second], names=[1, 0]))

        assert hash_object(frame([1, 2], [3, 4])) != hash_object(frame([3, 4], [1, 2]))
        assert hash_object(frame([1, 2], [3, 4])) == hash_object(frame([1, 2], [3, 4]))

    def test_arrays_in_the_cells_are_read_whole(self):
        long = np.arange(2000)
        other = long.copy()
        other[1000] = -1
        assert hash_object(pd.DataFrame({"v": [long]})) != hash_object(pd.DataFrame({"v": [other]}))
        assert hash_object(pd.DataFrame({"v": [long]})) == hash_object(pd.DataFrame({"v": [long.copy()]}))

    def test_what_a_subclass_adds_counts(self):
        class WithUnit(pd.DataFrame):
            _metadata = ["unit"]

            @property
            def _constructor(self):
                return WithUnit

        metres, feet = WithUnit({"x": [1.0]}), WithUnit({"x": [1.0]})
        metres.unit, feet.unit = "m", "ft"
        assert hash_object(metres) != hash_object(feet)

    def test_the_key_of_a_table_of_numbers_is_pinned(self):
        """Entries of earlier runs are found by it, so a change here has to be a decision."""
        frame = pd.DataFrame({0: np.arange(3, dtype=np.int64), 1: np.array([0.5, np.nan, 2.0])})
        assert hash_object(frame) == "7b53012b5563dba849ca620dbb0956fc"  # pragma: allowlist secret


class TestPandasColumns:
    @pytest.mark.parametrize(
        "first, second",
        [
            pytest.param(lambda: pd.Series([1, 2], index=[0, 1]), lambda: pd.Series([1, 2], index=[1, 0]), id="index"),
            pytest.param(lambda: pd.Series([1, 2], name="a"), lambda: pd.Series([1, 2], name="b"), id="name"),
            pytest.param(lambda: pd.Series([1, 2]), lambda: pd.Series([1.0, 2.0]), id="numbers of another type"),
            pytest.param(lambda: pd.Series([1, 2]), lambda: pd.Series([1, 2], dtype="Int64"), id="nullable numbers"),
            pytest.param(lambda: pd.Series([1, None], dtype="Int64"), lambda: pd.Series([1, 0], dtype="Int64"), id="missing number"),
            pytest.param(lambda: pd.Series([1, 2]), lambda: pd.Index([1, 2]), id="column and index"),
            pytest.param(
                lambda: pd.Series(["a", "b"], dtype=pd.CategoricalDtype(["a", "b"])),
                lambda: pd.Series(["a", "b"], dtype=pd.CategoricalDtype(["a", "b", "c"])),
                id="category without rows",
            ),
            pytest.param(
                lambda: pd.Series(["a", "b"], dtype=pd.CategoricalDtype(["a", "b"])),
                lambda: pd.Series(["a", "b"], dtype=pd.CategoricalDtype(["a", "b"], ordered=True)),
                id="order of the categories",
            ),
            pytest.param(
                lambda: pd.Series(["a", "b"], dtype=pd.CategoricalDtype(["a", "b"])).array,
                lambda: pd.Series(["a", "b"], dtype=pd.CategoricalDtype(["a", "b", "c"])).array,
                id="array of categories",
            ),
            pytest.param(
                lambda: pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("UTC")),
                lambda: pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("UTC").tz_convert("Europe/Berlin")),
                id="time zone",
            ),
            pytest.param(
                lambda: pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("UTC")),
                lambda: pd.Series(pd.to_datetime(["2020-01-01 00:00:00.000000001"]).tz_localize("UTC")),
                id="nanosecond with a time zone",
            ),
            pytest.param(lambda: pd.Series(pd.period_range("2020-01", periods=2, freq="M")), lambda: pd.Series(["2020-01", "2020-02"]), id="period and text"),
        ],
    )
    def test_columns_that_differ_have_different_keys(self, first, second):
        assert hash_object(first()) == hash_object(first())
        assert hash_object(second()) == hash_object(second())
        assert hash_object(first()) != hash_object(second())


class TestPolarsTables:
    pl = pytest.importorskip("polars")

    def _table(self) -> Any:
        return self.pl.DataFrame({"n": np.arange(1000, dtype=np.int64), "x": np.arange(1000.0), "t": [f"t{i}" for i in range(1000)]})

    def test_any_change_gives_another_key(self):
        pl = self.pl
        table = self._table()
        row = pl.int_range(pl.len()) == 500
        changed = [
            table.with_columns(pl.when(row).then(-1).otherwise(pl.col("n")).alias("n")),
            table.with_columns(pl.when(row).then(None).otherwise(pl.col("x")).alias("x")),
            table.with_columns(pl.when(row).then(pl.lit("?")).otherwise(pl.col("t")).alias("t")),
            table.rename({"n": "m"}),
            table.with_columns(pl.col("n").cast(pl.Int32)),
            table.select("x", "n", "t"),
            table.reverse(),
            table.head(999),
        ]
        keys = [hash_object(other) for other in [table, *changed]]
        assert len(set(keys)) == len(keys)

    def test_equal_tables_have_one_key_whatever_their_chunks(self):
        table = self._table()
        chunked = self.pl.concat([table.head(300), table.tail(700)], rechunk=False)
        assert chunked.n_chunks() == 2
        assert hash_object(chunked) == hash_object(table) == hash_object(table.clone())

    def test_columns_that_differ_have_different_keys(self):
        pl = self.pl
        moment = datetime.datetime(2020, 1, 1)
        columns = [
            pl.Series([0, 1]),
            pl.Series([0, 1], dtype=pl.UInt8),
            pl.Series([None, 1], dtype=pl.Int64),
            pl.Series([0, None], dtype=pl.Int64),
            pl.Series([None, None], dtype=pl.Int64),
            pl.Series([None, None], dtype=pl.Float64),
            pl.Series([False, True]),
            pl.Series([None, True]),
            pl.Series(["0", "1"]),
            pl.Series(["a", "b"], dtype=pl.Categorical),
            pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
            pl.Series(["a", "b"], dtype=pl.Enum(["a", "b", "c"])),
            pl.Series([moment, moment], dtype=pl.Datetime("us")),
            pl.Series([moment, moment], dtype=pl.Datetime("ms")),
            pl.Series([moment, moment], dtype=pl.Datetime("us", "UTC")),
            pl.Series([0, 1], dtype=pl.Int64).cast(pl.Time),
            pl.Series([0, 2], dtype=pl.Int64).cast(pl.Time),  # nanoseconds, which a Python time does not have
            pl.Series([[0], [1]], dtype=pl.List(pl.Int64)),
            pl.Series([[0], [1]], dtype=pl.List(pl.Int64)).cast(pl.List(pl.Datetime("ns"))),
            pl.Series([[0], [2]], dtype=pl.List(pl.Int64)).cast(pl.List(pl.Datetime("ns"))),
            pl.Series([{"a": 0}, {"a": 1}]),
            pl.Series([{"b": 0}, {"b": 1}]),
            pl.Series([b"0", b"1"]),
        ]
        keys = [hash_object(column) for column in columns]
        assert keys == [hash_object(column.clone()) for column in columns]
        assert len(set(keys)) == len(keys)

    def test_a_query_that_was_not_run_is_refused(self):
        with pytest.raises(TypeError, match="collect"):
            hash_object(self._table().lazy())

    def test_the_key_of_a_table_of_numbers_is_pinned(self):
        """Entries of earlier runs are found by it, so a change here has to be a decision."""
        table = self.pl.DataFrame({"a": [1, 2, None], "b": [0.5, None, 2.0]}, schema={"a": self.pl.Int64, "b": self.pl.Float64})
        assert hash_object(table) == "facd4a1a9ba46fc29bfc67b335959766"  # pragma: allowlist secret


class TestLargeTables:
    @pytest.mark.parametrize("kind", ["pandas", "polars"])
    def test_several_threads_give_the_key_of_one(self, kind, monkeypatch):
        table = _frame(50)
        if kind == "polars":
            table = pytest.importorskip("polars").DataFrame({name: table[name].tolist() for name in table})
        alone = hash_object(table)
        pools = []

        class CountedPool(dc.ThreadPoolExecutor):
            def __init__(self, *args, **kwargs):
                pools.append(1)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(dc, "ThreadPoolExecutor", CountedPool)
        monkeypatch.setattr(dc.os, "cpu_count", lambda: 4)
        assert hash_object(table) == alone and pools == []
        monkeypatch.setattr(dc, "_CELLS_PER_POOL", 100)
        monkeypatch.setattr(dc, "_ROWS_PER_POOL", 10)
        assert hash_object(table) == alone and pools == [1]


class TestArrays:
    def test_arrays_inside_an_array_of_objects_are_read_whole(self):
        def nested(middle):
            inner = np.arange(2000)
            inner[1000] = middle
            outer = np.empty(1, dtype=object)
            outer[0] = inner
            return outer

        assert hash_array_summary(nested(5)) == hash_array_summary(nested(5))
        assert hash_array_summary(nested(5)) != hash_array_summary(nested(6))

    def test_the_shape_of_an_array_of_objects_counts(self):
        values = [np.arange(3), np.arange(4), np.arange(5), np.arange(6)]
        flat = np.empty(4, dtype=object)
        flat[:] = values
        assert hash_array_summary(flat) != hash_array_summary(flat.reshape(2, 2))

    def test_the_names_of_the_fields_count(self):
        first = np.zeros(2, dtype=[("a", "<f8"), ("b", "<f8")])
        assert hash_array_summary(first) != hash_array_summary(first.astype([("a", "<f8"), ("c", "<f8")]))
        assert hash_array_summary(first) != hash_array_summary(first.view([("a", "<i8"), ("b", "<i8")]))
        second = first.copy()
        second["b"][1] = 1.0
        assert hash_array_summary(first) != hash_array_summary(second)

    def test_a_field_of_objects_is_read_by_value(self):
        def table(value):
            return np.array([(1, value)], dtype=[("n", "<i4"), ("o", object)])

        assert hash_array_summary(table("a")) == hash_array_summary(table("a"))
        assert hash_array_summary(table("a")) != hash_array_summary(table("b"))

    def test_the_mask_of_a_masked_array_counts(self):
        values = np.arange(4.0)
        keys = [
            hash_array_summary(values),
            hash_array_summary(np.ma.array(values)),
            hash_array_summary(np.ma.array(values, mask=[0, 1, 0, 0])),
            hash_array_summary(np.ma.array(values, mask=[0, 0, 1, 0])),
        ]
        assert len(set(keys)) == 4

    def test_what_is_under_the_mask_does_not_count(self):
        first, second = np.ma.array([1.0, 2.0], mask=[0, 1]), np.ma.array([1.0, 3.0], mask=[0, 1])
        assert hash_array_summary(first) == hash_array_summary(second)

    def test_what_a_subclass_adds_counts(self):
        class Quantity(np.ndarray):
            unit: str

        metres, feet, plain = (np.arange(3.0).view(Quantity) for _ in range(3))
        metres.unit, feet.unit = "m", "ft"
        assert hash_array_summary(metres) != hash_array_summary(feet)
        assert hash_array_summary(plain) == hash_array_summary(np.arange(3.0))

    def test_a_table_is_hashed_as_a_table(self):
        first = pd.DataFrame({"a": [1, 2]})
        assert hash_array_summary(first) == hash_object(first)
        assert hash_array_summary(first) != hash_array_summary(first.rename(columns={"a": "b"}))

    def test_the_unit_of_a_time_counts(self):
        assert hash_object(np.datetime64(1, "s")) != hash_object(np.datetime64(1, "ms"))
        assert hash_object(np.timedelta64(1, "s")) != hash_object(np.timedelta64(1, "ms"))
        assert hash_object(np.datetime64(1, "s")) == hash_object(np.datetime64(1, "s"))

    @pytest.mark.parametrize("kind", [np.longdouble, np.clongdouble])
    def test_a_number_python_has_no_type_for_is_hashed(self, kind):
        assert hash_object(kind(1.5)) == hash_object(kind(1.5))
        assert hash_object(kind(1.5)) != hash_object(kind(2.5))


@dataclasses.dataclass
class _Settings:
    rate: float
    layers: list


class _OtherSettings(_Settings):
    pass


class _Colour(enum.Enum):
    RED = 1
    BLUE = 2


class TestOtherObjects:
    def test_an_object_is_hashed_by_its_class_and_its_state(self):
        long = list(range(5000))
        assert hash_object(_Settings(0.1, long)) == hash_object(_Settings(0.1, list(long)))
        assert hash_object(_Settings(0.1, long)) != hash_object(_Settings(0.2, long))
        assert hash_object(_Settings(0.1, long)) != hash_object(_OtherSettings(0.1, long))

    def test_members_of_an_enumeration_are_told_apart(self):
        assert hash_object(_Colour.RED) == hash_object(_Colour.RED)
        assert hash_object(_Colour.RED) != hash_object(_Colour.BLUE)

    def test_a_class_is_hashed_by_its_name(self):
        assert hash_object(_Settings) == hash_object(_Settings)
        assert hash_object(_Settings) != hash_object(_OtherSettings)

    @pytest.mark.parametrize("value", [datetime.date(2020, 1, 2), decimal.Decimal("1.50"), datetime.timedelta(1), np.dtype("f4"), pd.Timestamp(5)])
    def test_a_value_whose_repr_shows_it_keeps_the_key_it_had(self, value):
        h = dc._hasher()
        h.update(b"R" + repr(value).encode())
        assert hash_object(value) == h.hexdigest()

    @pytest.mark.parametrize("make", [lambda: lambda: 1, threading.Lock, lambda: (i for i in range(3)), lambda: _frame], ids=["lambda", "lock", "generator", "function"])
    def test_what_has_no_content_is_refused(self, make):
        with pytest.raises(TypeError, match="hash its name or a version of it instead"):
            hash_object({"parameter": make()})

    def test_an_open_file_is_refused(self, tmp_path):
        with open(tmp_path / "f", "wb") as f, pytest.raises(TypeError, match="has no content that can be hashed"):
            hash_object(f)

    def test_an_object_that_contains_itself_is_refused(self):
        loop: list = []
        loop.append(loop)
        with pytest.raises(TypeError, match="contains itself"):
            hash_object(loop)

    def test_half_of_a_surrogate_pair_is_hashed(self):
        assert hash_object("\ud800") != hash_object("\ud801")
        assert compose_key("\ud800") != compose_key("\ud801")


class TestComposeKey:
    def test_a_part_whose_text_is_cut_counts_whole(self):
        assert compose_key("sum", _frame()) == compose_key("sum", _frame())
        assert compose_key("sum", _frame()) != compose_key("sum", _changed(_frame(), 500, "n", -1))
        long = np.arange(5000)
        other = long.copy()
        other[2500] = -1
        assert str(long) == str(other)
        assert compose_key("sum", long) != compose_key("sum", other)
        assert compose_key("sum", {"a": long}) != compose_key("sum", {"a": other})

    def test_a_part_that_prints_in_full_counts_as_its_text(self):
        assert compose_key("n", 5) == compose_key("n", "5")
        assert compose_key("d", datetime.date(2020, 1, 2)) == compose_key("d", "2020-01-02")
