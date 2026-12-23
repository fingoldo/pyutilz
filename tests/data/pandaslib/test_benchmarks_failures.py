"""What the format benchmarks do with an engine, a codec or a level that does not work here: the rest is still measured, and one warning per reason says
what is missing."""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest

import pyutilz.data.pandaslib as facade
from pyutilz.data.pandaslib import benchmarks


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2, 3]})


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, Any]], Callable[[Callable[[dict[str, Any]], Exception | None]], None]]:
    """The options of every measured config, and a function that sets which ones fail."""
    recorded: list[dict[str, Any]] = []
    rule: list[Callable[[dict[str, Any]], Exception | None]] = [lambda options: None]

    def measure(**options: Any) -> tuple[np.ndarray, ...]:
        recorded.append(options)
        error = rule[-1](options["write_params"])
        if error is not None:
            raise error
        return (np.ones(options["nrepeats"]),) * 4

    monkeypatch.setattr(facade, "measure_read_write_performance", measure)
    return recorded, rule.append


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


class TestParquet:
    def test_an_engine_that_cannot_be_loaded_is_named_once_and_the_other_one_is_measured(self, frame, calls, tmp_path, caplog):
        recorded, fail_when = calls
        fail_when(lambda params: ImportError("fastparquet is too old") if params["engine"] == "fastparquet" else None)
        out = benchmarks.benchmark_dataframe_parquet_compression(frame, str(tmp_path), nrepeats=1, max_compression_level=1)
        assert out["config"].tolist() == [f"parquet-pyarrow-{codec}{level}" for codec in ("snappy", "gzip", "brotli", "lz4", "zstd") for level in ("", "-1")]
        assert _warnings(caplog) == ["Skipping parquet engine fastparquet: fastparquet is too old"]
        assert sum(options["write_params"]["engine"] == "fastparquet" for options in recorded) == 1

    def test_a_codec_that_fails_is_left_out_with_its_levels(self, frame, calls, tmp_path, caplog):
        recorded, fail_when = calls
        fail_when(lambda params: OSError("not built with lz4") if params["compression"] == "lz4" else None)
        out = benchmarks.benchmark_dataframe_parquet_compression(frame, str(tmp_path), nrepeats=1, engines=("pyarrow",), max_compression_level=2)
        assert len(out) == 4 * 3
        assert not any("lz4" in config for config in out["config"])
        assert _warnings(caplog) == ["Skipping config parquet-pyarrow-lz4: OSError: not built with lz4"]
        assert sum(options["write_params"]["compression"] == "lz4" for options in recorded) == 1

    def test_a_missing_package_of_a_later_codec_does_not_drop_the_engine(self, frame, calls, tmp_path):
        _, fail_when = calls
        fail_when(lambda params: ImportError("no brotli") if params["compression"] == "brotli" else None)
        out = benchmarks.benchmark_dataframe_parquet_compression(frame, str(tmp_path), nrepeats=1, engines=("pyarrow",), max_compression_level=0)
        assert out["config"].tolist() == [f"parquet-pyarrow-{codec}" for codec in ("snappy", "gzip", "lz4", "zstd")]

    def test_levels_that_fail_for_one_reason_share_a_warning(self, frame, calls, tmp_path, caplog):
        _, fail_when = calls
        fail_when(lambda params: ValueError("snappy has no levels") if params["compression"] == "snappy" and "compression_level" in params else None)
        out = benchmarks.benchmark_dataframe_parquet_compression(frame, str(tmp_path), nrepeats=1, engines=("pyarrow",), max_compression_level=3)
        assert len(out) == 1 + 4 * 4
        assert _warnings(caplog) == ["Skipping config parquet-pyarrow-snappy-1, parquet-pyarrow-snappy-2, parquet-pyarrow-snappy-3: ValueError: snappy has no levels"]


class TestOtherFormats:
    def test_a_codec_without_its_package_does_not_stop_the_ones_after_it(self, frame, calls, tmp_path, caplog):
        _, fail_when = calls
        fail_when(lambda params: ImportError("no zstandard") if params["compression"]["method"] == "zstd" else None)
        rows: list[Any] = []
        benchmarks.benchmark_dataframe_csv_compression(rows, str(tmp_path), frame, 1)
        assert [row[0] for row in rows] == ["csv-zip", "csv-gzip", "csv-bz2", "csv-xz", "csv-tar"]
        assert _warnings(caplog) == ["Skipping config csv-zstd: ImportError: no zstandard"]

    def test_a_format_without_its_package_is_reported_once(self, frame, calls, tmp_path, caplog):
        _, fail_when = calls
        fail_when(lambda params: ImportError("no pytables"))
        rows: list[Any] = []
        benchmarks.benchmark_dataframe_hdf_compression(rows, str(tmp_path), frame, 1)
        assert rows == []
        assert len(_warnings(caplog)) == 1

    def test_every_hdf_level_has_a_name_and_a_file_of_its_own(self, frame, calls, tmp_path):
        recorded, _ = calls
        rows: list[Any] = []
        benchmarks.benchmark_dataframe_hdf_compression(rows, str(tmp_path), frame, 1)
        assert len({row[0] for row in rows}) == len({options["fname"] for options in recorded}) == 36
        assert {"hdf-zlib-1", "hdf-blosc-9"} <= {row[0] for row in rows}
        assert all(options["write_params"]["mode"] == "w" for options in recorded)  # the default appends to the file of the repeat before
