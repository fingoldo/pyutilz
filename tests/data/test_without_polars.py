"""Installs without the ``polars`` package: ``pandaslib`` works on pandas frames, and ``polarslib`` says which extra is missing.

polars is hidden from a process of its own, because the modules decide while they are imported."""

from __future__ import annotations

import os
import subprocess  # nosec B404 - runs this interpreter with a fixed argument
import sys
from pathlib import Path

import pyutilz

_CODE = """
import sys
sys.modules["polars"] = None  # an import of it fails as if it was not installed
import pandas as pd
from pyutilz.data import pandaslib

df = pd.DataFrame({"a": ["1", "2"], "c": [5.0, 5.0]})
assert str(pandaslib.optimize_dtypes(df, inplace=False)["a"].dtype) == "uint8"
assert str(pandaslib.ensure_dataframe_float32_convertability(df)["c"].dtype) == "float32"
assert pandaslib.get_df_memory_consumption(df) > 0
assert pandaslib.showcase_df_columns(df, use_markdown=False, use_print=False) == ({}, {"c": 0.0})
assert list(pandaslib.without_constant_columns(df).columns) == ["a"]
try:
    import pyutilz.data.polarslib
except ImportError as error:
    print(error.name, "|", error)
"""


def test_pandaslib_works_and_polarslib_names_the_extra() -> None:
    env = {**os.environ, "PYTHONPATH": str(Path(pyutilz.__file__).resolve().parents[1])}
    run = subprocess.run([sys.executable, "-c", _CODE], capture_output=True, text=True, timeout=300, env=env, check=False)  # nosec B603 - fixed argv, no shell
    assert run.returncode == 0, run.stderr[-2000:]
    name, message = run.stdout.strip().splitlines()[-1].split(" | ", 1)
    assert name == "polars"
    assert "pyutilz[polars]" in message
