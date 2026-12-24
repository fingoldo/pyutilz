"""Worker counts, 32-bit sizes, and the removal of mem_map_array files."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pyutilz.system import parallel

SRC = str(Path(__file__).resolve().parent.parent / "src")


def _add(a, b):
    return a + b


@pytest.mark.parametrize("n_jobs", [-1, 0])
def test_non_positive_job_counts_mean_all_cores(n_jobs):
    res = parallel.applyfunc_parallel([(1, 2), (3, 4)], _add, n_jobs=n_jobs, return_dataframe=False, use_threads=True)
    assert res == [3, 7]


def test_int32_sizes_give_the_same_plan_as_a_list():
    sizes = [1_900_000_000, 1_800_000_000, 1_200_000_000, 1_100_000_000, 900_000_000]
    assert parallel.distribute_work(np.array(sizes, dtype=np.int32), n_jobs=2)[1] == parallel.distribute_work(sizes, n_jobs=2)[1]


def test_no_mapped_file_outlives_the_process(tmp_path):
    code = "import numpy as np; from pyutilz.system import parallel; keep = parallel.mem_map_array(np.arange(10_000.0), 'x')"
    env = dict(os.environ, PYTHONPATH=SRC, TMP=str(tmp_path), TEMP=str(tmp_path), TMPDIR=str(tmp_path))
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=80)  # nosec B603
    assert not list(tmp_path.glob("pyutilz_memmap_*"))


def test_the_directory_of_a_dead_process_is_removed(tmp_path, monkeypatch):
    stale = tmp_path / "pyutilz_memmap_999999999_x"
    live = tmp_path / f"pyutilz_memmap_{os.getpid()}_y"
    stale.mkdir()
    live.mkdir()
    monkeypatch.setattr(parallel.tempfile, "gettempdir", lambda: str(tmp_path))
    parallel._remove_stale_mem_map_dirs()
    assert not stale.exists() and live.exists()
