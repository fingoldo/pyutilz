"""The numba similarity kernels release the interpreter lock: other Python threads run while one computes."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, List

import pytest

from pyutilz.text.similarity import _numba_api as api
from pyutilz.text.similarity import _numba_kernels as kernels

pytestmark = pytest.mark.skipif(not kernels.HAS_NUMBA or os.environ.get("NUMBA_DISABLE_JIT") == "1", reason="needs compiled numba kernels")


def _kernels() -> List[Any]:
    """Every compiled function of the kernel module."""
    return [value for value in vars(kernels).values() if hasattr(value, "targetoptions")]


def test_every_kernel_of_the_module_releases_the_lock() -> None:
    found = _kernels()
    assert len(found) >= 13
    assert [kernel.__name__ for kernel in found if not kernel.targetoptions.get("nogil")] == []


def test_this_thread_runs_while_another_is_inside_a_kernel_and_the_result_is_the_same() -> None:
    words = [f"WORD{number:05d}ABCDEFGH" for number in range(4000)]
    query = words[:6]
    buf, offsets, counts, _starts, n_query = api._prepare_batch(query, [query])
    kernels._sentences_similarity_batch_core(buf, offsets, counts, 1, n_query, 1)  # compiles, or loads from the cache, outside the timing
    repeats = 4
    while True:  # as many candidates as make one call long enough to watch on this machine
        buf, offsets, counts, _starts, n_query = api._prepare_batch(query, [words[i : i + 4] for i in range(0, 4000, 4)] * repeats)
        arguments = (buf, offsets, counts, len(counts) - 1, n_query, 1)
        before = time.perf_counter()
        expected = kernels._sentences_similarity_batch_core(*arguments)  # the first call also compiles
        if time.perf_counter() - before > 0.5:
            break
        repeats *= 2
    results: List[Any] = []
    span: List[float] = []

    def work() -> None:
        span.append(time.perf_counter())
        results.append(kernels._sentences_similarity_batch_core(*arguments))
        span.append(time.perf_counter())

    ticks: List[float] = []
    worker = threading.Thread(target=work)
    worker.start()
    while worker.is_alive():
        ticks.append(time.perf_counter())
        time.sleep(0.001)
    worker.join()
    started, finished = span
    assert finished - started > 0.1, "the call is too short to show anything"
    inside = [started, *(tick for tick in ticks if started < tick < finished), finished]
    assert max(later - earlier for earlier, later in zip(inside, inside[1:])) < (finished - started) / 2
    assert results[0].tolist() == expected.tolist()


def test_parallel_queries_from_several_threads_survive_the_workqueue_layer() -> None:
    """numba aborts the process when two threads enter a parallel kernel under `workqueue`; with the lock released that needs a module lock."""
    script = """
from concurrent.futures import ThreadPoolExecutor
from pyutilz.text.similarity import SentenceSimilarityIndex, sentences_similarity_numba_batch

words = [["ALPHA%d" % i, "BETA%d" % i] for i in range(3000)]
plain = SentenceSimilarityIndex(words, parallel=True)
covered = SentenceSimilarityIndex(words, parallel=True, required_coverage=0.5)
calls = [lambda: plain.query(["ALPHA1"]), lambda: covered.query(["ALPHA1"]), lambda: sentences_similarity_numba_batch(["ALPHA1"], words, parallel=True)]
expected = [call() for call in calls]
with ThreadPoolExecutor(6) as pool:
    for number, result in enumerate(pool.map(lambda i: calls[i % 3](), range(120))):
        assert result == expected[number % 3]
print("done")
"""
    source = str(Path(api.__file__).parents[3])
    env = {**os.environ, "NUMBA_THREADING_LAYER": "workqueue", "PYTHONPATH": source}
    run = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0 and run.stdout.strip() == "done", run.stdout + run.stderr
