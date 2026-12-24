"""``suppress_stdout_stderr`` blocks that overlap in any order leave the real streams behind."""

from __future__ import annotations

import sys
import threading

import pytest

from pyutilz.core.pythonlib import suppress_stdout_stderr


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["first in first out", "nested"])
def test_the_real_streams_are_back_after_two_blocks(order):
    real = sys.stdout, sys.stderr
    blocks = [suppress_stdout_stderr(), suppress_stdout_stderr()]
    for block in blocks:
        block.__enter__()
    blocks[order[0]].__exit__(None, None, None)
    print("still hidden")
    assert sys.stdout not in real
    blocks[order[1]].__exit__(None, None, None)
    assert (sys.stdout, sys.stderr) == real
    assert not sys.stdout.closed


def test_blocks_in_many_threads():
    real = sys.stdout, sys.stderr

    def work():
        for _ in range(200):
            with suppress_stdout_stderr():
                print("hidden")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert (sys.stdout, sys.stderr) == real
