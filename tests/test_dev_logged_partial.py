"""``logged`` around a callable that has no ``__name__``."""

import functools

from pyutilz.dev.logginglib import logged


def _double(x, results_log=None):
    return 2 * x


def test_logged_runs_a_partial():
    log: dict = {}
    assert logged(include_node_ip=False)(functools.partial(_double, 21))(results_log=log) == 42
    assert "_double" in log["function"]
