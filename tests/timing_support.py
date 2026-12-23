"""How long a call takes, for tests that compare two calls on the same machine instead of holding one to a number of seconds."""

from __future__ import annotations

import time
from typing import Callable


def best_seconds(call: Callable[[], object], runs: int = 3) -> float:
    """The shortest of ``runs`` runs of ``call``: the one that other programs have disturbed least."""
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        call()
        samples.append(time.perf_counter() - started)
    return min(samples)
