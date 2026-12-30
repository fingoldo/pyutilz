"""Every thread that the package makes is a daemon, is joined, or belongs to a context manager: the shared gate, with no exception.

``system.hardware_monitor.UtilizationMonitor`` started a thread that kept the interpreter alive at its exit whenever a caller
forgot ``.stop()``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.thread_lifecycle import assert_thread_lifecycle

import pyutilz


def test_every_thread_is_daemon_joined_or_lifecycle_managed():
    assert_thread_lifecycle(Path(pyutilz.__file__).resolve().parent, min_files=150)
