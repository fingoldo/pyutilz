"""Every ``open()``, temporary file and ``Popen`` is closed by a ``with`` block or says in a marker who closes it."""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.code_audit.resource_handle_safety import scan_resource_handle_safety

import pyutilz

SRC = Path(pyutilz.__file__).resolve().parent


def test_no_unmanaged_resource_acquisition():
    found = scan_resource_handle_safety(SRC)
    assert not found, "\n".join(str(f) for f in found)
