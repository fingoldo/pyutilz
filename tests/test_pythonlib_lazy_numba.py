"""``pyutilz.core.pythonlib`` does not import numba; ``njit`` and ``integer_digits`` bind it on first use and stay in the public surface."""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run(code: str) -> str:
    """Stdout of *code* run in a fresh interpreter, so the module state of this test process does not count."""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=300)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_importing_pythonlib_and_the_serialization_chain_does_not_import_numba() -> None:
    out = _run("import sys, pyutilz.core.pythonlib, pyutilz.core.serialization; print('numba' in sys.modules)")
    assert out == "False"


def test_njit_and_integer_digits_import_by_name_and_work() -> None:
    out = _run(
        "import sys\n"
        "from pyutilz.core.pythonlib import integer_digits, njit\n"
        "print(sys.modules.get('numba') is not None, integer_digits(1224), njit.__module__.split('.')[0])"
    )
    assert out == "True (4, {1, 2, 4}) numba"


def test_the_lazy_names_stay_in_dir_and_all() -> None:
    import pyutilz.core.pythonlib as pythonlib

    assert {"njit", "integer_digits"} <= set(dir(pythonlib)) and {"njit", "integer_digits"} <= set(pythonlib.__all__)


def test_an_unknown_name_still_raises_attribute_error() -> None:
    import pyutilz.core.pythonlib as pythonlib
    import pyutilz.core.pythonlib._common as common

    with pytest.raises(AttributeError):
        pythonlib.does_not_exist
    with pytest.raises(AttributeError):
        common.does_not_exist
