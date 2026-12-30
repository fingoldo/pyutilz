"""A public function whose docstring calls it deprecated warns when it is called: the shared gate over the package, with no exception.

``pandaslib.frames.remove_stale_columns`` was documented as a deprecated alias and never warned, so no caller and no
``-W error::DeprecationWarning`` run could see it.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.deprecated_docstring_without_warn import assert_deprecated_docstrings_warn

import pyutilz


def test_docstring_deprecated_functions_actually_warn():
    assert_deprecated_docstrings_warn(Path(pyutilz.__file__).resolve().parent, min_files=150)
