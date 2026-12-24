"""With no extra installed every module either imports, or says which package is missing and which extra installs it.

The scenarios of test_optional_deps_isolation.py leave a module's own extra in place, so they never see the install that has none of them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_meta.test_optional_deps_isolation import _OPTIONAL_DEP_GROUPS

pytest.importorskip("py_ci_shared.core_only_import")

from py_ci_shared.core_only_import import assert_core_only_import

SRC = Path(__file__).resolve().parents[2] / "src"


def test_every_module_imports_or_names_its_extra() -> None:
    hidden = {name for names in _OPTIONAL_DEP_GROUPS.values() for name in names}

    assert_core_only_import(SRC, "pyutilz", hidden=hidden, min_modules=100)
