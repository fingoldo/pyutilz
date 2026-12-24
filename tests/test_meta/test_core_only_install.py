"""With no extra installed every module either imports, or says which package is missing and which extra installs it.

The scenarios of test_optional_deps_isolation.py leave a module's own extra in place, so they never see the install that has none of them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyutilz

from tests.test_meta.test_optional_deps_isolation import _OPTIONAL_DEP_GROUPS

_SCRIPT = """
import importlib, json, pkgutil, sys
sys.path.insert(0, sys.argv[2])  # the tree under test, whatever pyutilz is installed
for name in json.loads(sys.argv[1]):
    sys.modules[name] = None
import pyutilz

def walk(package):
    for found in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        if found.name.rsplit(".", 1)[-1] == "__main__":
            continue
        try:
            module = importlib.import_module(found.name)
        except ImportError as exc:
            if "pyutilz[" not in str(exc):
                bad[found.name] = f"ImportError that names no extra: {exc}"
        except Exception as exc:
            bad[found.name] = f"{type(exc).__name__}: {exc}"
        else:
            if found.ispkg:
                walk(module)

bad = {}
walk(pyutilz)
print("RESULT" + json.dumps(bad))
"""


def test_every_module_imports_or_names_its_extra() -> None:
    hidden = sorted({name for names in _OPTIONAL_DEP_GROUPS.values() for name in names})
    source = str(Path(pyutilz.__file__).resolve().parents[1])
    command = [sys.executable, "-c", _SCRIPT, json.dumps(hidden), source]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240, check=False)

    assert result.returncode == 0, result.stderr[-4000:]
    bad = json.loads(result.stdout.rpartition("RESULT")[2])
    assert bad == {}
