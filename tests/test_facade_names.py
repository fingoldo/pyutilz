"""Every name a package or a legacy alias advertises resolves, in a process where nothing has been loaded before."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pyutilz

_PROGRAM = """
import importlib, json
import pyutilz

problems = []
for name in pyutilz._SUBPACKAGES:
    package = importlib.import_module("pyutilz." + name)
    for member in package.__all__:
        try:
            getattr(package, member)
        except ImportError:  # an optional dependency of that member is not installed
            continue
        except AttributeError as error:
            problems.append(f"pyutilz.{name}.{member}: {error}")

for alias, real in pyutilz._MODULE_ALIASES.items():
    try:
        target = importlib.import_module(real)
    except ImportError:
        continue
    bound = {}
    exec(f"from pyutilz.{alias} import *", bound)
    direct = {}
    exec(f"from {real} import *", direct)
    missing = sorted(set(direct) - set(bound))
    if missing:
        problems.append(f"from pyutilz.{alias} import * leaves out {missing[:5]}")
print(json.dumps(problems))
"""


def test_advertised_names_resolve_and_a_star_import_through_an_alias_binds_the_same_names():
    env = {**os.environ, "PYTHONPATH": str(Path(pyutilz.__file__).resolve().parents[1])}
    done = subprocess.run([sys.executable, "-c", _PROGRAM], capture_output=True, text=True, encoding="utf-8", env=env, timeout=280, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.splitlines()[-1]) == []
