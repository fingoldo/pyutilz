"""Install the built wheel with one extra at a time and import all its modules there.

The test jobs install the extras together, so a module that needs a package of another extra works in every test and fails for a user who installed only
the extra it belongs to. Here the bare wheel and each extra get an environment of their own, and every module of the wheel is imported in each of them:

* the modules of the extra have to work, and so have those that promise to work without any (both lists are the ones of the masking meta-test);
* any other module may fail for one reason only: a package is missing that this installation does not promise, and the error names it;
* the packages of the extra have to be importable themselves, also those that pyutilz imports only when a function is called;
* every module works in at least one of the environments: one that needs two extras can be used by nobody who follows the README.

Usage: ``python scripts/ci_extras_alone.py dist/pyutilz-1.1.0-py3-none-any.whl [--only core,web]``. Needs ``uv`` and ``packaging``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess  # nosec B404 - runs uv and the interpreters it has made, no shell
import sys
import tempfile
import zipfile
from email.parser import HeaderParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

from ci_check_extras import MODULES, packages

CORE = "core"

#: The meta-test that hides packages from the running interpreter knows which modules belong to which extra; the two checks share its tables.
TABLES = Path(__file__).resolve().parents[1] / "tests" / "test_meta" / "test_optional_deps_isolation.py"

#: The extras that get no environment here, with the reason. A new extra is checked unless it is added to this list.
NOT_CHECKED: Dict[str, str] = {
    "all": "it only names other extras, which are checked one by one",
    "dataframes": "it only names other extras, which are checked one by one",
    "stats": "an empty extra that is kept so that installing it still works",
    "dev": "tools for the tests; no module of pyutilz belongs to it",
    "docs": "the tool that builds the documentation; no module of pyutilz belongs to it",
    "gpu": "PyPI has the source of cupy only, and compiling it needs a CUDA toolkit",
    "tensorflow": "several hundred MB for the one function that imports it when it is called",
}

#: Packages that a module may miss although no extra brings them: development tools, which requirements-dev.txt installs.
TOOLS = frozenset({"py_ci_shared"})

#: Runs in the environment under test: reads the names to import from stdin and prints the failures as the last line.
PROBE = """
import importlib, json, sys

failures = []
for name in json.load(sys.stdin):
    try:
        importlib.import_module(name)
    except BaseException as exc:
        missing, cause = None, exc
        while cause is not None and missing is None:
            missing = cause.name if isinstance(cause, ImportError) else None
            cause = cause.__cause__ or cause.__context__
        failures.append([name, isinstance(exc, ImportError), missing, f"{type(exc).__name__}: {exc}"])
print()
print(json.dumps(failures))
"""


class Failure(NamedTuple):
    """One import that did not work: the module, whether an ImportError said so, the module that was missing, and the message."""

    module: str
    is_import_error: bool
    missing: Optional[str]
    message: str


class Wheel(NamedTuple):
    """What the wheel says about itself: its modules, its requirements and its extras."""

    path: Path
    modules: List[str]
    requirements: List[str]
    extras: List[str]


def read_wheel(path: Path) -> Wheel:
    """Read the module names and the metadata of the wheel at ``path``."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata = HeaderParser().parsestr(archive.read(next(name for name in names if name.endswith(".dist-info/METADATA"))).decode("utf-8"))
    files = [Path(name).with_suffix("") for name in names if name.endswith(".py") and not name.endswith("__main__.py")]
    modules = sorted(".".join(file.parent.parts if file.name == "__init__" else file.parts) for file in files)
    return Wheel(path, modules, metadata.get_all("Requires-Dist") or [], metadata.get_all("Provides-Extra") or [])


def shared_table(name: str) -> Any:
    """The literal assigned to ``name`` in the masking meta-test, read without importing it (it needs pytest)."""
    for node in ast.parse(TABLES.read_text(encoding="utf-8")).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return ast.literal_eval(node.value)
    raise LookupError(f"{TABLES.name} has no table {name}")


def modules_that_must_work(extra: str) -> Set[str]:
    """The modules that promise to work without any extra, and those that belong to ``extra``."""
    own = {module for module, group in shared_table("_LEAF_MODULE_OWN_GROUP").items() if group == extra}
    return own | set(shared_table("_ALWAYS_IMPORTABLE_SUBPACKAGES"))


def import_names(extras: Iterable[str], requirements: List[str]) -> Set[str]:
    """The modules of the packages that ``extras`` add to the core for this interpreter."""
    return {MODULES.get(name, name.replace("-", "_")) for name in packages(extras, requirements)}


def _same_package(missing: str, module: str) -> bool:
    """Whether ``missing`` is ``module``, a part of it or a parent of it: without google-genai the missing module is ``google`` or ``google.genai``."""
    return missing == module or missing.startswith(module + ".") or module.startswith(missing + ".")


def defects(failures: Iterable[Failure], required: Set[str], optional: Set[str], promised: Set[str]) -> List[str]:
    """The failures that this installation must not have. ``optional`` are the modules of all extras, ``promised`` those of the installed one."""
    allowed = (optional - promised) | TOOLS
    found = []
    for failure in failures:
        absent = failure.missing if failure.is_import_error else None
        if failure.module in required or failure.module in promised or absent is None or not any(_same_package(absent, module) for module in allowed):
            found.append(f"import {failure.module}: {failure.message}")
    return found


def probe(python: Path, names: List[str], folder: Path) -> List[Failure]:
    """Import ``names`` with ``python``, away from the checkout, and return the failures."""
    run = subprocess.run(  # nosec B603 - the interpreter that uv has just made, fixed arguments
        [str(python), "-I", "-c", PROBE], input=json.dumps(names), cwd=folder, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if run.returncode != 0 or not run.stdout.strip():
        return [Failure("(the interpreter)", False, None, f"exit code {run.returncode}: {run.stderr.strip()[-2000:]}")]
    return [Failure(*entry) for entry in json.loads(run.stdout.splitlines()[-1])]


def install(wheel: Wheel, extra: str, folder: Path) -> Path:
    """Make an environment in ``folder`` that holds the wheel with ``extra``, and return its interpreter."""
    environment = folder / "env"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    brackets = "" if extra == CORE else f"[{extra}]"
    requirement = f"pyutilz{brackets} @ {wheel.path.resolve().as_uri()}"
    subprocess.run(["uv", "venv", "--quiet", "--python", sys.executable, str(environment)], check=True)  # noqa: S607  # nosec B603 B607 - uv from the runner's PATH
    subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(python), requirement], check=True)  # noqa: S607  # nosec B603 B607 - as above
    return python


def check(wheel: Wheel, extra: str) -> Tuple[List[str], Set[str]]:
    """Install the wheel with ``extra`` and return what is wrong with it, and the modules that cannot be imported there."""
    optional = import_names(wheel.extras, wheel.requirements)
    promised = set() if extra == CORE else import_names([extra], wheel.requirements)
    with tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        failures = probe(install(wheel, extra, folder), sorted(promised) + wheel.modules, folder)
    return defects(failures, modules_that_must_work(extra), optional, promised), {failure.module for failure in failures}


def main(argv: Optional[List[str]] = None) -> int:
    """Check the bare wheel and every extra, or those named with ``--only``, and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--only", default="", help="comma-separated extras to check; core is the wheel without any")
    args = parser.parse_args(argv)
    wheel = read_wheel(args.wheel)
    stale = sorted(set(NOT_CHECKED) - set(wheel.extras))
    if stale:
        print(f"::error::NOT_CHECKED names extras that the wheel does not have: {', '.join(stale)}")
        return 2
    cases = [name for name in args.only.split(",") if name] or [CORE, *(extra for extra in wheel.extras if extra not in NOT_CHECKED)]
    failed = False
    nowhere = set(wheel.modules)
    for case in cases:
        found, failing = check(wheel, case)
        nowhere &= failing
        failed = failed or bool(found)
        print(f"{case}: {'ok' if not found else f'{len(found)} defects'}", flush=True)
        for defect in found:
            print(f"::error::{case}: {defect}", flush=True)
    if nowhere and not args.only:
        failed = True
        print(f"::error::no single extra is enough for {', '.join(sorted(nowhere))}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
