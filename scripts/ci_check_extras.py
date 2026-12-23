"""Check that every package of the extras that a CI job has installed can be imported.

The tests of an optional package are skipped when it cannot be imported. A package without a wheel for one Python, or one that fails while it is
imported, therefore used to leave a green run in which its tests had not run.

Usage: ``python scripts/ci_check_extras.py pandas,polars,web``. The names are extras of the installed ``pyutilz``; its metadata lists their packages,
and packages whose marker excludes this interpreter are left out.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from typing import Dict, Iterable, Iterator, List, Optional, Set

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

PROJECT = "pyutilz"

#: What to import for the distributions whose module is not called like them.
MODULES: Dict[str, str] = {
    "backports-zoneinfo": "backports.zoneinfo",
    "beautifulsoup4": "bs4",
    "google-cloud-storage": "google.cloud.storage",
    "google-genai": "google.genai",
    "gputil": "GPUtil",
    "pillow": "PIL",
    "psycopg2-binary": "psycopg2",
    "py-cpuinfo": "cpuinfo",
    "python-dateutil": "dateutil",
}


def packages(extras: Iterable[str], requirements: List[str]) -> Iterator[str]:
    """The distributions that ``extras`` add to the core for this interpreter; an extra that names other extras of the project brings theirs too."""
    parsed = [Requirement(text) for text in requirements]
    waiting: List[str] = [canonicalize_name(extra) for extra in extras]
    seen: Set[str] = set()
    # pandas stands in the core and in the extra of that name, orjson in the core below Python 3.13 and in ``speedups`` for the others.
    given: Set[str] = {canonicalize_name(requirement.name) for requirement in parsed if requirement.marker is None or requirement.marker.evaluate({"extra": ""})}
    while waiting:
        extra = waiting.pop()
        if extra in seen:
            continue
        seen.add(extra)
        for requirement in parsed:
            if requirement.marker is None or not requirement.marker.evaluate({"extra": extra}):
                continue
            name = canonicalize_name(requirement.name)
            if name == PROJECT:
                waiting.extend(canonicalize_name(other) for other in requirement.extras)
            elif name not in given:
                given.add(name)
                yield name


def import_error(distribution: str) -> Optional[str]:
    """The reason why the module of ``distribution`` cannot be imported, or None when it can."""
    module = MODULES.get(distribution, distribution.replace("-", "_"))
    try:
        importlib.import_module(module)
    except Exception as exc:  # a broken package can raise anything while it is imported
        return f"import {module}: {type(exc).__name__}: {exc}"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    """Import the packages of the extras named in ``argv`` and return the exit code."""
    arguments = sys.argv[1:] if argv is None else argv
    extras = [name for argument in arguments for name in argument.split(",") if name]
    declared: Set[str] = {canonicalize_name(name) for name in importlib.metadata.metadata(PROJECT).get_all("Provides-Extra") or []}
    unknown = sorted(extra for extra in extras if canonicalize_name(extra) not in declared)
    if unknown or not extras:
        print(f"::error::{PROJECT} has no extra {', '.join(unknown) or '(none was named)'}")
        return 2
    failed = 0
    for name in sorted(packages(extras, importlib.metadata.requires(PROJECT) or [])):
        reason = import_error(name)
        failed += reason is not None
        print(f"::error::{name} is installed for the tests but unusable: {reason}" if reason else f"ok {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
