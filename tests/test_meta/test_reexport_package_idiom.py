"""One idiom for a re-export package's submodule reaching back into its own package.

Several packages here are the result of a monolith split: the `__init__` imports its submodules and
re-exports their names, so a submodule importing the package back is a genuine cycle. Two spellings
were in use, neither documenting the other:

* `import <parent> as _facade` + attribute access at call time (`data/pandaslib`), and the same idea
  behind an object in `text/strings/_logproxy.py`;
* `from <parent> import <name>` -- which only ever "worked" by accident of import order.

The second form is the trap: plain `import x` binds the partially-initialised `sys.modules` entry and
defers the lookup, while `from x import name` needs the name to already exist and raises
``ImportError: cannot import name ... (most likely due to a circular import)``. It also snapshots the
value, so a name the facade is expected to be able to replace (a monkeypatched `HAS_IPYTHON`, a
mutable module global) stops being patchable. This test makes the choice mechanical rather than
folklore.
"""

from __future__ import annotations

import ast
from pathlib import Path

from py_ci_shared._core import Finding, ParsedFile, parse_file
from py_ci_shared._core.gate_scan import findings_over
from py_ci_shared.import_cycles import assert_no_import_cycles

import pyutilz

_SRC = Path(pyutilz.__file__).resolve().parent


def _from_imports_of_the_own_package(root: Path, package: str, min_files: int) -> list[Finding]:
    """The modules below *root*, the folder of *package*, that take a value out of the package they live in when they are imported."""
    modules = {path.relative_to(root).as_posix() for path in root.rglob("*.py")}

    def imports_in(parsed: ParsedFile) -> list[Finding]:
        folder, _, name = parsed.rel.rpartition("/")
        if name == "__init__.py":
            return []
        own_package = ".".join([package, *filter(None, folder.split("/"))])
        found = []
        for node in parsed.tree.body:  # module level only: a deferred import inside a function is fine
            if not (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == own_package):
                continue
            # Importing a SIBLING SUBMODULE this way is safe and common: the name resolves through
            # sys.modules rather than through the half-built parent's namespace, and a module object
            # cannot be the patchable value the rule is about.
            beside = f"{folder}/" if folder else ""
            values = [a.name for a in node.names if not {f"{beside}{a.name}.py", f"{beside}{a.name}/__init__.py"} & modules]
            if values:
                found.append(Finding(parsed.rel, node.lineno, "own-package", f"from {own_package} import {', '.join(values)}"))
        return found

    return findings_over(root, imports_in, min_files=min_files, allow_unparsed=False, use_git=None)


def test_no_import_cycle():
    """No strongly connected import component, and no import that breaks when a cycle member is imported first (shared gate)."""
    assert_no_import_cycles(_SRC, package="pyutilz", min_files=150)


def test_no_submodule_from_imports_its_own_package_at_top_level():
    offenders = [one.render() for one in _from_imports_of_the_own_package(_SRC, "pyutilz", min_files=150)]
    assert not offenders, (
        "a submodule must reach its own package via `import <parent> as _facade` + attribute access, "
        "never a top-level from-import (see the idiom comment in data/pandaslib/frames.py):\n  " + "\n  ".join(offenders)
    )


def test_the_facade_idiom_is_actually_in_use_where_it_is_documented():
    """Guards the test above against passing by vacuity if the packages it describes go away."""
    documented = [
        _SRC / "data" / "pandaslib" / "frames.py",
        _SRC / "data" / "pandaslib" / "io_ops.py",
        _SRC / "data" / "pandaslib" / "benchmarks.py",
    ]
    for path in documented:
        assert path.exists(), path
        aliases = {a.asname for node in parse_file(path).body if isinstance(node, ast.Import) for a in node.names}
        assert "_facade" in aliases, f"{path.name} no longer uses the documented `import <parent> as _facade` idiom"


def test_the_scan_tells_a_value_from_a_sibling_module(tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "__init__.py").write_text("from pkg.web import SESSION\n", encoding="utf-8")
    (tmp_path / "web" / "pages.py").write_text("from pkg.web import SESSION, cache\nfrom pkg.web import cache\nfrom pkg import web\ndef late():\n    from pkg.web import SESSION\n", encoding="utf-8")
    (tmp_path / "web" / "cache.py").write_text("import pkg.web as _facade\n", encoding="utf-8")
    (tmp_path / "top.py").write_text("from pkg import VERSION, web\n", encoding="utf-8")
    found = _from_imports_of_the_own_package(tmp_path, "pkg", min_files=1)
    assert [one.render() for one in found] == ["top.py:1: [own-package] from pkg import VERSION", "web/pages.py:1: [own-package] from pkg.web import SESSION"]
