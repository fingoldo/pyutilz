"""Meta-test: a test must STATE the optional dependency it needs, never assume it is installed.

Three CI rounds in a row went red for the same reason -- a test added by an audit wave exercised a
module behind an optional extra and passed on the dev box only because that extra happened to be
installed there (flask via ``pyutilz.dev.dashlib``, spacy via ``AdvancedTokenizer``). The individual
tests are fixed; this file exists so the fourth round cannot happen the same way.

Everything is derived, never hand-listed:

* ``_OPTIONAL_DEP_GROUPS`` / ``_LEAF_MODULE_OWN_GROUP`` come from ``test_optional_deps_isolation``,
  which already enumerates every extras group and the leaf modules it gates (and is itself pinned
  against ``pyproject.toml`` by ``test_every_declared_extra_has_a_masking_scenario``).
* Which of those groups CI actually installs is read out of ``.github/workflows/ci.yml``'s
  ``pip install -e ".[...]"`` line, so changing that line automatically changes what this file
  demands. Groups CI does NOT install are the ones a test may not assume.
* Requirements carrying an environment marker inside an INSTALLED group (``spacy ;
  python_version >= '3.10'``) are treated the same way: present on some legs, absent on others.
* The "X requires Y" ImportError messages raised by pyutilz's own lazy-dependency classes are
  scanned out of ``src/`` to map a class name to the package constructing it needs.

What this CANNOT catch is written out in ``test_gate_integrity``-style prose at the bottom of this
docstring, because a meta-test that overstates its reach is worse than none:

* It is static. A test that reaches an optional dependency INDIRECTLY -- through reflection, a
  fixture, a parametrised sweep over subpackages, ``hasattr`` on a lazy ``__getattr__`` -- imports
  nothing this scanner can see. That is exactly how the flask failure happened, and only running
  the suite with the dep masked would have caught it.
* It checks that a precondition is STATED, not that it is COMPLETE: a test that says
  ``importorskip("nltk")`` while also needing spacy satisfies the group-level rule. The
  class-requires check below closes that specific hole for classes whose own error message names
  the package, and nothing else.
* It only polices groups CI is currently known not to install. A dep that CI installs today is
  assumed available; the derivation means the demand appears the moment CI stops installing it.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of
from py_ci_shared._core.gate_scan import findings_over

from tests.test_meta.test_optional_deps_isolation import (
    _LEAF_MODULE_OWN_GROUP,
    _OPTIONAL_DEP_GROUPS,
    _declared_extras,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TESTS_DIR = _REPO_ROOT / "tests"
_SRC_DIR = _REPO_ROOT / "src" / "pyutilz"
_CI_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yml"

_CI_INSTALL_RE = re.compile(r"""pip install (?:--system )?-e ["']?\.\[([^\]]+)\]""")
# ``raise ImportError("AdvancedTokenizer requires spacy, which ...")`` -- the idiom pyutilz uses for
# a class whose dependency is imported lazily. The package name is the first word after "requires"; before it stands
# who requires it, and ``AdvancedTokenizer.tokenize`` is not needed to construct the class.
_REQUIRES_RE = re.compile(r"(?:(\S+)\s+)?\brequires\s+([A-Za-z_][A-Za-z0-9_.]*)")


def _ci_installed_extras() -> set:
    """Extras groups CI's install step passes to pip, read straight out of the workflow."""
    if not _CI_WORKFLOW.is_file():
        return set()
    m = _CI_INSTALL_RE.search(_CI_WORKFLOW.read_text(encoding="utf-8"))
    if not m:
        return set()
    return {part.strip() for part in m.group(1).split(",") if part.strip()}


def _marker_gated_roots() -> set:
    """Import roots of requirements that carry an environment marker inside an INSTALLED extra.

    ``spacy ; python_version >= '3.10'`` is installed on most legs and absent on 3.8/3.9, which is
    indistinguishable from "not installed at all" from a test's point of view. A package that an installed
    extra asks for without a marker as well (polars, which ``polars-ds`` wants in a later version) is on every leg.
    """
    try:
        import tomllib  # Python >= 3.11
    except ModuleNotFoundError:  # pragma: no cover - exercised only on the 3.8-3.10 CI legs
        import tomli as tomllib  # type: ignore[no-redef]

    pyproject = _REPO_ROOT / "pyproject.toml"
    if not pyproject.is_file():
        return set()
    with pyproject.open("rb") as f:
        data = tomllib.load(f)
    known_roots = {dep for deps in _OPTIONAL_DEP_GROUPS.values() for dep in deps}
    installed = _ci_installed_extras()
    marked, unmarked = set(), set()
    for group, requirements in data.get("project", {}).get("optional-dependencies", {}).items():
        if group not in installed:
            continue  # an absent group is already covered wholesale below
        for requirement in requirements:
            name = re.split(r"[;<>=!\[ ]", requirement.strip(), maxsplit=1)[0].lower()
            for root in known_roots:
                if root.lower().replace(".", "").replace("_", "") == name.replace("-", "").replace("_", ""):
                    (marked if ";" in requirement else unmarked).add(root)
    return marked - unmarked


def _gated_third_party_roots() -> set:
    """Top-level package names a test may NOT assume: every dep of an extras group CI does not
    install, plus marker-gated deps of the groups it does."""
    installed = _ci_installed_extras()
    roots = set()
    also_installed = set()
    for group, deps in _OPTIONAL_DEP_GROUPS.items():
        (also_installed if group in installed else roots).update(deps)
    # A dep listed by BOTH an absent and an installed group (pydantic: [dash] and [llm]) still
    # arrives with the install line, so demanding a precondition for it would be a false positive.
    roots -= also_installed
    roots.update(_marker_gated_roots())
    return roots


_PROBE_SCRIPT = """
import sys, importlib, importlib.abc, importlib.machinery
_BLOCKED = {blocked!r}


class _L(importlib.abc.Loader):
    def __init__(self, fullname):
        self.fullname = fullname

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise ImportError("(masked) " + self.fullname, name=self.fullname)


class _F(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        for b in _BLOCKED:
            if fullname == b or fullname.startswith(b + "."):
                return importlib.machinery.ModuleSpec(fullname, _L(fullname), is_package=True)
        return None


sys.meta_path.insert(0, _F())
for name in {modules!r}:
    try:
        importlib.import_module(name)
    except ImportError:
        print(name)
    except Exception:
        pass
"""


@lru_cache(maxsize=None)
def _leaf_modules_needing_a_precondition() -> frozenset:
    """Leaf modules that genuinely FAIL to import once their CI-absent group is masked.

    Membership in ``_LEAF_MODULE_OWN_GROUP`` alone is not enough to demand a precondition: several
    of those modules soft-import their group (try/except with a fallback) and import perfectly well
    without it -- ``pyutilz.web.web`` is the standing example, and CI proves it by running
    ``tests/test_web.py`` green with no ``web`` extra installed. Asking those tests for an
    importorskip would be a false positive that teaches people to add noise. So the set is measured,
    in one masked subprocess per group, rather than assumed.
    """
    installed = _ci_installed_extras()
    by_group: dict = {}
    for module, group in _LEAF_MODULE_OWN_GROUP.items():
        if group not in installed:
            by_group.setdefault(group, []).append(module)
    failing = set()
    for group, modules in sorted(by_group.items()):
        script = _PROBE_SCRIPT.format(blocked=_OPTIONAL_DEP_GROUPS[group], modules=sorted(modules))
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False)  # nosec B603 - fixed argv, our own interpreter
        failing.update(line.strip() for line in proc.stdout.splitlines() if line.strip() in modules)
    return frozenset(failing)


def _gated_pyutilz_modules() -> dict:
    """``{pyutilz module path: its extras group}`` for leaf modules that both belong to a group CI
    does not install AND actually stop importing when that group is absent."""
    installed = _ci_installed_extras()
    needs = _leaf_modules_needing_a_precondition()
    return {module: group for module, group in _LEAF_MODULE_OWN_GROUP.items() if group not in installed and module in needs}


def _required_packages_in(parsed: ParsedFile) -> list[Finding]:
    """The classes of one file (as the rule) with a package (as the message) that they say they require."""
    found = []
    for cls in nodes_of(parsed.tree, ast.ClassDef):
        for node in nodes_of(cls, ast.Raise):
            if not isinstance(node.exc, ast.Call):
                continue
            exc_name = getattr(node.exc.func, "id", None) or getattr(node.exc.func, "attr", None)
            if exc_name not in ("ImportError", "ModuleNotFoundError"):
                continue
            for arg in node.exc.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    m = _REQUIRES_RE.search(arg.value)
                    if m and "." not in (m.group(1) or ""):
                        found.append(Finding(parsed.rel, node.lineno, cls.name, m.group(2)))
    return found


@lru_cache(maxsize=2)
def _class_required_packages(root: Path = _SRC_DIR, min_files: int = 150) -> dict:
    """``{ClassName: packages}`` scanned out of ``src/`` for pyutilz's own lazy-dependency classes.

    Picks up ``raise ImportError("AdvancedTokenizer requires spacy, ...")`` and keys it by the class
    the raise sits in, so a test that constructs that class can be required to say so. This is the
    one check that catches an INCOMPLETE precondition rather than a missing one.
    """
    gated = _gated_third_party_roots() | {dep for deps in _OPTIONAL_DEP_GROUPS.values() for dep in deps}
    found = findings_over(root, _required_packages_in, min_files=min_files, allow_unparsed=False, use_git=None)
    required: dict = {}
    for one in found:
        if one.message in gated:
            required.setdefault(one.rule, set()).add(one.message)
    return required


def _stated_preconditions(tree: ast.AST, source: str) -> set:
    """Package names the file states a precondition for: any ``importorskip("x")`` argument, plus
    any name appearing inside a ``skipif`` mark expression."""
    stated = set()
    for node in nodes_of(tree, ast.Call):
        func = node.func
        name = getattr(func, "attr", None) or getattr(func, "id", None)
        if name == "importorskip" and node.args and isinstance(node.args[0], ast.Constant):
            value = node.args[0].value
            if isinstance(value, str):
                stated.add(value)
                stated.add(value.split(".")[0])
    for match in re.finditer(r"skipif\((.*?)\)", source, re.DOTALL):
        stated.update(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", match.group(1)))
    return stated


def _guarded_import_lines(tree: ast.AST) -> set:
    """Line numbers of import statements sitting inside a ``try:`` block -- the other legitimate way
    to state that a dependency may be absent."""
    return {child.lineno for node in nodes_of(tree, ast.Try) for child in nodes_of(node, ast.Import, ast.ImportFrom)}


def _imported_roots(tree: ast.AST) -> list:
    """``(dotted_name, lineno)`` for every import in the file, at any nesting depth."""
    found = []
    for node in nodes_of(tree, ast.Import, ast.ImportFrom):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, node.lineno))
        elif node.level == 0 and node.module:
            found.append((node.module, node.lineno))
    return found


def _violations(root: Path, class_requires: dict, min_files: int) -> list:
    """What the test files below *root* use without saying that it may be absent. *class_requires* is what :func:`_class_required_packages` gives."""
    gated_roots = _gated_third_party_roots()
    gated_modules = _gated_pyutilz_modules()

    # A file can only produce a finding if its text names a gated root, a gated module path or a
    # lazy-dependency class, so the others are passed over.
    tokens = {m for m in gated_modules} | {r for r in gated_roots} | set(class_requires)
    prefilter = re.compile("|".join(re.escape(t) for t in sorted(tokens))) if tokens else None

    def violations_in(parsed: ParsedFile) -> list:
        source, tree, problems = parsed.source, parsed.tree, []
        if not parsed.path.name.startswith("test_") or (prefilter is not None and not prefilter.search(source)):
            return []
        rel = f"tests/{parsed.rel}"
        stated = _stated_preconditions(tree, source)
        guarded_lines = _guarded_import_lines(tree)

        for dotted, lineno in _imported_roots(tree):
            if lineno in guarded_lines:
                continue
            root = dotted.split(".")[0]
            if dotted in gated_modules or any(dotted.startswith(m + ".") for m in gated_modules):
                group = gated_modules.get(dotted) or next(g for m, g in gated_modules.items() if dotted.startswith(m + "."))
                if not stated & set(_OPTIONAL_DEP_GROUPS[group]):
                    problems.append(
                        f"{rel}:{lineno} imports {dotted}, gated on the '{group}' extra that CI does not install, "
                        f"with no pytest.importorskip for any of {sorted(_OPTIONAL_DEP_GROUPS[group])}"
                    )
            elif dotted in gated_roots or root in gated_roots:
                # A sibling of the same extras group counts: the group installs as a unit, so
                # ``importorskip("dash_bootstrap_components")`` already establishes that ``dash``
                # is there. Only a file that names NOTHING from the group is unguarded.
                siblings = {d for g, deps in _OPTIONAL_DEP_GROUPS.items() if (root in deps or dotted in deps) for d in deps}
                if not (({dotted, root} | siblings) & stated):
                    problems.append(f"{rel}:{lineno} imports optional dependency {dotted} with no pytest.importorskip('{root}')")

        for cls_name, packages in class_requires.items():
            if not re.search(rf"\b{re.escape(cls_name)}\s*\(", source):
                continue
            problems += [
                f"{rel} constructs {cls_name}, which raises ImportError('... requires {package} ...') when "
                f"{package} is absent, with no pytest.importorskip('{package}')"
                for package in sorted(packages)
                if not {package, package.split(".")[0]} & stated
            ]
        return [Finding(parsed.rel, 1, "unstated-dependency", text) for text in problems]

    return sorted(one.message for one in findings_over(root, violations_in, min_files=min_files, allow_unparsed=False, use_git=None))


def test_ci_install_line_is_parseable():
    """The whole file derives from this line; a silent parse failure would make every check vacuous."""
    if not _CI_WORKFLOW.is_file():
        pytest.skip("no .github/workflows/ci.yml (running against an installed package)")
    installed = _ci_installed_extras()
    assert installed, 'could not read the extras from ci.yml\'s `pip install -e ".[...]"` step'
    declared = set(_declared_extras())
    if declared:
        unknown = installed - declared
        assert not unknown, f"ci.yml installs extras that pyproject.toml does not declare: {sorted(unknown)}"
    assert set(_OPTIONAL_DEP_GROUPS) - installed, (
        "no extras group is left uninstalled by CI, so this file's checks would be vacuous -- if CI "
        "genuinely installs everything now, delete this file rather than let it pass silently"
    )


def test_no_test_states_a_missing_optional_dep_precondition():
    """Every test file that imports an optional-dep-gated module must say so with importorskip.

    See this module's docstring for the (real) limits: this is a static scan, so an indirect reach
    -- reflection, a fixture, a parametrised sweep -- is invisible to it.
    """
    problems = _violations(_TESTS_DIR, _class_required_packages(), min_files=250)
    assert not problems, "test(s) reach an optional dependency CI may not have, without stating it:\n  " + "\n  ".join(problems)


def test_the_scanner_flags_a_planted_violation(tmp_path):
    """Negative control: the scan above is only worth its runtime if it actually fires."""
    gated = sorted(_gated_third_party_roots())
    if not gated:
        pytest.skip("no CI-absent optional dependency to plant an import of")
    (tmp_path / "test_planted.py").write_text(f"import {gated[0]}\n\n\ndef test_x():\n    assert True\n", encoding="utf-8")
    (tmp_path / "test_stated.py").write_text(f"import pytest\n\npytest.importorskip({gated[0]!r})\nimport {gated[0]}\n", encoding="utf-8")
    problems = _violations(tmp_path, {}, min_files=1)
    assert len(problems) == 1 and problems[0].startswith("tests/test_planted.py:1 ") and gated[0] in problems[0], problems


def test_the_scan_reads_the_package_that_a_class_requires(tmp_path):
    package, other = sorted({dep for deps in _OPTIONAL_DEP_GROUPS.values() for dep in deps})[:2]
    (tmp_path / "lazy.py").write_text(
        f"class Tokenizer:\n    def __init__(self):\n        raise ImportError('Tokenizer requires {package}, which is missing')\n"
        f"    def run(self):\n        raise ImportError('Tokenizer.run requires {other}')\n\n"
        "class Other:\n    def run(self):\n        raise ImportError('Other requires nothing_known')\n",
        encoding="utf-8",
    )
    assert _class_required_packages(tmp_path, min_files=1) == {"Tokenizer": {package}}


def test_the_scanner_flags_a_class_whose_package_is_not_stated(tmp_path):
    (tmp_path / "test_builds.py").write_text("import pytest\n\npytest.importorskip('one')\nTokenizer()\n", encoding="utf-8")
    problems = _violations(tmp_path, {"Tokenizer": {"one", "two"}}, min_files=1)
    assert [problem.split(", which")[0] for problem in problems] == ["tests/test_builds.py constructs Tokenizer"] and "requires two" in problems[0]
