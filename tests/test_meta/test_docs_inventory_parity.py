"""Documented inventories are computed from the thing they document.

Eleven findings in one documentation audit came from three inventories that had drifted
apart from their source of truth: extras-group descriptions against
``[project.optional-dependencies]``, module-orientation docs against the shipped tree, and
paths/markers named in prose against the tree and the pytest config. The next audit found the
same for what these checks did not look at: the packages of the core, the Python versions that
get a package, modules, test files and extras that are gone, and environment variables that no
text names. All of them are comparisons between two in-repo declarations, so none of them needs
a human to notice.

Rule (b) -- module coverage -- warns rather than blocks: a deliberately-undocumented private
helper is shaped exactly like an oversight, and only the ``_UNDOCUMENTED_BY_DESIGN`` set
below can tell them apart. It reports zero on the current tree, so the warning is live
rather than pre-suppressed.

The ``find_*`` functions take the files they read, so ``scripts/prove_meta_checks.py`` can show
each of them a copy with a planted defect.

Runtime: one TOML parse, the prose files, and the text of every module of src/ -- about two
seconds. No network, no subprocess.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# conftest ignores this module on python 3.8 only; elsewhere a missing install must fail
from py_ci_shared._core import Finding, ParsedFile
from py_ci_shared._core.gate_scan import findings_over

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "src" / "pyutilz"
PYPROJECT = REPO_ROOT / "pyproject.toml"
README = REPO_ROOT / "README.md"
PROSE_FILES = [REPO_ROOT / name for name in ("README.md", "CONTRIBUTING.md", "TESTING.md", "CHANGELOG.md")]
MODULE_DOCS = [REPO_ROOT / "README.md", REPO_ROOT / "docs" / "modules.md", REPO_ROOT / "docs" / "index.md", REPO_ROOT / "CHANGELOG.md"]
# What describes the present state: the changelog also names what is gone.
GUIDES = [REPO_ROOT / name for name in ("README.md", "CONTRIBUTING.md", "TESTING.md")] + sorted((REPO_ROOT / "docs").rglob("*.md"))

# The rows of the README's table of extras: | `[name]` | packages |, and the one for the core.
_EXTRAS_ROW_RE = r"\| `\[([\w-]+)\]` \| (.*?) \|"
_CORE_ROW_RE = r"\| none \| the core: (.*?) \|"
# A package in a row, with the Python versions that get it: spacy (from Python 3.10 on).
_PACKAGE_RE = re.compile(r"([A-Za-z][\w.-]*)(?: \(((?:from|below|Python) [^)]*)\))?")
# The prose sentence stating what the aggregate [all] group resolves to.
_AGGREGATE_RE = r"`\[(all)\]` = `([\w,]+)`"

# python-dateutil is a shared parsing pin carried by five separate groups; naming it in
# every row would bury the members that actually characterise each group.
_NOT_ENUMERATED_IN_PROSE = ("python-dateutil",)

# Groups deliberately absent from the table, each because something else documents
# them: [pandas] and [polars] are the halves of [dataframes], which IS documented and is the
# form contributors are told to install; [all] is documented by the prose sentence right
# below the table, which test_aggregate_extras_group_composition_is_accurate checks instead.
_GROUPS_DOCUMENTED_ELSEWHERE = ("pandas", "polars", "all")

# Modules intentionally absent from the orientation docs. Empty today -- the twelve-module
# backlog the audit found has been closed, so anything appearing here from now on is a
# deliberate decision someone had to write down.
_UNDOCUMENTED_BY_DESIGN: tuple[str, ...] = ()

# How the messages, comments and docstrings of the package name an extra: "pyutilz[web]", extra 'web', the [web] extra, the web extra.
_EXTRA_NAME_RES = tuple(
    re.compile(pattern)
    for pattern in (r"\bpyutilz\[([\w,-]+)\]", r"\bextra ['`]+([\w-]+)['`]", r"['`\[]([\w-]+)['`\]]+ extras?\b", r"\bthe (?!optional\b|whole\b)([a-z][\w-]*) extras?\b")
)

# The project's own functions that read an environment variable, and the variables of others that the package looks at.
_ENV_READERS = ("env_flag", "env_number", "env_int")
_VARIABLES_OF_OTHERS = frozenset({"PATH", "APPDATA", "USERNAME", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_PATH", "POLARS_MAX_THREADS"})


def _requirements(project: Dict[str, Any], extra: Optional[str]) -> Iterator[Requirement]:
    """The packages of one extra with those of the extras it names, or the packages of the core for None."""
    for spec in project["dependencies"] if extra is None else project["optional-dependencies"][extra]:
        requirement = Requirement(spec)
        if canonicalize_name(requirement.name) == canonicalize_name(project["name"]):
            for other in sorted(requirement.extras):
                yield from _requirements(project, other)
        else:
            yield requirement


def _versions_in_words(requirements: List[Requirement], versions: List[str]) -> str:
    """The Python versions that get the package, as the table puts it; nothing when all of them do."""
    on = [version for version in versions if any(r.marker is None or r.marker.evaluate({"python_version": version}) for r in requirements)]
    if on == versions:
        return ""
    if on == versions[:1]:
        return f"Python {on[0]} only"
    if on[-1] == versions[-1]:
        return f"from Python {on[0]} on"
    return f"below Python {versions[versions.index(on[-1]) + 1]}"


def find_package_table_problems(pyproject: Path, readme: Path) -> List[str]:
    """What the table of extras says wrongly about the core, and about the Python versions that get a package."""
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    versions = [found.group(1) for found in (re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", line) for line in project["classifiers"]) if found]
    text = readme.read_text(encoding="utf-8")
    core = re.search(_CORE_ROW_RE, text)
    if core is None:
        return [f"{readme.name}: the table of extras has no row for the core"]
    rows: Dict[Optional[str], str] = {None: core.group(1)}
    rows.update((name, row) for name, row in re.findall(_EXTRAS_ROW_RE, text) if name in extras)
    declared: Dict[Optional[str], Dict[str, List[Requirement]]] = {}
    for extra in (None, *extras):
        declared[extra] = {}
        for requirement in _requirements(project, extra):
            declared[extra].setdefault(re.sub(r"-binary$", "", canonicalize_name(requirement.name)), []).append(requirement)

    problems: List[str] = []
    for extra, row in rows.items():
        place = f"{readme.name}, {'the core' if extra is None else f'[{extra}]'}"
        stated = {canonicalize_name(name): words for name, words in _PACKAGE_RE.findall(row)}
        for name in sorted(set(stated) & set(declared[extra])):
            words = _versions_in_words(declared[extra][name], versions)
            if stated[name] != words:
                problems.append(f"{place}: {name} is installed {words or 'on every Python'}, the table says {stated[name] or 'nothing about versions'}")
        if extra is None:  # test_extras_group_descriptions_match_pyproject looks at the other rows
            elsewhere = {name for packages in declared.values() for name in packages}
            problems += [f"{place}: {name} is missing" for name in sorted(set(declared[None]) - set(stated))]
            problems += [f"{place}: {name} is not among the packages of the core" for name in sorted(set(stated) & elsewhere - set(declared[None]))]
    return problems


# What binds a name in a module: a definition, an assignment, an import (also inside brackets), or an entry of a table of lazy names and aliases.
# A comment is not enough.
_BINDINGS = (
    re.compile(r"(?m)^(?:async def|def|class) (\w+)"),
    re.compile(r"(?m)^(\w+) *[:=]"),
    re.compile(r"(?m)^ +(\w+)(?: as \w+)?,"),
    re.compile(r"(?m)^ *[\"'](\w+)[\"'] *[:,]"),
)
_IMPORT_LINE_RE = re.compile(r"(?m)^ *(?:from \S+ )?import (.*)")


def _bound_names_in(parsed: ParsedFile) -> List[Finding]:
    """The names that one module defines or passes on."""
    names = {name for pattern in _BINDINGS for name in pattern.findall(parsed.source)}
    names.update(name for line in _IMPORT_LINE_RE.findall(parsed.source) for name in re.findall(r"\w+", line))
    return [Finding(parsed.rel, 1, "binds", name) for name in sorted(names)]


def _bound_names(package: Path) -> Dict[str, Set[str]]:
    """``{module, as a path below the package without the ending: the names that it binds}``."""
    modules: Dict[str, Set[str]] = {path.relative_to(package).with_suffix("").as_posix(): set() for path in package.rglob("*.py")}
    for one in findings_over(package, _bound_names_in, min_files=1, allow_unparsed=False, use_git=None):
        modules.setdefault(one.path[: -len(".py")], set()).add(one.message)
    return modules


def _is_there(parts: List[str], modules: Dict[str, Set[str]]) -> bool:
    """Whether the parts of a dotted name lead to one of the modules, or to a name that the last of these modules defines or passes on.

    Not by an import: a folder with nothing but a forgotten ``__pycache__`` in it can be imported.
    """
    place = ""
    while parts and f"{place}{parts[0]}/__init__" in modules:
        place, parts = f"{place}{parts[0]}/", parts[1:]
    module = f"{place}{parts[0]}" if parts else ""
    if module in modules:
        parts = parts[1:]
    if not parts:
        return True
    if module in modules:
        return parts[0] in modules[module]
    return any(parts[0] in names for name, names in modules.items() if name.rpartition("/")[0] == place.rstrip("/"))


def find_phantom_names(texts: Iterable[Path], package: Path, tests: Path) -> List[str]:
    """Test files, and dotted names below ``pyutilz``, that the texts mention and the repository does not have."""
    test_files = {path.name for path in tests.rglob("test_*.py")}
    modules = _bound_names(package)
    problems: List[str] = []
    for path in texts:
        text = path.read_text(encoding="utf-8")
        problems += [f"{path.name}: no test file is called {name}" for name in sorted(set(re.findall(r"\btest_\w+\.py\b", text)) - test_files)]
        dotted = sorted(set(re.findall(r"(?<![\w/.-])pyutilz((?:\.\w+)+)", text)))
        problems += [f"{path.name}: there is no pyutilz{name}" for name in dotted if not _is_there(name[1:].split("."), modules)]
    return problems


def _unknown_extras(text: str, known: Set[str]) -> List[str]:
    return sorted({name for pattern in _EXTRA_NAME_RES for found in pattern.findall(text) for name in found.split(",")} - known)


def find_unknown_extras(files: Iterable[Path], pyproject: Path) -> List[str]:
    """Extras that the files, texts and modules, tell the reader to install, and pyproject.toml does not have."""
    known = set(tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"])
    files = list(files)

    def named_in(parsed: ParsedFile) -> List[Finding]:
        return [Finding(parsed.path.name, 1, "unknown-extra", name) for name in _unknown_extras(parsed.source, known)]

    modules = findings_over([path for path in files if path.suffix == ".py"], named_in, min_files=0, allow_unparsed=False, use_git=None)
    problems = [f"{path.name}: there is no extra {name!r}" for path in files if path.suffix != ".py" for name in _unknown_extras(path.read_text(encoding="utf-8"), known)]
    return problems + [f"{one.path}: there is no extra {one.message!r}" for one in modules]


def find_environment_variable_problems(package: Path, readme: Path) -> List[str]:
    """Variables that the package reads and the README's table lacks, and those in the table that no module names."""
    from py_ci_shared.readme_env_var_parity import find_env_vars_read, find_readme_documented_vars

    files = sorted(package.rglob("*.py"))
    documented = find_readme_documented_vars(readme)
    # In capitals only: the search also returns the words of a loop whose variable has the name of the one in an os.environ.get(name) of that file.
    read = {name for name in find_env_vars_read(files, reader_funcs=_ENV_READERS) if name.isupper()} - _VARIABLES_OF_OTHERS

    def named_in(parsed: ParsedFile) -> List[Finding]:
        code = parsed.source.lower()  # the keys of the providers are fields, in lower case
        return [Finding(parsed.rel, 1, "names", name) for name in sorted(documented) if name.lower() in code]

    named = {one.message for one in findings_over(package, named_in, min_files=1, allow_unparsed=False, use_git=None)}
    problems = [f"{name} is read, and {readme.name} does not document it" for name in sorted(read - documented)]
    return problems + [f"{readme.name} documents {name}, which no module names" for name in sorted(documented - named)]


def find_pages_outside_the_navigation(mkdocs: Path, docs: Path) -> List[str]:
    """Pages of the site that no menu entry leads to; a strict build only mentions them."""
    in_navigation = set(re.findall(r"(?m)^ *- .*?: *(\S+\.md) *$", mkdocs.read_text(encoding="utf-8")))
    return [f"{page} is not in the nav of {mkdocs.name}" for page in sorted(path.relative_to(docs).as_posix() for path in docs.rglob("*.md")) if page not in in_navigation]


def test_extras_group_descriptions_match_pyproject():
    """Every declared extras group is documented, and names exactly its own members."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_extras_documentation_drift

    problems = find_extras_documentation_drift(
        PYPROJECT,
        README,
        _EXTRAS_ROW_RE,
        ignore_packages=_NOT_ENUMERATED_IN_PROSE,
        undocumented_groups=_GROUPS_DOCUMENTED_ELSEWHERE,
    )
    assert_no_inventory_drift(problems, "extras-group documentation drift(s)")


def test_the_table_of_extras_names_the_core_and_the_python_versions():
    """Which packages the core brings, and which Python versions get a package, is what pyproject.toml says."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift

    assert_no_inventory_drift(find_package_table_problems(PYPROJECT, README), "wrong statement(s) in the table of extras")


def test_the_modules_test_files_and_extras_in_the_texts_exist():
    """Nobody is sent to a module or a test that is gone, or told to install an extra that never was."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift

    problems = find_phantom_names(GUIDES, PACKAGE, REPO_ROOT / "tests") + find_unknown_extras([*GUIDES, *sorted(PACKAGE.rglob("*.py"))], PYPROJECT)
    assert_no_inventory_drift(problems, "name(s) of something that does not exist")


def test_every_environment_variable_is_documented():
    """A switch that only the source mentions is one that nobody finds."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift

    assert_no_inventory_drift(find_environment_variable_problems(PACKAGE, README), "environment variable(s) with a gap between code and README")


def test_every_page_of_the_site_is_in_its_navigation():
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift

    assert_no_inventory_drift(find_pages_outside_the_navigation(REPO_ROOT / "mkdocs.yml", REPO_ROOT / "docs"), "page(s) that no menu entry leads to")


def test_aggregate_extras_group_composition_is_accurate():
    """README calls `[all,dev]` the recommended install; what `[all]` pulls in has to be right."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_aggregate_group_drift

    assert_no_inventory_drift(find_aggregate_group_drift(PYPROJECT, README, _AGGREGATE_RE), "aggregate extras-group composition drift(s)")


def test_documented_paths_exist():
    """A backtick-quoted repo path or glob in prose resolves to something real."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_phantom_doc_paths

    problems = find_phantom_doc_paths(PROSE_FILES, REPO_ROOT, search_roots=[REPO_ROOT / "src", REPO_ROOT / "src" / "pyutilz"])
    assert_no_inventory_drift(problems, "documented path(s) that do not exist")


def test_documented_pytest_markers_are_declared():
    """--strict-markers turns a documented-but-undeclared marker into a collection ERROR."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_undeclared_markers

    assert_no_inventory_drift(find_undeclared_markers(PROSE_FILES, PYPROJECT), "documented pytest marker(s) that are not declared")


def test_every_shipped_module_appears_in_some_documentation():  # audit-exempt: nondiscriminating_test -- advisory WARN-only documentation-coverage report; a blocking sibling enforces it
    """WARN-only: a module documented nowhere is a module nobody can find."""
    from py_ci_shared.docs_inventory_parity import find_undocumented_modules

    undocumented = find_undocumented_modules(REPO_ROOT / "src" / "pyutilz", MODULE_DOCS, undocumented_by_design=_UNDOCUMENTED_BY_DESIGN)
    if undocumented:
        import warnings

        warnings.warn(f"{len(undocumented)} shipped module(s) appear in no module-orientation doc:\n  " + "\n  ".join(undocumented), UserWarning, stacklevel=2)


def test_the_checks_find_a_name_a_variable_and_a_page_that_are_wrong(tmp_path):
    package, tests, docs = tmp_path / "pyutilz", tmp_path / "tests", tmp_path / "docs"
    for folder in (package / "web", tests, docs):
        folder.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "web" / "__init__.py").write_text("_LAZY = {\n    'lazy_name': 'pages',\n}\n", encoding="utf-8")
    (package / "web" / "pages.py").write_text("import os\nfrom json import loads as read\n# def gone\ndef get(): ...\nLIMIT = os.environ.get('PYUTILZ_LIMIT')\n", encoding="utf-8")
    (tests / "test_pages.py").write_text("", encoding="utf-8")
    text = tmp_path / "GUIDE.md"
    text.write_text(
        "pyutilz.web pyutilz.web.pages pyutilz.web.pages.get pyutilz.web.pages.read pyutilz.web.get pyutilz.web.lazy_name test_pages.py\n"
        "pyutilz.db pyutilz.web.pages.gone pyutilz.web.gone test_gone.py\n",
        encoding="utf-8",
    )
    assert find_phantom_names([text], package, tests) == [  # audit-exempt: source_text_assertion -- the artefact under test is a text: the function lists what a planted page says wrongly
        "GUIDE.md: no test file is called test_gone.py",
        "GUIDE.md: there is no pyutilz.db",
        "GUIDE.md: there is no pyutilz.web.gone",
        "GUIDE.md: there is no pyutilz.web.pages.gone",
    ]

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[project]\noptional-dependencies = {web = []}\n", encoding="utf-8")
    text.write_text("pip install pyutilz[web,dash]\n", encoding="utf-8")
    (package / "web" / "pages.py").write_text("raise ImportError('install pyutilz[imaging]')\n", encoding="utf-8")
    assert find_unknown_extras([text, package / "web" / "pages.py"], pyproject) == ["GUIDE.md: there is no extra 'dash'", "pages.py: there is no extra 'imaging'"]

    for page in ("index.md", "lost.md"):
        (docs / page).write_text("", encoding="utf-8")
    (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n", encoding="utf-8")
    assert find_pages_outside_the_navigation(tmp_path / "mkdocs.yml", docs) == ["lost.md is not in the nav of mkdocs.yml"]  # audit-exempt: source_text_assertion -- the artefact under test is a text: the function lists what a planted page says wrongly
