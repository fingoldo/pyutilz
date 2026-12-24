"""What a module binds at its top level, who rebinds it later, and how another module gets hold of the same thing."""

from __future__ import annotations

import ast
import builtins
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

from pyutilz.dev._name_flow import (
    CAPTURE,
    FUNCTIONS,
    LOAD,
    MENTION,
    REBIND,
    STORE,
    UNBIND,
    Flow,
    Reach,
    called_name,
    first_line,
    has_lazy_annotations,
    is_type_checking,
    own_level,
    swallows_by_name,
)

AnyImport = Union[ast.Import, ast.ImportFrom]

BUILTINS = frozenset(dir(builtins))
#: Every module has these for itself, so code that reads one of them means the module where it stands.
OWN_NAMES = frozenset(("__name__", "__file__", "__spec__", "__package__", "__path__", "__loader__", "__doc__", "__cached__"))

_CONTEXT_MANAGERS = frozenset(("contextmanager", "asynccontextmanager"))


#: Called without a namespace these look at the variables of the function that calls them.
SEES_VARIABLES = frozenset(("locals", "vars", "dir", "eval", "exec"))


def call_problem(node: ast.Call, own: bool, *, deeper: bool = False) -> str:
    """Why a call would do something else at another place, empty when it would not. ``own``: the moved code makes the call itself, no function defined in it;
    ``deeper``: the code gets one more function around it, so whoever counts callers finds another one."""
    name = called_name(node.func)
    plain = isinstance(node.func, ast.Name)
    given = len(node.args) + len(node.keywords)
    if plain and own and name in ("locals", "vars", "dir") and not given:
        return f"{name}() at line {node.lineno} means the variables where it stands"
    if plain and (name == "globals" or (name in ("eval", "exec") and given < 2)):
        return f"{name}() at line {node.lineno} works on the names of the module that it stands in"
    if deeper and (name in ("currentframe", "_getframe") or (own and any(k.arg == "stacklevel" for k in node.keywords))):
        return f"{name}() at line {node.lineno} counts the functions that called it"
    return ""


class Unit(NamedTuple):
    """One top-level statement of a module and what it does to the names of the module."""

    node: ast.stmt
    first: int
    last: int
    binds: FrozenSet[str]
    now: FrozenSet[str]  # read while the module is loaded
    later: FrozenSet[str]  # read when a function of the statement runs
    mentions: FrozenSet[str]  # in annotations that nothing evaluates
    rebinds: FrozenSet[str]  # bound when a function of the statement runs, through ``global``

    @property
    def reads(self) -> FrozenSet[str]:
        """The names that have to be there for the statement and its functions to run."""
        return self.now | self.later

    @property
    def touches(self) -> FrozenSet[str]:
        """Every name of the module that the statement has to do with."""
        return self.binds | self.now | self.later | self.mentions | self.rebinds


def units_of(tree: ast.Module) -> List[Unit]:
    """The top-level statements of a module in their order."""
    lazy = has_lazy_annotations(tree)
    out: List[Unit] = []
    for node in tree.body:
        used = _looked_up(node)
        by_kind: Dict[str, Set[str]] = {kind: set() for kind in (STORE, UNBIND, LOAD, CAPTURE, MENTION, REBIND)}
        for ev in Flow("module", [node], lazy_annotations=lazy).events():
            by_kind[ev.kind].add(ev.name)
        binds = frozenset(by_kind[STORE] | by_kind[UNBIND])
        now = frozenset(by_kind[LOAD])
        later = frozenset(by_kind[CAPTURE] | (by_kind[MENTION] & used))
        mentions = frozenset(by_kind[MENTION]) - later - now
        out.append(Unit(node, first_line(node), int(node.end_lineno or node.lineno), binds, now, later, mentions, frozenset(by_kind[REBIND])))
    return out


def _looked_up(node: ast.stmt) -> Set[str]:
    """The names in annotations that something looks up while the program runs although they are not evaluated: those of the fields of a class (dataclasses,
    pydantic) and those of a decorated function (web frameworks, command lines, type checks at run time)."""
    found: List[ast.AST] = []
    for part in ast.walk(node):
        if isinstance(part, ast.ClassDef):
            found += [st.annotation for st in part.body if isinstance(st, ast.AnnAssign)]
        elif isinstance(part, FUNCTIONS) and part.decorator_list:
            found += [arg.annotation for arg in ast.walk(part.args) if isinstance(arg, ast.arg) and arg.annotation is not None]
            found += [part.returns] if part.returns is not None else []
    return {ev.name for expr in found for ev in Flow("module", [_as_annotation(expr)]).events()}


def _as_annotation(expr: Any) -> ast.stmt:
    """A statement that has ``expr`` as an annotation, so that the names in its quoted parts are found as well; it binds nothing."""
    target = ast.copy_location(ast.Name(id="_", ctx=ast.Store()), expr)
    return ast.copy_location(ast.AnnAssign(target=target, annotation=expr, value=None, simple=1), expr)


class ModuleNames:
    """The names of a module as they are once it is loaded.

    Args:
        tree: the parsed module.
    """

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.lazy_annotations = has_lazy_annotations(tree)
        self.flow = Flow("module", tree.body, lazy_annotations=self.lazy_annotations)
        reach = Reach(self.flow)
        end = reach.before[self.flow.end]
        stored = {ev.name for ev in self.flow.events() if ev.kind == STORE}
        self.always: Set[str] = set(reach.names(end.always)) if end is not None else stored
        self.sometimes: Set[str] = set(reach.names(end.ever)) - self.always if end is not None else set()
        self.for_typing: Set[str] = {
            ev.name
            for node in own_level(tree.body)
            if isinstance(node, ast.If) and is_type_checking(node.test)
            for ev in Flow("module", node.body).events()
            if ev.kind == STORE
        } - self.always - self.sometimes
        self.rebound: Set[str] = {name for name, kind in zip(self.flow.names, self.flow.kinds) if kind == REBIND}
        self.reads: Set[str] = {name for name, kind in zip(self.flow.names, self.flow.kinds) if kind in (LOAD, CAPTURE)}
        imported = {id(alias): (node, alias) for node in own_level(tree.body) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
        self._bindings: Dict[str, List[Optional[Tuple[AnyImport, ast.alias]]]] = {}
        for ev in self.flow.events():
            if ev.kind in (STORE, UNBIND, REBIND):
                self._bindings.setdefault(ev.name, []).append(imported.get(id(ev.ref)) if ev.kind == STORE else None)
        self.stars = self.flow.stars
        self.makes_names = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("globals", "exec") for n in ast.walk(tree))
        self._swallowing = set(_swallowing(tree))

    def binds(self, name: str) -> bool:
        """Whether some statement of the module binds ``name`` at the top level, or some function through ``global``."""
        return name in self._bindings

    def defines(self, name: str) -> bool:
        """Whether something else than an import binds ``name``."""
        return None in self._bindings.get(name, [])

    def origin(self, name: str, package: Sequence[str]) -> Optional[str]:
        """The statement that imports ``name`` as this module of ``package`` does, with absolute names; None when anything but one import binds it."""
        texts = {import_text(*found, package) if found is not None else None for found in self._bindings.get(name, [])}
        return texts.pop() if len(texts) == 1 else None

    def swallows(self, expr: ast.expr) -> bool:
        """Whether a context manager can end an exception: a known one, or one of this module whose code says so."""
        return swallows_by_name(expr) or called_name(expr.func if isinstance(expr, ast.Call) else expr) in self._swallowing  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended


def _swallowing(tree: ast.Module) -> Iterator[str]:
    """The context managers of the module that can end an exception: ``__exit__`` returns something, or the ``yield`` stands in a ``try`` with handlers."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, FUNCTIONS) and method.name in ("__exit__", "__aexit__"):
                    returned = [r.value for r in own_level(method.body) if isinstance(r, ast.Return) and r.value is not None]
                    if any(not (isinstance(v, ast.Constant) and not v.value) for v in returned):
                        yield node.name
        elif isinstance(node, FUNCTIONS) and any(called_name(d) in _CONTEXT_MANAGERS for d in node.decorator_list):
            tries = [t for t in own_level(node.body) if isinstance(t, ast.Try) and t.handlers]
            if any(isinstance(n, ast.Yield) for t in tries for n in own_level(t.body)):
                yield node.name


# ---- imports


def package_of(module: str, *, is_package: bool = False) -> List[str]:
    """The package that relative imports of ``module`` start from, as a list of names: for the ``__init__.py`` of a package the package itself."""
    parts = module.split(".")
    if parts[-1] == "__init__":
        return parts[:-1]
    return parts if is_package else parts[:-1]


def module_name(module: str) -> str:
    """The name under which a module is imported: ``pkg`` and not ``pkg.__init__``, which would run the package a second time."""
    return module[: -len(".__init__")] if module.endswith(".__init__") else module


def absolute_module(level: int, name: str, package: Sequence[str]) -> str:
    """The absolute name of the module in ``from ..name import x``, written with ``level`` dots in a module of ``package``."""
    if not level:
        return name
    if level > len(package):
        raise ValueError(f"the relative import of {'.' * level}{name} goes beyond the top-level package {'.'.join(package) or '(none)'}")
    return ".".join([*package[: len(package) - level + 1], *([name] if name else [])])


def import_text(node: AnyImport, alias: ast.alias, package: Optional[Sequence[str]] = None) -> str:
    """The statement that imports this one name; with ``package`` a relative import is written as an absolute one."""
    tail = f" as {alias.asname}" if alias.asname else ""
    if isinstance(node, ast.Import):
        return f"import {alias.name}{tail}"
    name = node.module if node.module is not None else ""
    base = "." * node.level + name if package is None else absolute_module(node.level, name, package)
    return f"from {base} import {alias.name}{tail}"


def in_package(path: Path) -> Tuple[str, ...]:
    """The names of the packages around the file at ``path``, from the top-level one inwards; empty when its folder has no ``__init__.py``."""
    names: List[str] = []
    folder = path.resolve().parent
    while (folder / "__init__.py").exists() and folder.parent != folder:
        names.insert(0, folder.name)
        folder = folder.parent
    return tuple(names)
