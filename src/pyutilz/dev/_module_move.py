"""Take top-level statements out of a module into a new sibling, so that both modules together do what the old one did.

The engine of :func:`pyutilz.dev.freevar_analysis.split_out_module`, which moves a run of definitions, and of
:func:`pyutilz.dev.carve_by_name.carve_by_name`, which picks functions by name and pulls along what they need. Both only choose the statements; what may move,
what the new module has to import and what the old one gives back is decided here:

* A name that the moved code reads must be moved too, or be imported by the new module the way the old one imports it. An import guard (``try: import x`` with
  a fallback) and the logger of a module can stand in both modules; everything else exists once.
* A name that some function binds through ``global`` can live in one module only, with everybody who reads or binds it, and the old module does not offer it
  any more: a copy of its value would not follow.
* A name that is bound more than once (overloads, a second version) moves with all its definitions or not at all.
* The new module runs where the first moved statement stood, so nothing that acts while the module is loaded may be moved in front of something else that acts.
* What means the module itself does not move: ``__all__``, ``__getattr__``, ``__name__`` except for the logger, ``globals()``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable, Iterator, List, NamedTuple, Sequence, Set, Tuple

from pyutilz.dev._module_names import BUILTINS, OWN_NAMES, ModuleNames, Unit, call_problem, in_package, units_of
from pyutilz.dev._name_flow import FUNCTIONS, bound_by_import, called_name, is_type_checking, own_level
from pyutilz.dev._source_file import FIRST_LINES, SourceFile, must_compile, write_two

_LINE_LIMIT = 100
#: Calls that do nothing but make an object, so it does not matter whether they run a little earlier.
_HARMLESS = frozenset(
    (
        "ContextVar Counter Decimal Fraction Lock NewType Path RLock TypeVar abstractmethod cache cached_property classmethod compile dataclass defaultdict"
        " deque dict field float frozenset getLogger int len list lru_cache max min namedtuple object overload property range set sorted staticmethod str"
        " timedelta total_ordering tuple wraps"
    ).split()
)


class Moved(NamedTuple):
    """What a move did or would do: the names bound by the moved statements in their order, and the text of both modules."""

    names: List[str]
    target_text: str
    source_text: str


# ---- kinds of statements


def _is_future(node: ast.stmt) -> bool:
    """Whether the statement is ``from __future__ import ...``."""
    return isinstance(node, ast.ImportFrom) and node.module == "__future__"


def _suites(node: ast.stmt) -> List[ast.stmt]:
    """The statements in all bodies of an ``if`` or ``try``."""
    out: List[ast.stmt] = []
    for part in [node, *getattr(node, "handlers", [])]:
        for fld in ("body", "orelse", "finalbody"):
            out += getattr(part, fld, [])
    return out


def _only_imports(node: ast.stmt) -> bool:
    """Whether a statement does nothing but import, perhaps under a condition or with a constant as the fallback for what is not installed."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return not _is_future(node)
    if not isinstance(node, (ast.If, ast.Try)):
        return False
    inner = _suites(node)
    plain = [st for st in inner if not isinstance(st, ast.Pass) and not _sets_constant(st)]
    return bool(plain) and all(_only_imports(st) for st in plain)


def _sets_constant(node: ast.stmt) -> bool:
    """``x = None`` or ``x = other``."""
    return isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets) and isinstance(node.value, (ast.Constant, ast.Name))


def _makes_logger(node: ast.stmt) -> bool:
    """``logger = logging.getLogger(__name__)``: every module has one of its own."""
    value = node.value if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) else None
    return isinstance(value, ast.Call) and called_name(value.func) == "getLogger" and [getattr(a, "id", "") for a in value.args] == ["__name__"]


def _runs_twice(unit: Unit, module: ModuleNames) -> bool:
    """Whether the statement may stand in both modules."""
    return (_only_imports(unit.node) or _makes_logger(unit.node)) and not unit.binds & module.rebound  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended


def _is_quiet(node: ast.AST, module: ModuleNames) -> bool:
    """Whether running a statement does nothing but bind names, so that it can as well run earlier or later."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if not isinstance(node, (*FUNCTIONS, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Expr, ast.Pass)):
        return False
    if isinstance(node, ast.ClassDef):
        if any(called_name(base) not in BUILTINS | {"NamedTuple", "TypedDict", "Protocol", "Generic", "ABC", "Enum"} for base in node.bases) or node.keywords:
            return False  # the base class may keep a list of its subclasses
        if not all(_is_quiet(st, module) for st in node.body):
            return False
    for part in own_level([node]):
        if isinstance(part, ast.Call) and (called_name(part.func) not in _HARMLESS or module.defines(called_name(part.func))):
            return False
        if isinstance(part, (ast.Attribute, ast.Subscript)) and isinstance(part.ctx, ast.Store):
            return False
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)) and part in node.decorator_list and called_name(getattr(part, "func", part)) not in _HARMLESS:
            return False
    return True


def _of_package(node: ast.stmt, package: Sequence[str]) -> bool:
    """Whether a statement imports, while the program runs, a module of the package that the source belongs to."""
    if isinstance(node, ast.If) and is_type_checking(node.test):
        return False
    for part in own_level([node]):
        if isinstance(part, ast.ImportFrom) and (part.level or (package and (part.module or "").split(".")[0] == package[0])):
            return True
        if isinstance(part, ast.Import) and package and any(alias.name.split(".")[0] == package[0] for alias in part.names):
            return True
    return False


def _place_problems(unit: Unit) -> Iterator[str]:
    """What a statement holds that means the module where it stands."""
    special = sorted(name for name in unit.binds | unit.rebinds if name.startswith("__") and name.endswith("__"))
    if special:
        yield f"line {unit.first} binds {', '.join(special)}, which means the module itself"
    own = {id(n) for n in own_level([unit.node])}
    fitting = set(_fitting_uses(unit.node))
    for node in ast.walk(unit.node):
        text = call_problem(node, id(node) in own) if isinstance(node, ast.Call) else ""
        if isinstance(node, ast.Name) and node.id in (unit.reads & OWN_NAMES) - {"__package__"} and id(node) not in fitting:
            text = f"line {node.lineno} reads {node.id}, which is another one in the new module"
        if text:
            yield text


def _fitting_uses(node: ast.AST) -> Iterator[int]:
    """The ids of the names ``__name__`` and ``__file__`` whose use fits the new module as well: for a logger, and to find the folder, which stays the same."""
    for part in ast.walk(node):
        arg = part.args[0] if isinstance(part, ast.Call) and len(part.args) == 1 else None
        if isinstance(arg, ast.Name) and isinstance(part, ast.Call):
            name = called_name(part.func)
            if (arg.id, name) in (("__name__", "getLogger"), ("__file__", "dirname")):
                yield id(arg)
        inner = part.value if isinstance(part, ast.Attribute) and part.attr in ("parent", "parents") else None
        while isinstance(inner, (ast.Call, ast.Attribute)):  # Path(__file__).resolve().parent
            if isinstance(inner, ast.Call) and called_name(inner.func) == "Path" and len(inner.args) == 1:
                yield id(inner.args[0])
            inner = inner.func if isinstance(inner, ast.Call) else inner.value


# ---- the move


def _listed(names: Iterable[str]) -> str:
    """The first names of a sorted list, for a message."""
    every = sorted(names)
    return ", ".join(every[:8]) + (f" and {len(every) - 8} more" if len(every) > 8 else "")


class ModuleMove:
    """A module out of which statements are moved into a new file beside it.

    Args:
        source: the module.
        target: the file to make. Raises FileExistsError when it is there already, ValueError when it is not in the folder of ``source``.
    """

    def __init__(self, source: Path, target: Path) -> None:
        if target.exists():
            raise FileExistsError(f"{target} already exists; refusing to overwrite it")
        if source.resolve().parent != target.resolve().parent:
            raise ValueError(f"{target} must be a sibling of {source}: the modules import from each other with one dot")
        self.source, self.target = source, target
        self.file = SourceFile.read(source)
        self.lines = self.file.text.split("\n")
        self.tree = ast.parse(self.file.text, filename=str(source))
        self.module = ModuleNames(self.tree)
        self.units = units_of(self.tree)
        self.portable = self._portable()
        self.package = in_package(source)
        self.back_module = "." if source.name == "__init__.py" else f".{source.stem}"

    def _portable(self) -> Set[int]:
        """The statements that may stand in both modules, and that read nothing which exists in one of them only."""
        out = {i for i, unit in enumerate(self.units) if _runs_twice(unit, self.module)}
        while True:
            single = {name for i, unit in enumerate(self.units) if i not in out for name in unit.binds}
            tied = {i for i in out if self.units[i].reads & single}
            if not tied:
                return out
            out -= tied

    def _refuse(self, reason: str) -> ValueError:
        """The error for a move that cannot be made."""
        return ValueError(f"refusing to split {self.source}: {reason}")

    def binding(self, name: str) -> List[int]:
        """The statements that bind ``name``, imports only when nothing else does."""
        found = [i for i, unit in enumerate(self.units) if name in unit.binds]
        return [i for i in found if i not in self.portable] or found

    def with_needed(self, taken: Set[int]) -> Set[int]:
        """``taken`` and every statement that binds a name which these read, as long as it cannot simply be imported again."""
        out = set(taken)
        waiting = sorted(taken)
        while waiting:
            unit = self.units[waiting.pop()]
            for i in [i for name in unit.reads | unit.binds | unit.rebinds for i in self.binding(name)]:
                if i not in out and i not in self.portable:
                    out.add(i)
                    waiting.append(i)
        return out

    # ---- what stands against it

    def _check_state(self, taken: Set[int]) -> None:
        """Names that are bound more than once, or by a function, stay together with everybody who has to do with them."""
        fixed = {name for i in taken - self.portable for name in self.units[i].binds}
        torn = {name for i, unit in enumerate(self.units) if i not in taken for name in unit.binds & fixed}
        if torn:
            raise self._refuse(f"{_listed(torn)}: bound on both sides, so one side would not see what the other one does")
        moved = [self.units[i] for i in taken]
        rest = [unit for i, unit in enumerate(self.units) if i not in taken]
        shared = {
            name
            for name in self.module.rebound
            if any(name in unit.binds | unit.reads | unit.rebinds for unit in moved) and any(name in unit.binds | unit.reads | unit.rebinds for unit in rest)
        }
        if shared:
            users = sorted({name for unit in rest if shared & (unit.reads | unit.rebinds) for name in unit.binds} - shared)
            raise self._refuse(
                f"{_listed(shared)} is state that a function binds through `global`, and it can live in one module only; it is also used by what would stay"
                f"{': ' + _listed(users) if users else ''}"
            )

    def _check_order(self, taken: Set[int], copies: Set[int]) -> None:
        """Everything that moves runs where the first moved statement stood."""
        first = min(taken - self.portable, default=min(taken))
        early = sorted(self.units[i].first for i in copies | taken if i > first and _of_package(self.units[i].node, self.package))
        if early:
            raise self._refuse(
                f"the moved code needs the import at line {early[0]}, which stands below the split point: the module that it names may itself need what is"
                f" defined above that line, and {self.source.name} would not have it yet"
            )
        acting = [i for i in range(first, max(taken)) if i not in taken | self.portable and not _is_quiet(self.units[i].node, self.module)]
        for i in sorted(taken):
            before = [k for k in acting if k < i]
            if before and not _is_quiet(self.units[i].node, self.module):
                raise self._refuse(f"line {self.units[i].first} acts while the module is loaded, and it would run before line {self.units[before[0]].first}")

    def _check_lines(self, taken: Set[int]) -> None:
        """Statements that share a line go together, and none of them means the module where it stands."""
        for i, (one, two) in enumerate(zip(self.units, self.units[1:])):
            if one.last >= two.first and (i in taken) != (i + 1 in taken):
                raise self._refuse(f"line {one.last} holds a statement that moves and one that stays")
        problems = [text for i in sorted(taken) for text in _place_problems(self.units[i])]
        if problems:
            raise self._refuse("; ".join(problems[:4]))

    # ---- names

    def _copied(self, taken: Set[int]) -> Tuple[Set[int], Set[str], Set[str]]:
        """The imports that the new module repeats, the names that the moved code reads and that would stay behind, and those that only annotations mention."""
        moved = [self.units[i] for i in taken]
        done = {name for unit in moved for name in unit.binds}
        copies: Set[int] = set()

        def not_imported(names: Iterable[str]) -> Set[str]:
            """Collect the imports that bring the names, and what these imports read themselves. Returns the names that something else binds."""
            waiting, other = sorted(set(names)), set()
            while waiting:
                name = waiting.pop()
                if name in done:
                    continue
                done.add(name)
                binders = [i for i, unit in enumerate(self.units) if name in unit.binds]
                if not binders and name not in OWN_NAMES:  # a built-in name, or one that comes with a star import
                    binders = [i for i, unit in enumerate(self.units) if _has_star(unit.node) and i not in taken]
                if all(i in self.portable for i in binders):
                    copies.update(binders)
                    waiting += [read for i in binders for read in self.units[i].reads]
                else:
                    other.add(name)
            return other

        left = not_imported(name for unit in moved for name in unit.reads)
        mentioned = not_imported(name for unit in moved for name in unit.mentions) - self.module.rebound
        return copies, left, mentioned

    def _back_import(self, left: Set[str], first: int, back_import_ok: bool) -> str:
        """The import of names from the source, which is in the middle of its own import then: only what is bound above the split point is there."""
        if left and not back_import_ok:
            raise ValueError(
                f"refusing to split {self.source}: the moved range reads {len(left)} module-level name(s) that would stay behind "
                f"({_listed(left)}). Widen the range to include them, import them back explicitly, or pass "
                f"back_import_ok=True to have this function write the back-import for you."
            )
        below = {name for name in left if any(name in unit.binds for unit in self.units[first:])}
        if below:
            raise self._refuse(
                f"{len(below)} name(s) the moved range reads are defined BELOW the split "
                f"point ({_listed(below)}), so importing them back would be a real circular import. Move the "
                f"split point above them, or move them too."
            )
        partial = left - self.module.always
        if partial:
            raise self._refuse(f"{_listed(partial)}: not bound on every path, so it cannot be imported back")
        if not left:
            return ""
        return (
            f"# Imported back from `{self.source.stem}`, which is mid-import when this module loads: every name below is\n"
            f"# defined above the split point, so it is already bound by then. Verified by the splitter, not assumed.\n"
            f"from {self.back_module} import (\n" + "".join(f"    {name},\n" for name in sorted(left)) + ")"
        )

    # ---- text

    def _top(self, i: int) -> int:
        """The first line that belongs to the statement: the comment lines directly above it do, but not the one that says how the file is encoded."""
        line = self.units[i].first
        floor = self.units[i - 1].last if i else 0
        while line - 1 > floor and self.lines[line - 2].lstrip().startswith("#") and not (line <= 3 and FIRST_LINES.match(self.lines[line - 2])):
            line -= 1
        return line

    def _runs(self, taken: Set[int]) -> List[Tuple[int, int, List[int]]]:
        """The pieces of the file that move: first and last line of each, and its statements."""
        runs: List[Tuple[int, int, List[int]]] = []
        for i in sorted(taken):
            if runs and runs[-1][2][-1] == i - 1:
                top, _, members = runs.pop()
                runs.append((top, self.units[i].last, [*members, i]))
            else:
                runs.append((self._top(i), self.units[i].last, [i]))
        return runs

    def _import_block(self, copies: Set[int], wanted: Set[str], mentioned: Set[str]) -> str:
        """The imports of the new module: the statements of the source, plain ones reduced to the names that are needed."""
        names = wanted | {name for i in copies for name in self.units[i].reads}
        out = [_reduced(self.units[i].node, names, "\n".join(self.lines[self.units[i].first - 1 : self.units[i].last])) for i in sorted(copies)]
        if mentioned:
            if "TYPE_CHECKING" not in {name for i in copies for name in self.units[i].binds & names}:
                out.append("from typing import TYPE_CHECKING")
            out.append(f"if TYPE_CHECKING:\n    from {self.back_module} import {', '.join(sorted(mentioned))}")
        block = "\n".join(f"\n{text}\n" if text.startswith(("if ", "try:")) else text for text in out)
        return re.sub(r"\n{3,}(?=if |try:)", "\n\n", block).strip("\n")

    def make(self, taken: Set[int], docstring: str, reexport: Sequence[str], *, back_import_ok: bool = False, pulled: bool = False) -> Moved:
        """The text of both modules after the move of the statements ``taken``. Raises ValueError when they would not do what the source did.

        ``reexport``: the line above the import that gives the names back, the form of the line for each name, and what follows the bracket. ``pulled``: the
        statements were collected by need, so what is missing is no question of the chosen range.
        """
        if any(_is_future(self.units[i].node) for i in taken):
            raise self._refuse("a `from __future__` import belongs to its module")
        self._check_lines(taken)
        self._check_state(taken)
        copies, left, mentioned = self._copied(taken)
        if left and pulled:
            raise self._refuse(f"the moved code reads {_listed(left)}, which cannot be moved along")
        self._check_order(taken, copies)
        back = self._back_import(left, min(taken), back_import_ok)
        moved = [self.units[i] for i in sorted(taken)]
        names = list(dict.fromkeys(name for i, unit in zip(sorted(taken), moved) if i not in self.portable for name in _in_order(unit)))
        if not set(names) - self.module.rebound:
            raise ValueError("the selected range defines no top-level name")

        runs = self._runs(taken)
        future = ["\n".join(self.lines[unit.first - 1 : unit.last]) for unit in self.units if _is_future(unit.node)]
        wanted = {name for unit in moved for name in unit.touches}
        head = self._import_block(copies, wanted, mentioned)
        pieces = ["\n".join(self.lines[top - 1 : last]) for top, last, _ in runs]
        top = [docstring, *future, *([head] if head else []), *([back] if back else [])]
        target_text = "\n\n".join(top) + "\n\n\n" + "\n\n\n".join(pieces) + "\n"
        given = self._given(target_text, names, taken)
        source_text = self._rest(runs, given, reexport)
        self._prove(target_text, source_text, taken)
        return Moved(names, target_text, source_text)

    def _given(self, target_text: str, names: Sequence[str], taken: Set[int]) -> List[str]:
        """The names that the source imports back from the new module: all but the state behind ``global`` and what the moved code deletes again itself."""
        must_compile(target_text, self.target)
        made = ModuleNames(ast.parse(target_text))
        there = made.always | made.sometimes | made.for_typing
        given = [name for name in names if name not in self.module.rebound and name in there]
        partial = set(given) - made.always
        if partial:
            raise self._refuse(f"{_listed(partial)}: not bound on every path, so the source could not import it back (`del` it there when nothing needs it)")
        gone = (set(names) - there) & {name for i, unit in enumerate(self.units) if i not in taken for name in unit.reads}
        if gone:
            raise self._refuse(f"{_listed(gone)}: deleted again by the moved code, but read by what stays")
        if not given:
            raise ValueError("the selected range defines no top-level name")
        return given

    def _rest(self, runs: Sequence[Tuple[int, int, List[int]]], given: Sequence[str], reexport: Sequence[str]) -> str:
        """The source without the moved lines: the import that brings the names back stands where the first of them stood; imports among them stay."""
        above, name_form, behind = reexport
        lines = list(self.lines)
        for k, (top, last, members) in reversed(list(enumerate(runs))):
            kept = [line for i in members if i in self.portable for line in self.lines[self.units[i].first - 1 : self.units[i].last]]
            if k == 0:
                names = [name_form.format(name) for name in sorted(given)]
                lines[top - 1 : last] = [*kept, *([above] if above else []), f"from .{self.target.stem} import ({behind}", *names, ")"]
            else:
                while last < len(lines) and not lines[last].strip():
                    last += 1
                lines[top - 1 : last] = [*kept, *([""] if kept else [])]
        return "\n".join(lines)

    def _prove(self, target_text: str, source_text: str, taken: Set[int]) -> None:
        """The source compiles without the moved code, and both texts together hold every statement of the old one exactly once (imports may be there twice)."""
        must_compile(source_text, self.source)
        new = ast.parse(target_text)
        moved = [ast.dump(self.units[i].node) for i in sorted(taken)]
        if [ast.dump(node) for node in new.body[len(new.body) - len(moved) :]] != moved:
            raise self._refuse("a moved statement would change")
        stays = [ast.dump(unit.node) for i, unit in enumerate(self.units) if i not in taken or i in self.portable]
        rest = [node for node in ast.parse(source_text).body if not (isinstance(node, ast.ImportFrom) and (node.level, node.module) == (1, self.target.stem))]
        if [ast.dump(node) for node in rest] != stays:
            raise self._refuse("a statement that stays would change")

    def write(self, moved: Moved) -> None:
        """Write both files, the new one first and in UTF-8; when the second write fails, the new file is removed again."""
        new = SourceFile(self.target, moved.target_text, ends=(self.file.newline,))
        write_two(self.target, new.encoded(moved.target_text), self.source, self.file.encoded(moved.source_text))


def _has_star(node: ast.stmt) -> bool:
    """Whether the statement is ``from x import *``, perhaps in a guard."""
    return any(isinstance(part, ast.ImportFrom) and any(alias.name == "*" for alias in part.names) for part in own_level([node]))


def _in_order(unit: Unit) -> List[str]:
    """The names that a statement binds, in the order of the text as far as it tells one."""
    name = getattr(unit.node, "name", None)
    return [name] if isinstance(name, str) else sorted(unit.binds)


def _reduced(node: ast.stmt, names: Set[str], text: str) -> str:
    """The text of an import statement for the needed ``names`` only; ``text`` itself when it brings nothing else."""
    if not isinstance(node, (ast.Import, ast.ImportFrom)):
        return text
    keep = [alias for name, alias in bound_by_import(node) if name in names]  # ``import a.b, a.c`` binds the name ``a`` twice, and both count
    if len(keep) == len(node.names) or not keep:
        return text
    parts = [alias.name + (f" as {alias.asname}" if alias.asname else "") for alias in keep]
    if isinstance(node, ast.Import):
        return "\n".join(f"import {part}" for part in parts)
    line = f"from {'.' * node.level}{node.module or ''} import "
    if len(line) + len(", ".join(parts)) <= _LINE_LIMIT:
        return line + ", ".join(parts)
    return line + "(\n" + "".join(f"    {part},\n" for part in parts) + ")"
