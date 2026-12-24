"""An oracle for the tools of ``pyutilz.dev`` that move code: every move that a tool accepts is made, and the program has to behave as before.

The tables hold small functions and small modules, each with one construct that is easy to get wrong. The functions are deterministic, so another result,
another exception or another output after a move is a defect of the tool and nothing else.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib
import io
import itertools
import re
import sys
import textwrap
import types
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Sequence, Tuple

from pyutilz.dev._module_names import ModuleNames, units_of
from pyutilz.dev._name_flow import Flow, params_of
from pyutilz.dev.block_extract import ExtractionPlan, apply_extraction, plan_extraction, rename_in_function
from pyutilz.dev.carve_by_name import carve_by_name
from pyutilz.dev.freevar_analysis import split_out_module

_numbers = itertools.count()
_MAKES_STATE = 'state = __import__("types").SimpleNamespace()'
_NOT_BOUND = r"UnboundLocalError: [^|]*|AttributeError: 'types.SimpleNamespace' object has no attribute [^|]*"


class Sample(NamedTuple):
    """A module with a function ``f``, the arguments to call it with, and the function whose statements move."""

    source: str
    calls: Sequence[Tuple[Any, ...]]
    func: str = "f"


def outcome(func: Any, args: Sequence[Any]) -> str:
    """What a call does as far as its caller can see: the value or the exception, and what it prints."""
    out = io.StringIO()
    previous, sys.stdout = sys.stdout, out
    try:
        result = repr(func(*args))
    except Exception as exc:
        result = f"{type(exc).__name__}: {exc}"
    finally:
        if sys.stdout is out:  # a redirect made meanwhile by someone else stays
            sys.stdout = previous
    return f"{result} | {out.getvalue()}"


def outcomes(module: types.ModuleType, calls: Sequence[Sequence[Any]]) -> List[str]:
    """The outcome of each call of the module's function ``f``; the calls follow each other in one module, so what they leave behind counts too."""
    return [outcome(module.f, args) for args in calls]


def answers(module: types.ModuleType, asked: Sequence[str]) -> List[str]:
    """What the expressions give with the module as ``m``, one after the other: the value or the exception."""
    return [outcome(lambda text=text: eval(text, {"m": module}), ()) for text in asked]


class Workshop:
    """Packages of one module each, written below ``folder`` and imported under names of their own."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.names: List[str] = []

    def __enter__(self) -> "Workshop":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def package(self, source: str, beside: Mapping[str, str] = MappingProxyType({})) -> Path:
        """Write ``source`` as the module ``core`` of a new package, and the modules ``beside`` it; returns the path of ``core``."""
        name = f"moved_{next(_numbers)}"
        self.names.append(name)
        (self.folder / name).mkdir()
        (self.folder / name / "__init__.py").write_text("", encoding="utf-8")
        for stem, text in {**beside, "core": source}.items():
            (self.folder / name / f"{stem}.py").write_text(textwrap.dedent(text), encoding="utf-8")
        return self.folder / name / "core.py"

    def loaded(self, path: Path) -> types.ModuleType:
        """The module at ``path``, freshly imported with its package."""
        package = path.parent.name
        self.forget(package)
        with importing_from(self.folder):
            return importlib.import_module(f"{package}.{path.stem}")

    @staticmethod
    def forget(package: str) -> None:
        """Take the package and its modules out of ``sys.modules``: they exist only for one move."""
        for name in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
            sys.modules.pop(name)

    def close(self) -> None:
        """Forget every package."""
        for name in self.names:
            self.forget(name)


@contextlib.contextmanager
def importing_from(folder: Path) -> Iterator[None]:
    """Let the packages in ``folder`` be imported, without leaving compiled files behind that could be taken for those of a rewritten module."""
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()  # the folders were written a moment ago
    sys.path.insert(0, str(folder))
    try:
        yield
    finally:
        sys.path.remove(str(folder))
        sys.dont_write_bytecode = before


def ranges(source: str, func: str) -> List[Tuple[int, int]]:
    """The line ranges of all runs of whole statements in every body of the function."""
    tree = ast.parse(source)
    fn = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func)
    out: Dict[Tuple[int, int], None] = {}
    for node in ast.walk(fn):
        bodies = [getattr(node, fld, None) for fld in ("body", "orelse", "finalbody")]
        for body in [b for b in bodies if isinstance(b, list) and b]:
            for i, j in itertools.combinations_with_replacement(range(len(body)), 2):
                out[body[i].lineno, int(body[j].end_lineno or 0)] = None
    return list(out)


def with_state(shop: Workshop, sample: Sample) -> Tuple[str, List[str]]:
    """The module of the sample with ``state = SimpleNamespace()`` as the first statement of the function, and the variables that can live on that object."""
    source = textwrap.dedent(sample.source)
    tree = ast.parse(source)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == sample.func)
    lines = source.split("\n")
    lines.insert(fn.body[0].lineno - 1, " " * fn.body[0].col_offset + _MAKES_STATE)
    source = "\n".join(lines)
    names = []
    for name in sorted(Flow("function", fn.body, params=params_of(fn.args)).own_names()):
        with contextlib.suppress(ValueError):  # a parameter, or a variable that a nested function reads
            rename_in_function(shop.package(source), sample.func, {name: f"state.{name}"})
            names.append(name)
    return source, names


def try_extractions(shop: Workshop, sample: Sample, *, on_state: bool = False) -> Tuple[int, List[str]]:
    """Extract every range of the sample that is accepted. Returns how many were, and what went wrong.

    ``on_state``: the variables of the function move to attributes of one object, in the helper with ``state_names`` and in the function with
    ``rename_in_function``.
    """
    source, own = with_state(shop, sample) if on_state else (textwrap.dedent(sample.source), [])
    wanted = outcomes(shop.loaded(shop.package(source)), sample.calls)
    accepted, wrong = 0, []
    for start, end in ranges(source, sample.func):
        path = shop.package(source)
        plan = plan_extraction(path, sample.func, start, end)
        if plan.problems or source.split("\n")[start - 1].lstrip().startswith(_MAKES_STATE):  # the object itself is made before the block
            continue
        where = f"lines {start}-{end} of\n{source}"
        try:
            if not extracted(plan, path, own):
                continue
            accepted += 1
            got = outcomes(shop.loaded(path), sample.calls)
            if on_state:
                got, wanted = [[re.sub(_NOT_BOUND, "no value", text) for text in side] for side in (got, wanted)]
        except Exception as exc:
            wrong.append(f"{where}{type(exc).__name__}: {exc}")
            continue
        if got != wanted:
            wrong.append(f"{where}gave {got} and not {wanted}; the helper:\n{(path.parent / 'stages.py').read_text(encoding='utf-8')}")
    return accepted, wrong


def extracted(plan: ExtractionPlan, path: Path, on_state: Sequence[str]) -> bool:
    """Apply the plan, with the variables ``on_state`` as attributes of ``state``; False when that is refused with both files as they were."""
    package, before = path.parent.name, path.read_text(encoding="utf-8")
    options: Dict[str, Any] = {"state_names": on_state, "state_param": "state"} if on_state else {}
    try:
        apply_extraction(plan, "_helper", path.parent / "stages.py", f"{package}.stages", core_module=f"{package}.core", **options)
    except ValueError:
        if on_state and path.read_text(encoding="utf-8") == before and not (path.parent / "stages.py").exists():
            return False
        raise
    if on_state:
        fn = next(n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef) and n.name == plan.func)
        left = Flow("function", fn.body).names
        rename_in_function(path, plan.func, {name: f"state.{name}" for name in on_state if name in left})
    return True


class ModuleSample(NamedTuple):
    """A module, the expressions that are evaluated one after the other with the module as ``m``, and other modules of its package."""

    source: str
    asked: Sequence[str]
    beside: Mapping[str, str] = MappingProxyType({})


def split(path: Path, first: str, last: str) -> List[str]:
    """Split off the run of definitions, with an import back only when it does not go without."""
    try:
        return split_out_module(path, path.with_name("part.py"), first, last)
    except ValueError:
        return split_out_module(path, path.with_name("part.py"), first, last, back_import_ok=True)


def moves_of(source: str) -> Dict[str, Callable[[Path], List[str]]]:
    """Every move to try with a module: each run of top-level definitions split off, and each function carved out."""
    units = units_of(ast.parse(source))
    names = [min(unit.binds) for unit in units if unit.binds and not isinstance(unit.node, (ast.Import, ast.ImportFrom))]
    out: Dict[str, Callable[[Path], List[str]]] = {}
    for i, j in itertools.combinations_with_replacement(range(len(names)), 2):
        out[f"split {names[i]}..{names[j]}"] = functools.partial(split, first=names[i], last=names[j])
    for unit in units:
        if isinstance(unit.node, ast.FunctionDef):
            out[f"carve {unit.node.name}"] = functools.partial(carve_by_name, sibling="part", name_regex=re.escape(unit.node.name))
    return out


def try_moves(shop: Workshop, sample: ModuleSample) -> Tuple[int, List[str]]:
    """Make every move of the sample that is accepted. Returns how many were, and what went wrong."""
    source = textwrap.dedent(sample.source)
    whole = shop.loaded(shop.package(source, sample.beside))
    names = {name for name in vars(whole) if not name.startswith("__")}
    names -= ModuleNames(ast.parse(source)).rebound  # what a function binds through ``global`` is not given back
    wanted = answers(whole, sample.asked)
    accepted, wrong = 0, []
    for title, move in moves_of(source).items():
        path = shop.package(source, sample.beside)
        try:
            move(path)
        except ValueError:
            if path.read_text(encoding="utf-8") != source or path.with_name("part.py").exists():
                wrong.append(f"{title}: refused, but something was written")
            continue
        accepted += 1
        texts = "\n-----\n".join(p.read_text(encoding="utf-8") for p in (path, path.with_name("part.py")))
        try:
            module = shop.loaded(path)
            got, lost = answers(module, sample.asked), names - set(vars(module))
        except Exception as exc:
            wrong.append(f"{title}: {type(exc).__name__}: {exc}\n{texts}")
            continue
        if got != wanted or lost:
            wrong.append(f"{title}: gave {got} and not {wanted}, lost {sorted(lost)}\n{texts}")
    return accepted, wrong
