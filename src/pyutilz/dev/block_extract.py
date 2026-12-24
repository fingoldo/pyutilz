"""Extract a run of statements of a function into a helper function, with exact data flow.

:mod:`pyutilz.dev.freevar_analysis` answers "which names does this line range read from outside?". Lifting the range
into a helper needs more than that: which names it must hand BACK (assigned in the range, read later), whether it can be
lifted at all (an early ``return``, a ``break`` out of an enclosing loop), which module-level names the helper's module
must import, and - inside a loop - that the rest of the loop body both feeds the range and reads what it writes on the
next iteration. This module plans and applies such an extraction.

The answers come from the control flow graph of the function (:mod:`pyutilz.dev._name_flow`), so they hold for every way
through it: a loop that runs zero times, an exception that leaves a ``try`` body in the middle, the next pass of a loop,
a nested function that reads a variable later.

A plan's ``inputs`` are the names whose value the range needs from before; ``outputs`` are the names it binds that
somebody reads afterwards. An output that the range binds on some paths only is an input as well, because on the other
paths the old value has to come back.

Whatever would not mean the same in a helper is reported in ``problems``, and then nothing can be applied:

* ``return``, ``yield``, ``await``, a ``break`` or ``continue`` that leaves the range, ``global`` and ``nonlocal``, and a
  name that the function has declared ``global`` or ``nonlocal``;
* a name that is bound before the range on only SOME paths (a loop target, a name assigned only in a loop body or in one
  arm of an ``if``): an eager read of it would raise ``UnboundLocalError`` on the path that skipped the binding. Bind it
  before the enclosing loop or ``if`` (a sentinel such as ``seen = None``) and plan again;
* a new name that is bound on only some paths and read later, and a name that the range deletes and later code reads;
* a value that somebody sees while the range is still at work: a handler outside it, a function made before it that reads
  a name it binds, a function made in it that reads a name bound again afterwards;
* what depends on the place in the file: ``super()`` and ``__private`` names in a class, ``locals()``, ``globals()``,
  ``eval`` without a namespace, ``__name__``, and a module-level name that is rebound through ``global`` or that is not
  there on every path.

Two things the source does not tell and that are taken for granted: a context manager lets exceptions through unless it
is a known one or is defined in the same module, and nobody replaces the module's names from outside while it runs.

**State mode** (:func:`apply_extraction` ``state_names``): long-lived locals that many stages share can live on one
state object instead of being threaded through 20-40 parameters. Those names are rewritten to ``<state>.<name>`` in the
moved code at their positions, so comments and formatting survive (``ast.unparse`` would drop every comment). The function
that the block came from gets the same change with :func:`rename_in_function` after its last extraction. A variable without a
value raises AttributeError then, not UnboundLocalError.

Typical use::

    plan = plan_extraction("core.py", "fit", 120, 188)
    if not plan.problems:
        apply_extraction(plan, "_setup_inputs", "stages/_setup.py", "pkg.stages._setup", core_module="pkg.core")
"""

from __future__ import annotations

import ast
import copy
import keyword
import os
import re
import sys
import tokenize
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

from pyutilz.dev._module_names import (
    BUILTINS,
    OWN_NAMES,
    SEES_VARIABLES,
    ModuleNames,
    absolute_module,
    call_problem,
    import_text,
    module_name,
    package_of,
)
from pyutilz.dev._name_flow import (
    CAPTURE,
    ENTER,
    FUNCTIONS,
    GLOBAL_LOAD,
    GLOBAL_STORE,
    LEAVE,
    LOAD,
    MENTION,
    OUT,
    REBIND,
    STEP,
    STORE,
    UNBIND,
    Flow,
    Reach,
    called_name,
    first_line,
    name_events,
    own_level,
    own_parts,
    params_of,
)
from pyutilz.dev._source_file import Position, SourceFile, char_col, edited, must_compile, shifted, string_lines, tokens_of, write_two

__all__ = [
    "ExtractionPlan",
    "ExtractionResult",
    "absolutise_relative_imports",
    "apply_extraction",
    "import_lines",
    "name_events",
    "plan_extraction",
    "rename_in_function",
]

_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_BEGIN, _FINISH = "# --- imports (managed) ---", "# --- end imports ---"
#: Events that have to do with a name of the module, or with none, although the function has a variable of that name: a class body that binds the name reads
#: the module's one, and an annotation in a function is not evaluated.
_NOT_THE_VARIABLE = (MENTION, GLOBAL_LOAD, GLOBAL_STORE)


@dataclass
class ExtractionResult:
    """What :func:`apply_extraction` wrote: the call that replaced the statements, and the helper's source."""

    call: str
    helper_source: str


@dataclass
class ExtractionPlan:
    """What lifting ``[start, end]`` of ``func`` into a helper needs; ``problems`` non-empty means it cannot be lifted.

    ``module_names`` are the names that the helper's module has to import, ``typing_names`` those that only annotations mention, ``lazy_imports`` the imports
    of the function itself that the helper repeats. ``source`` is the text that the plan was made for.
    """

    path: Path
    func: str
    start: int
    end: int
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    module_names: List[str] = field(default_factory=list)
    lazy_imports: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    in_loop: bool = False
    typing_names: List[str] = field(default_factory=list)
    source: str = field(default="", repr=False)


# ---- the statements


class _Place(NamedTuple):
    """Where a function stands in its module."""

    node: Any  # the definition
    name: str  # with the classes and functions around it: ``Class.method``
    around: Tuple[Any, ...]  # those classes and functions, the outermost first


class _Block(NamedTuple):
    """The statements that a range of lines covers."""

    place: _Place
    stmts: List[ast.stmt]
    in_loop: bool  # a loop of the function repeats them


def _bodies(node: ast.AST) -> List[List[ast.stmt]]:
    """Every statement list nested directly in ``node``: its body, ``else`` and ``finally``, the handlers and the cases."""
    lists = [getattr(node, fld, None) for fld in ("body", "orelse", "finalbody")]
    lists += [part.body for part in [*getattr(node, "handlers", []), *getattr(node, "cases", [])]]
    return [stmts for stmts in lists if isinstance(stmts, list) and stmts]


def _functions(nodes: Iterable[ast.AST], around: Tuple[Any, ...] = ()) -> Iterator[_Place]:
    """Every function among the statements ``nodes`` and below them, in the order of the text."""
    for node in nodes:
        within = around
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            within = (*around, node)
            if isinstance(node, FUNCTIONS):
                yield _Place(node, ".".join(scope.name for scope in within), around)
        for stmts in _bodies(node):
            yield from _functions(stmts, within)


def _named(tree: ast.Module, func: str) -> List[_Place]:
    """The functions that ``func`` can mean: a plain name fits a method as well, ``Class.method`` only that one."""
    found = [place for place in _functions(tree.body) if place.name == func or place.name.endswith("." + func)]
    if not found:
        raise ValueError(f"no function {func!r}")
    return found


def _listed(places: Iterable[_Place]) -> str:
    """The functions with their lines, for a message."""
    return ", ".join(f"{place.name} (line {place.node.lineno})" for place in places)


def _statements_between(fn: Any, start: int, end: int) -> Optional[Tuple[List[ast.stmt], bool]]:
    """The statements that the lines cover, all from one body and none of them cut, and whether a loop repeats them; None when there are no such ones."""
    stmts, in_loop = fn.body, False
    while True:
        touched = [s for s in stmts if first_line(s) <= end and int(s.end_lineno or 0) >= start]
        if touched and all(start <= first_line(s) and int(s.end_lineno or 0) <= end for s in touched):
            return touched, in_loop
        if len(touched) != 1 or isinstance(touched[0], (*FUNCTIONS, ast.ClassDef)):
            return None
        parent = touched[0]
        inner = [body for body in _bodies(parent) if first_line(body[0]) <= end and int(body[-1].end_lineno or 0) >= start]
        if len(inner) != 1:
            return None
        stmts = inner[0]
        in_loop = in_loop or (isinstance(parent, _LOOPS) and stmts is parent.body)  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended


def _stands_alone(lines: Sequence[str], stmts: Sequence[ast.stmt], start: int, end: int) -> bool:
    """Whether nothing but blank lines and comments stands in the range besides the statements: no ``else:``, no code before or behind them on their lines."""
    covered = {n for s in stmts for n in range(first_line(s), int(s.end_lineno or 0) + 1)}
    others = [lines[n - 1].strip() for n in range(start, min(end, len(lines)) + 1) if n not in covered]
    head: Any = ([*getattr(stmts[0], "decorator_list", []), stmts[0]])[0]
    last = stmts[-1]
    before = lines[head.lineno - 1][: char_col(lines[head.lineno - 1], head.col_offset)]
    last_line = lines[int(last.end_lineno or 0) - 1]
    behind = last_line[char_col(last_line, int(last.end_col_offset or 0)) :]
    alone = before.strip() in ("", "@") and re.fullmatch(r"\s*;?\s*(#.*)?", behind) is not None
    return alone and not any(text and not text.startswith("#") for text in others)


def _find_block(tree: ast.Module, text: str, func: str, start: int, end: int) -> Union[_Block, str]:
    """The statements of the lines ``[start, end]`` in the function ``func``, or the reason why they are none that can be moved."""
    places = _named(tree, func)
    holding = [place for place in places if place.node.lineno <= start <= int(place.node.end_lineno or 0)]
    if not holding and len(places) > 1:
        return f"lines {start}-{end} are in none of the functions named {func}: {_listed(places)}"
    place = (holding or places)[-1]
    fn, lines = place.node, text.split("\n")
    found = _statements_between(fn, start, end)
    if found is None or not _stands_alone(lines, found[0], start, end):
        return f"lines {start}-{end} are not whole statements of one body of {func}"
    stmts, in_loop = found
    first = stmts[0]
    line = lines[first.lineno - 1]
    if isinstance(first, ast.If) and line[char_col(line, first.col_offset) :].startswith("elif"):
        return (
            f"lines {start}-{end} are an elif clause (line {first.lineno}); an elif cannot be lifted alone, so extract the whole "
            f"if statement or statements inside one of its branches"
        )
    if first is fn.body[0] and ast.get_docstring(fn, clean=False) is not None:
        return f"line {first.lineno} is the docstring of {func}"
    return _Block(place, stmts, in_loop)


# ---- what cannot live in a helper


def _control_problems(block: Sequence[ast.stmt]) -> List[str]:
    """Statements that work only in the function itself: an early return, yield or await, a break or continue leaving the block, global and nonlocal."""
    problems: List[str] = []
    leaving = (ast.Return, ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFor, ast.AsyncWith, ast.Global, ast.Nonlocal)

    def walk(node: ast.AST, in_loop: bool) -> None:
        """Look at ``node`` and what is below it in the same scope; ``in_loop``: a loop of the block is around it."""
        line = getattr(node, "lineno", 0)
        if isinstance(node, leaving):
            problems.append(f"{type(node).__name__} at line {line}")
        elif isinstance(node, (ast.Break, ast.Continue)) and not in_loop:
            problems.append(f"{type(node).__name__} at line {line} leaves the block")
        elif any(gen.is_async for gen in getattr(node, "generators", [])):
            problems.append(f"async comprehension at line {line}")
        repeated = {id(st) for st in node.body} if isinstance(node, _LOOPS) else set()  # what is in ``else`` belongs to the loop around
        for child in own_parts(node):
            walk(child, in_loop or id(child) in repeated)  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended

    for st in block:
        walk(st, False)
    return problems


def _outside_classes(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """``nodes`` and everything below them except the bodies of classes."""
    for node in nodes:
        yield node
        yield from _outside_classes(own_parts(node) if isinstance(node, ast.ClassDef) else ast.iter_child_nodes(node))


def _is_private(node: ast.AST) -> bool:
    """Whether the node carries a name like ``__x``, which the compiler rewrites to ``_Class__x`` inside a class."""
    names = [getattr(node, fld, None) for fld in ("id", "attr", "name", "arg", "asname")]
    return any(isinstance(name, str) and name.startswith("__") and not name.endswith("__") for name in names)


def _place_problems(block: _Block, binds: bool) -> List[str]:
    """Code whose meaning depends on the function, the class or the module where it stands; ``binds``: the block binds some name."""
    own = {id(n) for n in own_level(block.stmts)}
    calls = [call_problem(n, id(n) in own, deeper=True) for st in block.stmts for n in ast.walk(st) if isinstance(n, ast.Call)]
    problems = [text for text in calls if text]
    if binds:
        rest = [n for n in own_level(block.place.node.body) if isinstance(n, ast.Call) and id(n) not in own and called_name(n.func) in SEES_VARIABLES]
        problems += [f"{text}, and the block binds some of them" for text in (call_problem(n, True) for n in rest) if text]
    if any(isinstance(scope, ast.ClassDef) for scope in block.place.around):
        for node in _outside_classes(block.stmts):
            if isinstance(node, ast.Call) and called_name(node.func) == "super" and isinstance(node.func, ast.Name) and not node.args:
                problems.append(f"super() without arguments at line {node.lineno} works only inside the class")
            elif _is_private(node):
                line = getattr(node, "lineno", block.stmts[0].lineno)
                problems.append(f"a private name (two leading underscores) at line {line} works only inside the class")
    return problems


# ---- names


class _Seen(NamedTuple):
    """What may have been done so far to each name, on one way or another: sets of names as in :class:`Reach`."""

    untouched: int
    bound: int
    unbound: int

    def __or__(self, other: Any) -> "_Seen":
        """What may have been done on either of two ways."""
        return _Seen(self.untouched | other.untouched, self.bound | other.bound, self.unbound | other.unbound)


def _behind(flow: Flow, starts: Iterable[int]) -> Set[int]:
    """The nodes that control can come to after ``starts``."""
    out: Set[int] = set()
    waiting = list(starts)
    while waiting:
        n = waiting.pop()
        caught = flow.caught[n]
        for target in [*flow.next[n], *([caught] if caught is not None and caught != OUT else [])]:
            if target not in out:
                out.add(target)
                waiting.append(target)
    return out


def _bound_in(flow: Flow, nodes: Iterable[int]) -> Set[str]:
    """The names that get another value, or none, at one of the nodes."""
    return {flow.names[n] for n in nodes if flow.kinds[n] in (STORE, UNBIND, REBIND)}


class _Around:
    """The variables of the functions around a nested function.

    ``names`` are all of them. ``certain`` have a value whenever the nested function runs, and nobody but the function around it gives them another one;
    ``steady`` are those among them that keep it for good.
    """

    def __init__(self, module: ModuleNames, place: _Place) -> None:
        self.names: Set[str] = set()
        self.certain: Set[str] = set()
        self.steady: Set[str] = set()
        chain = [*place.around, place.node]
        for outer, inner in zip(chain, chain[1:]):
            if isinstance(outer, ast.ClassDef):
                continue  # its names are attributes, which the functions in it do not see
            flow = Flow("function", outer.body, params=params_of(outer.args), lazy_annotations=module.lazy_annotations, swallows=module.swallows)
            reach = Reach(flow)
            made = [(n, reach.before[n]) for n, ref in enumerate(flow.refs) if ref is inner and flow.kinds[n] == STORE]
            bound = [set(reach.names(state.always)) for _, state in made if state is not None]
            certain = (set.intersection(*bound) if bound else set()) | {inner.name}
            certain -= {name for name, kind in zip(flow.names, flow.kinds) if kind in (UNBIND, REBIND)}
            own = flow.own_names()
            self.names |= own
            self.certain = (self.certain - own) | certain
            self.steady = (self.steady - own) | (certain - _bound_in(flow, _behind(flow, [n for n, _ in made])))


def _said(text: str, names: Iterable[str]) -> List[str]:
    """One problem about some names, none when there are no names."""
    listed = sorted(names)
    return [f"{text}: {listed}"] if listed else []


class _Names:
    """What the block does to names, seen from the function around it.

    Args:
        module: the names of the module.
        block: the statements.
    """

    def __init__(self, module: ModuleNames, block: _Block) -> None:
        fn = block.place.node
        self.func = block.place.name
        self.module = module
        self.around = _Around(module, block.place)
        self.params = params_of(fn.args) | {p.name for p in getattr(fn, "type_params", [])}
        ends = (block.stmts[0], block.stmts[-1])
        flow = Flow("function", fn.body, params=self.params, lazy_annotations=module.lazy_annotations, block=ends, swallows=module.swallows)
        self.flow = flow
        self.reach = Reach(flow)
        self.own = flow.own_names()
        self.imports = {id(alias): node for node in own_level(fn.body) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
        self.guarded = {id(n) for t in own_level(fn.body) if isinstance(t, ast.Try) for n in own_level(t.body)}
        # A block in a ``finally`` is there twice: once for the ordinary way and once for exceptions.
        starts = [(n, state) for n, state in enumerate(self.reach.before) if state is not None and flow.kinds[n] == ENTER]
        self.reached = bool(starts)
        self.always, self.ever, self.captured, self.rebound = (-1 if starts else 0), 0, 0, 0
        for _, state in starts:
            self.always &= state.always
            self.ever |= state.ever
            self.captured |= state.captured
            self.rebound |= state.rebound
        self.seen: Dict[int, _Seen] = {}
        self.exits: List[Tuple[int, _Seen]] = []  # where control goes that leaves the block before its end, and what was done until then
        self._run([n for n, _ in starts])
        self.inside = [n for n in sorted(self.seen) if flow.inside[n]]
        self.leaves = [n for n in self.seen if flow.kinds[n] == LEAVE]
        self.end = _Seen(0, 0, 0)
        self.read_later = 0
        for n in self.leaves:
            self.end |= self.seen[n]
            self.read_later |= self.reach.live[n]

    def _run(self, starts: List[int]) -> None:
        """Follow every way through the block and note what may have been done on the way to each node."""
        flow = self.flow
        everything = self.reach.bits([*flow.names, *self.params])
        self.seen = {n: _Seen(everything, 0, 0) for n in starts}
        waiting = list(starts)
        while waiting:
            n = waiting.pop()
            state = after = self.seen[n]
            own = self.reach.bits([flow.names[n]])
            if flow.kinds[n] == STORE:
                after = _Seen(state.untouched & ~own, state.bound | own, state.unbound & ~own)
            elif flow.kinds[n] == UNBIND:
                after = _Seen(state.untouched & ~own, state.bound & ~own, state.unbound | own)
            caught = flow.caught[n]
            targets = [(t, after) for t in flow.next[n]] + ([(caught, state)] if caught is not None and caught != OUT else [])
            for target, new in targets:
                if not flow.inside[target] and flow.kinds[target] != LEAVE:
                    self.exits.append((target, new))
                    continue
                old = self.seen.get(target)
                merged = new if old is None else old | new
                if merged != old:
                    self.seen[target] = merged
                    if flow.kinds[target] != LEAVE:
                        waiting.append(target)

    def of_kind(self, *kinds: str) -> List[str]:
        """The names to which something of ``kinds`` happens in the block, in the order of evaluation."""
        return list(dict.fromkeys(self.flow.names[n] for n in self.inside if self.flow.kinds[n] in kinds))

    # ---- inputs and outputs

    def _take(self, plan: ExtractionPlan, name: str, half: Set[str], otherwise: Set[str]) -> None:
        """The block needs the value that the name has before it."""
        own = self.reach.bits([name])
        if self.always & own:
            plan.inputs += [name] if name not in plan.inputs else []
        else:
            (half if self.ever & own else otherwise).add(name)

    def fill(self, plan: ExtractionPlan) -> None:
        """Write what goes in and out, and what speaks against it, into the plan."""
        half: Set[str] = set()  # bound before the block on only some paths
        never: Set[str] = set()  # not bound before it at all
        risky: Set[str] = set()
        unsure: Set[str] = set()
        for n in self.inside:
            kind, name = self.flow.kinds[n], self.flow.names[n]
            if kind not in (LOAD, CAPTURE):
                continue
            if name in self.own:
                if self.seen[n].untouched & self.reach.bits([name]):
                    self._take(plan, name, half, never)
            elif name in self.around.names:
                if name in (self.around.certain if kind == LOAD else self.around.steady):
                    plan.inputs += [name] if name not in plan.inputs else []
                else:
                    unsure.add(name)
        wanted = self.read_later | self.captured
        plan.outputs = [name for name in self.reach.names(self.end.bound & wanted) if name in self.own]
        for name in plan.outputs:
            if self.end.untouched & self.reach.bits([name]):
                self._take(plan, name, half, risky)
        plan.problems += _said("new names bound only on some paths and read later", risky)
        if half:
            plan.problems.append(
                f"names bound before the block on only some paths (a loop target, or a name bound only in a loop body or one arm of an if): "
                f"{sorted(half)}; bind them before the enclosing loop or if (e.g. a None sentinel) so the block receives them"
            )
        # what the block binds by itself, on whichever way, it can also read by itself
        plan.problems += _said(f"reads names of {self.func} not available at the block", never - set(self.of_kind(STORE)))
        plan.problems += _said(f"variables of the functions around {self.func} that may have no value yet, or get another one", unsure)
        plan.problems += self._seen_from_outside(wanted) + self._shared_with_functions() + self._module_level(plan)
        self._repeat_imports(plan)

    def _seen_from_outside(self, wanted: int) -> List[str]:
        """What others would see of the block before it is finished, and what it takes away from them."""
        names, live = self.reach.names, self.reach.live
        at_exit = at_work = 0
        for target, state in self.exits:
            at_exit |= (state.bound | state.unbound) & live[target]
        for n in self.inside:
            if self.flow.kinds[n] == STEP:
                at_work |= (self.seen[n].bound | self.seen[n].unbound) & self.captured
        declared = [name for name in self.of_kind(STORE, UNBIND) if name in self.flow.declared_nonlocal] + self.of_kind(GLOBAL_STORE)
        return [
            *_said("names that the block deletes and that are read later", names(self.end.unbound & wanted)),
            *_said("names that the block binds and that code outside it reads when the block is left by an exception", names(at_exit)),
            *_said("names that the block binds while a function made before it can still read them", names(at_work)),
            *_said(f"names that {self.func} declares global or nonlocal and that the block binds", declared),
        ]

    def _shared_with_functions(self) -> List[str]:
        """Variables that a nested function and the code around it both use, one of them inside the block and the other one outside."""
        flow = self.flow
        used = self.of_kind(LOAD, STORE, UNBIND, CAPTURE)
        outside = {name for name, inside in zip(flow.names, flow.inside) if not inside} | self.params
        taken = [name for name in self.of_kind(REBIND) if name not in self.own or name in outside]
        again = _bound_in(flow, _behind(flow, self.leaves))
        return [
            *_said("names that a function made before the block binds (nonlocal) and that the block uses", set(used) & set(self.reach.names(self.rebound))),
            *_said("names that a function made in the block binds (nonlocal) and that are used outside it", taken),
            *_said("names that a function made in the block reads and that are bound again after it", set(self.of_kind(CAPTURE)) & self.own & again),
        ]

    def _module_level(self, plan: ExtractionPlan) -> List[str]:
        """Find out where the names come from that are not variables of any function: they have to be the same thing in the helper's module."""
        module = self.module
        elsewhere = self.own | self.around.names
        read = {name for name in self.of_kind(LOAD, CAPTURE) if name not in elsewhere} | set(self.of_kind(GLOBAL_LOAD))
        personal = read & OWN_NAMES
        shared = read & module.rebound
        partial = {name for name in read - personal - shared if module.binds(name) and name not in module.always}
        plain = {name for name in read if not module.binds(name) and name in BUILTINS and not module.stars}
        unknown = {name for name in read - personal - plain if not module.binds(name)}
        plan.module_names = sorted(read - personal - shared - partial - plain - unknown)
        plan.typing_names = sorted({name for name in self.of_kind(MENTION) if name not in elsewhere and module.binds(name)} - read - module.rebound)
        return [
            *_said("names that every module has for itself", personal),
            *_said("module-level names that a function binds (global), which a copy in another module would not follow", shared),
            *_said("module-level names that are not bound on every path", partial),
            *_said("names that nothing in sight binds (a star import may, or somebody from outside)", unknown),
        ]

    def _repeat_imports(self, plan: ExtractionPlan) -> None:
        """An input that nothing but an import in the function binds is imported again in the helper, lazily, instead of being passed: such an import usually
        exists to break a cycle, and a helper should get its own. One inside ``try`` (an optional dependency) stays a parameter: repeated without its guard it
        could raise."""
        sources: Dict[str, List[Optional[ast.AST]]] = {}
        for kind, name, ref in zip(self.flow.kinds, self.flow.names, self.flow.refs):
            if kind in (STORE, UNBIND, REBIND):
                sources.setdefault(name, []).append(ref)
        kept = self.params | set(self.of_kind(STORE, UNBIND))
        for name in [n for n in plan.inputs if n in sources and n not in kept]:
            found = [(self.imports.get(id(ref)), ref) for ref in sources[name]]
            texts = {import_text(node, alias) if node is not None and id(node) not in self.guarded else "" for node, alias in found}  # type: ignore[arg-type]
            line = texts.pop()
            if line and not texts:
                plan.inputs.remove(name)
                plan.lazy_imports += [line] if line not in plan.lazy_imports else []


def plan_extraction(path: Union[str, Path], func: str, start: int, end: int) -> ExtractionPlan:
    """Plan lifting the statements of ``func`` spanning lines ``[start, end]`` (one body, whole statements) into a helper.

    ``func`` may be written ``Class.method``; of several functions with one name the one is meant that contains the lines.

    An ``elif`` clause is refused: its range is a clause of its parent ``if``, and a helper cannot start with ``elif``.
    Lift the whole ``if`` statement, or a range inside one of its branches, instead. A name bound before the range on
    only some paths is never an input (see the module docstring); it is reported in ``problems`` so the caller can
    pre-bind it. ``problems`` non-empty means the range cannot be lifted as planned.
    """
    text = SourceFile.read(path).text
    plan = ExtractionPlan(path=Path(path), func=func, start=start, end=end, source=text)
    tree = ast.parse(text, filename=str(path))
    block = _find_block(tree, text, func, start, end)
    if isinstance(block, str):
        plan.problems.append(block)
        return plan
    plan.in_loop = block.in_loop
    names = _Names(ModuleNames(tree), block)
    if not names.reached:
        plan.problems.append(f"control never comes to lines {start}-{end}")
        return plan
    names.fill(plan)
    plan.problems += _control_problems(block.stmts) + _place_problems(block, bool(names.of_kind(STORE, UNBIND)))
    return plan


# ---- imports


def absolutise_relative_imports(text: str, module: str, *, is_package: bool = False) -> str:
    """Rewrite ``from .x import y`` in code taken from ``module`` to the absolute module it meant there.

    ``is_package``: the code comes from the ``__init__.py`` of the package ``module``, so one dot means ``module`` itself. An import that goes beyond the
    top-level package raises ValueError.
    """
    package = package_of(module, is_package=is_package)
    toks = [tok for tok in tokens_of(text) if tok.type not in (tokenize.NL, tokenize.COMMENT)]
    edits: List[Tuple[Position, Position, str]] = []
    depth = 0
    fresh = True  # a statement can begin with the next token
    for i, tok in enumerate(toks):
        if fresh and tok.string == "from" and toks[i + 1].string in (".", "..."):
            name = list(takewhile(lambda t: t.string != "import", toks[i + 1 :]))
            dots = len("".join(t.string for t in name)) - len("".join(t.string for t in name).lstrip("."))
            target = absolute_module(dots, "".join(t.string for t in name).lstrip("."), package)
            continued = " \\\n" * (name[-1].end[0] - name[0].start[0])  # keep the number of lines
            before = " " if tok.end == name[0].start else ""
            behind = " " if toks[i + 1 + len(name)].start == name[-1].end else ""
            edits.append((name[0].start, name[-1].end, before + target + continued + behind))
        if tok.type == tokenize.OP:
            depth += (tok.string in "([{") - (tok.string in ")]}")
        fresh = tok.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT) or (tok.string in (":", ";") and not depth)
    return edited(text, edits)


def _import_line(names: ModuleNames, name: str, module: str, *, is_package: bool) -> str:
    """How another module gets the ``name`` of ``module``: from where that one has it, or from ``module`` itself."""
    found = names.origin(name, package_of(module, is_package=is_package))
    return found if found is not None else f"from {module_name(module)} import {name}"


def import_lines(path: Union[str, Path], module: str, names: Iterable[str]) -> List[str]:
    """One import line per name, from where ``module`` (the file at ``path``) gets it: the same import statement made
    absolute for an imported name, ``from module import name`` for a name the module defines itself or binds in more than one way."""
    known = ModuleNames(ast.parse(SourceFile.read(path).text))
    return [_import_line(known, name, module, is_package=Path(path).name == "__init__.py") for name in names]


def _chunks(lines: List[str], tree: ast.Module, first: int) -> Tuple[List[Tuple[int, str, str]], str]:
    """The statements among ``lines``, of which the first one has the number ``first`` in the module: ``(rank, code, text with the comments above it)``. Second
    result: what is left after the last statement."""
    out: List[Tuple[int, str, str]] = []
    done = 0
    for node in tree.body:
        begin, end = first_line(node) - first, int(node.end_lineno or 0) - first + 1
        if begin < 0 or end > len(lines):
            continue
        if begin < done:  # two statements on one line
            continue
        out.append(_chunk("\n".join(lines[done:end]).strip("\n"), lines[begin]))
        done = end
    return out, "\n".join(lines[done:]).strip("\n")


def _chunk(text: str, code: str) -> Tuple[int, str, str]:
    """A piece of the import block with its place in the order: ``import x``, then ``from x import y``, then the rest."""
    return (0 if code.startswith("import ") else 1 if code.startswith("from ") else 2, code, text)


def _merged_imports(target: SourceFile, module: str, wanted: Dict[str, str], for_typing: Dict[str, str]) -> str:
    """The text of the target with the import lines ``{name: line}`` added between its markers. Raises when a name means something else there."""
    lines = target.text.split("\n")
    marks = [line.strip() for line in lines]
    if marks.count(_BEGIN) != 1 or marks.count(_FINISH) != 1 or marks.index(_BEGIN) > marks.index(_FINISH):
        raise ValueError(f"{target.path} needs the lines {_BEGIN!r} and {_FINISH!r}, in this order and once each, where the imports of moved code can go")
    tree = ast.parse(target.text)
    known = ModuleNames(tree)
    package = package_of(module, is_package=target.path.name == "__init__.py")
    i, j = marks.index(_BEGIN) + 1, marks.index(_FINISH)
    chunks, rest = _chunks(lines[i:j], tree, i + 1)
    for name, line in {**for_typing, **wanted}.items():
        have = known.origin(name, package)
        if have == line or (known.binds(name) and line == f"from {module_name(module)} import {name}"):
            continue  # it is there already
        same_package = have is not None and " as " not in have + line and have.startswith("import ") and line.startswith("import ")
        if (known.binds(name) and not same_package) or (not known.binds(name) and name in known.reads and name in BUILTINS):
            other = have or "its own or the built-in one"
            raise ValueError(f"{target.path} already uses the name {name!r} for something else ({other}); the moved code needs: {line}")
        chunks.append(_chunk(line, line) if name in wanted else _chunk(f"if TYPE_CHECKING:\n    {line}", "if TYPE_CHECKING:"))
    chunks.sort(key=lambda chunk: (chunk[0], chunk[1], chunk[2]))
    middle = "\n".join([*(text for _, _, text in chunks), *([rest] if rest else [])])
    return "\n".join([*lines[:i], *([middle] if middle else []), *lines[j:]])


# ---- rewriting names


def _replacements(flow: Flow, tree: ast.AST, text: str, mapping: Dict[str, str]) -> Dict[int, Tuple[Position, Position, str]]:
    """The edits that put ``mapping[name]`` in the place of every use of the variable, by the id of the name node. Raises ValueError for a use that cannot be
    replaced: only a plain name can stand after ``import ... as``, ``def``, ``except ... as``, in a pattern and before ``:=``."""
    lines = text.split("\n")
    walrus = {id(n.target) for n in ast.walk(tree) if isinstance(n, ast.NamedExpr)}
    edits: Dict[int, Tuple[Position, Position, str]] = {}
    for kind, name, line, ref in zip(flow.kinds, flow.names, flow.lines, flow.refs):
        if name not in mapping or kind in _NOT_THE_VARIABLE:
            continue
        if not isinstance(ref, ast.Name) or id(ref) in walrus or kind == REBIND:
            raise ValueError(f"{name!r} is bound at line {line} in a way that only a plain variable can be")
        if id(ref) in flow.in_fstring and sys.version_info < (3, 12):
            raise ValueError(f"{name!r} is used inside an f-string at line {line}, and before Python 3.12 the parser does not tell where")
        row = lines[ref.lineno - 1]
        ends = (char_col(row, ref.col_offset), char_col(row, int(ref.end_col_offset or 0)))
        edits[id(ref)] = ((ref.lineno, ends[0]), (ref.lineno, ends[1]), mapping[name])
    return edits


class _Replaced(ast.NodeTransformer):
    """The tree that the rewritten text has to give: the chosen name nodes as other expressions, relative imports as absolute ones."""

    def __init__(self, chosen: Dict[int, str], package: Optional[Sequence[str]] = None) -> None:
        self.chosen = chosen
        self.package = package

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """The expression for a chosen name."""
        if id(node) not in self.chosen:
            return node
        new: Any = ast.parse(self.chosen[id(node)], mode="eval").body
        if hasattr(new, "ctx"):
            new.ctx = node.ctx
        return new  # type: ignore[no-any-return]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        """The absolute form of a relative import."""
        if node.level and self.package is not None:
            node.module, node.level = absolute_module(node.level, node.module if node.module is not None else "", self.package), 0
        return node


def _dumped(nodes: Iterable[ast.AST], chosen: Dict[int, str], package: Optional[Sequence[str]] = None) -> List[str]:
    """The dump of each statement after :class:`_Replaced`; ``nodes`` themselves stay as they are."""
    memo: Dict[int, Any] = {}
    copies = copy.deepcopy(list(nodes), memo)
    rewrite = _Replaced({id(memo[ref]): text for ref, text in chosen.items()}, package)
    return [ast.dump(rewrite.visit(node)) for node in copies]


def rename_in_function(path: Union[str, Path], func: str, mapping: Dict[str, str]) -> int:
    """Rewrite every use of the local names in ``mapping`` inside ``func`` to the mapped expression (e.g.
    ``{"_hybrid_orth_pre_recipes": "recipes.hybrid_orth"}``), at the positions of the names, so comments and layout survive.

    ``func`` may be written ``Class.method``; a plain name that fits more than one function is refused, because which one is meant cannot be told.

    A name that ``func`` reads and that nothing binds any more, because :func:`apply_extraction` has moved its assignment onto a state object, is rewritten too.

    Refuses (``ValueError``) when a name is a parameter of ``func`` or no variable of it, is used by a nested function (a closure would still see the old name),
    appears inside an f-string before Python 3.12, is bound by an import, a definition, a handler, a pattern or a walrus, when the new name is taken, or when
    ``func`` calls ``locals``/``vars``/``eval``/``exec``. Afterwards the module must differ from before in these names only. Returns the number of occurrences
    rewritten.
    """
    source = SourceFile.read(path)
    tree = ast.parse(source.text, filename=str(path))
    places = _named(tree, func)
    exact = [place for place in places if place.name == func]
    if len(exact or places) > 1:
        raise ValueError(f"{func!r} names more than one function of {path}: {_listed(exact or places)}")
    fn = (exact or places)[0].node
    params = params_of(fn.args)
    if params & set(mapping):
        raise ValueError(f"parameters cannot be renamed: {sorted(params & set(mapping))}")
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SEES_VARIABLES:
            raise ValueError(f"{func} calls {node.func.id}() at line {node.lineno}; renaming locals would change what it sees")
    module = ModuleNames(tree)
    flow = Flow("function", fn.body, params=params, lazy_annotations=module.lazy_annotations)
    around = _Around(module, (exact or places)[0])
    of_others = set(mapping) - flow.own_names()
    unknown = sorted(name for name in of_others if name not in flow.names or name in around.names | BUILTINS or module.binds(name) or module.stars)
    if unknown:
        raise ValueError(f"{func} has no variables {unknown}")
    taken = sorted(new for new in mapping.values() if new in params or new in flow.names)
    if taken:
        raise ValueError(f"{func} already uses the names {taken}")
    shared = sorted({name for name, kind in zip(flow.names, flow.kinds) if name in mapping and kind in (CAPTURE, REBIND)})
    if shared:
        raise ValueError(f"nested functions of {func} use {shared}, and they would still see the old name")
    edits = _replacements(flow, fn, source.text, mapping)
    new_text = edited(source.text, edits.values())
    must_compile(new_text, path)
    if [ast.dump(node) for node in ast.parse(new_text).body] != _dumped(tree.body, {ref: new for ref, (_, _, new) in edits.items()}):
        raise ValueError(f"nothing was written: putting {mapping} into {func} would change more than the names")
    source.write(new_text)
    return len(edits)


def _to_state(text: str, names: Iterable[str], state: str) -> str:
    """``name`` -> ``state.name`` for the given names wherever they are variables of the code itself (comments and layout untouched). Attribute names
    (``obj.name``), keyword-argument names (``f(name=...)``) and what a comprehension or a nested function calls by the same name are left alone."""
    tree = ast.parse(text)
    return edited(text, _replacements(Flow("function", tree.body), tree, text, {name: f"{state}.{name}" for name in names}).values())


# ---- applying a plan


def _docstring(doc: str) -> str:
    """``doc`` as the literal of a docstring."""
    safe = doc.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return f'"""{safe[:-1]}\\""""' if safe.endswith('"') and not safe.endswith('\\"') else f'"""{safe}"""'


class _Helper(NamedTuple):
    """The new function and its call."""

    source: str
    call: str


def _write_helper(plan: ExtractionPlan, block: _Block, names: _Names, name: str, module: str, state_names: Set[str], state: str, doc: str) -> _Helper:
    """The text of the helper, whose statements are proved to be those of the block, and the call that takes their place."""
    is_package = plan.path.name == "__init__.py"
    package = package_of(module, is_package=is_package)
    flow = names.flow
    on_state = state_names & names.own
    events = zip(flow.refs, flow.names, flow.kinds, flow.inside)
    refs = {id(ref): name for ref, name, kind, inside in events if inside and name in on_state and kind not in _NOT_THE_VARIABLE}
    used = set(refs.values())
    both = sorted(n for n in used if names.module.binds(n) or n in BUILTINS)
    if both:
        raise ValueError(f"{both} cannot live on {state!r}: the module has such names too, and that is what the rest of {plan.func} would read then")
    if used and state not in names.reach.names(names.always) and state not in names.around.certain | names.module.always:
        raise ValueError(f"{plan.func} has no {state!r} at the block that could hold {sorted(used)}")
    if used and state in names.of_kind(STORE, UNBIND):
        raise ValueError(f"the block binds {state!r} itself, so it cannot be the state object")
    lines = plan.source.split("\n")
    top = lines[first_line(block.stmts[0]) - 1]
    indent = top[: len(top) - len(top.lstrip())]
    inside = {n - plan.start + 1 for n in string_lines(plan.source)}
    body = shifted("\n".join(lines[plan.start - 1 : plan.end]), indent, "", inside) + "\n"
    body = absolutise_relative_imports(body, module, is_package=is_package)
    if used:
        body = _to_state(body, used, state)
    lazy = "".join(absolutise_relative_imports(line + "\n", module, is_package=is_package) for line in plan.lazy_imports)
    if lazy:
        body = lazy + "\n" + body
    # a state local that carries the parameter's own name is the state object itself: it stays a plain parameter (rewriting it would give st.st)
    ins = [n for n in plan.inputs if n not in used and not (used and n == state)]
    ins = [n for n in ("self", "cls") if n in ins] + [n for n in ins if n not in ("self", "cls")]  # the receiver reads first
    outs = [n for n in plan.outputs if n not in used]
    params = ", ".join(([state] if used else []) + ins)
    source = f"def {name}({params}):\n    {_docstring(doc)}\n" + shifted(body, "", "    ", string_lines(body))
    source = source.rstrip("\n") + "\n" + (f"    return {', '.join(outs)}\n" if outs else "")
    must_compile(source, f"the helper {name}")
    made: Any = ast.parse(source).body[0]
    moved = made.body[1 + len(plan.lazy_imports) : len(made.body) - bool(outs)]
    if [ast.dump(node) for node in moved] != _dumped(block.stmts, {ref: f"{state}.{n}" for ref, n in refs.items()}, package):
        raise ValueError(f"nothing was written: lines {plan.start}-{plan.end} would mean something else in {name}")
    call = f"{name}({params})"
    return _Helper(source, indent + (", ".join(outs) + " = " + call if outs else call))


def _evaluates_annotations(stmts: Iterable[ast.AST]) -> bool:
    """Whether the statements hold a function or class with annotations, which are evaluated or not depending on the module that they stand in."""
    for node in (n for st in stmts for n in ast.walk(st)):
        if isinstance(node, FUNCTIONS):
            every = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *filter(None, (node.args.vararg, node.args.kwarg))]
            if node.returns is not None or any(arg.annotation is not None for arg in every):
                return True
        if isinstance(node, ast.ClassDef) and any(isinstance(n, ast.AnnAssign) for n in own_level(node.body)):
            return True
    return False


def _receiving(plan: ExtractionPlan, tree: ast.Module, path: Path) -> SourceFile:
    """The module that gets the helper: the one that is there, or a new one with the line ends and ``__future__`` imports of the source."""
    if path.exists():
        if os.path.samefile(path, plan.path):
            raise ValueError(f"the helper needs a module of its own, and {path} is the one that it comes from")
        return SourceFile.read(path)
    special = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    future = [f"from __future__ import {', '.join(a.name for a in n.names)}\n\n" for n in special]
    text = f'"""Stages of ``{plan.func}``."""\n\n{"".join(future)}{_BEGIN}\n{_FINISH}\n'
    return SourceFile(path, text, ends=(SourceFile.read(plan.path).newline,))


def apply_extraction(
    plan: ExtractionPlan,
    helper: str,
    target_path: Union[str, Path],
    target_module: str,
    *,
    core_module: str,
    state_names: Optional[Iterable[str]] = None,
    state_param: str = "st",
    doc: Optional[str] = None,
) -> "ExtractionResult":
    """Move the planned statements into ``helper`` at the end of ``target_path`` and call it in their place.

    ``core_module`` is the name of the module at ``plan.path``, ``target_module`` that of the one at ``target_path``, which is made if it does not exist yet. An
    existing one needs the two marker lines between which the imports of the moved code go.

    ``state_names``: plan inputs/outputs that live on a state object passed as ``state_param`` (read and written as
    ``st.name`` in the helper, neither passed nor returned); the call site passes the state object under the same name.

    Returns the call inserted and the helper's source. Raises ``ValueError``, with both files as they were, on a plan with problems, when the file has changed
    since the plan was made, when a name is taken where it is needed, and when the result would not compile or not hold the statements of the block.
    """
    if plan.problems:
        raise ValueError("; ".join(plan.problems))
    source = SourceFile.read(plan.path)
    if source.text != plan.source:
        raise ValueError(f"{plan.path} has changed since the extraction of lines {plan.start}-{plan.end} was planned; plan it again")
    tree = ast.parse(source.text)
    block = _find_block(tree, source.text, plan.func, plan.start, plan.end)
    if isinstance(block, str):
        raise ValueError(block)
    module = ModuleNames(tree)
    names = _Names(module, block)
    if not helper.isidentifier() or keyword.iskeyword(helper) or helper in names.flow.names or helper in names.params:
        raise ValueError(f"{plan.func} cannot call the helper {helper!r}: it is no name, or the function uses it already")
    doc = doc if doc is not None else f"Stage of ``{plan.func}``."
    made = _write_helper(plan, block, names, helper, core_module, set(state_names or ()) - {state_param}, state_param, doc)

    target = _receiving(plan, tree, Path(target_path))
    there = ModuleNames(ast.parse(target.text))
    if there.binds(helper):
        raise ValueError(f"{target_path} already has a {helper!r}")
    if there.lazy_annotations != module.lazy_annotations and _evaluates_annotations(block.stmts):
        raise ValueError(f"{target_path} and {plan.path} do not both have (or lack) `from __future__ import annotations`, and the block holds annotations")
    is_package = plan.path.name == "__init__.py"
    wanted = {n: _import_line(module, n, core_module, is_package=is_package) for n in plan.module_names}
    for_typing = {n: _import_line(module, n, core_module, is_package=is_package) for n in plan.typing_names}
    if for_typing:
        wanted.setdefault("TYPE_CHECKING", "from typing import TYPE_CHECKING")
    target_text = _merged_imports(target, target_module, wanted, for_typing).rstrip("\n") + "\n\n\n" + made.source

    lines = source.text.split("\n")
    indent = made.call[: len(made.call) - len(made.call.lstrip())]
    source_text = "\n".join([*lines[: plan.start - 1], f"{indent}from {target_module} import {helper}", made.call, *lines[plan.end :]])
    must_compile(target_text, target_path)
    must_compile(source_text, plan.path)
    write_two(target.path, target.encoded(target_text), plan.path, source.encoded(source_text))
    return ExtractionResult(call=made.call, helper_source=made.source)
