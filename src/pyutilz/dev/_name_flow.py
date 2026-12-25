"""What a piece of Python does to names: which ones it reads, binds and unbinds, in which order, and where control goes in between.

Moving code is safe only when every name means the same at the new place, and "is it read, is it assigned" does not answer that: the body of a loop runs no
times or twice, an exception leaves a ``try`` body in the middle, a nested function reads a variable when it is called and not where it is written down.
:class:`Flow` walks the statements of ONE scope in evaluation order and records each event as a node of a control flow graph. What the tools of this package
want to know (what is bound at this point on every way to it, who still reads this value) is then answered by following the graph.

Taken for granted, because the source does not tell: a context manager lets exceptions through unless its name or its definition in the same module says
otherwise (:func:`swallows_by_name`), and ``sorted(..., key=lambda ...)``, ``sum(x for x in ...)`` and their like are done with the function or the generator
when they return.
"""

from __future__ import annotations

import ast
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple

LOAD = "load"  # the value is needed now
STORE = "store"  # the name is bound now
UNBIND = "unbind"  # the name is unbound now
CAPTURE = "capture"  # a function made here reads the name whenever it runs
REBIND = "rebind"  # a function made here binds the name whenever it runs (``nonlocal``, and ``global`` seen from the module)
MENTION = "mention"  # the name stands in an annotation that nothing evaluates here
GLOBAL_LOAD = "global load"  # the module's name is read, whatever the scope itself binds
GLOBAL_STORE = "global store"  # the module's name is bound or unbound
STEP = "step"  # something that can raise and that can call any function: a call, an operator, an attribute, an iteration
LABEL = "label"  # a place that control comes to from elsewhere
ENTER = "enter"  # the block that the caller asked about begins
LEAVE = "leave"  # ... and ends

OUT = -1  # where an exception goes that nothing in this scope takes

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

_AT_ONCE = frozenset(("all", "any", "dict", "frozenset", "list", "max", "min", "set", "sorted", "sum", "tuple"))
_AT_ONCE_METHODS = frozenset(("extend", "join", "sort"))
_SWALLOWING = frozenset(("suppress", "raises", "assertRaises", "assertRaisesRegex"))


class Event(NamedTuple):
    """One thing that happens to one name; ``ref`` is the node of the tree that carries the name."""

    kind: str
    name: str
    line: int
    ref: Optional[ast.AST]


class _Hidden:
    """The names of a comprehension or of a class body: inside it they are not the names of the scope around it."""

    __slots__ = ("is_class", "names", "seen")

    def __init__(self, names: Set[str], *, is_class: bool) -> None:
        self.names = names
        self.is_class = is_class
        self.seen: Set[str] = set()  # of a class body: what is bound so far


class _Loop:
    """A loop: where ``continue`` goes, and the places that leave it by ``break``."""

    __slots__ = ("breaks", "head")

    def __init__(self, head: int) -> None:
        self.head = head
        self.breaks: List[int] = []


class _Final:
    """A ``finally``: where exceptions and jumps come in, and the jumps that go on after it."""

    __slots__ = ("entry", "jumps")

    def __init__(self, entry: int) -> None:
        self.entry = entry
        self.jumps: List[str] = []


def first_line(node: ast.AST) -> int:
    """The line where the text of a statement begins: that of its first decorator, if it has one."""
    lines = [d.lineno for d in getattr(node, "decorator_list", [])]
    return int(min([getattr(node, "lineno", 0), *lines]))


def params_of(args: ast.arguments) -> Set[str]:
    """Every parameter name of a function or lambda signature."""
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, *([args.vararg] if args.vararg else []), *([args.kwarg] if args.kwarg else [])]
    return {a.arg for a in every}


def called_name(node: ast.AST) -> str:
    """The last part of the name of what is called: ``run`` for ``run``, ``a.run`` and ``a.b().run``; empty when it has none."""
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


def swallows_by_name(node: ast.expr) -> bool:
    """Whether a context manager is one of the known ones that end an exception (``contextlib.suppress``, ``pytest.raises``)."""
    return isinstance(node, ast.Call) and called_name(node.func) in _SWALLOWING


def is_type_checking(node: ast.expr) -> bool:
    """Whether a condition is ``TYPE_CHECKING``, which is false whenever the program runs."""
    return called_name(node) == "TYPE_CHECKING"


def has_lazy_annotations(tree: ast.Module) -> bool:
    """Whether ``from __future__ import annotations`` keeps the annotations of the module from being evaluated."""
    return any(isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names) for n in tree.body)


def bound_by_import(node: ast.AST) -> Iterator[Tuple[str, ast.alias]]:
    """The names that an import statement binds, each with its alias node; a star import binds none that can be seen."""
    for alias in getattr(node, "names", []):
        if alias.name != "*":
            name = alias.asname if alias.asname else alias.name if isinstance(node, ast.ImportFrom) else alias.name.split(".")[0]
            yield name, alias


def own_parts(node: ast.AST) -> List[ast.AST]:
    """The parts of ``node`` that run in the scope where it stands: of a function or class its decorators, defaults and bases, not its body."""
    if isinstance(node, (*FUNCTIONS, ast.Lambda)):
        return [*getattr(node, "decorator_list", []), *node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *(k.value for k in node.keywords)]
    return list(ast.iter_child_nodes(node))


def own_level(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """``nodes`` and everything below them that runs in the same scope (see :func:`own_parts`)."""
    for node in nodes:
        yield node
        yield from own_level(own_parts(node))


def _constant(test: ast.expr) -> Optional[bool]:
    """The outcome of a condition that is a constant (``while True``), otherwise None."""
    return bool(test.value) if isinstance(test, ast.Constant) else None


def _pattern_names(pattern: ast.AST) -> List[Tuple[str, ast.AST]]:
    """The names that a ``match`` pattern binds, in the order of the text."""
    out: List[Tuple[str, ast.AST]] = []
    for attr in ("name", "rest"):  # MatchAs and MatchStar, MatchMapping
        name = getattr(pattern, attr, None)
        if isinstance(name, str):
            out.append((name, pattern))
    return [entry for child in ast.iter_child_nodes(pattern) for entry in _pattern_names(child)] + out


class Flow(ast.NodeVisitor):
    """The control flow graph of one scope: ``kinds[i]``, ``names[i]`` and ``lines[i]`` say what happens at node ``i``, ``next[i]`` where control goes then.

    ``caught[i]`` is the node to which an exception raised at ``i`` goes, :data:`OUT` when it leaves the scope, None when ``i`` cannot raise.

    Args:
        scope: ``"module"`` or ``"function"``.
        nodes: the statements of the scope (single expressions do as well).
        params: the names that are bound from the start.
        lazy_annotations: whether the annotations of definitions are left unevaluated.
        block: first and last statement of a block; the nodes of what is between them are marked in ``inside``.
        swallows: tells of a context manager whether it can end an exception.
    """

    def __init__(
        self,
        scope: str,
        nodes: Iterable[ast.AST],
        *,
        params: Iterable[str] = (),
        lazy_annotations: bool = False,
        block: Optional[Tuple[ast.AST, ast.AST]] = None,
        swallows: Callable[[ast.expr], bool] = swallows_by_name,
    ) -> None:
        nodes = list(nodes)
        self.scope = scope
        self.params = frozenset(params)
        self.lazy_annotations = lazy_annotations
        self.kinds: List[str] = []
        self.names: List[str] = []
        self.lines: List[int] = []
        self.refs: List[Optional[ast.AST]] = []
        self.next: List[List[int]] = []
        self.caught: List[Optional[int]] = []
        self.inside: List[bool] = []
        self.in_fstring: Set[int] = set()  # ids of the name nodes that stand in an f-string
        self.stars: List[int] = []  # the lines of ``from x import *``
        self.declared_global: Set[str] = set()
        self.declared_nonlocal: Set[str] = set()
        for n in own_level(nodes):
            if isinstance(n, ast.Global):
                self.declared_global.update(n.names)
            elif isinstance(n, ast.Nonlocal):
                self.declared_nonlocal.update(n.names)
        self.here: List[int] = []  # the nodes after which control comes to the next one
        self._block = block
        self._swallows = swallows
        self._in_block = False
        self._handler = OUT
        self._frames: List[Any] = []
        self._hidden: List[_Hidden] = []
        self._private: List[str] = []  # the ``as`` names of the handlers around
        self._unlisted: Set[int] = set()
        self._copies: Set[int] = set()
        self._at_once: Set[int] = set()
        self._copying = False  # a second copy of a ``finally`` body
        self._later = False  # in the part of a generator expression that runs when somebody asks for its elements
        self._fstrings = 0
        self._node(LABEL)
        self.statements(nodes)
        self.end = self._node(LABEL)  # control comes here from the last statement

    # ---- the graph

    def _node(self, kind: str, name: str = "", line: int = 0, ref: Optional[ast.AST] = None, *, raises: bool = False, linked: bool = True) -> int:
        """Append a node; with ``linked`` control comes to it from ``here`` and goes on after it."""
        n = len(self.kinds)
        self.kinds.append(kind)
        self.names.append(name)
        self.lines.append(line)
        self.refs.append(ref)
        self.next.append([])
        self.caught.append(self._handler if raises else None)
        self.inside.append(self._in_block)
        if self._copying:
            self._copies.add(n)
        if name in self._private:
            self._unlisted.add(n)
        if linked:
            for p in self.here:
                self.next[p].append(n)
            self.here = [n]
        return n

    def _step(self, node: ast.AST) -> None:
        """Something happens that can raise and can run any code."""
        if not self._later:
            self._node(STEP, line=getattr(node, "lineno", 0), raises=True)

    def _goto(self, target: int) -> None:
        """Control goes to ``target``; what follows in the text is not reached from here."""
        self._can_go(target)
        self.here = []

    def _can_go(self, target: int) -> None:
        """Control goes to ``target`` or on."""
        for p in self.here:
            self.next[p].append(target)

    def _join(self, *places: List[int]) -> None:
        """Control goes on from any of the places."""
        self.here = list(dict.fromkeys(p for group in places for p in group))

    def _jump(self, kind: str) -> None:
        """``break``, ``continue`` or ``return``: through the ``finally`` bodies on the way."""
        for frame in reversed(self._frames):
            if isinstance(frame, _Final):
                frame.jumps.append(kind)
                self._goto(frame.entry)
                return
            if kind == "continue":
                self._goto(frame.head)
                return
            if kind == "break":
                frame.breaks.extend(self.here)
                break
        self.here = []

    def _finally(self, body: Callable[[], None], final: Callable[[], None]) -> None:
        """Run ``body``, and ``final`` whichever way control leaves it: once for the ordinary way, once for exceptions and jumps."""
        frame = _Final(self._node(LABEL, linked=False))
        self._can_go(frame.entry)  # an interruption can come before the first statement has done anything
        outer, self._handler = self._handler, frame.entry
        self._frames.append(frame)
        body()
        self._frames.pop()
        self._handler = outer
        final()
        ordinary = self.here
        was, self._copying = self._copying, True
        self.here = [frame.entry]
        final()
        after = self.here
        self._raise_on()
        for kind in dict.fromkeys(frame.jumps):
            self.here = list(after)
            self._jump(kind)
        self._copying = was
        self.here = ordinary

    def _raise_on(self) -> None:
        """The exception that brought control here goes on to the next handler."""
        if self._handler != OUT:
            self._goto(self._handler)
        self.here = []

    # ---- names

    def _owner(self, name: str, *, from_function: bool) -> Optional[_Hidden]:
        """The comprehension or class body that ``name`` belongs to, None when it is a name of this scope (or of one around it)."""
        crossed = from_function  # neither a function nor a comprehension sees the names of the class body around it
        for hidden in reversed(self._hidden):
            if hidden.is_class:
                if not crossed and name in hidden.names:
                    return hidden
            elif name in hidden.names:
                return hidden
            else:
                crossed = True
        return None

    def _name(self, kind: str, name: str, ref: Optional[ast.AST], line: Optional[int] = None, *, from_function: bool = False) -> None:
        """Record what happens to ``name``, unless it belongs to a scope nested in this one. ``from_function``: a function nested here does it."""
        line = line if line is not None else int(getattr(ref, "lineno", 0))
        if self._later and kind == LOAD:
            kind = CAPTURE
        if kind not in (GLOBAL_LOAD, GLOBAL_STORE):
            if name == "__class__" and from_function and any(h.is_class for h in self._hidden):
                return  # the class around the method, which moves along with it
            owner = self._owner(name, from_function=from_function)
            if owner is not None:
                if owner.is_class and kind in (STORE, UNBIND):
                    owner.seen.add(name)
                if not owner.is_class or kind != LOAD or name in owner.seen:
                    return
                kind = GLOBAL_LOAD  # a class body that binds a name reads the module's one until then
            elif name in self.declared_global:
                kind = GLOBAL_LOAD if kind in (LOAD, CAPTURE) else GLOBAL_STORE if kind != MENTION else MENTION
        if self.scope == "module":  # here the module's names are the own ones
            kind = {GLOBAL_LOAD: LOAD, GLOBAL_STORE: STORE}.get(kind, kind)
        if self._fstrings and ref is not None:
            self.in_fstring.add(id(ref))
        self._node(kind, name, line, ref, raises=kind in (LOAD, GLOBAL_LOAD))

    def _bind(self, target: ast.AST) -> None:
        """The value at hand is assigned to ``target``."""
        if isinstance(target, ast.Name):
            self._name(STORE, target.id, target)
        elif isinstance(target, ast.Starred):
            self._bind(target.value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            self._step(target)
            for part in target.elts:
                self._bind(part)
        else:
            self._parts(target)
            self._step(target)

    def _parts(self, target: ast.AST) -> None:
        """What an attribute or an item is an attribute or an item of."""
        for attr in ("value", "slice"):
            part = getattr(target, attr, None)
            if part is not None:
                self.visit(part)

    def _nested(self, inner: "Flow", *, at_once: bool = False) -> None:
        """Take over what the function ``inner`` does to names that are not its own: when it runs, or right now."""
        start = list(self.here)
        for ev in inner.outward():
            kind = ev.kind
            if self.scope == "module":
                kind = {GLOBAL_LOAD: CAPTURE, GLOBAL_STORE: REBIND}.get(kind, kind)
            if at_once:
                kind = {CAPTURE: LOAD, REBIND: STORE}.get(kind, kind)
            self._name(kind, ev.name, ev.ref, ev.line, from_function=True)
        if at_once:
            self._join(self.here, start)
        self.in_fstring |= inner.in_fstring

    def own_names(self) -> Set[str]:
        """The names that belong to this scope: its parameters and everything it binds and does not declare to be somebody else's."""
        bound = {self.names[n] for n, kind in enumerate(self.kinds) if kind in (STORE, UNBIND)}
        return (bound | self.params) - self.declared_global - self.declared_nonlocal

    def outward(self) -> Iterator[Event]:
        """What a function with this body does, each time it runs, to names that are not its own."""
        own = self.own_names()
        for n, kind in enumerate(self.kinds):
            name = self.names[n]
            if n in self._copies:
                continue
            if kind in (LOAD, CAPTURE, MENTION, REBIND) and name not in own:
                yield Event(CAPTURE if kind == LOAD else kind, name, self.lines[n], self.refs[n])
            elif kind in (STORE, UNBIND) and name in self.declared_nonlocal:
                yield Event(REBIND, name, self.lines[n], self.refs[n])
            elif kind in (GLOBAL_LOAD, GLOBAL_STORE):
                yield Event(kind, name, self.lines[n], self.refs[n])

    def events(self) -> Iterator[Event]:
        """The events of all names, each once, in evaluation order. What happens to the ``as`` name of a handler inside that handler is left out."""
        for n, kind in enumerate(self.kinds):
            if self.names[n] and n not in self._unlisted and n not in self._copies:
                yield Event(kind, self.names[n], self.lines[n], self.refs[n])

    # ---- statements

    def statements(self, nodes: Iterable[ast.AST]) -> None:
        """One statement after the other; the block that the caller asked about gets its marks."""
        for node in nodes:
            if self._block is not None and node is self._block[0]:
                self._node(ENTER)
                self._in_block = True
            self.visit(node)
            if self._block is not None and node is self._block[1]:
                self._in_block = False
                self._node(LEAVE)

    def visit_Assign(self, node: ast.Assign) -> None:
        """The value, then its targets from left to right."""
        self.visit(node.value)
        for target in node.targets:
            self._bind(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """``x: int = 1`` binds like an assignment, ``x: int`` alone binds nothing. The annotation of a local variable is never evaluated."""
        if node.value is not None:
            self.visit(node.value)
            self._bind(node.target)
        elif not isinstance(node.target, ast.Name):
            self._parts(node.target)
        in_class = bool(self._hidden) and self._hidden[-1].is_class
        self._annotation(node.annotation, evaluated=self.scope == "module" or in_class)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        """``x += v`` reads ``x`` first, then ``v``, and binds ``x`` at the end."""
        if isinstance(node.target, ast.Name):
            self._name(LOAD, node.target.id, node.target)
        else:
            self._parts(node.target)
            self._step(node)
        self.visit(node.value)
        self._step(node)
        if isinstance(node.target, ast.Name):
            self._name(STORE, node.target.id, node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        """A walrus binds a name of the scope around the comprehension that it stands in."""
        self.visit(node.value)
        hidden, self._hidden = self._hidden, [h for h in self._hidden if h.is_class]
        self._name(REBIND if self._later else STORE, node.target.id, node.target)
        self._hidden = hidden

    def visit_Delete(self, node: ast.Delete) -> None:
        """``del x`` needs ``x`` to be there and unbinds it."""
        pending: List[ast.AST] = list(node.targets)
        while pending:
            target = pending.pop(0)
            if isinstance(target, ast.Name):
                self._name(LOAD, target.id, target)
                self._name(UNBIND, target.id, target)
            elif isinstance(target, (ast.Tuple, ast.List)):
                pending = [*target.elts, *pending]
            else:
                self._parts(target)
                self._step(target)

    def visit_Import(self, node: ast.stmt) -> None:
        """An import binds the first part of the name, or the name after ``as``."""
        self._step(node)
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            self.stars.append(node.lineno)
        for name, alias in bound_by_import(node):
            self._step(node)
            self._name(STORE, name, alias, node.lineno)

    visit_ImportFrom = visit_Import  # noqa: N815 -- names that ast.NodeVisitor looks for

    def visit_Global(self, node: ast.stmt) -> None:
        """``global`` and ``nonlocal`` do nothing by themselves; what they declare was collected before."""

    visit_Nonlocal = visit_Global  # noqa: N815

    def visit_If(self, node: ast.If) -> None:
        """Either the one body or the other; a constant condition leaves only one, and what is for type checkers never runs."""
        self._truth(node.test)
        outcome = False if is_type_checking(node.test) else _constant(node.test)
        start = list(self.here)
        self.here = [] if outcome is False else list(start)
        self.statements(node.body)
        ends = self.here
        self.here = [] if outcome is True else start
        self.statements(node.orelse)
        self._join(ends, self.here)

    def _looped(self, body: List[ast.stmt], head: int) -> List[int]:
        """The body of a loop, after which control is back at ``head``. Returns the places that ``break`` leaves it from."""
        frame = _Loop(head)
        self._frames.append(frame)
        self.statements(body)
        self._goto(head)
        self._frames.pop()
        return frame.breaks

    def visit_While(self, node: ast.While) -> None:
        """The condition, the body, the condition again."""
        head = self._node(LABEL)
        self._truth(node.test)
        out = [] if _constant(node.test) is True else list(self.here)
        breaks = self._looped(node.body, head)
        self.here = out
        self.statements(node.orelse)
        self._join(self.here, breaks)

    def visit_For(self, node: Any) -> None:
        """The iterable once; then the next element, the target and the body as long as there are elements."""
        self.visit(node.iter)
        self._step(node)
        head = self._node(LABEL)
        self._step(node)
        out = list(self.here)
        self._bind(node.target)
        breaks = self._looped(node.body, head)
        self.here = out
        self.statements(node.orelse)
        self._join(self.here, breaks)

    visit_AsyncFor = visit_For  # noqa: N815

    def visit_With(self, node: Any) -> None:
        """Each context manager with its ``as`` name, then the body."""
        self._with_items(node, 0)

    visit_AsyncWith = visit_With  # noqa: N815

    def _with_items(self, node: Any, k: int) -> None:
        """The context managers from the ``k``-th on, and the body inside them."""
        if k == len(node.items):
            self.statements(node.body)
            return
        item = node.items[k]
        self.visit(item.context_expr)
        self._step(node)
        ends = self._node(LABEL, linked=False) if self._swallows(item.context_expr) else None
        outer = self._handler
        if ends is not None:
            self._handler = ends
        if item.optional_vars is not None:
            self._bind(item.optional_vars)
        self._with_items(node, k + 1)
        self._handler = outer
        self._step(node)
        if ends is not None:  # the exception goes on, or the statement after the ``with`` follows
            after = self.here
            self.here = [ends]
            self._step(node)
            self._join(after, self.here)

    def visit_Try(self, node: Any) -> None:
        """The body, its handlers, ``else`` and ``finally``."""
        if node.finalbody:
            self._finally(lambda: self._handled(node), lambda: self.statements(node.finalbody))
        else:
            self._handled(node)

    visit_TryStar = visit_Try  # noqa: N815

    def _handled(self, node: Any) -> None:
        """A ``try`` without its ``finally``."""
        outer = self._handler
        dispatch = outer
        if node.handlers:
            dispatch = self._node(LABEL, linked=False)
            self._can_go(dispatch)
        self._handler = dispatch
        self.statements(node.body)
        self._handler = outer
        self.statements(node.orelse)
        ends = [self.here]
        if node.handlers:
            self.here = [dispatch]
            for handler in node.handlers:
                if handler.type is not None:
                    self.visit(handler.type)
                    self._step(handler)
                unmatched = list(self.here) if handler.type is not None and called_name(handler.type) != "BaseException" else []
                self._handler_body(handler)
                ends.append(self.here)
                self.here = unmatched
            self._raise_on()
        self._join(*ends)

    def _handler_body(self, handler: ast.ExceptHandler) -> None:
        """The body of a handler; its ``as`` name is unbound afterwards, whichever way control leaves it."""
        name = handler.name
        if not name:
            self.statements(handler.body)
            return
        self._private.append(name)
        self._name(STORE, name, handler)
        self._finally(lambda: self.statements(handler.body), lambda: self._name(UNBIND, name, handler))
        self._private.pop()

    def visit_Match(self, node: Any) -> None:
        """The first case that fits. A pattern binds its names when all of it fits, before its guard is looked at."""
        self.visit(node.subject)
        ends: List[List[int]] = []
        for case in node.cases:
            if getattr(case.pattern, "pattern", case) is None:  # ``case _`` and ``case name`` fit everything
                missed: List[int] = []
            else:
                for part in ast.walk(case.pattern):
                    if isinstance(part, ast.Name):  # of a class or of a dotted constant; what a pattern binds is no such node
                        self._name(LOAD, part.id, part)
                self._step(case.pattern)
                missed = list(self.here)
            for name, ref in _pattern_names(case.pattern):
                self._name(STORE, name, ref)
            if case.guard is not None:
                self._truth(case.guard)
                missed += self.here
            self.statements(case.body)
            ends.append(self.here)
            self.here = missed
        self._join(*ends, self.here)

    def visit_Return(self, node: ast.Return) -> None:
        """The value, then out of the function."""
        if node.value is not None:
            self.visit(node.value)
        self._jump("return")

    def visit_Break(self, node: ast.Break) -> None:  # unused-ok: the visitor interface passes the node
        """Behind the loop."""
        self._jump("break")

    def visit_Continue(self, node: ast.Continue) -> None:  # unused-ok: the visitor interface passes the node
        """To the next pass of the loop."""
        self._jump("continue")

    def visit_Raise(self, node: ast.Raise) -> None:
        """To the handler."""
        self.generic_visit(node)
        self._step(node)
        self.here = []

    def visit_Assert(self, node: ast.Assert) -> None:
        """The condition; when it is false, the message and an exception."""
        self._truth(node.test)
        start = list(self.here)
        if node.msg is not None:
            self.visit(node.msg)
        self._step(node)
        self.here = start

    # ---- definitions

    def _annotation(self, annotation: Optional[ast.expr], *, evaluated: bool) -> None:
        """The names of an annotation: read now when it is evaluated, otherwise only mentioned, as are those in its quoted parts."""
        if annotation is None:
            return
        quoted: List[ast.AST] = []
        literal = {id(n) for s in ast.walk(annotation) if isinstance(s, ast.Subscript) and called_name(s.value) == "Literal" for n in ast.walk(s)}
        for part in ast.walk(annotation):
            if isinstance(part, ast.Constant) and isinstance(part.value, str) and id(part) not in literal:
                try:
                    quoted.append(ast.parse(part.value, mode="eval"))
                except (SyntaxError, ValueError):  # best-effort: a text that is no annotation names nothing
                    continue
        if evaluated and not self.lazy_annotations:
            self.visit(annotation)
        else:
            quoted.append(annotation)
        for tree in quoted:
            for part in ast.walk(tree):
                if isinstance(part, ast.Name):
                    self._name(MENTION, part.id, part if tree is annotation else None, int(annotation.lineno))

    def _signature(self, args: ast.arguments) -> None:
        """The defaults of a signature, which are evaluated where the function is made."""
        for default in [*args.defaults, *(d for d in args.kw_defaults if d is not None)]:
            self.visit(default)

    def _type_params(self, node: ast.AST) -> Set[str]:
        """The names in the brackets of ``def f[T](...)``."""
        return {p.name for p in getattr(node, "type_params", [])}

    def visit_FunctionDef(self, node: Any) -> None:
        """Decorators, defaults and annotations now, the name, and the body whenever the function runs."""
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._signature(node.args)
        type_params = self._type_params(node)
        if type_params:
            self._hidden.append(_Hidden(type_params, is_class=False))
        a = node.args
        for arg in [*a.posonlyargs, *a.args, *([a.vararg] if a.vararg else []), *a.kwonlyargs, *([a.kwarg] if a.kwarg else [])]:
            self._annotation(arg.annotation, evaluated=True)
        self._annotation(node.returns, evaluated=True)
        if type_params:
            self._hidden.pop()
        if node.decorator_list:
            self._step(node)
        self._name(STORE, node.name, node)
        self._nested(self._scope_of(node.body, params_of(node.args) | type_params))

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def _scope_of(self, body: Sequence[ast.AST], params: Set[str]) -> "Flow":
        """The flow of a function nested in this scope."""
        return Flow("function", body, params=params, lazy_annotations=self.lazy_annotations, swallows=self._swallows)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Defaults now, the body when the function runs."""
        self._signature(node.args)
        self._nested(self._scope_of([node.body], params_of(node.args)), at_once=id(node) in self._at_once)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Decorators, bases and the body now; the names that the body binds are attributes of the class."""
        for part in [*node.decorator_list, *node.bases, *(k.value for k in node.keywords)]:
            self.visit(part)
        self._hidden.append(_Hidden(self._scope_of(node.body, set()).own_names(), is_class=True))
        self.statements(node.body)
        self._hidden.pop()
        self._step(node)
        self._name(STORE, node.name, node)

    def visit_TypeAlias(self, node: Any) -> None:
        """``type X = ...`` binds ``X`` and evaluates the rest when somebody asks for it."""
        was, self._later = self._later, True
        self._hidden.append(_Hidden(self._type_params(node), is_class=False))
        self.visit(node.value)
        self._hidden.pop()
        self._later = was
        self._bind(node.name)

    # ---- expressions

    def visit_Name(self, node: ast.Name) -> None:
        """A read; whoever binds a name goes through :meth:`_bind`."""
        self._name(LOAD, node.id, node)

    def _truth(self, test: ast.expr) -> None:
        """A condition: asking an object whether it is true can run code of its class."""
        self.visit(test)
        plain = isinstance(test, ast.Constant) or (isinstance(test, ast.Compare) and all(isinstance(op, (ast.Is, ast.IsNot)) for op in test.ops))
        if not plain:
            self._step(test)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        """``a and b`` looks at ``b`` only when ``a`` does not decide."""
        decided: List[int] = []
        for k, value in enumerate(node.values):
            if k:
                decided += self.here
            self._truth(value)
        self._join(self.here, decided)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        """One of the two."""
        self._truth(node.test)
        start = list(self.here)
        self.visit(node.body)
        ends = self.here
        self.here = start
        self.visit(node.orelse)
        self._join(ends, self.here)

    def visit_Compare(self, node: ast.Compare) -> None:
        """``a < b < c`` looks at ``c`` only when ``a < b`` is true."""
        self.visit(node.left)
        decided: List[int] = []
        for k, (op, right) in enumerate(zip(node.ops, node.comparators)):
            if k:
                decided += self.here
            self.visit(right)
            if not isinstance(op, (ast.Is, ast.IsNot)):
                self._step(node)
        self._join(self.here, decided)

    def _operands(self, node: ast.AST) -> None:
        """The parts from left to right, then the operation itself."""
        self.generic_visit(node)
        self._step(node)

    visit_BinOp = visit_Attribute = visit_Subscript = visit_Starred = _operands  # noqa: N815
    visit_Await = visit_Yield = visit_YieldFrom = visit_FormattedValue = visit_Interpolation = _operands  # noqa: N815

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        """The operand, then the operation; the sign of a number is part of the number."""
        self.visit(node.operand)
        if not isinstance(node.operand, ast.Constant):
            self._step(node)

    def visit_Call(self, node: ast.Call) -> None:
        """The function, its arguments, the call."""
        name = called_name(node.func)
        if name in (_AT_ONCE if isinstance(node.func, ast.Name) else _AT_ONCE_METHODS):
            self._at_once.update(id(a) for a in [*node.args, *(k.value for k in node.keywords)])
        self._operands(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        """Keys and values in turn."""
        for key, value in zip(node.keys, node.values):
            if key is not None:
                self.visit(key)
            self.visit(value)
        if not all(isinstance(key, ast.Constant) for key in node.keys):
            self._step(node)

    def visit_Set(self, node: ast.Set) -> None:
        """The elements, which have to be hashable."""
        self.generic_visit(node)
        if not all(isinstance(e, ast.Constant) for e in node.elts):
            self._step(node)

    def visit_JoinedStr(self, node: ast.AST) -> None:
        """An f-string; its names are noted, because before Python 3.12 their positions in the file are not known."""
        self._fstrings += 1
        self.generic_visit(node)
        self._fstrings -= 1

    visit_TemplateStr = visit_JoinedStr  # noqa: N815

    def _comprehension(self, node: Any) -> None:
        """The first iterable, then for each element the rest, which sees the targets as names of its own."""
        self.visit(node.generators[0].iter)
        self._step(node)
        head = self._node(LABEL)
        targets = {n.id for gen in node.generators for n in ast.walk(gen.target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self._hidden.append(_Hidden(targets, is_class=False))
        skipped: List[int] = []
        for k, gen in enumerate(node.generators):
            if k:
                self.visit(gen.iter)
                self._step(node)
            self._bind(gen.target)
            for test in gen.ifs:
                self._truth(test)
                skipped += self.here
        for part in ("key", "value", "elt"):
            if hasattr(node, part):
                self.visit(getattr(node, part))
        self._step(node)
        self._hidden.pop()
        self._join(self.here, skipped)
        self._goto(head)
        self.here = [head]

    visit_ListComp = visit_SetComp = visit_DictComp = _comprehension  # noqa: N815

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        """Like a list comprehension when the call around it uses it up; otherwise only the first iterable is looked at now."""
        if id(node) in self._at_once or self._later:
            self._comprehension(node)
            return
        first = node.generators[0]
        self.visit(first.iter)
        self._step(node)
        self._later = True
        nothing = ast.copy_location(ast.Constant(value=None), node)
        rest = [ast.comprehension(target=first.target, iter=nothing, ifs=first.ifs, is_async=first.is_async), *node.generators[1:]]
        self._comprehension(ast.copy_location(ast.ListComp(elt=node.elt, generators=rest), node))
        self._later = False


class Bound(NamedTuple):
    """What is known on the way to one node: bit sets over the names of a :class:`Reach`."""

    always: int  # bound on every way to it
    ever: int  # bound on some way to it
    captured: int  # read by a function that was made on some way to it
    rebound: int  # bound by a function that was made on some way to it


class Reach:
    """Who can see which value of which name in a :class:`Flow`. Sets of names are integers with one bit per name.

    Args:
        flow: the graph.
        at_start: names that are bound when the scope begins, besides its parameters.
        perhaps: names that may be bound then.
    """

    def __init__(self, flow: Flow, at_start: Iterable[str] = (), perhaps: Iterable[str] = ()) -> None:
        self.flow = flow
        at_start, perhaps = tuple(at_start), tuple(perhaps)  # both are read more than once
        self._bit: Dict[str, int] = {}
        for name in [*flow.params, *at_start, *perhaps, *flow.names]:
            if name:
                self._bit.setdefault(name, 1 << len(self._bit))
        self.start = Bound(self.bits([*flow.params, *at_start]), self.bits([*flow.params, *at_start, *perhaps]), 0, 0)
        # For every node what is known on the way to it (None: control never comes there), and the names whose value at that point somebody reads later.
        self.before = self._forward()
        self.live = self._backward()

    def bits(self, names: Iterable[str]) -> int:
        """The set of the given names; those that the graph does not know are left out."""
        out = 0
        for name in names:
            out |= self._bit.get(name, 0)
        return out

    def names(self, bits: int) -> List[str]:
        """The names of a set, sorted."""
        return sorted(name for name, bit in self._bit.items() if bits & bit)

    def _forward(self) -> List[Optional[Bound]]:
        """For every node what is known on the way to it, None for one that is never reached."""
        flow, bit = self.flow, self._bit
        before: List[Optional[Bound]] = [None] * len(flow.kinds)
        before[0] = self.start
        waiting = {0}
        while waiting:
            for n in range(min(waiting), len(flow.kinds)):
                state = before[n]
                if n not in waiting or state is None:
                    continue
                waiting.discard(n)
                always, ever, captured, rebound = state
                own, kind = bit.get(flow.names[n], 0), flow.kinds[n]
                if kind == STORE:
                    always, ever = always | own, ever | own
                elif kind == UNBIND:
                    always, ever = always & ~own, ever & ~own
                elif kind == CAPTURE:
                    captured |= own
                elif kind == REBIND:
                    rebound |= own
                after = Bound(always, ever, captured, rebound)
                caught = flow.caught[n]
                targets = [(t, after) for t in flow.next[n]] + ([(caught, state)] if caught is not None and caught != OUT else [])
                for target, new in targets:
                    old = before[target]
                    merged = new if old is None else Bound(old.always & new.always, old.ever | new.ever, old.captured | new.captured, old.rebound | new.rebound)
                    if merged != old:
                        before[target] = merged
                        waiting.add(target)
        return before

    def _backward(self) -> List[int]:
        """For every node the names whose value at that point somebody reads later, the node itself included."""
        flow, bit = self.flow, self._bit
        live = [0] * len(flow.kinds)
        changed = True
        while changed:
            changed = False
            for n in range(len(flow.kinds) - 1, -1, -1):
                out = 0
                for target in flow.next[n]:
                    out |= live[target]
                own, kind = bit.get(flow.names[n], 0), flow.kinds[n]
                if kind in (STORE, UNBIND):
                    out &= ~own
                elif kind in (LOAD, CAPTURE):
                    out |= own
                caught = flow.caught[n]
                if caught is not None and caught != OUT:
                    out |= live[caught]
                if out != live[n]:
                    live[n] = out
                    changed = True
        return live


def name_events(nodes: Iterable[ast.AST]) -> List[Tuple[int, str, str]]:
    """``(line, kind, name)`` of everything that ``nodes`` do to names, in evaluation order; ``kind`` is ``"load"`` or ``"store"``.

    * An assignment's value comes before its targets, ``x += v`` reads ``x`` and then binds it, ``del x`` counts as both.
    * Of comprehensions, lambdas and nested functions only the names count that they take from outside; one that they declare ``global`` or ``nonlocal`` is
      such a name also when they only bind it. A walrus inside a comprehension binds a name outside.
    * ``x: int`` without a value binds nothing. The names in annotations are listed as loads.
    * ``except ... as e`` binds ``e`` for its handler only, so neither the binding nor the reads inside the handler are listed.
    """
    kinds = {STORE: "store", UNBIND: "store", LOAD: "load", CAPTURE: "load", MENTION: "load", REBIND: "load"}
    return [(ev.line, kinds[ev.kind], ev.name) for ev in Flow("module", nodes).events()]
