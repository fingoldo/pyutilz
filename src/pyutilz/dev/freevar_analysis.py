"""Free-variable analysis for planning safe function/method extraction (monolith splits).

When carving a block of code out of a large function into its own sibling function/module, the
question that decides correctness is: which names does the block reference that it does NOT itself
define? Get that list wrong (miss one) and the extracted function raises ``NameError``/``UnboundLocalError``
at runtime on whatever code path first reaches the missed name -- often not caught by a quick smoke
import, since name lookup inside a function body is lazy.

This module answers that question directly from the AST instead of by eyeballing a 1000+ line
block: given a source file and a 1-indexed inclusive line range, it reports every name the range
LOADS that isn't bound (assigned, or bound as a ``def``/``async def``) within that same range --
the free variables the extracted function must receive as parameters (or resolve via ``self``,
module-level import, etc).

A companion check catches a sharper trap the naive Load/Store diff misses: a name that IS assigned
somewhere in the range but whose FIRST occurrence (by source position) is a Load. That name is
reassigned later, so a plain Store-anywhere-in-range filter reports it as "not free" -- but the block
still needs an INCOMING value for its first use. This shows up constantly in accumulator-style code
(``selected = [...]``, then repeated ``selected = [x for x in selected if ...]`` filters): the naive
check misses it entirely; ``find_names_needing_incoming_value`` catches it.

A range made of whole statements is analysed with :func:`pyutilz.dev.block_extract.name_events` (scope-aware,
evaluation-ordered), which has none of the false positives below; to go further and actually lift the range into a
helper, see :mod:`pyutilz.dev.block_extract`, which also follows every way through the function. The rest of this
paragraph applies only to a range that starts or ends in the middle of a statement, where the line-range walk is the
only option.

Known limitation (mid-statement ranges): comprehension/generator-expression loop variables (``[x for x in xs]``) get a
``Store`` context for ``x`` in the AST just like a real assignment, and a comprehension's own scope
is invisible to this line-range-only walk -- ``find_names_needing_incoming_value`` will report such
loop variables as false positives ("needs incoming value") when their first appearance in the range
happens to be inside the comprehension's ``for`` clause rather than its own binding. Skim the report:
single/double-letter names (``x``, ``_i``, ``nm``) reused across multiple comprehensions are almost
always this false-positive class, not a real dependency -- cross-check against the source before
adding one to a new function's signature.

For the OTHER half of a monolith split -- moving whole top-level definitions out to a sibling module rather
than carving a block out of one function -- see :func:`split_out_module`. A moved range that still reads a
module-level name staying behind is exactly the ``NameError`` on-an-untaken-branch this module exists to
prevent, so such a move is refused rather than written.

Typical workflow when splitting a large function:
    1. Read the block of code you want to extract; note its start/end line numbers.
    2. ``python -m pyutilz.dev.freevar_analysis <file.py> <start> <end>`` (or call
       :func:`find_free_names` / :func:`find_names_needing_incoming_value` directly).
    3. Build the new function's signature from the free-name report, threading each one through as an
       explicit keyword argument (never re-import fresh inside the new function purely to avoid
       threading a parameter -- that risks a real behavioural difference, e.g. reintroducing an import
       cycle the original code broke deliberately via a lazy import).
    4. Move the block verbatim (same indentation depth if the new function sits at the same nesting
       level as the code it was extracted from -- a top-level function's body moving into another
       top-level function's body needs NO extra indentation, only the ``def``/docstring wrapper).
    5. Run ``ruff check`` (unrestricted, no narrow ``--select``) on both the new file and the file the
       block was removed from -- it reliably catches now-dead imports in the old file and genuinely
       undefined names in the new one (``F821``) that a hand read missed.
    6. Run the real test suite (or at least the tests covering the exact mechanism the block
       implements) before trusting the split; a clean ``ruff`` pass proves the names resolve, not
       that the behaviour is unchanged.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Tuple, Union

from pyutilz.dev._module_move import ModuleMove
from pyutilz.dev._name_flow import bound_by_import, name_events
from pyutilz.dev._source_file import SourceFile

# ----------------------------------------------------------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------------------------------------------------------


@dataclass
class IncomingNameUse:
    """One name that is assigned somewhere in the analysed range but whose first use there is a read.

    Attributes
    ----------
    name
        The identifier.
    first_load_lineno
        1-indexed source line of its first (read-before-write, within the range) occurrence.
    """

    name: str
    first_load_lineno: int


@dataclass
class FreeVarReport:
    """Result of :func:`analyze_range`: everything a line range of a Python file depends on from
    outside itself.

    Attributes
    ----------
    free_names
        Names Loaded within the range that are never Stored (assigned, or bound as a
        ``def``/``async def``) anywhere in the range -- unconditionally external dependencies.
    needs_incoming_value
        Names that ARE assigned somewhere in the range, but whose first occurrence (by source
        position) is a Load -- the range reassigns them later but still needs a starting value.
        Includes comprehension-loop-variable false positives; see the module docstring.
    """

    free_names: list = field(default_factory=list)
    needs_incoming_value: list = field(default_factory=list)

    def all_dependency_names(self) -> "list[str]":
        """Every name (from both categories) that must be resolvable when the range is lifted into
        its own function -- the raw candidate list for that function's parameter signature."""
        return sorted({n for n in self.free_names} | {u.name for u in self.needs_incoming_value})


class _OccurrenceVisitor(ast.NodeVisitor):
    """Records every ``Name`` occurrence within ``[start_line, end_line]`` into ``occurrences``, keyed by identifier.

    Starts outside any statement and outside an assignment target, recording into ``occurrences``.

    Args:
        start_line: first line of the range to record.
        end_line: last line of the range to record.
        occurrences: dict that collects the recorded occurrences, keyed by identifier.
    """

    def __init__(self, start_line: int, end_line: int, occurrences: dict) -> None:
        self.start_line = start_line
        self.end_line = end_line
        self.occurrences = occurrences
        self.stmt_lineno = 0
        self.in_assign_target = False

    def visit(self, node: ast.AST) -> Any:
        """Track the enclosing statement's line so occurrences sort by statement, not by column."""
        if isinstance(node, ast.stmt):
            self.stmt_lineno = node.lineno
        return super().visit(node)

    def _record(self, name: str, lineno: int, col: int, is_store: bool) -> None:
        """Append one occurrence tuple for ``name``."""
        self.occurrences.setdefault(name, []).append((self.stmt_lineno or lineno, int(is_store and self.in_assign_target), col, lineno, is_store))

    def _add(self, name: str, node: Any, *, is_store: bool) -> None:
        """Record what happens to ``name`` at ``node`` if that falls inside the analysed line range."""
        if self.start_line <= node.lineno <= self.end_line:
            self._record(name, node.lineno, node.col_offset, is_store)

    def visit_Name(self, node: ast.Name) -> None:
        """Record one ``ast.Name`` node's position and Store/Load-ness if it falls inside the analysed line range."""
        self._add(node.id, node, is_store=isinstance(node.ctx, (ast.Store, ast.Del)))
        self.generic_visit(node)

    def _visit_import(self, node: ast.stmt) -> None:
        """An import binds the first part of each name, or the name after ``as``."""
        for name, _ in bound_by_import(node):
            self._add(name, node, is_store=True)

    visit_Import = _visit_import  # noqa: N815 -- ast.NodeVisitor's own dispatch-method naming convention
    visit_ImportFrom = _visit_import  # noqa: N815

    def _visit_named(self, node: Any) -> None:
        """A handler and a ``match`` pattern carry the names that they bind as texts, not as ``ast.Name`` nodes."""
        for name in (getattr(node, "name", None), getattr(node, "rest", None)):
            if isinstance(name, str):
                self._add(name, node, is_store=True)
        self.generic_visit(node)

    visit_ExceptHandler = _visit_named  # noqa: N815
    visit_MatchAs = visit_MatchStar = visit_MatchMapping = _visit_named  # noqa: N815 -- from Python 3.10 on; on older versions nothing calls them

    def _visit_assignment(self, node) -> None:
        """Visit an assignment's VALUE before its targets, so a same-statement read is seen first. ``x += v`` reads ``x`` too, although its node says only that
        ``x`` is bound."""
        self.stmt_lineno = node.lineno
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            self._add(node.target.id, node.target, is_store=False)
        value = getattr(node, "value", None)
        if value is not None:
            self.visit(value)
        was_target = self.in_assign_target
        self.in_assign_target = True
        try:
            targets = getattr(node, "targets", None) or [node.target]  # audit-exempt: default_via_or -- AnnAssign carries target, not targets; the falsy case means the single target
            for target in targets:
                self.visit(target)
        finally:
            self.in_assign_target = was_target

    visit_Assign = _visit_assignment  # noqa: N815 -- ast.NodeVisitor's own dispatch-method naming convention
    visit_AnnAssign = _visit_assignment  # noqa: N815
    visit_AugAssign = _visit_assignment  # noqa: N815

    def _visit_def(self, node) -> None:
        """Record a ``def``/``async def``/``class`` statement's own name -- and, for a function, its
        PARAMETERS -- as Store occurrences when its header line falls inside the analysed range.

        Parameters are ``ast.arg`` nodes, never ``ast.Name``, so they were never seen as bound and a
        moved function's own parameters were reported as free names, making split_out_module refuse
        a perfectly valid move.
        """
        if self.start_line <= node.lineno <= self.end_line:
            self.stmt_lineno = node.lineno
            self._record(node.name, node.lineno, node.col_offset, True)
            args = getattr(node, "args", None)
            if args is not None:
                every_arg = [
                    *getattr(args, "posonlyargs", []),
                    *args.args,
                    *([args.vararg] if args.vararg else []),
                    *args.kwonlyargs,
                    *([args.kwarg] if args.kwarg else []),
                ]
                for a in every_arg:
                    self._record(a.arg, a.lineno, a.col_offset, True)
        self.generic_visit(node)

    visit_FunctionDef = _visit_def  # noqa: N815 -- ast.NodeVisitor's own dispatch-method naming convention
    visit_AsyncFunctionDef = _visit_def  # noqa: N815
    visit_ClassDef = _visit_def  # noqa: N815


def _classify_occurrences(occurrences: dict) -> Tuple[list, list]:
    """Split name occurrences into names never bound in the range (free) and names read before their first store (needs incoming)."""
    free_names: list = []
    needs_incoming: list = []
    for name, occs in occurrences.items():
        occs.sort(key=lambda o: (o[0], o[1], o[2]))
        has_store = any(occ[4] for occ in occs)
        first_is_store = occs[0][4]
        if not has_store:
            free_names.append(name)
        elif not first_is_store:
            needs_incoming.append(IncomingNameUse(name=name, first_load_lineno=occs[0][3]))
    return free_names, needs_incoming


def analyze_range(path: Union[str, Path], start_line: int, end_line: int) -> FreeVarReport:
    """Compute the :class:`FreeVarReport` for the 1-indexed inclusive line range ``[start_line, end_line]``
    of the Python source file at ``path``.

    Parses the WHOLE file (not just the sliced range) so nested scopes, decorators, and multi-line
    expressions overlapping the range boundary still resolve to correct AST line numbers -- slicing the
    source text first and re-parsing it in isolation would break on any range that doesn't happen to
    start/end on a clean statement boundary with no external syntactic context (e.g. a range starting
    mid-``if``-block).
    """
    tree = ast.parse(SourceFile.read(path).text, filename=str(path))

    # Whole statements in the range: use block_extract's scope-aware, evaluation-ordered events, which know that a
    # comprehension's loop variable, a lambda's parameter or an ``except ... as e`` name is not a dependency (the
    # false-positive class the line-range walk below reports).
    statements = _maximal_statements(tree, start_line, end_line)
    if statements is not None:
        return _report_from_events(statements)

    # name -> list of (stmt_lineno, is_assign_target, col_offset, lineno, is_store) occurrences within
    # the range. The first three fields are the SORT key; ordering by the Name's own (lineno, col_offset)
    # got same-line accumulator patterns exactly backwards: in ``selected = [i for i in selected if i]``
    # the Store sits at column 0 and the Load at column ~11, so the name read as "written before read"
    # and was reported as neither free nor needing an incoming value -- the very trap this module exists
    # to catch. An assignment's value is evaluated BEFORE its targets are bound, so a target Store is
    # ordered after every Load of the same statement.
    occurrences: dict = {}

    _OccurrenceVisitor(start_line, end_line, occurrences).visit(tree)

    free_names, needs_incoming = _classify_occurrences(occurrences)

    return FreeVarReport(
        free_names=sorted(free_names),
        needs_incoming_value=sorted(needs_incoming, key=lambda u: u.name),
    )


def _maximal_statements(tree: ast.Module, start_line: int, end_line: int):
    """The outermost statements lying fully inside the range, or None when a statement straddles a range boundary
    (then only the line-range walk is meaningful)."""
    out: list = []

    def walk(node) -> bool:
        """Collect fully-contained statements; False when one straddles a range boundary."""
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.stmt):  # expressions, except handlers, match cases: statements may sit below
                if not walk(child):
                    return False
                continue
            s, e = child.lineno, _end_line(child)
            if start_line <= s and e <= end_line:  # fully inside: take it whole
                out.append(child)
            elif e < start_line or s > end_line:  # disjoint
                continue
            elif s < start_line and e > end_line:  # encloses the whole range: look inside
                if not walk(child):
                    return False
            else:  # straddles a boundary of the range
                return False
        return True

    return out if walk(tree) and out else None


def _report_from_events(statements: list) -> "FreeVarReport":
    """Free names and names needing an incoming value, from evaluation-ordered events of whole statements."""
    first: dict = {}
    stored: set = set()
    for line, kind, name in name_events(statements):
        first.setdefault(name, (line, kind))
        if kind == "store":
            stored.add(name)
    free = sorted(n for n, (_, k) in first.items() if n not in stored)
    incoming = sorted((IncomingNameUse(name=n, first_load_lineno=ln) for n, (ln, k) in first.items() if n in stored and k == "load"), key=lambda u: u.name)
    return FreeVarReport(free_names=free, needs_incoming_value=incoming)


def format_report(report: FreeVarReport, path: Union[str, Path], start_line: int, end_line: int) -> str:
    """Human-readable rendering of a :class:`FreeVarReport`, matching this module's CLI output."""
    lines = [f"=== {path}:{start_line}-{end_line} ==="]
    lines.append(f"Free (external) names referenced: {len(report.free_names)}")
    lines.extend(f"  {n}" for n in report.free_names)
    lines.append("")
    lines.append(
        f"Names STORED somewhere in range but whose FIRST use is a LOAD "
        f"(need an incoming value; comprehension-loop-variable false positives possible -- see module docstring): "
        f"{len(report.needs_incoming_value)}"
    )
    lines.extend(f"  {u.name}  (first load at line {u.first_load_lineno})" for u in report.needs_incoming_value)
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------------------------
# Module splitting
# ----------------------------------------------------------------------------------------------------------------------------


def _end_line(node: ast.AST) -> int:
    """A parsed node's last line. ``end_lineno`` is Optional on the node types only because the AST classes
    declare it so; every node produced by ``ast.parse`` carries one. Falling back explicitly rather than with
    ``or`` keeps a line number of 0 from being silently rewritten into the start line.

    Both reads go through ``getattr`` with a default: ``ast.AST`` itself genuinely carries NEITHER
    attribute -- expression-context nodes (``ast.Load``/``ast.Store``), operator nodes (``ast.Add``)
    and ``ast.Module`` have no ``lineno`` at all -- so an unguarded ``node.lineno`` fallback would
    raise AttributeError mid-rewrite for the sake of silencing the checker that said so."""
    end = getattr(node, "end_lineno", None)
    if end is not None:
        return int(end)
    return int(getattr(node, "lineno", 0) or 0)


def split_out_module(
    source: Union[str, Path], target: Union[str, Path], first: str, last: str, *, apply: bool = True, back_import_ok: bool = False
) -> "list[str]":
    """Move the contiguous run of top-level statements from the definition of ``first`` to that of ``last`` into a sibling ``target``.

    The common remedy for a module past a project's size limit is "sibling module + named re-export", and the
    risk in doing it by hand is silent drift: a body edited mid-move, a comment carrying the measurement that
    justified the code left behind, or a module-level constant the moved code still reads. All three are
    addressed structurally here rather than by review.

    * CONTIGUOUS, by line range, so every comment and blank line BETWEEN the moved definitions travels with
      them. A scattered set of names cannot express that (see :func:`pyutilz.dev.carve_by_name.carve_by_name` for
      one), and in a well-commented module the prose between two functions is often the part worth keeping most.
    * Everything the moved range reads is looked up among the module's OWN top-level names. The new module imports
      what the old one imports, import guards and the module's logger included. Anything else is a module-level name
      that would stay behind, and the move is REFUSED rather than written -- that is the ``NameError`` on an untaken
      branch this module exists to prevent.
    * State that a function binds through ``global`` can live in one module only, so it moves with everybody who uses
      it or not at all, and it is not given back: a copy of its value would not follow. The same goes for a name that is
      bound on both sides of the cut, and for what means the module itself (``__all__``, ``__name__``, ``globals()``).
    * Every statement, moved or not, is compared before and after; any difference refuses the write. An existing
      ``target`` raises FileExistsError.

    ``source`` keeps a ``from .<target> import name as name`` block in place of the moved range, so existing
    imports keep resolving; the explicit ``as`` form is what makes those names re-exported rather than merely
    imported. An import that stands inside the range stays in ``source`` as well. Returns the moved names. With
    ``apply=False`` nothing is written and every check still runs.

    ``back_import_ok=True`` relaxes only the second check, and only where relaxing it is safe GIVEN AN
    IMPORT ORDER: a left-behind name DEFINED ABOVE the split point is already bound by the time ``source``
    reaches its own import of ``target``, so the new module can import it back. A name defined BELOW is
    still refused - that one really is a circular import.

    THE CAVEAT THAT MATTERS, and it is not decidable here: the guarantee holds only when ``source`` is
    imported FIRST. If something imports ``target`` directly, the cycle runs the other way - ``target``
    imports ``source``, ``source`` reaches its re-export block and asks a half-built ``target`` for a name it
    has not defined yet, and the import dies. Measured on the first real use: a ``python -m`` entry point on
    the source module failed exactly this way, and because the failure surfaced as a non-zero exit swallowed
    by a shell pipeline, the build it was performing silently wrote nothing.

    So a back-import is a REAL dependency, not a formality. Prefer moving the shared names, or making one
    side's import call-time (inside the function that needs it) so no cycle exists at module level at all.
    Reach for ``back_import_ok`` when the source is unambiguously the only entry point, and re-run whatever
    imports the target directly before believing the split.
    """
    source, target = Path(source), Path(target)
    move = ModuleMove(source, target)
    begin, end = move.binding(first), move.binding(last)
    for name, found in ((first, begin), (last, end)):
        if not found:
            raise ValueError(f"{name!r} is not a top-level definition in this module")
    if begin[0] > end[-1]:
        raise ValueError(f"{first!r} must appear before {last!r} in {source}")
    docstring = (
        f'"""Split out of `{source.name}` to keep both modules under the size limit.\n\n'
        "Every statement was moved as it is, and everything that it reads was looked up: see `pyutilz.dev.freevar_analysis.split_out_module`.\n"
        '"""'
    )
    above = f"# Split out to `{target.stem}.py` for module size; re-exported by name so existing imports keep working."
    moved = move.make(set(range(begin[0], end[-1] + 1)), docstring, (above, "    {0} as {0},", ""), back_import_ok=back_import_ok)
    if apply:
        move.write(moved)
    return moved.names


def _main(argv: "list[str] | None" = None) -> int:
    """CLI entry point.

    ``python -m pyutilz.dev.freevar_analysis <file.py> <start_line> <end_line>`` reports free variables;
    ``python -m pyutilz.dev.freevar_analysis --split <source.py> <target.py> <first> <last> [--back-import] [--dry-run]``
    moves a contiguous run of top-level definitions out to a sibling module; ``--back-import`` is ``back_import_ok=True``.
    """
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--split":
        dry = "--dry-run" in args
        rest = [a for a in args[1:] if a not in ("--dry-run", "--back-import")]
        if len(rest) != 4:
            print("usage: python -m pyutilz.dev.freevar_analysis --split <source.py> <target.py> <first> <last> [--back-import] [--dry-run]", file=sys.stderr)  # noqa: T201 -- CLI usage message
            return 2
        try:
            moved = split_out_module(rest[0], rest[1], rest[2], rest[3], apply=not dry, back_import_ok="--back-import" in args)
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)  # noqa: T201 -- CLI's actual output
            return 1
        print(f"{'would move' if dry else 'moved'} {len(moved)} top-level name(s) to {rest[1]}; every statement verified identical")  # noqa: T201 -- CLI's actual output
        for name in moved:
            print(f"    {name}")  # noqa: T201 -- CLI's actual output
        return 0
    if len(args) != 3:
        print("usage: python -m pyutilz.dev.freevar_analysis <file.py> <start_line> <end_line>", file=sys.stderr)  # noqa: T201 -- CLI usage message
        return 2
    path, start_s, end_s = args
    report = analyze_range(path, int(start_s), int(end_s))
    print(format_report(report, path, int(start_s), int(end_s)))  # noqa: T201 -- CLI's actual output
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
