"""Carve named module-level functions, plus everything they need, out of an oversized module into a new sibling.

Complements :func:`pyutilz.dev.freevar_analysis.split_out_module`, which moves one CONTIGUOUS run of definitions: here the
functions are selected by NAME PATTERN (the ``_fit_step3_*`` helpers an extraction tool scattered through a module), and the
module-level statements they read from are pulled along transitively, so the sibling never has to import the module it came
from (no import cycle) and a monkeypatch of a moved name has exactly one place to land.

Imports are repeated in the sibling as far as it needs them, import guards and the module's logger included; everything else
exists once, in the sibling. A name that stays behind and stands only in an annotation is imported for the type checker. What
cannot be moved without changing what the program does is refused with the reason (see :mod:`pyutilz.dev._module_move`): state
that a function binds through ``global`` and that code staying behind uses too, or a statement that acts while the module is
loaded and would run before another one.

The source keeps ``from .<sibling> import (name, ...)  # noqa: F401`` in place of the first moved statement, so existing
importers keep resolving. Both modules are compared with the old one before anything is written, and the sibling is written
first: a failure leaves the source untouched instead of a source that has already lost its definitions.

CLI: ``python -m pyutilz.dev.carve_by_name SOURCE SIBLING NAME_REGEX [--dry-run]`` (``SIBLING`` is a module name or a path).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Union

from pyutilz.dev._module_move import ModuleMove
from pyutilz.dev._name_flow import FUNCTIONS

__all__ = ["carve_by_name"]


def carve_by_name(source: Union[str, Path], sibling: Union[str, Path], name_regex: str, *, apply: bool = True) -> List[str]:
    """Move the module-level functions whose names fully match ``name_regex`` (and what they need) into ``sibling``.

    ``sibling`` is a module name (``"_fit_steps"``, placed beside ``source``) or a path to the new file in the same folder. Returns the moved
    names in source order; with ``apply=False`` nothing is written. Raises FileExistsError when the sibling already exists, and ValueError when
    nothing matches or when the two modules would not do what the one did.
    """
    path = Path(source)
    sib = Path(sibling)
    move = ModuleMove(path, sib if sib.suffix == ".py" else path.parent / f"{sib.name}.py")
    rx = re.compile(name_regex)
    chosen = {i for i, unit in enumerate(move.units) if isinstance(unit.node, FUNCTIONS) and rx.fullmatch(unit.node.name)}
    if not chosen:
        raise ValueError(f"no module-level function in {path.name} fully matches {name_regex!r}")
    docstring = f'"""Helpers carved out of ``{path.stem}`` to keep that module under its size budget."""'
    moved = move.make(move.with_needed(chosen), docstring, ("", "    {0},", "  # noqa: F401  -- carved helpers"), pulled=True)
    if apply:
        move.write(moved)
    return moved.names


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point; returns the process exit code: 1 with the reason on stderr when the carve is refused."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source")
    parser.add_argument("sibling", help="new module name or path")
    parser.add_argument("name_regex", help="full-match pattern for the functions to move")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        moved = carve_by_name(args.source, args.sibling, args.name_regex, apply=not args.dry_run)
    except (ValueError, OSError) as exc:  # audit-exempt: non_neutral_except_fallback -- the failure is reported to the caller
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(f"{'would move' if args.dry_run else 'moved'} {len(moved)} definitions: {', '.join(moved)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
