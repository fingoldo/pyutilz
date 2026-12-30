"""The mypy_gate `--min-files` floor is derived from the measured source count, and both venues carry the same one.

A hand-set floor drifts: this repo's stood at 200 against a tree that had grown to 266 files, so a run that silently lost a
quarter of its scope still passed. The floor must sit between 90% and 100% of the files mypy checks today (every `.py`
under src/pyutilz); when the tree grows or shrinks past that band, re-measure (`python -m py_ci_shared.mypy_gate src/pyutilz`
prints the count) and move both copies together.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_FLOOR = re.compile(r"py_ci_shared\.mypy_gate --min-files (\d+) src/pyutilz")
_VENUES = (".pre-commit-config.yaml", ".github/workflows/mypy-full.yml")


def _floor_problem(texts: "dict[str, str]", measured: int) -> str:
    """What is wrong with the floors that the *texts* of the venues name, for a tree of *measured* files; empty when nothing is."""
    floors = {venue: [int(m) for m in _FLOOR.findall(text)] for venue, text in texts.items()}
    if not all(floors.values()):
        return f"a venue no longer runs mypy_gate with --min-files over src/pyutilz: {floors}"
    values = {v for found in floors.values() for v in found}
    if len(values) != 1:
        return f"the venues disagree on the mypy floor: {floors}"
    floor = values.pop()
    if not 0.9 * measured <= floor <= measured:
        return f"--min-files {floor} is not within 90-100% of the {measured} source files; re-measure and move both copies"
    return ""


def test_both_venues_run_mypy_gate_with_one_floor_sized_from_the_tree():
    """Pre-commit and CI name the same floor, within 90-100% of the current source-file count."""
    texts = {venue: (REPO_ROOT / venue).read_text(encoding="utf-8") for venue in _VENUES}
    problem = _floor_problem(texts, measured=sum(1 for _ in (REPO_ROOT / "src" / "pyutilz").rglob("*.py")))
    assert not problem, problem


@pytest.mark.parametrize(
    ("hook", "workflow", "problem"),
    [
        (95, 95, ""),
        (100, 100, ""),
        (89, 89, "re-measure"),
        (101, 101, "re-measure"),
        (95, 96, "disagree"),
        (95, None, "no longer runs"),
    ],
)
def test_the_rule_finds_a_floor_that_is_wrong_for_a_tree_of_a_hundred_files(hook, workflow, problem):
    texts = {venue: "" if floor is None else f"python -m py_ci_shared.mypy_gate --min-files {floor} src/pyutilz" for venue, floor in zip(_VENUES, (hook, workflow))}
    found = _floor_problem(texts, measured=100)
    assert problem in found and bool(found) == bool(problem)
