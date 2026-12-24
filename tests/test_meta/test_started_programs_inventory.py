"""Every program that the package starts is looked up by ``find_program``, and every function that starts one stands in ``tests/system/test_started_programs.py``.

``subprocess.run(["nvidia-smi"])`` and ``shutil.which("nvidia-smi")`` both look into the current directory first on Windows. The table there shows that
none of the functions in it does so, and is worth as much as it is complete.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator, List, Set, Tuple

import pytest

from tests.system.test_started_programs import ASKED

SRC = Path(__file__).resolve().parents[2] / "src" / "pyutilz"
_LOOK_UPS = frozenset({"find_program", "_find_program", "_resolve_binary"})
_STARTERS = frozenset({"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput", "system", "popen", "startfile"})
_LIBRARIES = frozenset({"subprocess", "_subprocess", "os", "_os", "asyncio"})

#: Files that start something in another way, with the reason.
_START_OTHERWISE = {
    "core/_programs.py": "run_program, through which all others go",
    "core/pythonlib/packages.py": "pip, by the full path of the running interpreter",
    "llm/claude_code_cli.py": "the Claude Code CLI has a look-up of its own, which knows the folders of its installers",
    "llm/claude_code_provider.py": "asks the CLI that claude_code_cli found",
}


def _calls(tree: ast.AST) -> Iterator[Tuple[str, str, ast.Call]]:
    """The owner, the name and the node of every call in ``tree``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                owner = node.func.value
                yield (owner.id if isinstance(owner, ast.Name) else owner.attr if isinstance(owner, ast.Attribute) else ""), node.func.attr, node
            elif isinstance(node.func, ast.Name):
                yield "", node.func.id, node


def _starts_by_itself(source: str) -> List[int]:
    """The lines on which ``source`` starts a program or looks one up without ``find_program``."""
    return [
        node.lineno
        for owner, name, node in _calls(ast.parse(source))
        if (owner in _LIBRARIES and (name in _STARTERS or name.startswith(("exec", "spawn", "posix_spawn", "create_subprocess")))) or name in {"which", "Popen"}
    ]


def _looked_up(source: str) -> Set[str]:
    """The names of the programs that ``source`` looks up."""
    return {
        node.args[0].value
        for _, name, node in _calls(ast.parse(source))
        if name in _LOOK_UPS and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
    }


def _sources() -> Iterator[Tuple[str, str]]:
    for path in SRC.rglob("*.py"):
        yield path.relative_to(SRC).as_posix(), path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("subprocess.run(['nvidia-smi'])", True),
        ("_subprocess.check_output(['lscpu'])", True),
        ("os.system('cls')", True),
        ("await asyncio.create_subprocess_exec('claude')", True),
        ("path = shutil.which('gh')", True),
        ("path = which('gh')", True),
        ("Popen(['gh'])", True),
        ("run_program([find_program('gh')], timeout=1)", False),
        ("runner.run(job)", False),
        ("spec.loader.exec_module(module)", False),
    ],
)
def test_the_scan_knows_a_start_when_it_sees_one(source, found):
    assert bool(_starts_by_itself(source)) is found


def test_every_program_is_started_through_find_program():
    starting = {place: lines for place, source in _sources() if (lines := _starts_by_itself(source))}
    others = {place: lines for place, lines in starting.items() if place not in _START_OTHERWISE}
    assert not others, f"look the program up with pyutilz.core._programs.find_program and start it with run_program: {others}"
    assert set(_START_OTHERWISE) == set(starting), "an entry of _START_OTHERWISE that starts nothing any more"


def test_every_program_that_is_looked_up_is_tried():
    names = set().union(*(_looked_up(source) for _, source in _sources()))
    assert names == {name for _, programs in ASKED.values() for name in programs}
