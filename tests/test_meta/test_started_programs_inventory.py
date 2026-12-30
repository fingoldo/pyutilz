"""Every program that the package starts is looked up by ``find_program``, and every function that starts one stands in ``tests/system/test_started_programs.py``.

``subprocess.run(["nvidia-smi"])`` and ``shutil.which("nvidia-smi")`` both look into the current directory first on Windows. The table there shows that
none of the functions in it does so, and is worth as much as it is complete.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Set, Tuple

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of, parse_text
from py_ci_shared._core.gate_scan import findings_over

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
    "llm/_claude_code_account.py": "asks the CLI that claude_code_cli found",
}


def _calls(tree: ast.AST) -> Iterator[Tuple[str, str, ast.Call]]:
    """The owner, the name and the node of every call in ``tree``."""
    for node in nodes_of(tree, ast.Call):
        if isinstance(node.func, ast.Attribute):
            owner = node.func.value
            yield (owner.id if isinstance(owner, ast.Name) else owner.attr if isinstance(owner, ast.Attribute) else ""), node.func.attr, node
        elif isinstance(node.func, ast.Name):
            yield "", node.func.id, node


def _starts_by_itself(tree: ast.Module) -> List[int]:
    """The lines on which the module starts a program or looks one up without ``find_program``."""
    return [
        node.lineno
        for owner, name, node in _calls(tree)
        if (owner in _LIBRARIES and (name in _STARTERS or name.startswith(("exec", "spawn", "posix_spawn", "create_subprocess")))) or name in {"which", "Popen"}
    ]


def _looked_up(tree: ast.Module) -> Set[str]:
    """The names of the programs that the module looks up."""
    return {
        node.args[0].value
        for _, name, node in _calls(tree)
        if name in _LOOK_UPS and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
    }


def _starts_and_look_ups_in(parsed: ParsedFile) -> List[Finding]:
    """Rule ``starts`` for each line that starts a program by itself, rule ``looks-up`` with the name of each program looked up."""
    starts = [Finding(parsed.rel, line, "starts", "a program") for line in _starts_by_itself(parsed.tree)]
    return starts + [Finding(parsed.rel, 1, "looks-up", name) for name in sorted(_looked_up(parsed.tree))]


@lru_cache(maxsize=2)
def _starts_and_look_ups(root: Path, min_files: int) -> Tuple[Dict[str, List[int]], Set[str]]:
    """The lines that start a program by themselves, by file, and the names of all programs that are looked up."""
    found = findings_over(root, _starts_and_look_ups_in, min_files=min_files, allow_unparsed=False, use_git=None)
    starting: Dict[str, List[int]] = {}
    for one in found:
        if one.rule == "starts":
            starting.setdefault(one.path, []).append(one.line)
    return starting, {one.message for one in found if one.rule == "looks-up"}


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
    assert bool(_starts_by_itself(parse_text(source))) is found


def test_every_program_is_started_through_find_program():
    starting, _ = _starts_and_look_ups(SRC, min_files=150)
    others = {place: lines for place, lines in starting.items() if place not in _START_OTHERWISE}
    assert not others, f"look the program up with pyutilz.core._programs.find_program and start it with run_program: {others}"
    assert set(_START_OTHERWISE) == set(starting), "an entry of _START_OTHERWISE that starts nothing any more"


def test_every_program_that_is_looked_up_is_tried():
    _, names = _starts_and_look_ups(SRC, min_files=150)
    assert names == {name for _, programs in ASKED.values() for name in programs}


def test_the_scan_gathers_the_starts_and_the_look_ups_of_all_files(tmp_path):
    (tmp_path / "a.py").write_text("run_program([find_program('gh')])\nsubprocess.run(['gh'])\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("_find_program('nvidia-smi')\nfind_program(name)\n", encoding="utf-8")
    assert _starts_and_look_ups(tmp_path, min_files=1) == ({"a.py": [2]}, {"gh", "nvidia-smi"})
