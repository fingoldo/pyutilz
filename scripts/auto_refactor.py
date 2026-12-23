"""
Look through the source of pyutilz for two recurring patterns.

1. Wildcard imports from typing are replaced by the names that the file uses.
2. Mutable default arguments are reported. Changing one needs a look at its callers, so nothing is rewritten.

Run with: python scripts/auto_refactor.py
The exit code is 1 when there was no file to look at, otherwise 0.
"""

import ast
import re
import sys
import typing
from pathlib import Path
from typing import Dict, List, Set

# The library's own modules. Tests, scripts, build output and other checkouts below the repository are left alone.
SOURCE_ROOT = Path(__file__).resolve().parent.parent / "src"


def _names_used(tree: ast.AST) -> Set[str]:
    """Every name that the code reads, those in quoted annotations included."""
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        for annotation in (getattr(node, "annotation", None), getattr(node, "returns", None)):
            if annotation is not None:
                quoted = [part.value for part in ast.walk(annotation) if isinstance(part, ast.Constant) and isinstance(part.value, str)]
                names.update(re.findall(r"\w+", " ".join(quoted)))
    return names


def fix_typing_wildcard_import(file_path: Path) -> List[str]:
    """
    Replace 'from typing import *' with explicit imports.

    Returns the imported names; the list is empty, and the file untouched, when there is no such import or none of its names is used.
    """
    # newline="" keeps the line ends of the file as they are, on Windows too.
    with open(file_path, encoding="utf-8", newline="") as f:
        content = f.read()

    if "from typing import *" not in content:
        return []

    tree = ast.parse(content)
    used = sorted(_names_used(tree) & set(typing.__all__))
    wildcard_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == "typing" and node.names[0].name == "*"]
    if not used or not wildcard_lines:
        return []

    lines = content.split("\n")
    for number in wildcard_lines:
        lines[number - 1] = re.sub(r"from typing import \*[^\r]*", f"from typing import {', '.join(used)}", lines[number - 1])
    with open(file_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines))
    return used


def find_mutable_defaults(root: Path) -> Dict[str, List[str]]:
    """
    The mutable default arguments (list, dict, set) in function signatures below ``root``: relative path -> one line for each of them.

    Delegates to ``py_ci_shared.code_audit.scan_mutable_defaults``, which also tells a default that the function
    changes (P0) from one that is only read (Low).
    """
    from py_ci_shared.code_audit import scan_mutable_defaults

    found: Dict[str, List[str]] = {}
    for finding in scan_mutable_defaults(root):
        found.setdefault(finding.file, []).append(f"line {finding.line} [{finding.severity}]: {finding.detail.split(': ')[0]}")
    return found


def scan_and_fix_all(root: Path = SOURCE_ROOT) -> int:
    """Look at every Python file below ``root``, apply the fixes, print the report and return the exit code."""
    py_files = sorted(root.rglob("*.py"))
    if not py_files:
        print(f"[ERROR] No Python file below {root}: nothing was looked at.")
        return 1
    print(f"{len(py_files)} Python files below {root}")

    fixed = 0
    for file_path in py_files:
        names = fix_typing_wildcard_import(file_path)
        if names:
            fixed += 1
            print(f"[OK] Fixed the typing import in {file_path.relative_to(root)}: {', '.join(names)}")

    mutable_defaults = find_mutable_defaults(root)
    for name, functions in sorted(mutable_defaults.items()):
        print(f"[WARN] Mutable defaults in {name}:")
        for function in functions:
            print(f"       - {function}")

    print(f"\nTyping wildcard imports fixed in {fixed} files, mutable defaults to look at in {len(mutable_defaults)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(scan_and_fix_all())
