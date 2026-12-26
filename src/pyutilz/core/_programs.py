"""Starting other programs: where they are looked up, and how long they may take.

Every place that starts a program goes through :func:`find_program`, because the usual ways also look into the current directory on Windows.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404 - run_program is the one place below that starts something; it takes a list and never a shell
from typing import List, Optional, Sequence

# The endings that Windows tries for a program named without one, where PATHEXT says nothing.
_WINDOWS_ENDINGS = (".COM", ".EXE", ".BAT", ".CMD")


def _file_names(name: str) -> List[str]:
    """The names under which the program may lie in a folder: on Windows with every ending of PATHEXT, unless ``name`` has one already."""
    if os.name != "nt":
        return [name]
    endings = [ending for ending in os.environ.get("PATHEXT", "").split(os.pathsep) if ending] or list(_WINDOWS_ENDINGS)  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended
    if name.lower().endswith(tuple(ending.lower() for ending in endings)):
        return [name]
    return [name + ending for ending in endings]


def _is_fixed(folder: str) -> bool:
    """Whether ``folder`` is the same folder wherever the process stands: an absolute path, on Windows with a drive or a share."""
    return os.path.isabs(folder) and (os.name != "nt" or bool(os.path.splitdrive(folder)[0]))


def find_program(name: str, also_in: Sequence[str] = ()) -> Optional[str]:
    """The absolute path of the program ``name``, or None when no folder of PATH has it.

    The current directory is never searched. Windows looks there first: for a bare name given to ``subprocess``, and in ``shutil.which`` as well, even when
    that gets a ``path`` of its own. A program planted in the folder where somebody happens to start a script would then run with the rights of that person.
    Entries of PATH that depend on the current directory (an empty one, ``.``, ``bin``) are left out for the same reason.

    Args:
        name: The bare name, without a folder and on Windows without an ending.
        also_in: Folders to search after those of PATH.

    Returns:
        The path, or None.
    """
    if os.path.basename(name) != name:
        raise ValueError(f"find_program looks up a bare name, not {name!r}")
    # Windows allows quotation marks around an entry; they are no part of the folder's name.
    folders = [entry.strip('"') for entry in os.environ.get("PATH", "").split(os.pathsep)]
    for folder in [*folders, *also_in]:
        if not _is_fixed(folder):
            continue
        for file_name in _file_names(name):
            path = os.path.join(folder, file_name)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
    return None


def run_program(argv: Sequence[str], timeout: float) -> "subprocess.CompletedProcess[bytes]":
    """Run ``argv`` and return its exit code and what it wrote, as bytes.

    The program gets no input, so that one which asks for a password ends instead of waiting for the terminal. Outside Windows it answers in English whatever
    the language of the user is, because whoever reads the answer looks for English labels.

    Args:
        argv: The program and its arguments.
        timeout: Seconds after which the program is ended.

    Returns:
        The finished process.

    Raises:
        subprocess.TimeoutExpired: The program took longer than ``timeout`` seconds; it has been ended.
        OSError: It could not be started.
    """
    environment = None if os.name == "nt" else {**os.environ, "LC_ALL": "C"}
    return subprocess.run(  # nosec B603 - a list and no shell; the callers build it from constants and from the path that find_program returned
        list(argv), stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, env=environment, check=False
    )
