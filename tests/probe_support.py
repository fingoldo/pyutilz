"""A computer that does not exist, for the tests of the probes: which programs it has, what they answer, and which system it says it is."""

from __future__ import annotations

import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Union

import pytest

# Where the programs of the made-up computer lie.
_FOLDER = "/programs/"


class FakePrograms:
    """The programs of a made-up computer. One that a test does not install is not there.

    Only the look-up on PATH and the start of a process are replaced: those of ``module``, by default the ones that the probes of ``pyutilz.system.system``
    use. What becomes of an answer is the real code: the decoding of its bytes, the exit code, the parsing.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: Optional[ModuleType] = None, find: str = "_find_program", run: str = "_run_program") -> None:
        if module is None:
            from pyutilz.system.system import _common  # needs psutil, which the module that a test names may not

            module = _common
        self.started: List[List[str]] = []  # what was run, without the folder of the program
        self.timeouts: List[float] = []
        self._answers: Dict[str, Any] = {}
        monkeypatch.setattr(module, find, self._find)
        monkeypatch.setattr(module, run, self._run)
        # Another computer: what is known about the one before does not hold for it.
        for name, remembered in (("probing", "_sockets_by_lscpu"), ("sysinfo", "_nvcc_version")):
            loaded = sys.modules.get(f"pyutilz.system.system.{name}")
            if loaded is not None:
                getattr(loaded, remembered).cache_clear()

    def install(
        self, name: str, prints: Union[str, bytes] = b"", exit_code: int = 0, complains: Union[str, bytes] = b"", error: Optional[BaseException] = None
    ) -> None:
        """Let ``name`` print ``prints`` to stdout and ``complains`` to stderr and end with ``exit_code``, or let its start raise ``error``.

        A text has to be ASCII: in which encoding a program writes depends on the system. Give bytes for anything else.
        """
        self._answers[name] = error if error is not None else (exit_code, _as_bytes(prints), _as_bytes(complains))

    def _find(self, name: str, also_in: Sequence[str] = ()) -> Optional[str]:
        return _FOLDER + name if name in self._answers else None

    def _run(self, argv: Sequence[str], timeout: float) -> "subprocess.CompletedProcess[bytes]":
        programs = [part[len(_FOLDER) :] for part in argv if part.startswith(_FOLDER)]
        assert argv[0].startswith(_FOLDER), f"started by a bare name, which Windows looks up in the current directory first: {argv}"
        self.started.append([part[len(_FOLDER) :] if part.startswith(_FOLDER) else part for part in argv])
        self.timeouts.append(timeout)
        answer = self._answers[programs[-1]]  # `sudo -n dmidecode` is answered by dmidecode
        if isinstance(answer, BaseException):
            raise answer
        exit_code, prints, complains = answer
        return subprocess.CompletedProcess(list(argv), exit_code, prints, complains)


def _as_bytes(text: Union[str, bytes]) -> bytes:
    return text.encode("ascii") if isinstance(text, str) else text


def survey_on(monkeypatch: pytest.MonkeyPatch, system: str) -> None:
    """Let ``get_system_info`` believe that it runs on ``system``, a name as ``platform.system()`` gives it. The rest of Python goes on knowing better."""
    from pyutilz.system.system import sysinfo

    monkeypatch.setattr(sysinfo, "platform", SimpleNamespace(system=lambda: system, python_implementation=lambda: "CPython", python_version=lambda: "3.11.5"))


class SleepingPassesTime:
    """The module ``time`` for code that waits: sleeping lets the time pass, and nothing really waits. The wall clock is not there, so nobody can use it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        """The seconds since a moment that means nothing."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Let the time pass."""
        self.now += seconds


def cuda_numbers(monkeypatch: pytest.MonkeyPatch, number_by_uuid: Optional[Dict[str, int]]) -> None:
    """Which number CUDA gives each GPU in this process; None when neither cupy nor numba is there to tell."""
    from pyutilz.system import gpu_dispatch

    numbers = None if number_by_uuid is None else {uuid.lower(): number for uuid, number in number_by_uuid.items()}
    monkeypatch.setattr(gpu_dispatch, "_cuda_ordinals_by_uuid", lambda: numbers)
