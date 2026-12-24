"""No function of the package starts a program that lies in the current directory.

Windows looks there before it looks into PATH, for a bare name given to ``subprocess`` and in ``shutil.which`` alike; elsewhere an empty entry of PATH has the
same effect. A file named ``nvidia-smi.exe`` in a downloads folder would then run with the rights of whoever starts a script there. The table below names every
function that asks another program; ``tests/test_meta/test_started_programs_inventory.py`` holds it to what the source starts.
"""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest

from pyutilz.dev import ci_log_analyzer
from pyutilz.system.system import fsutils, probing, sysinfo

# The function -> the programs it asks.
ASKED = {
    "lscpu": (probing.get_lscpu_info, ["lscpu"]),
    "sockets": (probing.get_nix_cpu_sockets_number, ["lscpu"]),
    "dmidecode": (probing.parse_dmidecode_info, ["sudo", "dmidecode"]),
    "macOS power plan": (probing.get_macos_power_plan, ["pmset"]),
    "Windows power plan": (probing.get_windows_power_plan_cmd, ["powercfg"]),
    "nvidia-smi": (probing.get_nvidia_smi_info, ["nvidia-smi"]),
    "PCI devices": (fsutils.list_linux_devices, ["pylspci"]),
    "machine id, Windows": (sysinfo._windows_machine_id, ["wmic"]),
    "machine id, Android": (sysinfo._android_machine_id, ["getprop"]),
    "machine id, macOS": (sysinfo._mac_machine_id, ["ioreg"]),
    "CUDA toolkit": (sysinfo._nvcc_version, ["nvcc"]),
    "GitHub CLI": (lambda: ci_log_analyzer._gh(["run", "list"]), ["gh"]),
}


class _StartedError(Exception):
    """Raised instead of starting anything."""


@pytest.fixture
def started(monkeypatch):
    """What the code under test tries to start. ``run``, ``check_output`` and ``check_call`` all go through ``Popen``."""
    attempts = []

    def popen(argv, *args, **kwargs):
        attempts.append(argv)
        raise _StartedError(argv)

    monkeypatch.setattr(subprocess, "Popen", popen)
    probing._sockets_by_lscpu.cache_clear()
    sysinfo._nvcc_version.cache_clear()
    return attempts


def _plant(folder, names):
    folder.mkdir()
    for name in names:
        for ending in ("", ".exe", ".cmd"):
            path = folder / (name + ending)
            path.write_bytes(b"")
            path.chmod(0o755)


def _call(ask):
    try:
        ask()
    except (_StartedError, OSError, subprocess.SubprocessError):
        pass  # some of them raise when their program is missing, most return None


@pytest.mark.parametrize("function", sorted(ASKED))
class TestEachFunctionThatAsksAProgram:
    def test_a_planted_one_is_not_started(self, function, started, monkeypatch, tmp_path):
        ask, names = ASKED[function]
        _plant(tmp_path / "downloads", names)
        monkeypatch.chdir(tmp_path / "downloads")
        monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tmp_path)]))
        _call(ask)
        # On Linux dmidecode and sudo may be found in the folders for administrators, which is as it should be.
        assert [argv for argv in started if not os.path.isabs(argv[0]) or str(tmp_path) in argv[0]] == []

    def test_the_installed_one_is_started_by_its_full_path(self, function, started, monkeypatch, tmp_path):
        ask, names = ASKED[function]
        _plant(tmp_path / "programs", names)
        _plant(tmp_path / "downloads", names)
        monkeypatch.chdir(tmp_path / "downloads")
        monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tmp_path / "programs")]))
        _call(ask)
        (argv,) = started
        programs = [part for part in argv if part.startswith(str(tmp_path))]
        assert [os.path.dirname(part) for part in programs] == [str(tmp_path / "programs")] * len(names)
        assert [os.path.splitext(os.path.basename(part))[0] for part in programs] == names
        assert programs[0] == argv[0]


def test_a_program_of_another_system_is_simply_not_there(started, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(probing, "platform", SimpleNamespace(system=lambda: "Linux"))
    assert probing.get_nvidia_smi_info() is None
    assert started == []
