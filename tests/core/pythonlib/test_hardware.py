"""Behaviour of ``pyutilz.core.pythonlib.hardware``: outside a notebook kernel ``is_jupyter_notebook`` is False, a CPU flag
that is not present is reported as absent, every probe returns a plain bool, and ``is_cuda_available`` gives the same answer
on repeated calls because it is memoized for the process. Probes that need a real device are only checked for their type."""

from __future__ import annotations

import sys
import types

import pytest

from pyutilz.core.pythonlib import hardware


@pytest.fixture()
def fresh_cpu_probe():
    """Forget the CPU flags read so far, and afterwards whatever a mocked probe has left."""
    hardware._cpu_flags.cache_clear()
    yield
    hardware._cpu_flags.cache_clear()


class TestNotebookDetection:
    def test_a_plain_python_process_is_not_a_notebook(self):
        assert hardware.is_jupyter_notebook() is False


class TestCpuFlags:
    def test_an_unknown_flag_is_absent(self):
        assert hardware.check_cpu_flag("zzz_no_such_flag") is False

    def test_the_default_probe_returns_a_bool(self):
        assert isinstance(hardware.check_cpu_flag("avx2"), bool)

    def test_the_cpu_is_probed_once_however_many_flags_are_asked_for(self, fresh_cpu_probe, monkeypatch):
        """One probe takes about 2 s, and building polars features asks several times per subgroup value."""
        probes = []
        monkeypatch.setitem(sys.modules, "cpuinfo", types.SimpleNamespace(get_cpu_info=lambda: probes.append(1) or {"flags": ["avx2", "sse4_2"]}))
        assert [hardware.check_cpu_flag(flag) for flag in ("avx2", "sse4_2", "avx512f", "avx2")] == [True, True, False, True]
        assert len(probes) == 1

    def test_a_probe_that_failed_is_tried_again(self, fresh_cpu_probe, monkeypatch):
        answers = iter([OSError("no memory"), {"flags": ["avx2"]}])

        def probe():
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setitem(sys.modules, "cpuinfo", types.SimpleNamespace(get_cpu_info=probe))
        assert hardware.check_cpu_flag("avx2") is False
        assert hardware.check_cpu_flag("avx2") is True


class TestCudaProbe:
    def test_the_probe_returns_a_bool(self):
        assert isinstance(hardware.is_cuda_available(), bool)

    def test_repeated_calls_agree(self):
        assert hardware.is_cuda_available() == hardware.is_cuda_available()
