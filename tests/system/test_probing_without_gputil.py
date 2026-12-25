"""When GPUtil cannot be imported, the log says why.

GPUtil imports ``distutils``, which Python 3.12 has removed. It was installed and still "not available", and the message advised to install it.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import pytest

from pyutilz.performance.kernel_tuning import registry
from pyutilz.system.system import misc, probing

REASON = "No module named 'distutils'"


@pytest.fixture(autouse=True)
def _gputil_without_distutils(monkeypatch, tmp_path, caplog):
    (tmp_path / "GPUtil.py").write_text(f"raise ModuleNotFoundError({REASON!r}, name='distutils')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "GPUtil", raising=False)
    caplog.set_level(logging.WARNING)


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def test_the_list_of_the_gpus(caplog):
    assert probing.get_gpuutil_gpu_info() == []
    assert _warnings(caplog) == [f"Can't import GPUtil: ModuleNotFoundError: {REASON}"]


def test_the_check_of_the_free_memory(caplog):
    assert misc._gpu_initial_conditions_ok(4.0, []) is False
    (message,) = _warnings(caplog)
    assert message == f"GPUtil not available, so the requested GPUs (All) and their free RAM (4.0 GB) cannot be verified: ModuleNotFoundError: {REASON}"


def test_the_tuning_of_all_kernels(caplog, monkeypatch):
    kernel = SimpleNamespace(gpu_capable=True, scenario_specs=list)
    monkeypatch.setattr(registry, "discover_tuners", lambda package, **kwargs: {"kernel": kernel})
    assert registry.retune_all(package="any") == {}
    (message,) = _warnings(caplog)
    assert REASON in message and 'pip install "pyutilz[system]"' in message
