"""Without GPUtil, neither a requested GPU nor its free RAM can be verified, so the check refuses them."""

import sys

from pyutilz.system.system import misc


def _no_gputil(monkeypatch):
    """Make `import GPUtil` raise ImportError, as on a host where the package is not installed."""
    monkeypatch.setitem(sys.modules, "GPUtil", None)


def test_a_requested_gpu_minimum_is_refused_when_gputil_is_missing(monkeypatch):
    _no_gputil(monkeypatch)
    assert misc._gpu_initial_conditions_ok(4.0, []) is False


def test_a_named_gpu_is_refused_when_gputil_is_missing(monkeypatch, caplog):
    """The limits for its load would otherwise be checked against nothing, and nothing is always idle."""
    _no_gputil(monkeypatch)
    assert misc._gpu_initial_conditions_ok(0.0, [0, 1]) is False
    (record,) = caplog.records
    assert record.getMessage().startswith("GPUtil not available, so the requested GPUs ([0, 1]) and their free RAM (0.0 GB) cannot be verified: ")


def test_no_requested_gpu_minimum_passes_when_gputil_is_missing(monkeypatch):
    _no_gputil(monkeypatch)
    assert misc._gpu_initial_conditions_ok(0.0, []) is True
