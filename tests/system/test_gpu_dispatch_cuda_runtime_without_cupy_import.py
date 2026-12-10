"""The kernel-tuning cache's provenance and the GPU probes read the CUDA runtime through ``cupy_backends`` without importing the ``cupy`` package (whose import parses
every installed distribution's metadata), and give the same values the cupy import gives."""

import json
import subprocess
import sys

import pytest

pytest.importorskip("cupy_backends.cuda.api.runtime")

_PROBE = r"""
import json, sys
from pyutilz.performance.kernel_tuning.cache import cache_base as cb
from pyutilz.system import gpu_dispatch as gd
prov = cb._build_provenance()
free = gd._free_bytes_via_cupy(None)
out = {"cupy_imported": "cupy" in sys.modules, "prov": prov, "device": cb._current_device_id()}
import cupy
cb._build_provenance_cached.cache_clear()
cb._gpu_summary_cached.cache_clear()
out["prov_via_cupy"] = cb._build_provenance()
out["cupy_version"] = cupy.__version__
out["free_gap"] = abs(int(cupy.cuda.runtime.memGetInfo()[0]) - int(free)) if free is not None else None
print(json.dumps(out, default=str))
"""


def _cuda_usable() -> bool:
    """Whether the runtime bindings see a device."""
    from cupy_backends.cuda.api import runtime

    try:
        return int(runtime.getDeviceCount()) > 0
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_usable(), reason="no CUDA device")
def test_provenance_does_not_import_cupy_and_matches_the_cupy_values():
    """A fresh process builds the provenance and reads the device id and free VRAM without importing cupy; the values equal the ones read through cupy."""
    run = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=300, check=True)
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["cupy_imported"] is False
    assert out["prov"]["cupy_version"] == out["cupy_version"]
    for key in ("cupy_version", "cuda_runtime_version", "cuda_driver_version"):
        assert out["prov"][key] == out["prov_via_cupy"][key]
    assert out["device"] == 0
    assert out["free_gap"] is not None and out["free_gap"] < 64 * 1024 * 1024  # the cupy import itself creates a context and takes a little memory


def test_cupy_version_reads_the_version_file_when_cupy_is_not_imported(monkeypatch):
    """Without cupy in ``sys.modules`` the version comes from ``cupy/_version.py`` text, equal to what the import reports."""
    from pyutilz.performance.kernel_tuning.cache import cache_base as cb

    cupy = pytest.importorskip("cupy")
    monkeypatch.delitem(sys.modules, "cupy")  # restored at teardown
    assert cb._cupy_version() == cupy.__version__
