"""Meta-test: no wall-clock measurement in pyutilz times GPU work without synchronizing the device.

A CUDA launch is asynchronous, so a timer stopped straight after it measures the launch, not the
compute. Measured on this repo's box with a cupy 4000x4000 float32 matmul: 0.0366 ms unsynchronized
vs 69.42 ms synchronized, a 1894x under-count. ``time_backend`` shipped exactly that defect, and its
output is written into the on-disk kernel-tuning cache -- which is read back in later sessions and
by mlframe, so one unsynchronized timer locks the wrong backend in permanently and across projects.
Nothing about the number looks wrong once it is in the cache, which is why this has to be caught at
the source rather than by inspecting results.

The rule lives in ``py_ci_shared.gpu_timing_sync`` (unit-tested there) because mlframe carries the
same exposure; this file only points it at pyutilz's source tree. Blocking, no baseline: the tree is
at zero, and a deliberate launch-latency measurement declares itself with an in-source
``gpu-timing-async-intentional`` comment instead of a grandfathered entry.

Static only -- no CUDA device, no cupy, no GPU of any kind is needed to run it.
"""

from __future__ import annotations

import ast
from pathlib import Path

# py-ci-shared requires python>=3.9, so tests/conftest.py ignores this module on the 3.8 legs; on every other leg a
# missing install fails collection instead of skipping the gate.
from py_ci_shared import gpu_timing_sync
from py_ci_shared._core import Finding, ParsedFile, nodes_of
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

PYUTILZ_DIR = Path(pyutilz.__file__).resolve().parent
SRC_ROOT = PYUTILZ_DIR.parent

# Keys are "<path relative to src/>::<function>". Empty by design: prefer the in-source
# ``gpu-timing-async-intentional`` marker, which keeps the justification beside the measurement.
ALLOWLIST: frozenset = frozenset()


def test_no_unsynchronized_gpu_timings_in_pyutilz() -> None:
    gpu_timing_sync.assert_no_unsynchronized_gpu_timings(sorted(PYUTILZ_DIR.rglob("*.py")), root=SRC_ROOT, allowlist=ALLOWLIST)


def test_checker_flags_the_kernel_tuning_regression_shape(tmp_path: Path) -> None:
    """The gate must be able to fail, on the exact shape ``time_backend`` shipped.

    Without this the meta-test above is indistinguishable from a check that scans nothing -- the
    recurring failure mode across this repo's audit waves has been a gate that passes because it
    never actually looked.
    """
    regression_shape = '''
import time
from typing import Callable


def time_backend(fn, make_inputs, *, n_iters=2, timer: Callable[[], float] = time.perf_counter) -> float:
    """Median per-call wall time of a CPU or GPU backend, contended (see GPUtil idle gate)."""

    def _run(inputs_list, out):
        for args in inputs_list:
            t0 = timer()
            fn(*args)
            out.append(timer() - t0)

    samples: list = []
    _run([make_inputs() for _ in range(n_iters)], samples)
    return min(samples)
'''
    path = tmp_path / "benchmark.py"
    path.write_text(regression_shape.lstrip("\n"), encoding="utf-8")
    findings = gpu_timing_sync.find_unsynchronized_gpu_timings([path])
    assert [(f.function, f.shape) for f in findings] == [("_run", "injected-callable-in-gpu-module")]


def _null_stream_syncs_in(parsed: ParsedFile) -> list[Finding]:
    """Every ``<x>.Stream.null.synchronize()`` / ``<x>.null.synchronize()`` call of one file."""
    return [
        Finding(parsed.rel, node.lineno, "null-stream-sync", "a wait for the null stream alone")
        for node in nodes_of(parsed.tree, ast.Call)
        if isinstance(node.func, ast.Attribute)
        and node.func.attr == "synchronize"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "null"
    ]


def test_no_null_stream_only_sync_in_pyutilz() -> None:
    """The shared gate accepts ANY sync call, so it could not see that ``synchronize_gpu_if_available`` waited only on
    cupy's null stream (other streams, per-thread default streams and numba.cuda were timed at launch; audit
    2026-09-26 GEN-4). A null-stream wait is never a device barrier; use ``cupy.cuda.runtime.deviceSynchronize()``."""
    offenders = findings_over(PYUTILZ_DIR, _null_stream_syncs_in, min_files=150, allow_unparsed=False, use_git=None)
    assert offenders == [], "null-stream-only GPU sync (not a device barrier):\n" + "\n".join(one.render() for one in offenders)


def test_null_stream_checker_can_fail(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text("import cupy as _cp\n\ndef f():\n    _cp.cuda.Stream.null.synchronize()\n    _cp.cuda.runtime.deviceSynchronize()\n", encoding="utf-8")
    assert [one.line for one in findings_over(tmp_path, _null_stream_syncs_in, min_files=1, allow_unparsed=False, use_git=None)] == [4]


def test_the_timing_helper_is_a_device_barrier() -> None:
    """Behavioural half: with a fake cupy that has a live context, the helper must call ``deviceSynchronize``."""
    import sys
    from unittest import mock

    import pyutilz.dev.benchmarking as bm

    cp = mock.MagicMock(name="cupy")
    cp.cuda.runtime.getDeviceCount.return_value = 1
    cp.cuda.driver.ctxGetCurrent.return_value = 1
    with mock.patch.dict(sys.modules, {"cupy": cp}), mock.patch.object(bm, "_numba_cuda_initialised", return_value=False):
        bm.synchronize_gpu_if_available()
    cp.cuda.runtime.deviceSynchronize.assert_called_once_with()
