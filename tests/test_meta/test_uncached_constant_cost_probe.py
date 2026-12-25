"""No function repeats on every call a probe whose answer cannot change within the process.

A helper that shells out, rebuilds a ``ctypes`` library handle, probes the CPU or calls ``os.makedirs(exist_ok=True)``
on every call pays for it each time: 64 ms per dispatch decision was measured for one nvidia-smi run.

Each finding is either memoized or, where the probe has to be re-taken, marked on its line:
``# audit-exempt: uncached_constant_cost_probe -- <reason>``.
"""

from __future__ import annotations

from pathlib import Path

import pyutilz
from py_ci_shared.code_audit import scan_uncached_constant_cost_probe

SRC_DIR = Path(pyutilz.__file__).resolve().parent

# Owned by another session; their findings are handed over there.
NOT_CHECKED = "llm/claude_code_"
_MARKER = "# audit-exempt: uncached_constant_cost_probe -- "


def _marked(file: str, line: int) -> bool:
    """The scanner does not read markers itself."""
    return _MARKER in (SRC_DIR / file).read_text(encoding="utf-8").splitlines()[line - 1]  # audit-exempt: source_text_assertion -- the marker comment is what is being read


def test_no_uncached_constant_cost_probe() -> None:
    findings = [f for f in scan_uncached_constant_cost_probe(SRC_DIR) if not f.file.startswith(NOT_CHECKED) and not _marked(f.file, f.line)]
    assert not findings, "\n".join(f"{f.file}:{f.line}  {f.detail}" for f in findings)
