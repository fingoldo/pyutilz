"""The tuner discovery walks a package without importing its benchmark subpackages, whose scripts run their work at import."""

import sys
from unittest.mock import patch

from pyutilz.performance.kernel_tuning import discover_tuners


def test_discovery_leaves_benchmark_subpackages_alone(tmp_path, monkeypatch, caplog):
    """Every library module is imported, nested and after a broken neighbour too; nothing under ``_benchmarks`` or ``benchmarks`` is, at any depth."""
    root = tmp_path / "walked_pkg"
    files = {
        "__init__.py": "",
        "first.py": "",
        "broken.py": "raise RuntimeError('broken module')",
        "sub/__init__.py": "",
        "sub/leaf.py": "",
        "sub/benchmarks/__init__.py": "raise AssertionError('imported')",
        "_benchmarks/__init__.py": "",
        "_benchmarks/bench_slow.py": "raise AssertionError('imported')",
        "my_benchmarks_helper.py": "",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with patch.dict(sys.modules):  # puts sys.modules back as it was, so the walked package does not stay imported
        discover_tuners("walked_pkg")
        loaded = {name for name in sys.modules if name.startswith("walked_pkg")}
    assert loaded == {"walked_pkg", "walked_pkg.first", "walked_pkg.sub", "walked_pkg.sub.leaf", "walked_pkg.my_benchmarks_helper"}
    assert "walked_pkg.broken" in caplog.text and "benchmarks" not in caplog.text.replace("my_benchmarks_helper", "")
