"""Small behaviour that depends on one value: a scalar operand, an address part, a lost file, a silent tunnel."""

import logging
import pkgutil
from datetime import datetime
from importlib import import_module

import numpy as np
import pytest

from pyutilz.performance.kernel_tuning.residency import operands_residency
from pyutilz.system import incremental_backup, monitoring


class _Device:
    __cuda_array_interface__: dict = {}


def test_a_numpy_scalar_is_no_host_array():
    assert operands_residency((_Device(), np.float32(1), np.int64(2))) == "device"


def test_a_job_name_is_one_part_of_the_address():
    endpoint, _data, _params = monitoring._heartbeat_target("nightly backup #2/a?", 0, None, "healthchecks.io", None)
    assert endpoint == "https://hc-ping.com/nightly%20backup%20%232%2Fa%3F/0"


def test_a_file_removed_after_the_scan_does_not_end_the_run(tmp_path, caplog):
    sources = []
    for name in ("a", "b", "c"):
        path = tmp_path / name
        path.write_text(name)
        sources.append(incremental_backup.Candidate(name, path, incremental_backup.file_sha256(path), 1, False))
    sources[1].source.unlink()
    manifest: dict = {}
    with caplog.at_level(logging.WARNING):
        done = incremental_backup.copy_to_folder(tmp_path / "out", sources, manifest, tmp_path / "manifest.json", f"{datetime(2026, 1, 1):%Y%m%d}")
    assert done == 2 and sorted(manifest) == ["a", "c"]
    assert "b" in caplog.text


def test_every_connection_keyword_set_has_keepalives():
    pytest.importorskip("psycopg2")
    from pyutilz.database._keepalives import TCP_KEEPALIVES
    from pyutilz.database.db import connection

    params = connection._postgres_connect_params("d", "h", 5432, "u", "p", None, None)
    assert {key: params[key] for key in TCP_KEEPALIVES} == TCP_KEEPALIVES


@pytest.mark.parametrize("package", ["pyutilz.core", "pyutilz.dev", "pyutilz.system"])
def test_every_public_submodule_is_reachable_as_an_attribute(package):
    parent = import_module(package)
    hook = parent.__getattr__
    names = [info.name for info in pkgutil.iter_modules(parent.__path__) if not info.name.startswith("_")]
    unknown = []
    for name in names:
        try:
            if hook(name) is None:
                unknown.append(name)
        except ImportError:  # an extra that is not installed is another matter than a name that the hook does not know
            pass
    assert names and not unknown, unknown
