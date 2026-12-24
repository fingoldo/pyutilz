"""A cache removes only what it wrote: files of other programs in its folder survive eviction and ``clear``."""

import os

from pyutilz.core.disk_cache import DiskCache

_FOREIGN = ("report.csv", "model.joblib", "notes", "data.pkl.bak", "other.sha256")


def test_a_foreign_file_older_than_every_entry_survives_eviction_and_clear(tmp_path):
    for name in _FOREIGN:
        (tmp_path / name).write_bytes(b"x" * 5_000)
        os.utime(tmp_path / name, (1_000_000, 1_000_000))
    cache = DiskCache(tmp_path, max_size_bytes=2_000)
    for number in range(4):
        cache.put(f"key{number}", b"v" * 1_000)
    assert _FOREIGN and all((tmp_path / name).exists() for name in _FOREIGN)
    cache.clear()
    assert sorted(path.name for path in tmp_path.iterdir() if path.name in _FOREIGN) == sorted(_FOREIGN)
    assert not list(tmp_path.glob("key*.pkl"))
