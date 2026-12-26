"""A git-tracked gzip backup for a machine-local cache, with auto-restore when the local copy is
missing or empty.

Ported from a downstream project's own LLM-cache durability fix (`autopsia`, 2026-08-13): a
multi-hour paid LLM classification run's verdict cache lived only under ``~/.cache`` with zero
backup anywhere, and survived a close call (a seed-directory wipe) purely by luck. The pattern this
module generalizes -- refresh a git-tracked gzip snapshot on every cache write, auto-restore from
it when the local cache is missing/empty -- was then found duplicated near-verbatim three times in
that project (a JSON-object cache, a second near-identical JSON-object cache, and a JSONL ledger)
before being pulled out here so a new cache in ANY project can opt in with two function calls
instead of re-copying the pattern a fourth time.

Two independent shapes are supported, matching the two the downstream project actually had:

- :func:`write_json_checkpoint` / :func:`read_json_with_checkpoint_fallback` for a cache that is a
  single JSON-serializable object (typically ``dict[str, Any]``) rewritten wholesale on every
  write -- the common shape for a ``{id: verdict}``-style cache.
- :func:`write_bytes_checkpoint` / :func:`read_bytes_with_checkpoint_fallback` for a cache that is
  itself a file on disk (a JSONL append-only ledger, a SQLite database) -- the checkpoint is a gzip of
  whatever the live file currently holds, no re-serialization. A SQLite database is copied through
  SQLite, because the rows written last may still lie in its ``-wal`` file and not in the database file.

Both write paths use the same atomic-rename discipline as the rest of this package's file-writing
helpers (a per-process-unique temp file, then ``Path.replace``): a crash mid-write can never leave
a torn/corrupt checkpoint that silently reads back as valid-but-wrong data.

Never a substitute for a real backup strategy on genuinely irreplaceable data -- this exists for
the specific, narrower case of a LOCALLY REGENERATED cache (an LLM call result, a scraped API
response) whose loss costs re-computation time/money but not correctness, where "committed to git"
is itself the durability guarantee a project already relies on for everything else in the repo.
"""

from __future__ import annotations

import gzip
import logging
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from pyutilz.core import jsonlib
from pyutilz.core.atomic_write import replace_content

logger = logging.getLogger(__name__)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path`` via a per-process-unique temp file that then replaces it --
    atomic on both POSIX and Windows (same volume), so a crash mid-write never leaves ``path``
    holding a torn/partial file that a reader could mistake for valid data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_content(path, payload)


def write_json_checkpoint(obj: Any, checkpoint_path: Path) -> None:
    """Gzip a JSON serialization of ``obj`` to ``checkpoint_path``, atomically. Call this after
    every write to the live cache so the checkpoint is never more than one write stale -- a human
    still has to ``git add``/commit the resulting file, but its on-disk content is always current,
    never dependent on a separately-remembered backup script."""
    payload = jsonlib.dumps_bytes(obj, indent=True, sort_keys=True)
    _atomic_write_bytes(checkpoint_path, gzip.compress(payload, mtime=0))


def read_json_with_checkpoint_fallback(cache_path: Path, checkpoint_path: Path) -> Any:
    """Read and return the JSON object at ``cache_path``. If ``cache_path`` is missing or empty
    (a fresh checkout, a wiped local cache directory) and ``checkpoint_path`` exists, decompresses
    and parses the checkpoint instead, writes it back out to ``cache_path`` (so the next call
    reads it directly, and any live-cache-writing code path stays oblivious to where the data
    originally came from), and returns it. Returns ``None`` if neither exists -- the same honest-
    absence contract as a cache that was simply never populated."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return jsonlib.loads(cache_path.read_text(encoding="utf-8"))
    if not checkpoint_path.exists():
        return None
    obj = jsonlib.loads(gzip.decompress(checkpoint_path.read_bytes()).decode("utf-8"))
    # Atomic (temp + replace): a concurrent reader must never see the restored cache half-written.
    _atomic_write_bytes(cache_path, jsonlib.dumps_bytes(obj, indent=True, sort_keys=True))
    return obj


def _current_content(path: Path) -> bytes:
    """What the file at ``path`` holds now; of a SQLite database a consistent copy, with the rows that only its write-ahead log has yet.

    SQLite is asked whether the file is a database, instead of reading its first bytes here: on POSIX systems closing a file drops every lock that
    the process holds on it, also the locks of an open connection to the same database.
    """
    from pyutilz.system.incremental_backup import snapshot_sqlite

    with tempfile.TemporaryDirectory() as folder:
        try:
            return snapshot_sqlite(path, Path(folder) / "snapshot").read_bytes()
        except sqlite3.DatabaseError as exc:
            if "not a database" not in str(exc):
                raise  # locked or damaged: a copy of its bytes would replace a good checkpoint with a torn one
    return path.read_bytes()


def write_bytes_checkpoint(cache_path: Path, checkpoint_path: Path) -> None:
    """Gzip a snapshot of the file at ``cache_path`` to ``checkpoint_path``, atomically. For a cache that IS a file on disk (a JSONL
    ledger, a SQLite database) rather than an in-memory object serialized fresh each time -- no re-serialization, just a compressed copy
    of what is currently there. The snapshot of a SQLite database has every committed row, also while the database is open in WAL mode.

    A no-op if ``cache_path`` does not exist yet or is empty: :func:`read_bytes_with_checkpoint_fallback` takes an empty file for a lost
    one, so it must not replace the checkpoint that it would be restored from.

    Args:
        cache_path: The file to take the snapshot of.
        checkpoint_path: Where the compressed snapshot goes.

    Raises:
        sqlite3.DatabaseError: the database is damaged, or another connection keeps it locked for several seconds. The checkpoint stays as it was.
    """
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        return
    _atomic_write_bytes(checkpoint_path, gzip.compress(_current_content(cache_path), mtime=0))


def _remove_leftover_logs(cache_path: Path, content: bytes) -> None:
    """Remove the ``-wal``, ``-shm`` and ``-journal`` files that a lost SQLite database left beside ``cache_path``, before ``content`` is put there.

    SQLite would replay them into the restored database and mix the rows of the two without an error.
    """
    from pyutilz.system.incremental_backup import SQLITE_HEADER, SQLITE_SIDECARS

    if not content.startswith(SQLITE_HEADER):
        return
    leftovers = [path for path in (Path(f"{cache_path}{suffix}") for suffix in SQLITE_SIDECARS) if path.is_file()]
    if leftovers:
        logger.warning("Removing %s: left by the lost database, and SQLite would replay it into the restored one", ", ".join(map(str, leftovers)))
    for leftover in leftovers:
        leftover.unlink()


def read_bytes_with_checkpoint_fallback(cache_path: Path, checkpoint_path: Path) -> bool:
    """Restore ``cache_path`` from ``checkpoint_path`` if ``cache_path`` is missing or empty and
    the checkpoint exists. Returns ``True`` if a restore happened, ``False`` otherwise (including
    when ``cache_path`` already had real content, or neither file exists) -- a caller that needs
    the actual bytes reads ``cache_path`` itself afterward, since restoring in place (rather than
    returning the bytes directly) is what lets an existing file-based reader (a SQLite connection
    open, a line-by-line JSONL scan) pick it up with no further change."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return False
    if not checkpoint_path.exists():
        return False
    content = gzip.decompress(checkpoint_path.read_bytes())
    _remove_leftover_logs(cache_path, content)
    _atomic_write_bytes(cache_path, content)
    return True
