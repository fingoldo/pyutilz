"""Incremental, append-only backup of directories that must never be lost: to a folder (a network share) or to S3.

The pieces a project wires into its own CLI:

- `BackupTarget` names a directory and, optionally, which of its files count; `find_changes` hashes every file (SQLite databases, recognised by
  content, through the online backup API, so a live one is read consistently) and returns those whose sha256 differs from the manifest. The
  `-wal`, `-shm` and `-journal` files of a database are not stored: the copy already holds what they say, and SQLite would replay a restored old
  one into newer data. A file or folder that is there but cannot be read does not stop the others; `find_changes` names each one and returns them
  in `Changes.unreadable`, so that a CLI can end with a failure code.
- `copy_to_folder` packs the changes into tar.gz archives built locally and copies each into `<dest>/archives/` in one write; a network
  share costs about half a second per file operation, so one object per file took a day for 57k small files and an archive takes minutes.
  `restore_from_folder` unpacks the latest copy of every file; one whose bytes differ from the manifest is never written under its own name.
- `upload_to_s3` uploads each change as a new object under a key carrying the date and hash (Glacier Deep Archive by default).
- `snapshot_tree` copies a directory into a new timestamped folder.
- `task_script` / `daily_task_command` register a daily Windows task through a batch file (`schtasks /TR` takes at most 261 characters).

Nothing here deletes or overwrites a stored object: archive and object names carry a date, a hash or a random suffix, and the manifest is
replaced atomically, retrying while a share holds the file just written.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import time
import uuid
import zlib
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import quote

logger = logging.getLogger(__name__)

SQLITE_HEADER = b"SQLite format 3\x00"
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")
SQLITE_SUFFIXES = (".sqlite3", ".sqlite", ".db")  # what was copied through the online backup API before manifest entries recorded it as `snapshot`
LOCK_WAIT_SECONDS = 5.0  # how long a database may stay locked by another process before this run skips it
_SQLITE_BUSY_CODES = (5, 6)  # SQLITE_BUSY and SQLITE_LOCKED; the sqlite3 module names them only from Python 3.11
_ByteSource = Union[IO[bytes], gzip.GzipFile]
_DAMAGED = (FileNotFoundError, EOFError, tarfile.TarError, zlib.error, gzip.BadGzipFile)  # what a missing or damaged stored object raises
FOLDER_MANIFEST = "_manifest.json"
FOLDER_ARCHIVE_DIR = "archives"
FOLDER_LEGACY_MANIFEST = "_manifest_one_file_objects.json"  # records of one-file gzip objects written before archives; the objects stay
ARCHIVE_BYTES = 256 * 1024 * 1024  # raw bytes per archive
_CHUNK_BYTES = 1 << 16  # read size; allocating a 1 MiB buffer took five times as long as everything else about hashing a small file
REPLACE_ATTEMPTS = 8  # a network share can hold a just-written file locked for a moment; the rename is retried with doubling waits
DEEP_ARCHIVE = "DEEP_ARCHIVE"

Manifest = Dict[str, Dict[str, Any]]


class CredentialError(RuntimeError):
    """A required environment variable is missing; the message names it and never carries a value."""


@dataclass(frozen=True)
class BackupTarget:
    """One directory to back up: `label` is its stable prefix in the manifest, `path` where it lives, `why` what it holds.

    `files` picks the files that count (a callable over `path`); by default every regular file under `path`, recursively."""

    label: str
    path: Path
    why: str = ""  # audit-exempt: unread_declared_field -- documents the target where the list of targets is written
    files: Optional[Callable[[Path], Iterable[Path]]] = None


@dataclass(frozen=True)
class Candidate:
    """One file that is new or changed since the manifest: `rel` is its manifest key, `source` what is read, `size` its bytes.

    `snapshot` is True for a database: `source` is then a private consistent copy, not the live file."""

    rel: str
    source: Path
    sha256: str
    size: int
    snapshot: bool = False


class Changes(List[Candidate]):
    """What one scan found to store, and in `unreadable` (`"<path>: <why>"` each) what is there but could not be read and so is NOT in the backup.

    A run whose `unreadable` is not empty is not a complete backup: a CLI should end with a failure code after it has stored the rest."""

    def __init__(self) -> None:
        super().__init__()
        self.unreadable: List[str] = []


def require_env(names: Sequence[str]) -> None:
    """Raise `CredentialError` naming every variable in `names` that is unset or empty."""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise CredentialError(f"missing environment variable(s): {', '.join(missing)}; set them in the environment of this process, no .env file is read")


def file_sha256(path: Path) -> str:
    """Hex sha256 of the file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _listing_error(folder: Path) -> Optional[str]:
    """Why this process may not list `folder`, or None; a walk leaves the files of such a folder out without saying so."""
    try:
        with os.scandir(folder):
            return None
    except OSError as exc:  # audit-exempt: non_neutral_except_fallback -- the caller reports the folder
        return str(exc)


def _files_under(root: Path, unreadable: Optional[List[str]] = None) -> Iterator[Path]:
    """Every regular file under `root`, sorted; the folders whose files are left out are logged once, after the walk.

    With `unreadable`, a folder that may not be listed (`root` included) is added to it instead; only links, which are not followed, are logged here."""
    left_out: List[str] = []

    def note(folder: Path, error: str) -> None:
        """A folder that may not be listed."""
        if unreadable is None:
            left_out.append(str(folder))
        else:
            unreadable.append(f"{folder}: {error}")

    root_error = _listing_error(root) if root.is_dir() else None
    if root_error is not None:
        note(root, root_error)
    for path in sorted(root.rglob("*")):  # walk-ok: a data directory, every file of which must be kept
        if path.is_file():
            yield path
        elif path.is_dir():
            error = _listing_error(path)
            if error is not None:
                note(path, error)
            elif path.is_symlink():
                left_out.append(str(path))
    if left_out:
        logger.warning("%d folder(s) are NOT in this backup, they are links or cannot be listed, e.g. %s", len(left_out), "; ".join(left_out[:3]))


def target_files(target: BackupTarget, unreadable: Optional[List[str]] = None) -> Iterator[Tuple[str, Path]]:
    """`(manifest key, path)` for every file of the target, keyed `<label>/<path relative to the target>`; `unreadable` collects unlistable folders."""
    if target.files is not None:
        for path in target.files(target.path):
            yield f"{target.label}/{path.relative_to(target.path).as_posix()}", path
        return
    if not target.path.exists():
        return
    for path in _files_under(target.path, unreadable):
        yield f"{target.label}/{path.relative_to(target.path).as_posix()}", path


def _listed(targets: Sequence[BackupTarget], manifest: Mapping[str, Mapping[str, Any]], unreadable: List[str]) -> List[Tuple[str, Path]]:
    """`(manifest key, path)` of every file of every target, listed before anything is read.

    Labels or files that would share a key are refused, because only one of them could be restored, and so is a label that leads out of the restore folder.
    A target without files is logged, as an error when the manifest shows that it had some: a drive that is not mounted looks like that."""
    labels = [os.path.normcase(_inside(Path(), target.label)) for target in targets]
    twice = sorted({label for label in labels if labels.count(label) > 1})
    if twice:
        raise ValueError(f"backup targets share a label: {', '.join(twice)}; the files of one would replace those of the other")
    paths: Dict[str, Path] = {}
    for target in targets:
        count = 0
        for rel, path in target_files(target, unreadable):
            count += 1
            if paths.setdefault(rel, path) != path:
                raise ValueError(f"{paths[rel]} and {path} would both be stored as {rel}; give their targets labels that do not contain each other")
        if not count:
            stored = sum(key.startswith(f"{target.label}/") for key in manifest)
            level = logging.ERROR if stored else logging.WARNING
            logger.log(level, "backup target %s has no files at %s; the manifest holds %d file(s) of it", target.label, target.path, stored)
    return list(paths.items())


def _read_only_uri(absolute: str) -> str:
    """The SQLite URI that opens the absolute posix-style path read-only; `#`, `?` and `%` are quoted, or SQLite would open, and create, a file of another name.

    `C:/x` needs a slash in front, and `//host/share/x` keeps both of its own, because a URI authority other than `localhost` is refused."""
    root = "" if absolute.startswith("/") else "/"
    return f"file://{root}{quote(os.fsencode(absolute), safe='/:')}?mode=ro"  # url-part-ok: a slash or nothing


def _open_read_only(path: Path, timeout: float) -> sqlite3.Connection:
    """A read-only connection to `path`."""
    return sqlite3.connect(_read_only_uri(Path(os.path.abspath(path)).as_posix()), uri=True, timeout=timeout)


def _is_sqlite(path: Path) -> bool:
    """True for a SQLite database, judged by content: `.db` is also used by other formats, and SQLite files carry any suffix.

    A file with the SQLite header that SQLite refuses (truncated, damaged) is not one: it can only be copied byte for byte."""
    with path.open("rb") as handle:
        if handle.read(len(SQLITE_HEADER)) != SQLITE_HEADER:
            return False
    try:
        with closing(_open_read_only(path, timeout=0)) as con:
            con.execute("PRAGMA schema_version").fetchone()
    except sqlite3.OperationalError:  # audit-exempt: non_neutral_except_fallback -- the header has said that it is a database
        return True  # locked right now, or it needs recovery first
    except sqlite3.DatabaseError as exc:
        logger.warning("%s has a SQLite header but SQLite refuses it (%s); it is copied byte for byte", path, exc)
        return False
    return True


def _database_of(name: str) -> Optional[str]:
    """The database that a `-wal`, `-shm` or `-journal` file name belongs to; None for any other name."""
    return next((name[: -len(suffix)] for suffix in SQLITE_SIDECARS if name.endswith(suffix)), None)


def _is_sidecar(path: Path) -> bool:
    """True for a log or index file that SQLite keeps beside a database which is there."""
    database = _database_of(str(path))
    return database is not None and Path(database).is_file() and _is_sqlite(Path(database))


def _online_backup(source: sqlite3.Connection, out: Path) -> None:
    """Copy the database behind `source` to `out` and close both. `Connection.backup` alone retries a locked database for ever; here it gives up."""
    started = time.monotonic()

    def stop_when_locked(status: int, _remaining: int, _total: int) -> None:
        """Called after every attempt to copy; raising ends the backup."""
        if status in _SQLITE_BUSY_CODES and time.monotonic() - started >= LOCK_WAIT_SECONDS:
            raise sqlite3.OperationalError("database is locked")

    with closing(source), closing(sqlite3.connect(str(out))) as copy:
        source.backup(copy, progress=stop_when_locked)


def _recovered_backup(path: Path, out: Path) -> None:
    """Copy a database that a read-only connection cannot open: a crashed writer left a journal that must be applied first, or its folder is read-only.

    SQLite needs write access for that, so it works on a private byte copy of the database and its logs, refused when one of them changed or went meanwhile."""

    def state() -> List[Tuple[str, int, int]]:
        """Suffix, size and modification time of the database file and of each log beside it."""
        parts = [(suffix, Path(f"{path}{suffix}")) for suffix in ("", "-wal", "-journal")]
        return [(suffix, part.stat().st_size, part.stat().st_mtime_ns) for suffix, part in parts if part.is_file()]

    before = state()
    with tempfile.TemporaryDirectory() as tmp:
        twin = Path(tmp) / "database"
        with suppress(FileNotFoundError):  # one that went shows in the comparison
            for suffix, _size, _mtime in before:
                shutil.copyfile(f"{path}{suffix}", f"{twin}{suffix}")
        if state() != before:
            raise sqlite3.OperationalError(f"{path} changed while it was copied")
        _online_backup(sqlite3.connect(str(twin)), out)


def snapshot_sqlite(path: Path, out: Path) -> Path:
    """A consistent copy of a live SQLite file at `out`, taken through the online backup API; returns `out`, which only ever holds a complete copy.

    Raises `sqlite3.OperationalError` when the file is missing, or when another process keeps the database locked for `LOCK_WAIT_SECONDS`."""
    partial = out.with_name(f"{out.name}.partial")
    try:
        try:
            _online_backup(_open_read_only(path, timeout=LOCK_WAIT_SECONDS), partial)
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc) or not path.is_file():
                raise  # a byte copy beside a writer would be torn, and one of nothing would be an empty database
            _recovered_backup(path, partial)
        replace_with_retry(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    return out


def load_manifest(path: Path) -> Manifest:
    """The manifest `{key: {sha256, size, ...}}`; empty when none exists yet."""
    if not path.exists():
        return {}
    loaded = json.loads(path.read_bytes())
    return dict(loaded) if isinstance(loaded, dict) else {}


def replace_with_retry(src: Path, dst: Path, attempts: int = REPLACE_ATTEMPTS, first_wait: float = 0.25) -> None:
    """`os.replace`, retried when the destination is briefly locked (an SMB share right after a write denies the rename now and then)."""
    wait = first_wait
    for attempt in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:  # noqa: PERF203 -- per-attempt retry loop; the try/except IS the retry mechanism
            if attempt == attempts:
                raise
            logger.warning("replace %s -> %s denied (attempt %d of %d), retrying in %.2fs: %s", src, dst, attempt, attempts, wait, exc)
            time.sleep(wait)
            wait *= 2


def save_manifest(path: Path, manifest: Mapping[str, Mapping[str, Any]]) -> None:
    """Write the manifest atomically (sorted keys, temp file, then a retried replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    replace_with_retry(tmp, path)


def _is_gone(path: Path) -> bool:
    """True when nothing is at `path` any more; False when it is there, or when that cannot even be asked."""
    try:
        path.stat()
    except FileNotFoundError:
        return True
    except OSError:  # audit-exempt: non_neutral_except_fallback -- a path that cannot be asked about counts as unreadable
        return False
    return False


def find_changes(targets: Sequence[BackupTarget], manifest: Mapping[str, Mapping[str, Any]], staging: Path) -> Changes:
    """Files whose sha256 differs from the manifest or that the manifest has not seen; SQLite databases are snapshotted under `staging` first.

    A file removed mid-run is left out with a warning. A file or folder that is there but cannot be read (locked, damaged, no access) does not stop the
    scan: each is logged as an error after it and returned in `Changes.unreadable`, so that the caller can fail the run. Raises `ValueError` when
    two targets share a label or two files a manifest key; a target without files is logged."""
    found = Changes()
    gone: List[str] = []
    for rel, path in _listed(targets, manifest, found.unreadable):
        try:
            if _is_sidecar(path):
                continue
            snapshot = _is_sqlite(path)
            source = snapshot_sqlite(path, staging / f"{uuid.uuid4().hex}.sqlite") if snapshot else path
            digest = file_sha256(source)
            size = source.stat().st_size
        except (OSError, sqlite3.Error) as exc:
            (gone if _is_gone(path) else found.unreadable).append(f"{path}: {exc}")
            continue
        if manifest.get(rel, {}).get("sha256") != digest:
            found.append(Candidate(rel, source, digest, size, snapshot))
    if gone:
        logger.warning("%d file(s) went away during the scan, e.g. %s", len(gone), "; ".join(gone[:3]))
    if found.unreadable:
        logger.error("%d file(s) NOT in this backup, cannot be read: %s", len(found.unreadable), "; ".join(found.unreadable))
    return found


def utc_day() -> str:
    """Today's UTC date as `YYYYMMDD`, the date part of every stored name."""
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def object_key(prefix: str, rel: str, digest: str, day: str) -> str:
    """Stable, never-reused object key: prefix, manifest key, date and the first 16 hash characters."""
    return f"{prefix}/{rel}/{day}-{digest[:16]}"


def _entry(item: Candidate, sha256: str, size: int, **stored_as: str) -> Dict[str, Any]:
    """The manifest entry of a stored file; for a database, and for a file whose suffix looks like one, it says whether the copy is a snapshot."""
    entry: Dict[str, Any] = {"sha256": sha256, "size": size, **stored_as}
    if item.snapshot or PurePosixPath(item.rel).suffix in SQLITE_SUFFIXES:
        entry["snapshot"] = item.snapshot
    return entry


def upload_to_s3(
    client: Any,
    bucket: str,
    changes: Sequence[Candidate],
    manifest: Manifest,
    manifest_path: Path,
    day: str,
    key_prefix: str,
    storage_class: str = DEEP_ARCHIVE,
) -> int:
    """Upload each change as a new object, saving the manifest after every file; returns the number uploaded. There is no delete call.

    A live file is copied to the temporary folder first and that copy is hashed and uploaded, so the key and the manifest describe the bytes that were
    stored even when the file changed after the scan. The folder needs room for the largest changed file."""
    done = 0
    gone: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for item in changes:
            source, digest, size = item.source, item.sha256, item.size
            if not item.snapshot:
                source = Path(tmp) / "upload"
                try:
                    live = item.source.open("rb")
                except OSError as exc:  # removed or locked since the scan: the next run picks it up
                    gone.append(f"{item.source}: {exc}")
                    continue
                with live:
                    digest, size = _copy_hashed(live, source)
            key = object_key(key_prefix, item.rel, digest, day)
            client.upload_file(str(source), bucket, key, ExtraArgs={"StorageClass": storage_class})
            manifest[item.rel] = _entry(item, digest, size, object_key=key)
            save_manifest(manifest_path, manifest)
            done += 1
    _report_gone(gone)
    return done


def _report_gone(gone: Sequence[str]) -> None:
    """One warning for the files that could no longer be opened after the scan."""
    if gone:
        logger.warning("%d file(s) went away or were locked after the scan and are not stored this run, e.g. %s", len(gone), "; ".join(gone[:3]))


class _HashingReader:
    """Reads a file while hashing exactly the bytes it hands over, so the manifest describes what was stored."""

    def __init__(self, handle: _ByteSource) -> None:
        self._handle = handle
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        """The next `size` bytes, added to the running hash."""
        chunk = self._handle.read(size)
        self.digest.update(chunk)
        return chunk


def _copy_hashed(source: _ByteSource, out: Path) -> Tuple[str, int]:
    """Write everything `source` yields to `out`; returns the hex sha256 and the number of those bytes."""
    reader = _HashingReader(source)
    with out.open("wb") as handle:
        shutil.copyfileobj(reader, handle, _CHUNK_BYTES)
        return reader.digest.hexdigest(), handle.tell()


def _chunks(changes: Sequence[Candidate], limit: int) -> Iterator[List[Candidate]]:
    """Consecutive groups of changes, each at most `limit` raw bytes unless one file alone is larger."""
    group: List[Candidate] = []
    size = 0
    for item in changes:
        if group and size + item.size > limit:
            yield group
            group, size = [], 0
        group.append(item)
        size += item.size
    if group:
        yield group


def copy_to_folder(dest: Path, changes: Sequence[Candidate], manifest: Manifest, manifest_path: Path, day: str, archive_bytes: int = ARCHIVE_BYTES) -> int:
    """Pack the changes into tar.gz archives built locally and copied into `dest/archives/` one file each; returns the number of files.

    An existing archive is never rewritten. The manifest is saved after every archive and names only archives already in place, so an
    interrupted run is resumed by the next one. Each entry records the sha256 and size of the bytes actually archived."""
    stamp = f"{datetime.now(timezone.utc).strftime('%H%M%S%f')}-{uuid.uuid4().hex[:8]}"
    done = 0
    gone: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for index, group in enumerate(_chunks(changes, archive_bytes)):
            name = f"{FOLDER_ARCHIVE_DIR}/{day}-{stamp}-{index:03d}.tar.gz"
            target = dest / name
            if target.exists():
                raise FileExistsError(f"{target} already exists; an archive is never rewritten")
            local = Path(tmp) / f"{index:03d}.tar.gz"
            entries: Manifest = {}
            with tarfile.open(local, "w:gz", compresslevel=6) as tar:
                for item in group:
                    info = tarfile.TarInfo(item.rel)
                    try:
                        opened = item.source.open("rb")
                    except OSError as exc:
                        gone.append(f"{item.source}: {exc}")
                        continue
                    with opened as handle:
                        info.size = os.fstat(handle.fileno()).st_size
                        reader = _HashingReader(handle)
                        tar.addfile(info, reader)  # type: ignore[arg-type]
                    entries[item.rel] = _entry(item, reader.digest.hexdigest(), info.size, archive=name, member=item.rel)
            if not entries:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            staging = target.with_name(target.name + ".partial")
            shutil.copyfile(local, staging)
            replace_with_retry(staging, target)
            manifest.update(entries)
            save_manifest(manifest_path, manifest)
            done += len(entries)
    _report_gone(gone)
    return done


def _inside(root: Path, name: str) -> Path:
    """`root/name` for a label or a name read back from the backup, refused when it leads outside `root`.

    Judged from the text for both path flavours, without touching the disk: one file operation on a share can cost half a second."""
    windows = PureWindowsPath(name)
    if windows.drive or windows.root or ".." in windows.parts or not windows.parts:
        raise ValueError(f"not a relative path inside the backup: {name!r}")
    return root / name


def _write_checked(partial: Path, target: Path, data: _ByteSource, sha256: str) -> bool:
    """Write one restored file through `partial`; False, with nothing left behind, when its bytes do not have the recorded sha256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if _copy_hashed(data, partial)[0] != sha256:
            return False
        replace_with_retry(partial, target)
        return True
    finally:
        partial.unlink(missing_ok=True)


def _stored_in_run(entry: Mapping[str, Any]) -> str:
    """The sortable date and run part of the name an entry is stored under."""
    stored = next((entry[key] for key in ("archive", "object_key") if entry.get(key)), "")
    return PurePosixPath(stored).name.rpartition("-")[0]


def _is_snapshot(rel: str, entry: Mapping[str, Any]) -> bool:
    """True when the stored file came from the online backup API; entries that do not say so are older, and the suffix decided it then."""
    return bool(entry.get("snapshot", PurePosixPath(rel).suffix in SQLITE_SUFFIXES))


def _restored_as(rel: str, manifest: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    """The name a stored file is restored under: its own key, except for a `-wal`, `-shm` or `-journal` file that SQLite would replay into newer data.

    Backups made before these files were left out hold them. The snapshot of a database already has their content, so beside one they are not restored (None).
    Beside a byte copy one may be needed, or may be an ordinary file; stored in an earlier run than the copy, it returns as `<key>.older`."""
    name = _database_of(rel) or ""
    database = manifest.get(name)
    if database is None:
        return rel
    if _is_snapshot(name, database):
        return None
    return f"{rel}.older" if _stored_in_run(manifest[rel]) < _stored_in_run(database) else rel


def _restore_targets(manifest: Mapping[str, Mapping[str, Any]], out_dir: Path) -> List[Tuple[str, Path]]:
    """`(manifest key, path to write)` for every entry a restore brings back, sorted. What is left out or renamed is logged.

    Raises `ValueError` for a key that leads outside `out_dir`, and when `out_dir` already holds a log that SQLite would replay into a restored database."""
    names = {rel: _restored_as(rel, manifest) for rel in sorted(manifest)}
    targets = [(rel, _inside(out_dir, name)) for rel, name in names.items() if name is not None]
    logs = [Path(f"{path}{suffix}") for rel, path in targets if _is_snapshot(rel, manifest[rel]) for suffix in ("-wal", "-journal")]
    in_the_way = [str(log) for log in logs if log.is_file() and log.stat().st_size]
    if in_the_way:
        raise ValueError(f"SQLite would replay {len(in_the_way)} log file(s) found in {out_dir} into restored databases, move them away: {in_the_way[:3]}")
    left_out = [rel for rel, name in names.items() if name is None]
    if left_out:
        logger.warning("not restoring %d SQLite log file(s) whose content the stored database has, e.g. %s", len(left_out), "; ".join(left_out[:3]))
    renamed = [str(name) for rel, name in names.items() if name not in (rel, None)]
    if renamed:
        logger.warning("%d file(s) named like a SQLite log, but stored before their database, are restored as, e.g., %s", len(renamed), "; ".join(renamed[:3]))
    return targets


def _restore_archive(archive: Path, partial: Path, wanted: Dict[str, Tuple[str, Path, str]], failed: List[str]) -> int:
    """Restore the `wanted` members `{member: (key, target, sha256)}` of one archive; returns how many, and adds what could not be restored to `failed`.

    The archive is copied off the share once and read front to back: pulling members out of a tar.gz in another order re-decompresses it from the start for
    every backward step, which over a share took two hours for a fifth of the data before the read failed."""
    restored = 0
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "archive.tar.gz"
        try:
            shutil.copyfile(archive, local)
            with tarfile.open(local, "r|gz") as tar:
                for member in tar:
                    data = tar.extractfile(member) if member.name in wanted and member.isfile() else None
                    if data is None:
                        continue
                    rel, target, digest = wanted.pop(member.name)
                    if _write_checked(partial, target, data, digest):
                        restored += 1
                    else:
                        failed.append(f"{rel} does not match its recorded sha256")
        except _DAMAGED as exc:
            failed.append(f"{archive.name} cannot be read to its end ({exc!r})")
    if wanted:
        failed.append(f"{archive.name} lacks {len(wanted)} member(s) the manifest names, e.g. {sorted(wanted)[:3]}")
    return restored


def restore_from_folder(dest: Path, out_dir: Path) -> int:
    """Unpack the latest copy of every manifest entry under `out_dir/<manifest key>`, checking each against its sha256; returns the count.

    What is damaged does not stop the rest: `ValueError` at the end names every file whose bytes differ from the manifest, which is then not written, and every
    archive that is missing, cut short or lacks a member. A manifest that names a path outside `dest` or `out_dir` is refused before anything is read, and so is
    an `out_dir` with a SQLite log that would be replayed into a restored database. Log files that older backups stored beside a database are left out, or
    returned as `<key>.older`, with a warning.

    Entries without an archive are one-file gzip objects named `<object_key>.gz`."""
    manifest = load_manifest(dest / FOLDER_MANIFEST)
    by_archive: Dict[Path, Dict[str, Tuple[str, Path, str]]] = {}
    one_file: List[Tuple[Path, str, Path, str]] = []
    failed: List[str] = []
    taken: Dict[str, str] = {}
    for rel, target in _restore_targets(manifest, out_dir):
        entry = manifest[rel]
        twin = taken.setdefault(os.path.normcase(target), rel)
        if twin != rel:
            failed.append(f"{rel} has the same name as {twin} on this system")
        elif "archive" in entry:
            by_archive.setdefault(_inside(dest, entry["archive"]), {})[entry["member"]] = (rel, target, entry["sha256"])
        else:
            one_file.append((_inside(dest, f"{entry['object_key']}.gz"), rel, target, entry["sha256"]))
    partial = out_dir / f"{uuid.uuid4().hex[:12]}.partial"
    restored = sum(_restore_archive(archive, partial, wanted, failed) for archive, wanted in sorted(by_archive.items()))
    for stored, rel, target, digest in one_file:
        try:
            with gzip.open(stored, "rb") as src:
                intact = _write_checked(partial, target, src, digest)
        except _DAMAGED as exc:
            failed.append(f"{rel} cannot be read ({exc!r})")
            continue
        if intact:
            restored += 1
        else:
            failed.append(f"{rel} does not match its recorded sha256")
    if failed:
        raise ValueError(f"restored {restored} file(s), but {len(failed)} problem(s) remain: " + "; ".join(failed[:20]))
    return restored


def set_aside_one_file_objects(dest: Path, manifest: Manifest) -> Manifest:
    """Move the records of one-file gzip objects into `FOLDER_LEGACY_MANIFEST` and return the rest, so those files are archived again.

    The objects themselves stay on the share; restoring thousands of them one share operation at a time costs hours, an archive seconds."""
    legacy = {rel: entry for rel, entry in manifest.items() if "archive" not in entry}
    if not legacy:
        return manifest
    path = dest / FOLDER_LEGACY_MANIFEST
    kept = load_manifest(path)
    for rel, entry in legacy.items():
        kept.setdefault(rel, entry)
    save_manifest(path, kept)
    return {rel: entry for rel, entry in manifest.items() if "archive" in entry}


def archived_entries(manifest: Mapping[str, Dict[str, Any]]) -> Manifest:
    """Only the entries stored in archives: what a dry run compares against, without moving the one-file records aside."""
    return {rel: entry for rel, entry in manifest.items() if "archive" in entry}


def snapshot_tree(source: Path, dest_root: Path, stamp: Optional[str] = None) -> Path:
    """Copy every file under `source` into a new `dest_root/<stamp>` folder and return it; refuses a destination inside `source`.

    SQLite databases go through the online backup API so a copy taken while a server writes is consistent, and their log files are left out; every other
    file is copied byte for byte."""
    source, dest_root = source.resolve(), dest_root.resolve()
    if dest_root == source or source in dest_root.parents:
        raise ValueError(f"backup destination {dest_root} is inside the data directory {source}")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") if stamp is None else stamp
    target = dest_root / name
    target.mkdir(parents=True, exist_ok=False)
    for path in _files_under(source):
        if _is_sidecar(path):
            continue
        out = target / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        if _is_sqlite(path):
            snapshot_sqlite(path, out)
        else:
            shutil.copy2(path, out)
    return target


def summary(changes: Sequence[Candidate]) -> str:
    """`N file(s), B bytes (G GB)` for a list of changes."""
    total = sum(c.size for c in changes)
    return f"{len(changes)} file(s), {total} bytes ({total / 1e9:.3f} GB)"


def _batch_quoted(text: str) -> str:
    """`text` in double quotes for a line of a batch file, spelled so that cmd.exe hands it on unchanged.

    Between quotes cmd interprets only `%`, which is doubled. A quote inside `text` would end that protection, so then every special character gets a caret
    instead. A line break ends the command whatever is done, and is refused."""
    if "\n" in text or "\r" in text:
        raise ValueError(f"a batch file cannot hold a value with a line break: {text!r}")
    line = f'"{text}"'
    if '"' in text:
        line = re.sub(r'[&|<>^"]', r"^\g<0>", line)
    return line.replace("%", "%%")


def _batch_argument(arg: str) -> str:
    """One program argument for a batch file; a Windows program reads backslashes before a quote, or before the closing one, in pairs."""
    if re.fullmatch(r"[\w.:=+,@-]+", arg, flags=re.ASCII):
        return arg
    return _batch_quoted(re.sub(r'(\\*)("|\Z)', lambda run: run.group(1) * 2 + ('\\"' if run.group(2) else ""), arg))


def task_script(cwd: Path, argv: Sequence[str], log_path: Path, env: Optional[Mapping[str, str]] = None, python: str = sys.executable) -> str:
    """A Windows batch file that enters `cwd`, sets `env`, runs `python <argv>` and appends its output to `log_path`.

    Values arrive exactly as given, `%`, `&` and quotes included; one with a line break raises `ValueError`."""
    lines = ["@echo off", f"cd /d {_batch_quoted(str(cwd))}"]
    lines += [f"set {_batch_quoted(f'{name}={value}')}" for name, value in sorted((env or {}).items())]
    lines.append(" ".join([_batch_quoted(python), *map(_batch_argument, argv), ">>", _batch_quoted(str(log_path)), "2>&1"]))
    return "\r\n".join(lines) + "\r\n"


def daily_task_command(task_name: str, run: str, time_of_day: str = "03:00") -> List[str]:
    """The `schtasks` argument list for a daily task; without `/F` it never overwrites an existing task. `run` must fit in 261 characters."""
    if len(run) > 261:
        raise ValueError(f"schtasks /TR takes at most 261 characters, got {len(run)}; run a batch file from task_script instead")
    return ["schtasks", "/Create", "/SC", "DAILY", "/ST", time_of_day, "/TN", task_name, "/TR", run]
