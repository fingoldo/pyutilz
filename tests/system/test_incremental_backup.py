"""Incremental backup: only changes are stored, nothing is overwritten or deleted, and a restore is byte-identical or refused."""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from pyutilz.system import incremental_backup as ib


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A directory with two small files."""
    root = tmp_path / "data"
    root.mkdir()
    (root / "a.jsonl").write_bytes(b"one\n")
    (root / "sub").mkdir()
    (root / "sub" / "b.jsonl").write_bytes(b"two\n")
    return root


def _run(targets: List[ib.BackupTarget], dest: Path, tmp_path: Path, archive_bytes: int = ib.ARCHIVE_BYTES) -> int:
    """One folder backup run the way a CLI wires it: set aside one-file records, find changes, archive them."""
    manifest_path = dest / ib.FOLDER_MANIFEST
    manifest = ib.set_aside_one_file_objects(dest, ib.load_manifest(manifest_path))
    staging = tmp_path / "staging"
    staging.mkdir(exist_ok=True)
    changes = ib.find_changes(targets, manifest, staging)
    return ib.copy_to_folder(dest, changes, manifest, manifest_path, ib.utc_day(), archive_bytes=archive_bytes)


def _archives(dest: Path) -> List[Path]:
    """The archives under the destination, sorted."""
    return sorted((dest / ib.FOLDER_ARCHIVE_DIR).glob("*.tar.gz"))


def test_first_run_archives_everything_second_nothing_a_change_one_new_archive(data: Path, tmp_path: Path) -> None:
    targets = [ib.BackupTarget("d", data)]
    dest = tmp_path / "share"
    assert _run(targets, dest, tmp_path) == 2
    first = _archives(dest)
    assert len(first) == 1
    assert _run(targets, dest, tmp_path) == 0
    assert _archives(dest) == first
    (data / "a.jsonl").write_bytes(b"one\nmore\n")
    assert _run(targets, dest, tmp_path) == 1
    after = _archives(dest)
    assert len(after) == 2 and set(first) <= set(after)
    assert not list(dest.rglob("*.partial"))
    out = tmp_path / "restored"
    assert ib.restore_from_folder(dest, out) == 2
    assert (out / "d" / "a.jsonl").read_bytes() == b"one\nmore\n"
    assert (out / "d" / "sub" / "b.jsonl").read_bytes() == b"two\n"


def test_archives_split_by_raw_size(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "share"
    assert _run([ib.BackupTarget("d", data)], dest, tmp_path, archive_bytes=1) == 2
    assert len(_archives(dest)) == 2


def test_restore_refuses_bytes_that_do_not_match_the_manifest(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "share"
    _run([ib.BackupTarget("d", data)], dest, tmp_path)
    manifest = ib.load_manifest(dest / ib.FOLDER_MANIFEST)
    manifest["d/a.jsonl"]["sha256"] = "0" * 64
    ib.save_manifest(dest / ib.FOLDER_MANIFEST, manifest)
    with pytest.raises(ValueError, match=r"d/a.jsonl"):
        ib.restore_from_folder(dest, tmp_path / "restored")


def test_restore_refuses_an_archive_missing_a_named_member(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "share"
    _run([ib.BackupTarget("d", data)], dest, tmp_path)
    manifest = ib.load_manifest(dest / ib.FOLDER_MANIFEST)
    manifest["d/ghost.jsonl"] = dict(manifest["d/a.jsonl"], member="d/ghost.jsonl")
    ib.save_manifest(dest / ib.FOLDER_MANIFEST, manifest)
    with pytest.raises(ValueError, match="lacks 1 member"):
        ib.restore_from_folder(dest, tmp_path / "restored")


def test_one_file_objects_restore_and_are_archived_again_with_their_records_kept(data: Path, tmp_path: Path) -> None:
    dest = tmp_path / "share"
    key = "prefix/d/a.jsonl/20261127-0123456789abcdef"
    (dest / key).parent.mkdir(parents=True)
    with gzip.open(dest / f"{key}.gz", "wb") as out:
        out.write(b"one\n")
    old = {"sha256": ib.file_sha256(data / "a.jsonl"), "size": 4, "object_key": key}
    ib.save_manifest(dest / ib.FOLDER_MANIFEST, {"d/a.jsonl": old})
    assert ib.restore_from_folder(dest, tmp_path / "legacy") == 1
    assert (tmp_path / "legacy" / "d" / "a.jsonl").read_bytes() == b"one\n"
    assert _run([ib.BackupTarget("d", data)], dest, tmp_path) == 2
    manifest = ib.load_manifest(dest / ib.FOLDER_MANIFEST)
    assert sorted(manifest) == ["d/a.jsonl", "d/sub/b.jsonl"]
    assert all("archive" in e for e in manifest.values())
    assert ib.load_manifest(dest / ib.FOLDER_LEGACY_MANIFEST) == {"d/a.jsonl": old}
    assert (dest / f"{key}.gz").exists()
    assert ib.archived_entries({"x": old, **manifest}) == manifest


def test_manifest_keeps_every_archived_file_when_a_later_archive_fails(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = ib.Candidate("d/a.jsonl", data / "a.jsonl", ib.file_sha256(data / "a.jsonl"), 4)
    second = ib.Candidate("d/second.jsonl", data / "a.jsonl", ib.file_sha256(data / "a.jsonl"), 4)
    copy, copied = ib.shutil.copyfile, []

    def copy_once(source, target):
        if copied:
            raise OSError("the destination went away")
        copied.append(target)
        return copy(source, target)

    monkeypatch.setattr(ib.shutil, "copyfile", copy_once)
    dest = tmp_path / "share"
    manifest: ib.Manifest = {}
    with pytest.raises(OSError, match="went away"):
        ib.copy_to_folder(dest, [good, second], manifest, dest / ib.FOLDER_MANIFEST, "20261127", archive_bytes=1)
    saved = ib.load_manifest(dest / ib.FOLDER_MANIFEST)
    assert list(saved) == ["d/a.jsonl"]
    assert (dest / saved["d/a.jsonl"]["archive"]).exists()


def test_find_changes_snapshots_sqlite_honours_a_file_selector_and_skips_unreadable(data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db = data / "store.sqlite3"
    con = sqlite3.connect(str(db))
    con.execute("create table t (x)")
    con.execute("insert into t values (1)")
    con.commit()
    staging = tmp_path / "staging"
    staging.mkdir()
    only_db = ib.BackupTarget("d", data, files=lambda root: [root / "store.sqlite3"])
    try:
        changes = ib.find_changes([only_db], {}, staging)
    finally:
        con.close()
    assert [c.rel for c in changes] == ["d/store.sqlite3"]
    assert changes[0].source.parent == staging
    removed = ib.BackupTarget("d", data, files=lambda root: [root / "nope.jsonl", root / "gone.jsonl"])
    with caplog.at_level("WARNING", logger=ib.__name__):
        scan = ib.find_changes([removed], {}, staging)
    assert scan == [] and scan.unreadable == []
    assert [(r.levelname, r.getMessage().split(",")[0]) for r in caplog.records] == [("WARNING", "2 file(s) went away during the scan")]


def test_every_unreadable_store_is_named_and_the_others_are_still_found(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    for number in range(5):
        (other / f"store{number}.db").write_bytes(b"x")
    real = ib.file_sha256

    def locked(path: Path) -> str:
        """`file_sha256` while another program holds every store of `other`."""
        if path.parent == other:
            raise PermissionError("held")
        return real(path)

    monkeypatch.setattr(ib, "file_sha256", locked)
    with caplog.at_level("WARNING", logger=ib.__name__):
        scan = ib.find_changes([ib.BackupTarget("o", other), ib.BackupTarget("d", data)], {}, tmp_path)
    assert [change.rel for change in scan] == ["d/a.jsonl", "d/sub/b.jsonl"]
    assert scan.unreadable == [f"{other / f'store{number}.db'}: held" for number in range(5)]
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == [f"{len(scan.unreadable)} file(s) NOT in this backup, cannot be read: {'; '.join(scan.unreadable)}"]


def test_a_target_without_files_is_logged_as_an_error_once_it_had_some_and_the_others_are_kept(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A drive that is not mounted looks like an empty directory; "0 changes" every night would hide it."""
    absent = ib.BackupTarget("x", tmp_path / "absent")
    with caplog.at_level("WARNING", logger=ib.__name__):
        assert [change.rel for change in ib.find_changes([absent, ib.BackupTarget("d", data)], {}, tmp_path)] == ["d/a.jsonl", "d/sub/b.jsonl"]
        assert ib.find_changes([absent], {"x/one": {}, "x/two": {}, "xy/other": {}}, tmp_path) == []
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
        ("WARNING", f"backup target x has no files at {tmp_path / 'absent'}; the manifest holds 0 file(s) of it"),
        ("ERROR", f"backup target x has no files at {tmp_path / 'absent'}; the manifest holds 2 file(s) of it"),
    ]


def test_targets_whose_files_could_not_be_restored_apart_are_refused(data: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "b.jsonl").write_bytes(b"another b\n")
    with pytest.raises(ValueError, match="share a label: same"):
        ib.find_changes([ib.BackupTarget("same", data), ib.BackupTarget("same", other)], {}, tmp_path)
    with pytest.raises(ValueError, match=r"would both be stored as d/sub/b\.jsonl"):
        ib.find_changes([ib.BackupTarget("d", data), ib.BackupTarget("d/sub", other)], {}, tmp_path)
    assert len(ib.find_changes([ib.BackupTarget("d", data), ib.BackupTarget("e", other)], {}, tmp_path)) == 3


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows treats names that differ in case as one")
def test_names_that_windows_treats_as_one_are_refused_or_reported(data: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="share a label"):
        ib.find_changes([ib.BackupTarget("D", data), ib.BackupTarget("d", data / "sub")], {}, tmp_path)
    dest, out = tmp_path / "share", tmp_path / "restored"
    changes = [
        ib.Candidate("d/README", data / "a.jsonl", ib.file_sha256(data / "a.jsonl"), 4),
        ib.Candidate("d/readme", data / "sub" / "b.jsonl", ib.file_sha256(data / "sub" / "b.jsonl"), 4),
    ]
    ib.copy_to_folder(dest, changes, {}, dest / ib.FOLDER_MANIFEST, "20261127")
    with pytest.raises(ValueError, match="d/readme has the same name as d/README on this system"):
        ib.restore_from_folder(dest, out)
    assert (out / "d" / "README").read_bytes() == b"one\n"


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "../up",
        "a/../../up",
        "/abs",
        "C:",
        "C:/abs",  # audit-exempt: hardcoded_absolute_path_in_test -- the name is refused, nothing is looked up there
        "C:rel",
        "..\\up",
        "//host/share/x",
    ],
)
def test_a_name_that_leads_out_of_the_folder_is_refused_everywhere(name: str, data: Path, tmp_path: Path) -> None:
    """In a label when the backup is made; in a key, an archive or an object name of the manifest, which lies on a share, before anything is read."""
    with pytest.raises(ValueError, match="not a relative path inside the backup"):
        ib.find_changes([ib.BackupTarget(name, data)], {}, tmp_path)
    dest, out = tmp_path / "in" / "share", tmp_path / "in" / "restored"
    _run([ib.BackupTarget("d", data)], dest, tmp_path)
    before = sorted(tmp_path.rglob("*"))
    whole = ib.load_manifest(dest / ib.FOLDER_MANIFEST)
    good = whole["d/a.jsonl"]
    planted: List[ib.Manifest] = [
        {**whole, name: good},
        {**whole, "d/zz": {**good, "archive": name}},
        {**whole, "d/zz": {"sha256": good["sha256"], "size": 4, "object_key": f"{name}/x"}},
    ]
    for manifest in planted[: 2 if name == "." else 3]:  # "./x" is an ordinary name
        ib.save_manifest(dest / ib.FOLDER_MANIFEST, manifest)
        with pytest.raises(ValueError, match="not a relative path inside the backup"):
            ib.restore_from_folder(dest, out)
        assert sorted(tmp_path.rglob("*")) == before


def test_restore_brings_back_everything_that_is_intact_and_names_the_rest(data: Path, tmp_path: Path) -> None:
    """One bad file or archive must not cost the others, and bytes that fail their check never get the file's name."""
    dest, out = tmp_path / "share", tmp_path / "restored"
    targets = [ib.BackupTarget("d", data)]
    (data / "tampered.txt").write_bytes(b"tampered")
    _run(targets, dest, tmp_path)
    for name in ("cut", "gone"):
        (data / name).write_bytes(name.encode() * 1000)
        _run(targets, dest, tmp_path)
    key = "old/d/one/20261127-0123456789abcdef"
    (dest / key).parent.mkdir(parents=True)
    (dest / f"{key}.gz").write_bytes(gzip.compress(b"one file object")[:-9])
    manifest = ib.load_manifest(dest / ib.FOLDER_MANIFEST)
    manifest["d/tampered.txt"]["sha256"] = "0" * 64
    manifest["d/one"] = {"sha256": hashlib.sha256(b"one file object").hexdigest(), "size": 15, "object_key": key}
    ib.save_manifest(dest / ib.FOLDER_MANIFEST, manifest)
    cut, gone = dest / manifest["d/cut"]["archive"], dest / manifest["d/gone"]["archive"]
    cut.write_bytes(cut.read_bytes()[:40])
    gone.unlink()
    with pytest.raises(ValueError) as info:
        ib.restore_from_folder(dest, out)
    assert {path.relative_to(out).as_posix(): path.read_bytes() for path in out.rglob("*") if path.is_file()} == {
        "d/a.jsonl": b"one\n",
        "d/sub/b.jsonl": b"two\n",
    }
    message = str(info.value)
    assert message.startswith("restored 2 file(s), but ")
    for part in ("d/tampered.txt does not match", f"{cut.name} cannot be read", f"{gone.name} cannot be read", "d/one cannot be read"):
        assert part in message


def test_a_file_is_hashed_whole_whatever_its_size(tmp_path: Path) -> None:
    for size in (0, 1, ib._CHUNK_BYTES, ib._CHUNK_BYTES + 1):
        (tmp_path / "f").write_bytes(b"x" * size)
        assert ib.file_sha256(tmp_path / "f") == hashlib.sha256(b"x" * size).hexdigest()


def test_replace_retries_a_briefly_locked_destination_then_succeeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src, dst = tmp_path / "a.tmp", tmp_path / "b.json"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    real_replace = ib.os.replace
    denials = iter([True, True, False])
    waits: List[float] = []

    def flaky(a: Any, b: Any) -> None:
        if next(denials):
            raise PermissionError(5, "Access is denied")
        real_replace(a, b)

    monkeypatch.setattr(ib.os, "replace", flaky)
    monkeypatch.setattr(ib.time, "sleep", waits.append)
    ib.replace_with_retry(src, dst)
    assert dst.read_bytes() == b"new"
    assert waits == [0.25, 0.5]


def test_replace_gives_up_after_the_last_attempt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def denied(_a: Any, _b: Any) -> None:
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(ib.os, "replace", denied)
    monkeypatch.setattr(ib.time, "sleep", lambda _s: None)
    with pytest.raises(PermissionError):
        ib.replace_with_retry(tmp_path / "a", tmp_path / "b", attempts=3)


class FakeS3:
    """Records every call; any method other than `upload_file` would be an error."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def upload_file(self, path: str, bucket: str, key: str, ExtraArgs: Dict[str, str]) -> None:
        """Record one upload."""
        self.calls.append({"path": path, "bucket": bucket, "key": key, "extra": ExtraArgs})


def test_s3_upload_writes_new_keys_only_and_records_them(data: Path, tmp_path: Path) -> None:
    client = FakeS3()
    manifest_path = tmp_path / "m.json"
    manifest: ib.Manifest = {}
    changes = ib.find_changes([ib.BackupTarget("d", data)], manifest, tmp_path)
    assert ib.upload_to_s3(client, "bkt", changes, manifest, manifest_path, "20261127", "pre") == 2
    digest = hashlib.sha256(b"one\n").hexdigest()
    assert client.calls[0]["key"] == f"pre/d/a.jsonl/20261127-{digest[:16]}"
    assert client.calls[0]["extra"] == {"StorageClass": ib.DEEP_ARCHIVE}
    assert ib.load_manifest(manifest_path)["d/a.jsonl"]["object_key"] == client.calls[0]["key"]
    assert ib.find_changes([ib.BackupTarget("d", data)], manifest, tmp_path) == []


def test_s3_records_the_bytes_that_were_uploaded_not_those_of_the_scan(data: Path, tmp_path: Path) -> None:
    """A log that grows between the scan and its turn in the queue is stored as it is then, so the key and the manifest have to say so."""
    stored: Dict[str, bytes] = {}

    class Reading(FakeS3):
        """Keeps what an upload reads."""

        def upload_file(self, path: str, bucket: str, key: str, ExtraArgs: Dict[str, str]) -> None:
            """Read the file, as an upload does, while the live one goes on growing."""
            with (data / "a.jsonl").open("ab") as live:
                live.write(b"later\n")
            stored[key] = Path(path).read_bytes()

    manifest: ib.Manifest = {}
    changes = ib.find_changes([ib.BackupTarget("d", data)], manifest, tmp_path)
    (data / "a.jsonl").write_bytes(b"one\ntwo\n")
    ib.upload_to_s3(Reading(), "bkt", changes, manifest, tmp_path / "m.json", "20261127", "pre")
    entry = manifest["d/a.jsonl"]
    digest = hashlib.sha256(b"one\ntwo\n").hexdigest()
    assert entry == {"sha256": digest, "size": 8, "object_key": f"pre/d/a.jsonl/20261127-{digest[:16]}"}
    assert stored[entry["object_key"]] == b"one\ntwo\n"


def test_snapshot_tree_copies_into_a_new_stamped_folder_and_refuses_one_inside(data: Path, tmp_path: Path) -> None:
    made = ib.snapshot_tree(data, tmp_path / "backups", stamp="s1")
    assert (made / "sub" / "b.jsonl").read_bytes() == b"two\n"
    with pytest.raises(FileExistsError):
        ib.snapshot_tree(data, tmp_path / "backups", stamp="s1")
    with pytest.raises(ValueError, match="inside the data directory"):
        ib.snapshot_tree(data, data / "backups")


def test_task_script_and_daily_command(tmp_path: Path) -> None:
    body = ib.task_script(tmp_path / "repo dir", ["-m", "bench.backup", "--dest-dir", "//host/share"], tmp_path / "t.log", {"DATA": "data dir/x y"}, python="py.exe")
    assert body.endswith("\r\n")
    assert f'cd /d "{tmp_path / "repo dir"}"' in body
    assert 'set "DATA=data dir/x y"' in body
    assert f'"py.exe" -m bench.backup --dest-dir "//host/share" >> "{tmp_path / "t.log"}" 2>&1' in body
    cmd = ib.daily_task_command("T", '"t dir/t.cmd"')
    assert cmd[-2:] == ["/TR", '"t dir/t.cmd"'] and "/F" not in cmd
    with pytest.raises(ValueError, match="261"):
        ib.daily_task_command("T", "x" * 262)


def test_task_script_refuses_a_value_with_a_line_break(tmp_path: Path) -> None:
    for argv, env in ((["two\nlines"], {}), ([], {"A": "two\r\nlines"})):
        with pytest.raises(ValueError, match="line break"):
            ib.task_script(tmp_path, argv, tmp_path / "t.log", env)


@pytest.mark.skipif(sys.platform != "win32", reason="runs the batch file with cmd.exe")
def test_a_task_script_hands_every_value_on_unchanged(tmp_path: Path) -> None:
    """Run for real: `%4` is a batch parameter, `&` starts a new command, and quotes and backslashes have rules of their own."""
    home = tmp_path / "50%PATH% & more"
    home.mkdir()
    (home / "show.py").write_text("import json, os, sys\nprint(json.dumps([os.getcwd(), sys.argv[1:], os.environ['URL'], os.environ['SAID']]))\n", encoding="ascii")
    argv = ["p%40ss", "a&b", "a b", "", 'say "hi" & <go> ^', "ends with\\", 'quote\\"inside', "%PATH%", "x|y", "tab\there", "(1)", "!x!", "k=v;w,z", "^", "*"]
    env = {"URL": "https://h/p%40ss?a=1&b=%2F", "SAID": 'he said "x & y" 100%'}
    script = tmp_path / "task.cmd"
    script.write_bytes(ib.task_script(home, ["show.py", *argv], home / "t & t.log", env).encode("ascii"))
    subprocess.run(["cmd.exe", "/d", "/c", str(script)], check=True, timeout=60)  # noqa: S607 - from PATH
    assert json.loads((home / "t & t.log").read_text(encoding="ascii")) == [str(home), argv, env["URL"], env["SAID"]]


def test_require_env_names_the_missing_variable_and_not_a_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IB_PRESENT", "secret-value")
    monkeypatch.delenv("IB_ABSENT", raising=False)
    with pytest.raises(ib.CredentialError) as info:
        ib.require_env(["IB_PRESENT", "IB_ABSENT"])
    assert "IB_ABSENT" in str(info.value) and "secret-value" not in str(info.value)
    assert "no .env file is read" in str(info.value)
    assert ib.summary([ib.Candidate("a", Path("a"), "h", 2_000_000_000)]) == "1 file(s), 2000000000 bytes (2.000 GB)"
