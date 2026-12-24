"""Behaviour of ``pyutilz.system.system.fsutils``.

``ensure_dir_exists``: a missing directory and its parents are created and the call reports that it was created, an existing one is left as it is and reports
that it already existed, and a repeated call does not raise. Everything runs under ``tmp_path``.

``get_max_singledisk_free_space_gb``: which drives count, and how often.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from pyutilz.system.system import fsutils


def test_a_missing_directory_and_its_parents_are_created(tmp_path):
    target = tmp_path / "a" / "b"
    assert fsutils.ensure_dir_exists(str(target)) is False
    assert target.is_dir()


def test_an_existing_directory_is_reported_as_existing(tmp_path):
    assert fsutils.ensure_dir_exists(str(tmp_path)) is True


def test_a_repeated_call_does_not_raise(tmp_path):
    target = str(tmp_path / "x")
    fsutils.ensure_dir_exists(target)
    assert fsutils.ensure_dir_exists(target) is True


@pytest.fixture
def drives(monkeypatch):
    """Make up drives: ``drives(mount point, device, total, free)`` in GB; without a total the drive cannot be read."""
    space = {}

    def usage(mountpoint):
        if isinstance(space[mountpoint], OSError):
            raise space[mountpoint]
        return space[mountpoint]

    def add(mountpoint, device, total=None, free=0, options="rw,noatime", filesystem="ext4"):
        reserved = 0 if total is None else total // 20  # what only the administrator may use, so the share in use is not 1 - free / total
        space[mountpoint] = (
            OSError(64, "The specified network name is no longer available")
            if total is None
            else SimpleNamespace(total=total * 2**30, free=free * 2**30, percent=round(100 * (total - reserved - free) / (total - reserved), 1))
        )
        return SimpleNamespace(mountpoint=mountpoint, device=device, opts=options, fstype=filesystem)

    monkeypatch.setattr(fsutils.psutil, "disk_usage", usage)
    return add


class TestTheSpaceOnTheDrives:
    def test_the_drive_with_the_most_free_space_is_the_best_one(self, drives):
        partitions = [drives("/", "/dev/sda1", 100, 19), drives("/data", "/dev/sdb1", 1000, 380), drives("/home", "/dev/sdc1", 200, 100)]
        assert fsutils.get_max_singledisk_free_space_gb(partitions) == (380.0, 60.0, "/data", 1300.0, 499.0)

    def test_one_that_cannot_be_read_costs_only_itself(self, drives, caplog):
        """A network drive whose server is away took the figures of all drives with it."""
        partitions = [drives("Z:", "Z:"), drives("C:", "C:", 100, 38)]
        assert fsutils.get_max_singledisk_free_space_gb(partitions) == (38.0, 60.0, "C:", 100.0, 38.0)
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert record.getMessage().startswith("The space on Z: cannot be read, so it is missing from the totals: ")

    def test_one_that_is_shown_at_several_places_counts_once(self, drives):
        """A container shows its disk under /etc/hosts, /etc/hostname and /etc/resolv.conf, and a btrfs drive appears once for each subvolume."""
        partitions = [drives(place, "/dev/sda1", 100, 38) for place in ("/", "/etc/hosts", "/etc/hostname")]
        assert fsutils.get_max_singledisk_free_space_gb(partitions) == (38.0, 60.0, "/", 100.0, 38.0)

    def test_a_place_that_cannot_be_read_does_not_hide_the_others_of_its_drive(self, drives):
        partitions = [drives("/secret", "/dev/sda1"), drives("/", "/dev/sda1", 100, 38)]
        assert fsutils.get_max_singledisk_free_space_gb(partitions)[2:] == ("/", 100.0, 38.0)

    def test_only_drives_that_can_be_written_to_count(self, drives):
        """``errors=remount-ro`` has "ro" in it, and "rw" stands in no other option."""
        partitions = [drives("/cdrom", "/dev/sr0", 1000, 900, options="ro"), drives("/", "/dev/sda1", 100, 38, options="rw,errors=remount-ro")]
        assert fsutils.get_max_singledisk_free_space_gb(partitions)[2:] == ("/", 100.0, 38.0)

    def test_the_file_system_can_be_asked_for(self, drives):
        partitions = [drives("/", "/dev/sda1", 1000, 900), drives("/mnt", "/dev/sdb1", 100, 38, filesystem="ntfs")]
        assert fsutils.get_max_singledisk_free_space_gb(partitions, required_filesystem="ntfs")[2:] == ("/mnt", 100.0, 38.0)

    def test_without_a_drive_there_is_nothing(self, drives):
        assert fsutils.get_max_singledisk_free_space_gb([]) == (0.0, 0.0, "", 0.0, 0.0)
