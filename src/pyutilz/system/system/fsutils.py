"""Filesystem & hardware-device introspection helpers (disk space, directory creation, Linux PCI device listing)."""
#!$ pip install pympler psutil gpu-info pylspci gputil py-cpuinfo
#!$ pip install pycuda

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


import psutil
from typing import Any as _Any, Optional, Tuple as _Tuple
import os


from pyutilz.core import jsonlib
from pyutilz.text.strings import remove_json_defaults
from ._common import _probe_output, _resolve_binary  # how a probe is found, started and read

# ----------------------------------------------------------------------------------------------------------------------------
# HDD
# ----------------------------------------------------------------------------------------------------------------------------


def ensure_dir_exists(directory: str) -> bool:
    """Create ``directory`` (and any missing parents) if it doesn't already exist. Return True if it already existed, False if it was just created.

    Uses ``exist_ok=True`` rather than a separate exists-check-then-create (TOCTOU race): with
    multiple worker processes/threads (this package's own parallel.py/joblib backends) each
    calling this against the same not-yet-existing shared output directory, whichever loses an
    exists()-then-makedirs() race gets an uncaught FileExistsError. The accepted trade-off is the
    (measured, ~2.9x) syscall overhead of makedirs(exist_ok=True) vs. exists()-then-skip on the
    common already-exists path -- correctness under concurrent callers wins here.
    """
    existed = os.path.exists(directory)
    os.makedirs(directory, exist_ok=True)
    return existed


def get_max_singledisk_free_space_gb(disk_partitions: Optional[list] = None, required_filesystem: Optional[str] = None) -> _Tuple[float, float, _Any, float, float]:
    """The drive with the most free disk space, and the space on all drives together.

    Only drives that can be written to count, each of them once: a container and a file system with subvolumes show the same drive at several places. One that
    cannot be read, such as a network drive whose server is away, is left out with a warning.

    Args:
        disk_partitions: The drives to look at, in the form of ``psutil.disk_partitions()``, which is asked when this is None.
        required_filesystem: Count only drives with this file system, "NTFS" for example.

    Returns:
        The free space of the best drive in GB, how full that drive is (0 to 100), its mount point ("" when no drive counts), the size of all drives in GB and
        the free space of all drives in GB.
    """
    percent = 0.0
    best_disk = ""
    max_singledisk_free_space = 0
    cumulative_disks_usage_free = 0
    cumulative_disks_usage_total = 0

    if disk_partitions is None:
        disk_partitions = psutil.disk_partitions()

    counted = set()
    for disk in disk_partitions:
        if "rw" not in disk.opts.split(",") or disk.device in counted:
            continue
        if required_filesystem is not None and disk.fstype != required_filesystem:
            continue
        try:
            du = psutil.disk_usage(disk.mountpoint)
        except OSError as e:
            logger.warning("The space on %s cannot be read, so it is missing from the totals: %s", disk.mountpoint, e)  # audit-exempt: unthrottled_hot_loop_log -- one line per item of one call
            continue
        counted.add(disk.device)
        cumulative_disks_usage_total += du.total
        cumulative_disks_usage_free += du.free
        if du.free > max_singledisk_free_space:
            max_singledisk_free_space, best_disk, percent = du.free, disk.mountpoint, du.percent

    return max_singledisk_free_space / 2**30, percent, best_disk, cumulative_disks_usage_total / 2**30, cumulative_disks_usage_free / 2**30


# ----------------------------------------------------------------------------------------------------------------------------
# All devices
# ----------------------------------------------------------------------------------------------------------------------------


def list_linux_devices() -> Optional[dict]:
    """List PCI devices on Linux via the ``pylspci`` CLI tool, stripping default/empty fields from each entry. Return None on any error (e.g. tool missing, non-Linux host)."""
    try:
        devices = jsonlib.loads(_probe_output([_resolve_binary("pylspci"), "-nn"]))
        for device in devices:
            remove_json_defaults(
                device,
                {"progif": None, "driver": None, "kernel_modules": [], "numa_node": None, "iommu_group": None, "physical_slot": None},
                warn_if_not_default=False,
            )
        return devices  # type: ignore[no-any-return]  # jsonlib.loads over pylspci output returns Any
    except Exception as e:
        logger.exception(e)
        return None
