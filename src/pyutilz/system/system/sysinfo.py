"""Cross-platform collection of system/hardware information (OS, CPU, GPU, RAM, disk, network)."""

#!$ pip install pympler psutil gpu-info pylspci gputil py-cpuinfo
#!$ pip install pycuda

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
from typing import Callable as _Callable, List as _List, Tuple as _Tuple

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


import functools as _functools
import uuid
import re
import socket, psutil
import platform
import subprocess  # nosec B404 - only its TimeoutExpired is used here; the probes are started by _probe_output with a fixed list of arguments, never a shell


from pyutilz.text.strings import remove_json_attributes as _remove_json_attributes

from ._common import _probe_output, _resolve_binary  # how a probe is found, started and read
from .misc import get_os_info
from .probing import (
    get_power_plan,
    get_battery_info,
    get_cpu_info,
    get_wmi_cpuinfo,
    get_lscpu_info,
    get_linux_board_info,
    get_nix_cpu_sockets_number,
    get_nvidia_smi_info,
    get_cuda_gpu_details,
    get_gpuutil_gpu_info,
    check_large_pages_support,
    summarize_system_info,
    parse_dmidecode_info,
)
from .probing import _NVIDIA_IDS
from .fsutils import get_max_singledisk_free_space_gb, list_linux_devices
from pyutilz.system.psutil_compat import get_cpu_freq as _get_cpu_freq  # private alias: keeps the facade's public surface unchanged

# ----------------------------------------------------------------------------------------------------------------------------
# The identity of the machine
# ----------------------------------------------------------------------------------------------------------------------------

# Seconds for the one question that has to be answered. wmic needs many of them on a busy machine.
_IDENTITY_TIMEOUT_S = 60.0

# Where Linux keeps the id of the machine. Images of containers come with empty files, so that each container can get an id of its own.
_LINUX_MACHINE_ID_FILES = ("/var/lib/dbus/machine-id", "/etc/machine-id")


def _windows_machine_id() -> str:
    """The UUID of the computer. wmic is deprecated, and Windows 11 24H2 and later come without it."""
    # The first line is the heading of the column.
    lines = _probe_output([_resolve_binary("wmic"), "csproduct", "get", "uuid"], timeout=_IDENTITY_TIMEOUT_S).splitlines()
    return next((line.strip() for line in lines[1:] if line.strip()), "")


def _linux_machine_id() -> str:
    """The id that D-Bus or systemd gave the installation, blank when neither did."""
    for path in _LINUX_MACHINE_ID_FILES:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                machine_id = f.read().strip()
        except OSError as e:
            logger.debug("No machine id in %s: %s", path, e)
            continue
        if machine_id:
            return machine_id
    return ""


def _android_machine_id() -> str:
    """The serial number of the device."""
    return _probe_output([_resolve_binary("getprop"), "ril.serialnumber"], timeout=_IDENTITY_TIMEOUT_S).strip()


def _mac_machine_id() -> str:
    """The hardware UUID of the Mac, blank when ioreg does not name one."""
    answer = _probe_output([_resolve_binary("ioreg"), "-rd1", "-c", "IOPlatformExpertDevice"], timeout=_IDENTITY_TIMEOUT_S)
    found = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]*)"', answer)
    return found.group(1).strip() if found else ""


# What platform.system() says -> what the id is called there, and who knows it. macOS calls itself "Darwin".
_MACHINE_IDS = {
    "Windows": ("Windows serial", _windows_machine_id),
    "Linux": ("Linux machine-id", _linux_machine_id),
    "Android": ("Android serial", _android_machine_id),
    "Darwin": ("Mac UUID", _mac_machine_id),
}


def _own_machine_id() -> str:
    """The id that the operating system has for this machine, blank (with a warning) when it has none to give.

    Returns:
        The id, or a blank string.

    Raises:
        subprocess.TimeoutExpired: The answer took too long. It is not replaced by another id: the same machine would then be registered as a new one, only
            because it was busy at that moment.
    """
    current_system = platform.system()
    if current_system not in _MACHINE_IDS:
        logger.warning("Unrecognized platform %r; using machine GUID fallback for os_serial", current_system)
        return ""
    name, ask = _MACHINE_IDS[current_system]
    try:
        machine_id = ask()
    except subprocess.TimeoutExpired:
        raise
    except Exception as e:
        logger.warning("Could not extract %s: %s: %s", name, type(e).__name__, e)
        return ""
    if not machine_id:
        logger.warning("Could not extract %s: the answer is empty", name)
    return machine_id


def _collect_machine_identity(info: dict) -> None:
    """Add ``host_name``, ``os_machine_guid`` and ``os_serial``, the fields by which distributed.register_scraper finds the node of this machine again.

    Where the machine has no id of its own to give, an id made from the MAC address stands for both.
    """
    info["os_machine_guid"] = info["os_serial"] = _own_machine_id() or str(uuid.UUID(int=uuid.getnode()))  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended
    info["host_name"] = socket.gethostname()


# ----------------------------------------------------------------------------------------------------------------------------
# The other parts of the answer, each with a collector of its own
# ----------------------------------------------------------------------------------------------------------------------------


def _collect_os_details(info: dict) -> None:
    """Add what get_os_info knows: system, machine, version, platform, architecture, edition."""
    os_info_dict = get_os_info()
    if os_info_dict:
        info.update(os_info_dict)


def _collect_power_plan(info: dict) -> None:
    """Add the active power plan, where there is one."""
    power_plan = get_power_plan()
    if power_plan:
        info["power_plan"] = power_plan


def _collect_battery_info(info: dict) -> None:
    """Add the state of the battery, where there is one."""
    battery_info = get_battery_info()
    if battery_info:
        info["battery_info"] = battery_info


def _collect_external_ip(info: dict) -> None:
    """Add the IP address under which the internet sees this machine."""
    try:
        from pyutilz.web import web
    except ImportError as e:
        logger.warning("return_network_info needs the packages of the extra pyutilz[web], so there is no host_external_ip: %s", e)
        return
    info["host_external_ip"] = web.get_external_ip()


def _collect_cpu_info(info: dict) -> None:
    """Add the CPU: what it is, its sockets, cores and threads, and the limits of its frequency."""
    cpu_info = get_cpu_info()
    if cpu_info:
        info["cpu"] = cpu_info

    # Platform-specific CPU info
    if platform.system() == "Windows":
        cpu_wmi_info = get_wmi_cpuinfo()
        if cpu_wmi_info:
            info["cpu_wmi_info"] = cpu_wmi_info
    else:
        cpu_lscpu_info = get_lscpu_info()
        if cpu_lscpu_info:
            info["cpu_lscpu_info"] = cpu_lscpu_info
        cpu_board_info = get_linux_board_info()
        if cpu_board_info:
            info["cpu_board_info"] = cpu_board_info
        sockets = (cpu_lscpu_info or {}).get("Socket(s)")
        info["cpu_num_sockets"] = sockets if isinstance(sockets, int) else get_nix_cpu_sockets_number()

    info["cpu_num_cores"] = psutil.cpu_count(logical=False)
    info["cpu_num_threads"] = psutil.cpu_count(logical=True)

    cpu_freq = _get_cpu_freq(psutil_module=psutil)
    info["cpu_min_frequency_mhz"] = cpu_freq.min if cpu_freq is not None else None
    info["cpu_max_frequency_mhz"] = cpu_freq.max if cpu_freq is not None else None


def _collect_ram_total(info: dict) -> None:
    """Add the size of the RAM."""
    info["ram_total_gb"] = psutil.virtual_memory().total / 2**30


def _collect_gpu_info(info: dict) -> None:
    """Add the nvidia-smi GPU details and their CUDA capabilities."""
    gpu_nvidia_smi_info = get_nvidia_smi_info(include_ids=True, include_stats=False)
    if not gpu_nvidia_smi_info:
        return
    try:
        gpu_cuda_capabilities = get_cuda_gpu_details(gpu_nvidia_smi_info)
        if gpu_cuda_capabilities:
            info["gpu_cuda_capabilities"] = gpu_cuda_capabilities
    finally:
        # The ids were needed to find the numbers that CUDA gives the GPUs; they are no part of the answer.
        for gpu in gpu_nvidia_smi_info.get("gpu", []):
            _remove_json_attributes(gpu, _NVIDIA_IDS)
        info["gpu_nvidia_smi_info"] = gpu_nvidia_smi_info


def _collect_large_pages_support(info: dict) -> None:
    """Add whether the system can use large pages, where that is known."""
    large_pages_support = check_large_pages_support()
    if large_pages_support is not None:
        info["large_pages_support"] = large_pages_support


# Seconds over which the load of the CPU is measured. psutil's documentation asks for at least 0.1.
_CPU_LOAD_INTERVAL_S = 0.1


def _collect_usage_stats(info: dict) -> None:
    """Add the current CPU frequency, CPU load and free RAM."""
    info["ram_free_gb"] = psutil.virtual_memory().free / 2**30

    cpu_freq = _get_cpu_freq(psutil_module=psutil)
    info["cpu_current_frequency_mhz"] = cpu_freq.current if cpu_freq is not None else None

    # One measurement over a time of its own. Without an interval psutil compares with the reading before, whenever that was, and the first one of a process
    # is 0.0.
    threads = psutil.cpu_percent(interval=_CPU_LOAD_INTERVAL_S, percpu=True)
    info["cpu_current_load_percent"] = round(sum(threads) / max(len(threads), 1), 1)
    info["cpu_current_threads_load_percents"] = threads


def _collect_python_version(info: dict) -> None:
    """Add the name and the version of the interpreter."""
    info["python_version"] = platform.python_implementation() + " " + platform.python_version()


@_functools.lru_cache(maxsize=1)
def _nvcc_version() -> str:
    """The version of the CUDA compiler. It does not change, so it is asked once per process; a failure raises and is not remembered."""
    found = re.search(r", V(\d+\.\d+\.\d+)", _probe_output([_resolve_binary("nvcc"), "--version"]))
    if found is None:
        raise ValueError("nvcc names no version")
    return found.group(1)


def _numba_sees_cuda() -> bool:
    """Whether numba is installed and reports a GPU that CUDA can use."""
    try:
        from numba import cuda
    except ImportError:
        return False
    return bool(cuda.is_available())


def _collect_cuda_version(info: dict) -> None:
    """Add the version of the CUDA toolkit, where one is installed and numba reports a GPU for it."""
    if not _numba_sees_cuda():
        return
    try:
        info["cuda_version"] = _nvcc_version()
    except Exception as e:  # nosec B110 - most machines with a GPU have only the driver
        logger.debug("The version of the CUDA toolkit is not known: %s: %s", type(e).__name__, e)


def _collect_gpu_usage_stats(info: dict) -> None:
    """Add the nvidia-smi and GPUtil current usage stats, each best-effort."""
    if not _numba_sees_cuda():
        return
    # Use new GPU detection
    try:
        gpu_stats = get_nvidia_smi_info(include_stats=True)
        if gpu_stats:
            info["gpu_current_stats_nvidia_smi"] = gpu_stats
    except Exception as e:  # nosec B110 - best-effort GPU usage stats; absent/misbehaving nvidia-smi must not break overall system_info collection
        logger.debug("Could not get nvidia-smi GPU stats: %s", e)

    # Keep legacy gpuutil for backward compatibility with usage stats
    try:
        info["gpu_current_stats"] = get_gpuutil_gpu_info()
    except Exception as e:  # nosec B110 - best-effort legacy GPUtil stats; absent GPUtil/driver must not break overall system_info collection
        logger.debug("Could not get GPUtil GPU stats: %s", e)


def _collect_hdd_info(info: dict) -> None:
    """Add the aggregate and best-single-disk free space fields."""
    (
        max_singledisk_free_space,
        singledisk_usage_percent,
        best_disk,
        cumulative_disks_usage_total,
        cumulative_disks_usage_free,
    ) = get_max_singledisk_free_space_gb()

    info["hdd_free_space_gb"] = cumulative_disks_usage_free
    info["hdd_total_space_gb"] = cumulative_disks_usage_total
    info["hdd_max_singledisk_free_space_gb"] = max_singledisk_free_space
    # Which mountpoint has the most free space, and how full it is (0 to 100) -- distinct from the
    # aggregate hdd_max_singledisk_free_space_gb, which is capacity-in-GB with no per-disk context.
    info["hdd_best_disk"] = best_disk
    info["hdd_best_disk_usage_percent"] = singledisk_usage_percent


def _collect_hardware_details(info: dict) -> None:
    """Add the WMI summary on Windows, or the dmidecode info and Linux device list elsewhere."""
    # psutil.boot_time() #1564925068.0
    # psutil.users() #[suser(name='TheLocalCommander', terminal=None, host='0.0.0.0', started=1564925062.0, pid=None)]
    # psutil.disk_io_counters(perdisk=True) #{'PhysicalDrive0': sdiskio(read_count=1073232, write_count=9990341, read_bytes=43034913280, write_bytes=203126582272, read_time=1536, write_time=8487)}
    if platform.system() == "Windows":
        # Use enhanced WMI summary
        system_wmi_summary = summarize_system_info()
        if system_wmi_summary:
            info["system_wmi_summary"] = system_wmi_summary
    else:
        # Linux: dmidecode info
        dmidecode_info = parse_dmidecode_info()
        if dmidecode_info:
            info["dmidecode_info"] = dmidecode_info

        # Linux devices list
        try:
            info["devices_list"] = list_linux_devices()
        except Exception as e:  # nosec B110 - best-effort optional Linux devices listing (needs pylspci); must not break overall system_info collection
            logger.debug("Could not list Linux devices: %s", e)


def _attempt(collect: _Callable[[dict], None], info: dict) -> None:
    """Run one collector. An error costs the fields of this collector and no others."""
    try:
        collect(info)
    except Exception:
        logger.exception("get_system_info: %s failed, so its fields are missing", collect.__name__)


def get_system_info(
    return_hdd_info: bool = False,
    return_os_info: bool = False,
    return_sensitive_info: bool = False,
    return_hardware_info: bool = False,
    return_hardware_details: bool = False,
    return_usage_stats: bool = False,
    return_network_info: bool = False,
    only_stats: bool = False,
) -> dict:
    """Get comprehensive system information.

    Each flag works on its own and adds its part of the answer; ``python_version`` is always there. A part that cannot be read is logged and left out, and the
    others are not touched by that.

    Args:
        return_hdd_info: Include disk space information
        return_os_info: Include OS details, power plan, battery
        return_sensitive_info: Include machine GUID, host name, serial (REQUIRED for distributed.py)
        return_hardware_info: Include CPU, GPU, RAM details and the version of the CUDA toolkit
        return_hardware_details: Include detailed WMI/dmidecode info
        return_usage_stats: Include current CPU/GPU/RAM usage
        return_network_info: Include external IP address (asks a server on the internet; needs the extra ``web``)
        only_stats: Minimal stats mode: no program is started and no GPU asked for the CUDA version and the GPU usage

    Returns:
        dict: System information based on requested flags. Sizes are in GB (2**30 bytes), frequencies in MHz, loads and ``hdd_best_disk_usage_percent`` from 0
        to 100.

    Raises:
        Exception: Only from the machine's identity (``return_sensitive_info``): whoever looks a node up by it must not get a dict without it.

    Note:
        For backward compatibility with distributed.py, a call without flags includes the OS details, the identity, the version of the CUDA toolkit and the
        GPU usage.
    """
    # Backward compatibility: distributed.py needs sensitive info by default
    is_default = not only_stats and not any(
        [
            return_hdd_info,
            return_os_info,
            return_sensitive_info,
            return_hardware_info,
            return_hardware_details,
            return_usage_stats,
            return_network_info,
        ]
    )
    collectors: _List[_Tuple[bool, _Callable[[dict], None]]] = [
        (return_os_info or is_default, _collect_os_details),
        (return_os_info or is_default, _collect_power_plan),
        (return_os_info or is_default, _collect_battery_info),
        (return_network_info, _collect_external_ip),
        (return_hardware_info, _collect_cpu_info),
        (return_hardware_info, _collect_ram_total),
        (return_hardware_info, _collect_gpu_info),
        (return_hardware_info, _collect_large_pages_support),
        (return_usage_stats, _collect_usage_stats),
        (True, _collect_python_version),
        ((return_hardware_info or is_default) and not only_stats, _collect_cuda_version),
        ((return_usage_stats or is_default) and not only_stats, _collect_gpu_usage_stats),
        (return_hdd_info, _collect_hdd_info),
        (return_hardware_details, _collect_hardware_details),
    ]
    info: dict = {}
    if return_sensitive_info or is_default:
        _collect_machine_identity(info)  # no _attempt: its errors belong to the caller
    for is_wanted, collect in collectors:
        if is_wanted:
            _attempt(collect, info)
    return info
