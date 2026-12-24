"""System/hardware probing helpers: CPU, memory, GPU, OS and BIOS info via psutil, WMI, lscpu, nvidia-smi, etc."""

#!$ pip install pympler psutil gpu-info pylspci gputil py-cpuinfo
#!$ pip install pycuda

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
import dataclasses as _dataclasses

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


import functools as _functools
import re
import psutil
import platform
import os, subprocess  # nosec B404 - only its TimeoutExpired is used here; the probes are started by _run_probe with a fixed list of arguments, never a shell


from pyutilz.text.strings import remove_json_defaults, remove_json_attributes
from typing import Any as _Any, Callable as _Callable, List as _List, Optional, Union

from ._common import remove_nas, summarize_devices, dict_to_tuple
from ._common import _probe_output, _resolve_binary, _run_probe  # how a probe is found, started and read
from pyutilz.system.psutil_compat import has_psutil_function as _has_psutil_function  # private alias: keeps the facade's public surface unchanged

# A number as lscpu and dmidecode print it: without thousands separators, so that "0,128" stays what it is there, a list of two CPUs.
_PLAIN_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")


def _number_or_text(text: str) -> _Any:
    """``text`` as an int, or as a float where it has a fraction, when it is a plain number; any other text as it is."""
    if _PLAIN_NUMBER.fullmatch(text) is None:
        return text
    if "." not in text:
        return int(text)
    number = float(text)
    return int(number) if number.is_integer() else number


# ----------------------------------------------------------------------------------------------------------------------------
# CPU
# ----------------------------------------------------------------------------------------------------------------------------


@_functools.lru_cache(maxsize=1)
def _probe_cpu(probe: _Callable[[], dict]) -> dict:
    """The answer of ``probe``, which takes seconds and does not change within a process; keyed by the function, so a replaced one is asked again."""
    return probe()


def get_cpu_info() -> Optional[dict]:
    """Get CPU information using py-cpuinfo with filtered output.

    Returns:
        dict: Filtered CPU information (excludes version strings, hz fields, count)
    """
    try:
        import cpuinfo
    except ImportError:
        logger.warning("py-cpuinfo not available")
        return None

    from pyutilz.core.pythonlib import sort_dict_by_key

    cpu_info = dict(_probe_cpu(cpuinfo.get_cpu_info))
    for key in "python_version cpuinfo_version hz_advertised hz_advertised_friendly hz_actual hz_actual_friendly count".split():
        cpu_info.pop(key, None)
    if "flags" in cpu_info:
        flags = cpu_info.get("flags", [])
        if isinstance(flags, (list, tuple)):
            cpu_info["flags"] = " ".join(sorted(flags))
    return sort_dict_by_key(cpu_info)


def get_wmi_cpuinfo() -> Optional[_List[dict]]:
    """Get CPU information via Windows WMI.

    Returns:
        dict: Summarized CPU information from Win32_Processor
    """
    try:
        import wmi
    except ImportError:
        logger.warning("wmi not available (Windows only)")
        return None

    try:
        c = wmi.WMI()
        return summarize_devices(  # wmi is Windows-only and ships no stubs, so summarize_devices over its objects is Any
            c.Win32_Processor(),
            exclude_pros=set(
                "CreationClassName SystemCreationClassName DeviceID SystemName ProcessorId SerialNumber Status StatusInfo LoadPercentage AssetTag Description".split()
            ),
        )
    except Exception as e:
        logger.exception(e)
        return None


def get_lscpu_info() -> Optional[dict]:
    """Get lscpu information as a dictionary (Linux only).

    Returns:
        dict: Dictionary containing lscpu information with type conversion

    Example:
        {'Architecture': 'x86_64', 'CPU(s)': 6, 'Thread(s) per core': 1,
         'Core(s) per socket': 1, 'Socket(s)': 6, 'Model': 79,
         'Model name': 'Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz',
         'CPU MHz': 2199.998, 'BogoMIPS': 4399.99, ...}
    """
    from pyutilz.core.pythonlib import sort_dict_by_key

    lscpu_dict = {}
    try:
        output = _probe_output([_resolve_binary("lscpu")])

        for line in output.split("\n"):
            if ":" in line:
                key, value = line.split(":", 1)
                if "Vulnerability" not in key:
                    lscpu_dict[key.strip()] = _number_or_text(value.strip())

        if "Flags" in lscpu_dict:
            lscpu_dict["Flags"] = " ".join(sorted(lscpu_dict["Flags"].split(" ")))
    except Exception as e:
        logger.warning("An error occurred while running lscpu: %s", e)
        return None

    return sort_dict_by_key(lscpu_dict)


def get_linux_board_info() -> dict:
    """Get motherboard information from /sys/devices (Linux only).

    Returns:
        dict: Board vendor, name, and version
    """
    board_info = {}
    try:
        # Linux sysfs files are ASCII by spec; the explicit encoding avoids the locale-dependent default, and a vendor that
        # writes another byte into them must not take the whole answer away.
        with open("/sys/devices/virtual/dmi/id/board_vendor", encoding="utf-8", errors="replace") as f:
            board_info["Vendor"] = f.read().strip()
        with open("/sys/devices/virtual/dmi/id/board_name", encoding="utf-8", errors="replace") as f:
            board_info["Name"] = f.read().strip()
        with open("/sys/devices/virtual/dmi/id/board_version", encoding="utf-8", errors="replace") as f:
            board_info["Version"] = f.read().strip()
    except OSError as e:
        logger.error("Error reading board information: %s", e)
    return board_info


@_dataclasses.dataclass
class _DmiState:
    """Mutable cursor state while walking dmidecode output section by section."""

    summary: list = _dataclasses.field(default_factory=list)
    section_dict: dict = _dataclasses.field(default_factory=dict)
    features_name: _Any = None
    features: _List[_Any] = _dataclasses.field(default_factory=list)
    keep_section: bool = False
    current_section: Optional[str] = None


def _flush_features(state: _DmiState) -> None:
    """Store the collected feature list under its key (if any) and start a fresh list."""
    if state.features_name and state.features:
        state.section_dict[state.features_name] = tuple(sorted(state.features))
        state.features = []


# The words in the keys of dmidecode whose values are quantities. Everything else keeps its text: a part number such as "00123" is no number, although it
# looks like one.
_DMI_QUANTITY = re.compile(
    r"\b(?:Capacity|Clock|Count|Current|Elements|Enabled|Handles|Height|Number Of|Power|Rank|Size|Slots|Speed|Temperature|Value|Voltage|Width)\b", re.IGNORECASE
)


def _parse_dmi_value(key: str, value: str) -> _Any:
    """Convert a dmidecode value to a number where its key names a quantity ("Core Count", "Rank"); identifiers and everything else stay text."""
    value = value.strip()
    return _number_or_text(value) if _DMI_QUANTITY.search(key) else value


def _handle_indented_line(state: _DmiState, line: str, skip_keys: set, skip_values: set) -> None:
    """Process one tab-indented dmidecode line inside the current section (a ``key: value`` pair or a feature)."""
    if not state.keep_section:
        return
    if ":" in line:
        key, value = map(str.strip, line.split(":", 1))
        _flush_features(state)  # a list can be followed by the next one at once
        state.features_name = key if value == "" else None
        state.features = []
        if key not in skip_keys and value not in skip_values and not (key.endswith("Handle")):
            state.section_dict[key] = _parse_dmi_value(key, value)
    elif state.features_name and line.startswith("\t\t"):
        state.features.append(line.strip())


def _emit_section(state: _DmiState) -> None:
    """Append the finished section (tagged with its ItemType) to the summary."""
    _flush_features(state)
    state.features_name = None
    state.section_dict["ItemType"] = state.current_section
    state.summary.append(dict_to_tuple(state.section_dict))


def _start_section(state: _DmiState, current_section: str, interesting_sections: list, sections_to_avoid: list) -> None:
    """Begin a new top-level section, keeping it only when it is interesting and not on the avoid list."""
    state.current_section = current_section
    state.keep_section = any(interesting in current_section for interesting in interesting_sections) and current_section not in sections_to_avoid


def parse_dmidecode_info(
    skip_keys: Optional[set] = None,
    skip_values: Optional[set] = None,
) -> Optional[list]:
    """Parse dmidecode output for hardware information (Linux only).

    Args:
        skip_keys: Keys to skip in output
        skip_values: Values to skip in output

    Returns:
        list: List of dicts with hardware info (BIOS, System, Processor, Memory, etc.)
    """
    if skip_keys is None:
        skip_keys = {
            "Address",
            "Asset Tag",
            "Locator",
            "Bank Locator",
            "ID",
            "UUID",
            "OEM Information",
            "Serial Number",
            "Socket Designation",
        }
    if skip_values is None:
        skip_values = {
            "Not Provided",
            "Unknown",
            "Not Specified",
            "Unspecified",
            "None",
            "To Be Filled By O.E.M.",
            "",
            None,
        }
    from collections import Counter

    try:
        # `sudo -n` (non-interactive), and _run_probe closes the input and sets a timeout: with stdin still
        # attached a password-needing sudo waited FOREVER, and register_scraper calls this while holding
        # _identity_lock, deadlocking every other thread's heartbeat.
        result = _run_probe([_resolve_binary("sudo"), "-n", _resolve_binary("dmidecode")])
    except Exception as e:
        logger.error("dmidecode running problem: %s", e)
        return None

    if result.returncode != 0:
        logger.warning("dmidecode could not be run (exit code %s), so there is no hardware table: %s", result.returncode, result.stderr.strip())
        return None
    output = result.stdout

    interesting_sections = "BIOS;System;Chassis;Processor;Memory Device;Base Board;Memory Controller;Memory Module;Cache;System Configuration Options;Portable Battery;Voltage Probe".split(
        ";"
    )
    sections_to_avoid = "Memory Array Mapped Address;System Boot Information".split(";")

    state = _DmiState()
    for line in output.splitlines():
        if line.startswith("\t"):
            _handle_indented_line(state, line, skip_keys, skip_values)
        elif line.strip():
            # `keep_section`, not `section_dict`: a kept section whose every key was dropped by
            # skip_keys/skip_values left section_dict empty, so the whole item -- ItemType included --
            # silently vanished from the summary. skip_keys is documented as dropping KEYS; a caller
            # skipping the identifying fields of, say, BIOS Information still needs to see that the
            # section exists.
            if state.keep_section and state.current_section is not None:
                _emit_section(state)
                state.section_dict = {}
            _start_section(state, line.strip(), interesting_sections, sections_to_avoid)

    if state.keep_section and state.current_section is not None:
        _emit_section(state)

    return [{"item": dict(k), "Count": v} for k, v in Counter(state.summary).items()]


def summarize_system_info() -> Optional[dict]:
    """Get comprehensive system info via WMI (Windows only).

    Returns:
        dict: GPU, RAM, Cache, Board, BIOS, OS information
    """
    try:
        import wmi
    except ImportError:
        logger.warning("wmi not available (Windows only)")
        return None

    try:
        c = wmi.WMI()

        res = {}
        res["GPU"] = summarize_devices(
            c.Win32_VideoController(),
            exclude_pros=set(
                "CreationClassName SystemCreationClassName DeviceID PNPDeviceID InfFilename InfSection Name SystemName InstalledDisplayDrivers DeviceID Status Caption Description".split()
            ),
        )

        res["RAM"] = summarize_devices(
            c.Win32_PhysicalMemory(),
            exclude_pros=set("BankLabel DeviceLocator InstallDate SerialNumber SKU Tag CreationClassName Caption Description Name PositionInRow".split()),
        )

        res["PhysicalMemoryArray"] = summarize_devices(
            c.Win32_PhysicalMemoryArray(),
            exclude_pros=set("BankLabel DeviceLocator InstallDate SerialNumber SKU Tag CreationClassName Caption Description Name PositionInRow".split()),
        )

        res["CACHE"] = summarize_devices(
            c.Win32_CacheMemory(),
            exclude_pros=set(
                "CreationClassName SystemCreationClassName DeviceID SystemName Caption Description Name Status StatusInfo CurrentSRAM SupportedSRAM".split()
            ),
        )

        res["BOARD"] = summarize_devices(
            c.Win32_BaseBoard(),
            exclude_pros=set(
                "CreationClassName SystemCreationClassName DeviceID SerialNumber Status StatusInfo Caption Description Name Tag ConfigOptions".split()
            ),
        )

        res["BIOS"] = summarize_devices(
            c.Win32_BIOS(),
            exclude_pros=set("CreationClassName SystemCreationClassName DeviceID PNPDeviceID Status SystemName Caption Description Name Tag".split()),
        )

        res["OS"] = summarize_devices(
            c.Win32_OperatingSystem(),
            exclude_pros=set(
                "CreationClassName CSCreationClassName SystemCreationClassName DeviceID PNPDeviceID Status BootDevice CSName FreePhysicalMemory FreeSpaceInPagingFiles FreeVirtualMemory InstallDate NumberOfLicensedUsers NumberOfProcesses NumberOfUsers Name Organization RegisteredUser SerialNumber SizeStoredInPagingFiles SystemDevice SystemDirectory SystemDrive TotalVirtualMemorySize TotalVisibleMemorySize WindowsDirectory LastBootUpTime LocalDateTime".split()
            ),
        )

        return res
    except Exception as e:
        logger.exception(e)
        return None


@_functools.lru_cache(maxsize=1)
def _sockets_by_lscpu() -> int:
    """The number of CPU sockets that ``lscpu`` names. It does not change, so it is asked once per process; a failure raises and is not remembered."""
    found = re.search(r"Socket\(s\):(.+)", _probe_output([_resolve_binary("lscpu")]))
    if found is None:
        raise ValueError("lscpu names no number of sockets")
    return int(found.group(1))


def get_nix_cpu_sockets_number() -> int:
    """Returns the number of physical CPU sockets on Linux by parsing `lscpu` output; falls back to 1 on any failure."""
    try:
        return _sockets_by_lscpu()
    except Exception as e:
        logger.warning("The number of CPU sockets is not known, so it counts as 1: %s: %s", type(e).__name__, e)
        return 1


# ----------------------------------------------------------------------------------------------------------------------------
# Large Pages Support
# ----------------------------------------------------------------------------------------------------------------------------


def check_huge_pages_linux() -> bool:
    """Check if huge pages are enabled on Linux.

    Returns:
        bool: True if huge pages are available
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if "HugePages_Total" in line:
                    huge_pages_total = int(line.split()[1])
                    return huge_pages_total > 0
    except Exception as e:
        logger.warning("Error checking huge pages: %s", e)
    return False


def check_large_pages_windows() -> bool:
    """Check if large pages are supported on Windows.

    Returns:
        bool: True if large pages are available
    """
    import ctypes

    try:
        # Get the minimum size for large pages
        GetLargePageMinimum = ctypes.windll.kernel32.GetLargePageMinimum  # type: ignore[attr-defined]  # Windows-only: ctypes.windll / ctypes.WinDLL are absent on the Linux CI runner, where this same line is a genuine attr-defined
        GetLargePageMinimum.restype = ctypes.c_size_t
        large_page_size = GetLargePageMinimum()
        return bool(large_page_size > 0)
    except Exception as e:
        logger.warning("Error checking large pages: %s", e)
    return False


def check_huge_pages_macos() -> Optional[bool]:
    """Whether large pages can be used on macOS: not known, so always None.

    No tool of macOS reports it. ``vm_stat``, which was asked before, prints its counts of free and active pages on every Mac, whatever their size.
    """
    return None


def check_large_pages_support() -> Optional[bool]:
    """Cross-platform check for large pages support.

    Returns:
        Optional[bool]: True/False if large pages support could be determined on the current
        platform, None where it cannot be: on macOS and on an unrecognized/unsupported platform.
    """
    current_system = platform.system()
    if current_system == "Linux":
        return bool(check_huge_pages_linux())
    elif current_system == "Windows":
        return bool(check_large_pages_windows())
    elif current_system == "Darwin":
        return check_huge_pages_macos()
    else:
        logger.warning("Unsupported operating system: %s", current_system)
        return None


# ----------------------------------------------------------------------------------------------------------------------------
# Power & Battery
# ----------------------------------------------------------------------------------------------------------------------------


def get_linux_power_plan() -> Optional[_List[str]]:
    """Get CPU frequency scaling governor on Linux.

    Returns:
        list: Sorted list of unique CPU governors
    """
    from collections import Counter

    governors = []
    try:
        for cpu in os.listdir("/sys/devices/system/cpu/"):
            if cpu.startswith("cpu") and cpu[3:].isdigit():
                with open(f"/sys/devices/system/cpu/{cpu}/cpufreq/scaling_governor", encoding="utf-8") as f:
                    governors.append(f.read().strip())
        return sorted(list(Counter(governors).keys()))
    except Exception as e:
        logger.warning("Error getting Linux power plan: %s", e)
        return None


def get_macos_power_plan() -> Optional[dict]:
    """Get power plan settings on macOS.

    Returns:
        dict: Power plan settings from pmset
    """
    try:
        res = _run_probe([_resolve_binary("pmset"), "-g", "custom"]).stdout
        if not res:
            return None
        return dict(plan_full_name=res)
    except Exception as e:
        logger.warning("Error getting macOS power plan: %s", e)
        return None


# The answer of powercfg: the label before the GUID is in the display language of Windows, and the name of a plan can have parentheses of its own.
_ACTIVE_SCHEME = re.compile(r"(?P<guid>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\s*\((?P<name>.+)\)", re.IGNORECASE)


def get_windows_power_plan_cmd() -> Optional[dict]:
    """Get active power plan using powercfg command (Windows fallback).

    Returns:
        dict: plan_guid and plan_name

    Example outputs:
        Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)
        Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (HP Recommended)
    """
    try:
        res = _run_probe([_resolve_binary("powercfg"), "/getactivescheme"]).stdout
        if not res:
            return None

        scheme = _ACTIVE_SCHEME.search(res)
        if scheme is not None:
            return dict(plan_guid=scheme.group("guid"), plan_name=scheme.group("name"))
        else:
            return dict(plan_full_name=res)
    except Exception as e:
        logger.warning("Error getting Windows power plan via cmd: %s", e)
        return None


def get_windows_power_plan() -> Optional[dict]:
    """Get active power plan via WMI (Windows only).

    Returns:
        dict: plan_guid and plan_name
    """
    try:
        import wmi
    except ImportError:
        logger.warning("wmi not available, falling back to powercfg")
        return get_windows_power_plan_cmd()

    try:
        c = wmi.WMI(namespace=r"root\cimv2\power")
        for plan in c.Win32_PowerPlan():
            if plan.IsActive:
                return dict(plan_guid=plan.InstanceID, plan_name=plan.ElementName)
        return None
    except Exception as e:
        logger.warning("WMI power plan query failed: %s, falling back to powercfg", e)
        return get_windows_power_plan_cmd()


def get_power_plan() -> Optional[dict]:
    """Get current power plan across all platforms.

    Returns:
        A dict on every platform, None when nothing is known: ``plan_guid`` and ``plan_name`` (or ``plan_full_name``) on Windows, ``plan_full_name`` on macOS,
        and elsewhere ``governors``, the sorted list of the CPU frequency governors in use.
    """
    current_system = platform.system()
    if current_system == "Windows":
        return get_windows_power_plan()
    if current_system == "Darwin":
        return get_macos_power_plan()
    governors = get_linux_power_plan()
    return {"governors": governors} if governors else None


def get_battery_info() -> Optional[dict]:
    """Get battery information if available.

    Returns:
        dict: Battery status (percent, secsleft, power_plugged) or None if no battery, or if this
        platform's psutil has no sensors_battery() at all (the attribute is platform-gated upstream)
    """
    if not _has_psutil_function("sensors_battery", psutil):
        # Absent capability, not a failure: reporting it through the exception handler below logged
        # a full traceback on every call on platforms that simply do not implement the sensor.
        logger.debug("psutil.sensors_battery() is not available on this platform; no battery info")
        return None
    try:
        battery_info = psutil.sensors_battery()
        if battery_info:
            battery_info = battery_info._asdict()
        return battery_info  # type: ignore[no-any-return]  # psutil ships no stubs; sensors_battery()._asdict() is Any
    except Exception as e:
        logger.exception(e)
        return None


# ----------------------------------------------------------------------------------------------------------------------------
# GPU info
# ----------------------------------------------------------------------------------------------------------------------------

# CUDA compute capability to cores mapping
CUDA_SM_TO_CORES = {
    30: 192,
    32: 192,
    35: 192,
    37: 192,
    50: 128,
    52: 128,
    53: 128,
    60: 64,
    61: 128,
    62: 128,
    70: 64,
    72: 64,
    75: 64,
    80: 64,
    86: 128,
    87: 128,
    89: 128,
    90: 128,
}


# The fields of a GPU entry of nvidia-smi that tell this one card from every other.
_NVIDIA_IDS = "@id serial uuid board_id".split()


def _clean_nvidia_gpu(gpu: dict, include_ids: bool, include_stats: bool) -> None:
    """Strip defaults and noisy attributes from one parsed nvidia-smi GPU entry, in place."""
    remove_json_defaults(
        gpu,
        {
            "addressing_mode": "None",
            "mig_devices": "None",
            "accounting_mode": "Disabled",
            "minor_number": "0",
            "multigpu_board": "No",
            "display_mode": "Enabled",
            "display_active": "Enabled",
            "persistence_mode": "Enabled",
            "gpu_virtualization_mode": {
                "virtualization_mode": "None",
                "host_vgpu_mode": "N/A",
                "vgpu_heterogeneous_mode": "N/A",
            },
            "gpu_reset_status": {"reset_required": "No", "drain_and_reset_recommended": "N/A"},
            "cc_protected_memory_usage": {"total": "0 MiB", "used": "0 MiB", "free": "0 MiB"},
            "encoder_stats": {"session_count": "0", "average_fps": "0", "average_latency": "0"},
            "fbc_stats": {"session_count": "0", "average_fps": "0", "average_latency": "0"},
        },
    )
    remove_json_defaults(gpu, {"gpu_virtualization_mode": {"virtualization_mode": "None", "host_vgpu_mode": "N/A"}})

    remove_json_attributes(
        gpu,
        "processes accounted_processes pci clocks_event_reasons clocks_event_reasons_counters clocks_throttle_reasons ecc_errors retired_pages remapped_rows "
        "module_power_readings gpu_memory_power_readings supported_clocks".split(),
    )

    if not include_ids:
        remove_json_attributes(gpu, _NVIDIA_IDS)

    if not include_stats:
        _strip_nvidia_gpu_stats(gpu)


# The live values inside the parts of a GPU entry whose other values describe the card. Which of the power readings exist depends on the release of the driver.
_NVIDIA_LIVE_VALUES = {
    "fb_memory_usage": "reserved used free".split(),
    "temperature": "gpu_temp gpu_temp_tlimit memory_temp".split(),
    "power_readings": "power_state power_draw".split(),
    "gpu_power_readings": "power_state power_draw average_power_draw instant_power_draw".split(),
}


def _strip_nvidia_gpu_stats(gpu: dict) -> None:
    """Remove the live utilization/temperature/power sub-trees from one GPU entry, in place."""
    remove_json_attributes(
        gpu,
        "bar1_memory_usage fan_speed performance_state utilization encoder_stats fbc_stats clocks applications_clocks default_applications_clocks".split(),
    )
    for part, live_values in _NVIDIA_LIVE_VALUES.items():
        if gpu.get(part):
            remove_json_attributes(gpu[part], live_values)


# The keys of nvidia-smi whose values name something. They stay text: as a float the driver version "570.10" would be 570.1, and a serial number would lose
# its leading zeros.
_NVIDIA_NAME = re.compile(r"(?:version|serial|serial_number|part_number|uuid|guid|_id|_object|product_name)$")


def _parse_nvidia_smi(output: str) -> Optional[dict]:
    """The log inside the XML that nvidia-smi printed, or None (with a warning) when it printed something else."""
    import xmltodict

    try:
        log = xmltodict.parse(output, force_list=["gpu"]).get("nvidia_smi_log")
    except Exception as e:
        logger.warning("nvidia-smi printed something that is no XML (%s: %s): %.200r", type(e).__name__, e, output)
        return None
    if not isinstance(log, dict):
        logger.warning("nvidia-smi printed an XML document without the element nvidia_smi_log: %.200r", output)
        return None
    return log


def get_nvidia_smi_info(
    include_ids: bool = False,
    include_stats: bool = True,
) -> Optional[dict]:
    """Get GPU information from nvidia-smi (NVIDIA GPUs only).

    Args:
        include_ids: Include GPU serial, UUID, board_id fields
        include_stats: Include current utilization, temperature, power stats

    Returns:
        dict: Parsed nvidia-smi output with driver version, CUDA version, GPU details. Versions and numbers that name something are text.
        None when nvidia-smi is missing or did not answer properly.
    """
    try:
        import xmltodict  # noqa: F401 - _parse_nvidia_smi needs it; without it there is no point in asking the driver
    except ImportError:
        logger.warning("xmltodict not available")
        return None

    from pyutilz.core.pythonlib import sort_dict_by_key

    # Run nvidia-smi with XML output. A 10 s timeout guards against wedged
    # drivers (real incident class on Windows after a GPU reset); without the
    # timeout an import of this module on a misbehaving host blocks forever.
    try:
        result = _run_probe([_resolve_binary("nvidia-smi"), "-q", "-x"], timeout=10)
    except FileNotFoundError:
        logger.warning("nvidia-smi not found (NVIDIA GPU not present or drivers not installed)")
        return None
    except subprocess.TimeoutExpired:
        logger.warning("nvidia-smi did not respond within 10s; assuming GPU is wedged / unavailable")
        return None

    # Check if command executed successfully
    if result.returncode != 0:
        logger.error("Error running nvidia-smi: %s %s", result.stdout, result.stderr)
        return None

    res = _parse_nvidia_smi(result.stdout)
    if res is None:
        return None

    remove_json_attributes(res, ["timestamp", "processes"])
    # remove_nas() is PURE -- it returns a cleaned copy and mutates nothing -- so both calls below
    # must have their result assigned back. Called as bare statements, every "N/A" survived into
    # the returned dict and to_float("N/A") then raised inside _collect_sample, losing EVERY sample
    # on a card reporting e.g. power_draw: N/A.
    gpu_list = res.get("gpu", [])
    for gpu_idx, gpu in enumerate(gpu_list):
        _clean_nvidia_gpu(gpu, include_ids, include_stats)
        gpu_list[gpu_idx] = remove_nas(gpu, keep_text=_NVIDIA_NAME.search)

    if "gpu" in res:
        res["gpu"] = [sort_dict_by_key(gpu) for gpu in res["gpu"]]

    cleaned: Optional[dict] = remove_nas(res, keep_text=_NVIDIA_NAME.search)

    return cleaned


def get_gpu_cuda_capabilities(
    device_id: int = 0, cu_device_token: str = "CU_DEVICE_ATTRIBUTE_"
) -> Optional[dict]:  # nosec B107 - "CU_DEVICE_ATTRIBUTE_" is a CUDA enum-name prefix used to strip it from numba's enums attribute names, not a credential
    """Get all CUDA capabilities for a GPU device using numba.

    Args:
        device_id: CUDA device ID (0 for first GPU)
        cu_device_token: Prefix for CUDA device attributes

    Returns:
        dict: All CUDA device attributes including compute capability, cores, memory
    """
    try:
        from numba.cuda.cudadrv import enums
        from numba import cuda
    except ImportError:
        logger.warning("numba.cuda not available")
        return None

    from pyutilz.core.pythonlib import sort_dict_by_key

    try:
        res = {}
        cuda.select_device(device_id)
        device = cuda.get_current_device()
        attribs = [name.replace(cu_device_token, "") for name in dir(enums) if name.startswith(cu_device_token)]

        for attr in attribs:
            res[attr] = getattr(device, attr)

        remove_json_attributes(res, ["PCI_BUS_ID"])
        remove_json_defaults(
            res,
            {
                "PCI_DEVICE_ID": 0,
                "PCI_DOMAIN_ID": 0,
            },
        )

        if "COMPUTE_CAPABILITY_MAJOR" in res and "COMPUTE_CAPABILITY_MINOR" in res and "MULTIPROCESSOR_COUNT" in res:
            cuda_float_version = int(res["COMPUTE_CAPABILITY_MAJOR"]) * 10 + int(res["COMPUTE_CAPABILITY_MINOR"])
            cores_per_sm = CUDA_SM_TO_CORES.get(cuda_float_version, 128)
            res["TOTAL_CUDA_CORES"] = cores_per_sm * int(res["MULTIPROCESSOR_COUNT"])

        return sort_dict_by_key(res)
    except Exception as e:
        logger.exception(e)
        return None


def get_cuda_gpu_details(cuda_gpu_info: Optional[dict]) -> dict:
    """Combine nvidia-smi info with CUDA capabilities for all GPUs.

    Args:
        cuda_gpu_info: Output from get_nvidia_smi_info(). With ``include_ids=True`` the GPUs are matched by their uuid; without it they are taken to have the
            same numbers in CUDA as in nvidia-smi, which holds for a single GPU.

    Returns:
        dict: Mapping of the number that CUDA gives a GPU in this process to its CUDA capabilities. A GPU that CUDA does not see here
        (``CUDA_VISIBLE_DEVICES``) is left out.
    """
    if cuda_gpu_info is None:
        return {}

    from pyutilz.system.gpu_dispatch import _gputil_to_cuda_ids

    # nvidia-smi lists the GPUs in the order of its own numbers. `gpu_module_id` is the place on the board, not a number of either kind.
    listed = [{"id": position, "uuid": gpu.get("uuid")} for position, gpu in enumerate(cuda_gpu_info.get("gpu", []))]
    if all(gpu["uuid"] for gpu in listed):
        listed = _gputil_to_cuda_ids(listed)
    return {gpu["id"]: get_gpu_cuda_capabilities(gpu["id"]) for gpu in listed}


# What GPUtil gives in MiB. `memoryUtil` is a share between 0 and 1.
_GPUTIL_SIZES = frozenset({"memoryTotal", "memoryFree", "memoryUsed"})


def _read_gpu_attrs(gpu: _Any, attrs: list) -> dict:
    """Read the requested attributes off one GPUtil device, scaling memory to GB and load to percent."""
    cur_device = dict()
    for attr in attrs:
        val = getattr(gpu, attr)
        if attr in _GPUTIL_SIZES:
            val = val / 1024
        elif attr == "load":
            val = val * 100
        cur_device[attr] = val
    return cur_device


def get_gpuutil_gpu_info(attrs: Union[str, list] = "name,memoryTotal,memoryFree,load,driver,id,temperature,uuid") -> list:
    """Get GPU utilization stats using GPUtil (lightweight nvidia-smi wrapper).

    Args:
        attrs: Comma-separated list of attributes to retrieve

    Returns:
        list: List of dicts with GPU stats (memory in GB, load in %)
    """
    if isinstance(attrs, str):
        attrs = attrs.split(",")
    if "id" not in attrs:
        # Was an `assert`, which vanishes under `python -O`; gpu_dispatch then indexed g["id"]
        # unconditionally and failed with a KeyError deep in dispatch instead of here, by name.
        raise ValueError(f'get_gpuutil_gpu_info: "id" must be among the requested attrs, got {attrs}')

    devices: _List[_Any] = []

    try:
        import GPUtil
    except Exception as e:
        logger.warning("Can't import GPUtil: %s: %s", type(e).__name__, e)
        return devices

    try:
        gpus = GPUtil.getGPUs()
    except Exception as e:
        logger.exception(e)
        return devices

    for gpu in gpus:
        try:
            devices.append(_read_gpu_attrs(gpu, attrs))
        except Exception as e:  # noqa: PERF203 -- per-iteration fault isolation is intentional (one bad GPU shouldn't truncate the rest)
            # One bad GPU's attribute read must not silently truncate the whole result --
            # compute_total_gpus_ram() sums this list directly, so a partial list would
            # silently undercount capacity with no signal anything was skipped.
            logger.exception(
                "get_gpuutil_gpu_info: skipping a GPU after an attribute-read error (%s)", e
            )  # audit-exempt: unthrottled_hot_loop_log -- one per GPU that fails enumeration, bounded by the GPU count

    if len(devices) < len(gpus):
        logger.warning("get_gpuutil_gpu_info: only %d of %d detected GPU(s) were successfully enumerated", len(devices), len(gpus))

    return devices


# Backward-compatible alias
get_gpuinfo_gpu_info = get_gpuutil_gpu_info


def compute_total_gpus_ram(gpus: list) -> dict:
    """Compute aggregate GPU RAM stats from a list of GPU info dicts.

    Args:
        gpus: List of dicts as returned by get_gpuutil_gpu_info()

    Returns:
        dict with gpu_max_ram_total, gpus_ram_total, gpus_ram_free
    """
    if not gpus:
        return {"gpu_max_ram_total": 0, "gpus_ram_total": 0, "gpus_ram_free": 0}
    totals = [g.get("memoryTotal", 0) for g in gpus]
    frees = [g.get("memoryFree", 0) for g in gpus]
    return {
        "gpu_max_ram_total": max(totals) if totals else 0,
        "gpus_ram_total": sum(totals),
        "gpus_ram_free": sum(frees),
    }
