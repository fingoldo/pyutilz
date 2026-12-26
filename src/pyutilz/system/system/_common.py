"""Common system/hardware-introspection helpers: starting the programs that the probes ask, dict/dataclass cleanup and WMI device summarization."""

#!$ pip install pympler psutil gpu-info pylspci gputil py-cpuinfo
#!$ pip install pycuda

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
from typing import Any as _Any, Callable as _Callable, Dict as _Dict, List as _List, Optional, Sequence as _Sequence, Tuple as _Tuple

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import os as _os
import platform as _platform
import subprocess as _subprocess  # nosec B404 - only its exceptions and the type of its answer are used here; run_program starts the probes

from pyutilz.core._programs import find_program as _find_program, run_program as _run_program
from pyutilz.core.env_number import finite_float as _finite_float

# ----------------------------------------------------------------------------------------------------------------------------
# Child processes
# ----------------------------------------------------------------------------------------------------------------------------

# Seconds that a probe may take. register_scraper asks for the system info while it holds the lock of the node's identity: a tool that hangs would stop
# every heartbeat.
_PROBE_TIMEOUT_S = 10.0

# Tools for administrators, dmidecode for one. An ordinary user of Debian does not have these folders on PATH, although sudo would let them run what lies there.
_ADMIN_FOLDERS = () if _os.name == "nt" else ("/usr/sbin", "/sbin")


class _BinaryNotFoundError(FileNotFoundError):
    """Raised by :func:`_resolve_binary` when a probe's executable is not on PATH.

    Subclasses FileNotFoundError, not OSError: "the binary is not there" is exactly what the
    stdlib raises when subprocess cannot find it, and every caller here was already written
    against that shape. Widening it to a bare OSError silently bypassed those handlers - GPU
    probing on a machine without nvidia-smi went from a clean None to an exception on every
    call, so hardware monitoring collected nothing at all on any GPU-less host.
    """


def _resolve_binary(name: str) -> str:
    """Return the ABSOLUTE path of ``name`` as found on PATH, or raise :class:`_BinaryNotFoundError`.

    Every probe of this package starts a tool of the operating system. Given a bare name, Windows looks into the current directory before PATH, so an
    ``nvidia-smi.exe`` planted in the folder from which a script happens to be started would run with the rights of its user. See
    :func:`pyutilz.core._programs.find_program`, which never looks there.
    """
    path = _find_program(name, also_in=_ADMIN_FOLDERS)
    if path is None:
        raise _BinaryNotFoundError(f"{name!r} not found on PATH")
    return path


def _decode_child_output(raw: bytes) -> str:
    """Decode subprocess output using the platform's console encoding, never failing on a bad byte.

    Tools for the console of Windows write in its OEM code page, neither in UTF-8 nor in the ANSI code page that ``text=True`` assumes. With the wrong one the
    name of a power plan is garbled, or the output is lost altogether where a byte has no meaning in it.
    """
    if _platform.system() == "Windows":
        try:
            return raw.decode("oem", errors="replace")
        except LookupError:  # pragma: no cover - "oem" codec is always present on Windows
            pass
    return raw.decode("utf-8", errors="replace")


def _run_probe(argv: _Sequence[str], timeout: float = _PROBE_TIMEOUT_S) -> "_subprocess.CompletedProcess[str]":
    """Ask one tool: its exit code and what it wrote, as text. It gets no input and is ended after ``timeout`` seconds (``subprocess.TimeoutExpired``)."""
    run = _run_program(argv, timeout=timeout)
    return _subprocess.CompletedProcess(run.args, run.returncode, _decode_child_output(run.stdout), _decode_child_output(run.stderr))


def _probe_output(argv: _Sequence[str], timeout: float = _PROBE_TIMEOUT_S) -> str:
    """What the tool prints. Raises ``subprocess.CalledProcessError`` when it reports a failure and ``TimeoutExpired`` when it does not answer in time."""
    run = _run_probe(argv, timeout)
    run.check_returncode()
    return run.stdout


# ----------------------------------------------------------------------------------------------------------------------------
# String & Float Utilities
# ----------------------------------------------------------------------------------------------------------------------------


def remove_nas(obj: _Any, keep_text: Optional[_Callable[[str], object]] = None) -> _Any:
    """Recursively removes 'N/A' values from a dict and converts numeric strings to floats.

    Args:
        obj: Value to clean. Typically a dict at the top level, but the recursion below feeds
            itself arbitrary dict values / list items, so lists, strings and scalars are all
            valid inputs and each has its own branch.
        keep_text: Asked with a key, says whether the string under it stays a string; it holds on every level. For versions, serial numbers and other names
            that only look like a number: as a float "570.10" loses its last digit and "00123" its zeros. The ``search`` of a compiled pattern fits.

    Returns:
        The cleaned value: a dict for a dict, a list for a list, a float for a numeric string,
        and the input unchanged otherwise.
    """
    if isinstance(obj, dict):
        return {k: v if keep_text and isinstance(v, str) and keep_text(k) else remove_nas(v, keep_text) for k, v in obj.items() if v != "N/A"}
    elif isinstance(obj, list):
        return [remove_nas(item, keep_text) for item in obj if item != "N/A"]
    elif isinstance(obj, str):
        number = _finite_float(obj)
        if number is None:
            logger.debug("remove_nas: %r is not a finite number, kept as-is", obj)
            return obj
        return number
    else:
        return obj


# ----------------------------------------------------------------------------------------------------------------------------
# WMI Helpers (Windows)
# ----------------------------------------------------------------------------------------------------------------------------

# WMI availability codes, as the schema of Win32_Processor.Availability names them
availability_dict = {
    1: "Other",
    2: "Unknown",
    3: "Running/Full Power",
    4: "Warning",
    5: "In Test",
    6: "Not Applicable",
    7: "Power Off",
    8: "Off Line",
    9: "Off Duty",
    10: "Degraded",
    11: "Not Installed",
    12: "Install Error",
    13: "Power Save - Unknown",
    14: "Power Save - Low Power Mode",
    15: "Power Save - Standby",
    16: "Power Cycle",
    17: "Power Save - Warning",
    18: "Paused",
    19: "Not Ready",
    20: "Not Configured",
    21: "Quiesced",
}

# WMI memory characteristics codes
characteristics_dict = {
    0: "Reserved",
    1: "Unknown",
    2: "DRAM",
    3: "Static RAM",
    4: "Cache DRAM",
    5: "EDO",
    6: "EDRAM",
    7: "VRAM",
    8: "SRAM",
    9: "RAM",
    10: "ROM",
    11: "Flash",
    12: "EEPROM",
    13: "FEPROM",
    14: "EPROM",
    15: "CDRAM",
    16: "3DRAM",
    17: "SDRAM",
    18: "SGRAM",
    19: "RDRAM",
    20: "DDR",
    21: "DDR2",
    22: "DDR2 FB-DIMM",
    24: "DDR3",
    25: "FBD2",
    26: "DDR4",
}


def decode_memory_type(memory_type: int) -> str:
    """Decode WMI memory type code to human-readable string.

    Args:
        memory_type: WMI memory type code (integer)

    Returns:
        Human-readable memory type (e.g., "DDR4", "DDR3")
    """
    memory_types = {
        0: "Unknown",
        1: "Other",
        2: "DRAM",
        3: "Synchronous DRAM",
        4: "Cache DRAM",
        5: "EDO",
        6: "EDRAM",
        7: "VRAM",
        8: "SRAM",
        9: "RAM",
        10: "ROM",
        11: "Flash",
        12: "EEPROM",
        13: "FEPROM",
        14: "EPROM",
        15: "CDRAM",
        16: "3DRAM",
        17: "SDRAM",
        18: "SGRAM",
        19: "RDRAM",
        20: "DDR",
        21: "DDR2",
        22: "DDR2 FB-DIMM",
        24: "DDR3",
        25: "FBD2",
        26: "DDR4",
    }
    return memory_types.get(memory_type, "Unknown")


def decode_cpu_upgrade_method(upgrade_method: int) -> str:
    """Decode WMI CPU upgrade method code to socket type.

    Args:
        upgrade_method: WMI upgrade method code (integer)

    Returns:
        CPU socket type (e.g., "Socket AM4", "LGA1151")
    """
    upgrade_method_dict = {
        1: "Other",
        2: "Unknown",
        3: "Daughter Board",
        4: "ZIF Socket",
        5: "Replacement/Piggy Back",
        6: "None",
        7: "LIF Socket",
        8: "Slot 1",
        9: "Slot 2",
        10: "370 Pin Socket",
        11: "Slot A",
        12: "Slot M",
        13: "Socket 423",
        14: "Socket A (Socket 462)",
        15: "Socket 478",
        16: "Socket 754",
        17: "Socket 940",
        18: "Socket 939",
        19: "Socket mPGA604",
        20: "Socket LGA771",
        21: "Socket LGA775",
        22: "Socket S1",
        23: "Socket AM2",
        24: "Socket F (1207)",
        25: "Socket LGA1366",
        26: "Socket G34",
        27: "Socket AM3",
        28: "Socket C32",
        29: "Socket LGA1156",
        30: "Socket LGA1567",
        31: "Socket PGA988A",
        32: "Socket BGA1288",
        33: "rPGA988B",
        34: "BGA1023",
        35: "BGA1024",
        36: "BGA1155",
        37: "Socket LGA1356",
        38: "Socket LGA2011",
        39: "Socket FS1",
        40: "Socket FS2",
        41: "Socket FM1",
        42: "Socket FM2",
        43: "Socket LGA2011-3",
        44: "Socket LGA1356-3",
        45: "Socket LGA1150",
        46: "Socket BGA1168",
        47: "Socket BGA1234",
        48: "Socket BGA1364",
        49: "Socket AM4",
        50: "Socket LGA1151",
        51: "Socket BGA1356",
        52: "Socket BGA1440",
        53: "Socket BGA1515",
        54: "Socket LGA3647-1",
        55: "Socket SP3",
        56: "Socket SP3r2",
        57: "Socket LGA2066",
        58: "Socket BGA1392",
        59: "Socket BGA1510",
        60: "Socket BGA1528",
    }
    return upgrade_method_dict.get(upgrade_method, "Unknown")


def dict_to_tuple(d: _Dict[str, _Any]) -> _Tuple[_Any, ...]:
    """Convert dict to sorted tuple for hashing purposes.

    Args:
        d: Dictionary to convert

    Returns:
        Sorted tuple of (key, value) pairs
    """
    return tuple(sorted(d.items()))


def get_wmi_obj_as_dict(
    obj: _Any,
    exclude_pros: Optional[set] = None,
    ensure_float: Optional[set] = None,
    ensure_int: Optional[set] = None,
    decode_dict: Optional[dict] = None,
) -> _Dict[str, _Any]:
    """Convert WMI object to dictionary with type conversion.

    Args:
        obj: WMI object to convert
        exclude_pros: Property names to exclude
        ensure_float: Property names to convert to float
        ensure_int: Property names to convert to int
        decode_dict: Dict mapping property names to decoder functions

    Returns:
        Dictionary representation of WMI object
    """
    if decode_dict is None:
        decode_dict = {}
    if ensure_float is None:
        ensure_float = set()
    if ensure_int is None:
        ensure_int = set()
    if exclude_pros is None:
        exclude_pros = set()
    obj_dict = {}
    for prop in obj.properties:
        if prop in exclude_pros:
            continue
        obj_dict[prop] = _convert_wmi_value(prop, getattr(obj, prop), ensure_float, ensure_int, decode_dict)
    return obj_dict


def _convert_wmi_value(prop: str, value: _Any, ensure_float: set, ensure_int: set, decode_dict: dict) -> _Any:
    """Convert one WMI property value: float, int (truncation logged), a decoder from ``decode_dict``, or as-is."""
    if prop in ensure_float:
        number = _finite_float(value)
        value = value if number is None else number
    elif prop in ensure_int:
        try:
            float_value = float(value)  # non-finite-ok: int() below raises for nan and inf, and the handler keeps the value
            int_value = int(float_value)
            if float_value != int_value:
                logger.debug(
                    "ensure_int truncated a fractional value for property %r: %r -> %r (precision loss)",
                    prop,
                    value,
                    int_value,
                )
            value = int_value
        except (ValueError, TypeError):
            pass
    elif prop in decode_dict:
        value = decode_dict[prop](value)
    return value


def summarize_devices(
    devices: _Any,
    exclude_pros: Optional[set] = None,
    ensure_float: Optional[set] = None,
    ensure_int: Optional[set] = None,
    decode_dict: Optional[dict] = None,
) -> _List[_Dict[str, _Any]]:
    """Aggregate identical hardware devices with counts.

    Args:
        devices: List of WMI device objects
        exclude_pros: Property names to exclude
        ensure_float: Property names to convert to float
        ensure_int: Property names to convert to int
        decode_dict: Dict mapping property names to decoder functions

    Returns:
        List of unique devices with "Count" field added
    """
    if decode_dict is None:
        decode_dict = {}
    if ensure_float is None:
        ensure_float = set()
    if ensure_int is None:
        ensure_int = set()
    if exclude_pros is None:
        exclude_pros = set()
    from collections import Counter

    device_dicts = []
    for obj in devices:
        obj_dict = get_wmi_obj_as_dict(obj, exclude_pros, ensure_float, ensure_int, decode_dict)
        device_dicts.append(obj_dict)

    # Count identical devices
    device_tuples = [dict_to_tuple(d) for d in device_dicts]
    counts = Counter(device_tuples)

    # Create unique list with counts
    unique_devices = []
    seen = set()
    for device_dict, device_tuple in zip(device_dicts, device_tuples):
        if device_tuple not in seen:
            device_dict["Count"] = counts[device_tuple]
            unique_devices.append(device_dict)
            seen.add(device_tuple)

    return unique_devices
