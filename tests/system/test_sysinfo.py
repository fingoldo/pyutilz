"""``get_system_info``: which flag gives which fields, what the failure of one part costs, and by what a machine is known again."""

from __future__ import annotations

import logging
import subprocess
import uuid
from types import SimpleNamespace

import pytest

from pyutilz.system.system import sysinfo
from tests.probe_support import FakePrograms, survey_on

GB = 2**30

# What every probe answers on the made-up machine. Those that start a program are among them; their parsing has tests of its own.
ANSWERS = {
    "get_os_info": {"system": "Linux"},
    "get_power_plan": {"governors": ["performance"]},
    "get_battery_info": {"percent": 80},
    "get_cpu_info": {"brand_raw": "a CPU"},
    "get_lscpu_info": {"Socket(s)": 2},
    "get_linux_board_info": {"Vendor": "a vendor"},
    "check_large_pages_support": False,
    "get_cuda_gpu_details": {0: {"TOTAL_CUDA_CORES": 768}},
    "get_gpuutil_gpu_info": [{"id": 0}],
    "get_max_singledisk_free_space_gb": (100.0, 60.0, "/data", 500.0, 200.0),
    "parse_dmidecode_info": [{"item": {"ItemType": "BIOS Information"}, "Count": 1}],
    "list_linux_devices": [{"slot": "00:00.0"}],
    "_nvcc_version": "12.4.99",
    "_numba_sees_cuda": True,
}

OS = {"system", "power_plan", "battery_info"}
IDENTITY = {"host_name", "os_machine_guid", "os_serial"}
CPU = {
    "cpu",
    "cpu_lscpu_info",
    "cpu_board_info",
    "cpu_num_sockets",
    "cpu_num_cores",
    "cpu_num_threads",
    "cpu_min_frequency_mhz",
    "cpu_max_frequency_mhz",
}
GPU_USAGE = {"gpu_current_stats_nvidia_smi", "gpu_current_stats"}
LOAD = {"ram_free_gb", "cpu_current_frequency_mhz", "cpu_current_load_percent", "cpu_current_threads_load_percents"}
DISKS = {"hdd_free_space_gb", "hdd_total_space_gb", "hdd_max_singledisk_free_space_gb", "hdd_best_disk", "hdd_best_disk_usage_percent"}

FIELDS = {
    "return_os_info": OS,
    "return_sensitive_info": IDENTITY,
    "return_hardware_info": CPU | {"ram_total_gb", "gpu_nvidia_smi_info", "gpu_cuda_capabilities", "large_pages_support", "cuda_version"},
    "return_usage_stats": LOAD | GPU_USAGE,
    "return_network_info": {"host_external_ip"},
    "return_hdd_info": DISKS,
    "return_hardware_details": {"dmidecode_info", "devices_list"},
}
ALWAYS = {"python_version"}


@pytest.fixture
def machine(monkeypatch):
    """A Linux machine on which every probe answers. Gives the list of the probes that were asked."""
    asked = []

    def answering(name, answer):
        def probe(*args, **kwargs):
            asked.append(name)
            return answer

        return probe

    survey_on(monkeypatch, "Linux")
    for name, answer in ANSWERS.items():
        monkeypatch.setattr(sysinfo, name, answering(name, answer))

    def nvidia_smi(include_ids=False, include_stats=True):
        asked.append("get_nvidia_smi_info")
        return {"gpu": [{"product_name": "a GPU", **({"uuid": "GPU-a", "serial": "00123"} if include_ids else {})}]}

    monkeypatch.setattr(sysinfo, "get_nvidia_smi_info", nvidia_smi)
    monkeypatch.setattr(sysinfo, "_own_machine_id", lambda: "the-id")
    monkeypatch.setattr(sysinfo, "socket", SimpleNamespace(gethostname=lambda: "the-host"))
    monkeypatch.setattr(
        sysinfo,
        "psutil",
        SimpleNamespace(
            virtual_memory=lambda: SimpleNamespace(total=16 * GB, free=4 * GB),
            cpu_count=lambda logical: 8 if logical else 4,
            cpu_freq=lambda percpu=False: SimpleNamespace(current=2400.0, min=800.0, max=3600.0),
            cpu_percent=lambda interval=None, percpu=False: [10.0, 30.0],
        ),
    )
    web = pytest.importorskip("pyutilz.web.web")
    monkeypatch.setattr(web, "get_external_ip", lambda: "203.0.113.9")
    return asked


class TestTheFlags:
    @pytest.mark.parametrize("flag", sorted(FIELDS))
    def test_each_of_them_works_alone(self, machine, flag):
        """The identity needed ``return_os_info`` as well, and the usage of the GPUs came with every call."""
        assert set(sysinfo.get_system_info(**{flag: True})) == FIELDS[flag] | ALWAYS

    def test_together_they_give_everything(self, machine):
        info = sysinfo.get_system_info(**dict.fromkeys(FIELDS, True))
        assert set(info) == set().union(*FIELDS.values()) | ALWAYS

    def test_a_call_without_any_is_enough_to_register_a_node(self, machine):
        assert set(sysinfo.get_system_info()) == OS | IDENTITY | GPU_USAGE | {"cuda_version"} | ALWAYS

    def test_the_identity_does_not_take_the_place_of_the_others(self, machine):
        """Asked for alone it is the only part, although a call without flags has it too."""
        assert set(sysinfo.get_system_info(return_sensitive_info=True)) == IDENTITY | ALWAYS

    @pytest.mark.parametrize("flags", [{}, {"return_usage_stats": True}, {"return_hardware_info": True}], ids=["none", "usage", "hardware"])
    def test_only_stats_asks_neither_for_the_gpu_usage_nor_for_the_cuda_version(self, machine, flags):
        info = sysinfo.get_system_info(only_stats=True, **flags)
        assert not (GPU_USAGE | {"cuda_version"}) & set(info)
        assert not {"get_gpuutil_gpu_info", "_nvcc_version"} & set(machine)

    def test_only_stats_alone_asks_nobody(self, machine):
        assert set(sysinfo.get_system_info(only_stats=True)) == ALWAYS
        assert machine == []


class TestTheValues:
    def test_frequencies_are_in_mhz_and_sizes_in_gb(self, machine):
        info = sysinfo.get_system_info(return_hardware_info=True, return_usage_stats=True)
        assert (info["cpu_min_frequency_mhz"], info["cpu_max_frequency_mhz"], info["cpu_current_frequency_mhz"]) == (800.0, 3600.0, 2400.0)
        assert (info["ram_total_gb"], info["ram_free_gb"]) == (16.0, 4.0)

    def test_the_load_of_the_cpu_is_that_of_its_threads_at_the_same_time(self, machine):
        info = sysinfo.get_system_info(return_usage_stats=True)
        assert (info["cpu_current_load_percent"], info["cpu_current_threads_load_percents"]) == (20.0, [10.0, 30.0])

    def test_the_load_is_measured_over_a_time_of_its_own(self, machine, monkeypatch):
        """Without an interval the first reading of a process is 0.0, and a later one covers the time since somebody else asked."""
        intervals = []
        monkeypatch.setattr(sysinfo.psutil, "cpu_percent", lambda interval=None, percpu=False: intervals.append(interval) or [50.0])
        sysinfo.get_system_info(return_usage_stats=True)
        assert intervals == [0.1]

    def test_the_ids_of_a_gpu_find_its_capabilities_and_are_not_returned(self, machine, monkeypatch):
        seen = []
        monkeypatch.setattr(sysinfo, "get_cuda_gpu_details", lambda answer: seen.append([dict(gpu) for gpu in answer["gpu"]]) or {0: {}})
        info = sysinfo.get_system_info(return_hardware_info=True)
        assert seen == [[{"product_name": "a GPU", "uuid": "GPU-a", "serial": "00123"}]]
        assert info["gpu_nvidia_smi_info"] == {"gpu": [{"product_name": "a GPU"}]}

    def test_the_ids_of_a_gpu_are_not_returned_when_cuda_fails_either(self, machine, monkeypatch):
        monkeypatch.setattr(sysinfo, "get_cuda_gpu_details", _breaks)
        info = sysinfo.get_system_info(return_hardware_info=True)
        assert info["gpu_nvidia_smi_info"] == {"gpu": [{"product_name": "a GPU"}]}

    def test_lscpu_is_asked_once_for_the_cpu_and_its_sockets(self, machine):
        assert sysinfo.get_system_info(return_hardware_info=True)["cpu_num_sockets"] == 2
        assert machine.count("get_lscpu_info") == 1


def _breaks(*args, **kwargs):
    raise RuntimeError("this probe is broken")


class TestWhatAFailureCosts:
    # The probe that fails -> the fields that are missing then. Everything else is still there.
    LOST = {
        "get_os_info": {"system"},
        "get_power_plan": {"power_plan"},
        "get_battery_info": {"battery_info"},
        "get_cpu_info": CPU,
        "get_nvidia_smi_info": {"gpu_nvidia_smi_info", "gpu_cuda_capabilities", "gpu_current_stats_nvidia_smi"},
        "check_large_pages_support": {"large_pages_support"},
        "get_gpuutil_gpu_info": {"gpu_current_stats"},
        "get_max_singledisk_free_space_gb": DISKS,
        "parse_dmidecode_info": {"dmidecode_info", "devices_list"},
        "list_linux_devices": {"devices_list"},
        "_nvcc_version": {"cuda_version"},
    }

    @pytest.mark.parametrize("probe", sorted(LOST))
    def test_a_broken_probe_costs_its_own_fields_only(self, machine, monkeypatch, probe):
        """All parts stood in one ``try``: the first failure ended the survey, and everything after it was missing."""
        monkeypatch.setattr(sysinfo, probe, _breaks)
        info = sysinfo.get_system_info(**dict.fromkeys(FIELDS, True))
        assert set().union(*FIELDS.values()) - set(info) == self.LOST[probe]

    def test_it_is_logged_with_the_part_that_failed(self, machine, monkeypatch, caplog):
        monkeypatch.setattr(sysinfo, "get_cpu_info", _breaks)
        sysinfo.get_system_info(return_hardware_info=True)
        (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert record.getMessage() == "get_system_info: _collect_cpu_info failed, so its fields are missing"
        assert record.exc_info[0] is RuntimeError

    def test_a_broken_identity_belongs_to_the_caller(self, machine, monkeypatch):
        """Whoever registers a node by it must not get a dict without it."""
        monkeypatch.setattr(sysinfo, "socket", SimpleNamespace(gethostname=_breaks))
        with pytest.raises(RuntimeError, match="this probe is broken"):
            sysinfo.get_system_info()

    def test_a_broken_probe_does_not_hide_the_identity(self, machine, monkeypatch):
        monkeypatch.setattr(sysinfo, "get_os_info", _breaks)
        assert IDENTITY <= set(sysinfo.get_system_info())

    def test_the_external_address_without_the_web_extra(self, machine, monkeypatch, caplog):
        monkeypatch.setitem(__import__("sys").modules, "pyutilz.web", None)
        info = sysinfo.get_system_info(return_network_info=True)
        assert set(info) == ALWAYS
        (message,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert message.startswith("return_network_info needs the packages of the extra pyutilz[web], so there is no host_external_ip: ")


# ----------------------------------------------------------------------------------------------------------------------------
# By what a machine is known again
# ----------------------------------------------------------------------------------------------------------------------------

MAC_ANSWER = """+-o J313AP  <class IOPlatformExpertDevice, id 0x100000110, registered, matched, active, busy 0 (1 ms), retain 36>
    {
      "IOPlatformSerialNumber" = "C02XXXXXXX"
      "IOPlatformUUID" = "AAAA-BBBB-CCCC"
    }
"""

# System -> the program that knows the id, its arguments, what it prints when it knows the id, and when it does not.
TELLERS = {
    "Windows": (["wmic", "csproduct", "get", "uuid"], "UUID                                  \r\r\nAAAA-BBBB-CCCC  \r\r\n\r\r\n", "UUID  \r\r\n  \r\r\n"),
    "Android": (["getprop", "ril.serialnumber"], "AAAA-BBBB-CCCC\n", "\n"),
    "Darwin": (["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], MAC_ANSWER, '"IOPlatformUUID" = ""\n'),
}


def _made_of_the_mac_address() -> str:
    return str(uuid.UUID(int=uuid.getnode()))


@pytest.fixture
def programs(monkeypatch):
    return FakePrograms(monkeypatch)


class TestTheIdentity:
    @pytest.mark.parametrize("system", sorted(TELLERS))
    def test_the_program_of_the_system_is_asked(self, monkeypatch, programs, system):
        survey_on(monkeypatch, system)
        argv, answer, _ = TELLERS[system]
        programs.install(argv[0], answer)
        info = sysinfo.get_system_info(return_sensitive_info=True)
        assert (info["os_machine_guid"], info["os_serial"]) == ("AAAA-BBBB-CCCC", "AAAA-BBBB-CCCC")
        assert programs.started == [argv]
        assert programs.timeouts == [60.0]

    @pytest.mark.parametrize("system", sorted(TELLERS))
    @pytest.mark.parametrize("why", ["not installed", "fails", "blank answer"])
    def test_a_machine_without_an_id_gets_one_made_of_its_mac_address(self, monkeypatch, programs, caplog, system, why):
        """A blank id was returned as it was, and all machines that have none were one node."""
        survey_on(monkeypatch, system)
        argv, _, blank = TELLERS[system]
        if why == "fails":
            programs.install(argv[0], exit_code=1, complains="no such class")
        elif why == "blank answer":
            programs.install(argv[0], blank)
        info = sysinfo.get_system_info(return_sensitive_info=True)
        assert info["os_machine_guid"] == info["os_serial"] == _made_of_the_mac_address()
        (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert record.getMessage().startswith("Could not extract ")

    @pytest.mark.parametrize("system", sorted(TELLERS))
    def test_a_busy_machine_does_not_get_another_id(self, monkeypatch, programs, system):
        """It would be registered as a new node, only because the answer came too late once."""
        survey_on(monkeypatch, system)
        programs.install(TELLERS[system][0][0], error=subprocess.TimeoutExpired(system, 60.0))
        with pytest.raises(subprocess.TimeoutExpired):
            sysinfo.get_system_info(return_sensitive_info=True)

    @pytest.mark.parametrize(
        "of_dbus, of_systemd, expected",
        [("abc123\n", "def456\n", "abc123"), (None, "def456\n", "def456"), ("", "def456\n", "def456"), ("  \n", "", None), (None, None, None)],
        ids=["both", "no D-Bus", "blank D-Bus", "both blank", "neither"],
    )
    def test_linux_has_it_in_a_file(self, monkeypatch, tmp_path, of_dbus, of_systemd, expected):
        """The images of containers come with empty files."""
        survey_on(monkeypatch, "Linux")
        files = [tmp_path / "dbus", tmp_path / "systemd"]
        for path, text in zip(files, [of_dbus, of_systemd]):
            if text is not None:
                path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(sysinfo, "_LINUX_MACHINE_ID_FILES", tuple(map(str, files)))
        info = sysinfo.get_system_info(return_sensitive_info=True)
        assert info["os_machine_guid"] == (expected or _made_of_the_mac_address())

    def test_a_system_that_nobody_knows(self, monkeypatch, programs, caplog):
        survey_on(monkeypatch, "Plan 9")
        info = sysinfo.get_system_info(return_sensitive_info=True)
        assert info["os_serial"] == _made_of_the_mac_address()
        assert [r.getMessage() for r in caplog.records] == ["Unrecognized platform 'Plan 9'; using machine GUID fallback for os_serial"]


class TestTheCudaToolkit:
    ANSWER = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.4, V12.4.99\n"

    @pytest.fixture(autouse=True)
    def _with_a_gpu(self, monkeypatch, programs):
        monkeypatch.setattr(sysinfo, "_numba_sees_cuda", lambda: True)

    def _version(self):
        info = {}
        sysinfo._collect_cuda_version(info)
        return info.get("cuda_version")

    def test_it_is_asked_once(self, programs):
        """Starting the compiler takes seconds, and its version does not change while a process runs."""
        programs.install("nvcc", self.ANSWER)
        assert [self._version(), self._version()] == ["12.4.99", "12.4.99"]
        assert programs.started == [["nvcc", "--version"]]

    @pytest.mark.parametrize(
        "trouble",
        [{"exit_code": 1}, {"prints": "no version here"}, {"error": subprocess.TimeoutExpired("nvcc", 10)}],
        ids=["fails", "odd answer", "hangs"],
    )
    def test_a_failure_is_not_remembered(self, programs, trouble):
        programs.install("nvcc", **trouble)
        assert self._version() is None
        programs.install("nvcc", self.ANSWER)
        assert self._version() == "12.4.99"

    def test_without_a_gpu_nobody_is_asked(self, programs, monkeypatch):
        monkeypatch.setattr(sysinfo, "_numba_sees_cuda", lambda: False)
        programs.install("nvcc", self.ANSWER)
        assert self._version() is None
        assert programs.started == []
