"""The probes that ask a program of the operating system: how it is found, how its answer is read, and what they return when there is none."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys

import pytest

from pyutilz.system.system import _common, probing
from tests.probe_support import FakePrograms, cuda_numbers

# In which encoding a program for the console writes on this machine.
CONSOLE = "oem" if platform.system() == "Windows" else "utf-8"


@pytest.fixture
def programs(monkeypatch):
    return FakePrograms(monkeypatch)


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


class TestTheProgram:
    def test_one_on_path_has_an_absolute_path(self):
        resolved = _common._resolve_binary(os.path.basename(sys.executable))
        assert os.path.isabs(resolved)
        assert os.path.exists(resolved)

    def test_a_missing_one_is_a_file_that_is_not_there(self):
        """The probes were written against FileNotFoundError, which subprocess raises for it."""
        with pytest.raises(FileNotFoundError, match="'nosuch_binary_zz' not found on PATH"):
            _common._resolve_binary("nosuch_binary_zz")


class TestItsText:
    """A byte without a meaning is replaced, so that it does not take the rest of the answer with it."""

    def test_it_is_read_in_the_encoding_of_the_console(self):
        raw = "héllo".encode()
        assert _common._decode_child_output(raw) == raw.decode(CONSOLE, errors="replace")

    def test_plain_ascii_stays_what_it_is(self):
        assert _common._decode_child_output(b"nvidia-smi 535.0") == "nvidia-smi 535.0"

    def test_an_invalid_byte_is_replaced_not_raised(self):
        assert _common._decode_child_output(b"ok\xff\xfe").startswith("ok")


class TestLscpu:
    def test_numbers_are_numbers_and_lists_stay_lists(self, programs):
        """`CPU(s) 0,128` read as a number was 128."""
        programs.install(
            "lscpu",
            "CPU(s): 256\nOn-line CPU(s) list: 0,128\nCPU MHz: 2200.000\nBogoMIPS: 4399.99\nModel name: AMD EPYC 7742\nVulnerability Meltdown: Not affected\n",
        )
        assert probing.get_lscpu_info() == {
            "CPU(s)": 256,
            "On-line CPU(s) list": "0,128",
            "CPU MHz": 2200,
            "BogoMIPS": 4399.99,
            "Model name": "AMD EPYC 7742",
        }

    def test_the_number_of_sockets_is_asked_once(self, programs):
        programs.install("lscpu", "Socket(s):     2\n")
        assert [probing.get_nix_cpu_sockets_number(), probing.get_nix_cpu_sockets_number()] == [2, 2]
        assert programs.started == [["lscpu"]]

    @pytest.mark.parametrize(
        "trouble",
        [{"exit_code": 1}, {"prints": "Architecture: x86_64\n"}, {"prints": "Socket(s): many\n"}, {"error": subprocess.TimeoutExpired("lscpu", 10)}],
        ids=["fails", "names none", "names no number", "hangs"],
    )
    def test_a_failure_counts_as_one_socket_with_a_warning_and_is_not_remembered(self, programs, caplog, trouble):
        programs.install("lscpu", **trouble)
        assert probing.get_nix_cpu_sockets_number() == 1
        (message,) = _warnings(caplog)
        assert message.startswith("The number of CPU sockets is not known, so it counts as 1: ")
        programs.install("lscpu", "Socket(s): 4\n")
        assert probing.get_nix_cpu_sockets_number() == 4


class TestDmidecode:
    @pytest.fixture(autouse=True)
    def _with_sudo(self, programs):
        programs.install("sudo")

    @staticmethod
    def _section(programs, text):
        programs.install("dmidecode", f"Handle 0x0, DMI type 0, 24 bytes\n{text}")
        (entry,) = probing.parse_dmidecode_info()
        return entry["item"]

    @pytest.mark.parametrize("part_number", ["00123", "1E5", "123_456", "nan", "inf", "12345678901234567890"])
    def test_a_name_that_looks_like_a_number_stays_text(self, programs, part_number):
        item = self._section(programs, f"Memory Device\n\tPart Number: {part_number}\n")
        assert item == {"ItemType": "Memory Device", "Part Number": part_number}

    def test_quantities_are_numbers(self, programs):
        item = self._section(programs, "Processor Information\n\tCore Count: 8\n\tRank: 2\n\tMaximum Voltage: 1.35\n\tMax Speed: 3600\n\tMinimum Value: -5\n")
        assert item == {"ItemType": "Processor Information", "Core Count": 8, "Rank": 2, "Maximum Voltage": 1.35, "Max Speed": 3600, "Minimum Value": -5}

    def test_a_list_right_after_another_one_does_not_replace_it(self, programs):
        item = self._section(programs, "Cache Information\n\tSupported SRAM Types:\n\t\tSynchronous\n\tInstalled Features:\n\t\tError Correction\n")
        assert item == {"ItemType": "Cache Information", "Supported SRAM Types": ("Synchronous",), "Installed Features": ("Error Correction",)}

    def test_a_refusal_is_no_empty_table(self, programs, caplog):
        programs.install("dmidecode", exit_code=1, complains="sudo: a password is required\n")
        assert probing.parse_dmidecode_info() is None
        assert _warnings(caplog) == ["dmidecode could not be run (exit code 1), so there is no hardware table: sudo: a password is required"]

    def test_nobody_is_asked_for_a_password(self, programs):
        """register_scraper asks while it holds a lock, so one question would stop every heartbeat."""
        programs.install("dmidecode")
        assert probing.parse_dmidecode_info() == []
        assert programs.started == [["sudo", "-n", "dmidecode"]]
        assert programs.timeouts == [10.0]


class TestThePowerPlan:
    GUID = "381b4222-f694-41f0-9685-ff5bb260df2e"

    @pytest.mark.parametrize(
        "label, name",
        [
            ("Power Scheme GUID", "Balanced"),
            ("GUID схемы питания", "Сбалансированная"),
            ("GUID des Energieschemas", "Höchstleistung"),
            ("Power Scheme GUID", "Office (quiet)"),
        ],
    )
    def test_windows_answers_in_its_own_language(self, programs, label, name):
        raw = f"{label}: {self.GUID}  ({name})\r\n".encode(CONSOLE, errors="replace")
        programs.install("powercfg", raw)
        assert probing.get_windows_power_plan_cmd() == {"plan_guid": self.GUID, "plan_name": name.encode(CONSOLE, errors="replace").decode(CONSOLE)}

    def test_it_is_a_dict_on_linux_too(self, monkeypatch):
        """Windows and macOS gave a dict, Linux a list, so ``plan.get(...)`` worked on two of the three."""
        monkeypatch.setattr(probing.platform, "system", lambda: "Linux")
        monkeypatch.setattr(probing, "get_linux_power_plan", lambda: ["ondemand", "performance"])
        assert probing.get_power_plan() == {"governors": ["ondemand", "performance"]}

    @pytest.mark.parametrize("nothing", [None, []])
    def test_a_virtual_machine_without_governors_has_none(self, monkeypatch, nothing):
        monkeypatch.setattr(probing.platform, "system", lambda: "Linux")
        monkeypatch.setattr(probing, "get_linux_power_plan", lambda: nothing)
        assert probing.get_power_plan() is None


def test_nobody_knows_about_large_pages_on_a_mac(monkeypatch, programs):
    """Every Mac prints "Pages free", which was taken for a yes."""
    monkeypatch.setattr(probing.platform, "system", lambda: "Darwin")
    programs.install("vm_stat", "Pages free: 10.\nPages active: 20.\n")
    assert probing.check_large_pages_support() is None


# The answer of a driver of 2025 for one GPU, shortened.
NVIDIA_XML = """<?xml version="1.0" ?>
<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v12.dtd">
<nvidia_smi_log>
    <timestamp>Thu Dec 24 06:00:00 2026</timestamp>
    <driver_version>570.10</driver_version>
    <cuda_version>12.10</cuda_version>
    <attached_gpus>1</attached_gpus>
    <gpu id="00000000:01:00.0">
        <product_name>4090</product_name>
        <serial>00123</serial>
        <uuid>GPU-aaaa</uuid>
        <vbios_version>86.0</vbios_version>
        <board_id>0x100</board_id>
        <gpu_part_number>900</gpu_part_number>
        <platformInfo><module_id>1</module_id></platformInfo>
        <fan_speed>45 %</fan_speed>
        <fb_memory_usage><total>4096 MiB</total><reserved>100 MiB</reserved><used>1024 MiB</used><free>2972 MiB</free></fb_memory_usage>
        <utilization><gpu_util>35 %</gpu_util></utilization>
        <temperature><gpu_temp>45 C</gpu_temp><gpu_temp_tlimit>40 C</gpu_temp_tlimit><gpu_temp_max_threshold>102 C</gpu_temp_max_threshold></temperature>
        <gpu_power_readings>
            <power_state>P0</power_state>
            <average_power_draw>N/A</average_power_draw>
            <instant_power_draw>98.7 W</instant_power_draw>
            <current_power_limit>75.00 W</current_power_limit>
        </gpu_power_readings>
        <clocks><sm_clock>1500 MHz</sm_clock></clocks>
        <max_clocks><sm_clock>2100 MHz</sm_clock></max_clocks>
        <accounting_buffer_size>4000</accounting_buffer_size>
    </gpu>
</nvidia_smi_log>
"""


class TestNvidiaSmi:
    @pytest.fixture(autouse=True)
    def _reads_xml(self):
        pytest.importorskip("xmltodict")

    def test_versions_and_numbers_that_name_something_stay_text(self, programs):
        """The driver 570.10 is not 570.1, and a serial number keeps its zeros."""
        programs.install("nvidia-smi", NVIDIA_XML)
        answer = probing.get_nvidia_smi_info(include_ids=True)
        assert (answer["driver_version"], answer["cuda_version"]) == ("570.10", "12.10")
        (gpu,) = answer["gpu"]
        assert {key: gpu[key] for key in ("product_name", "serial", "uuid", "vbios_version", "board_id", "gpu_part_number")} == {
            "product_name": "4090",
            "serial": "00123",
            "uuid": "GPU-aaaa",
            "vbios_version": "86.0",
            "board_id": "0x100",
            "gpu_part_number": "900",
        }
        assert gpu["accounting_buffer_size"] == 4000.0
        assert "average_power_draw" not in gpu["gpu_power_readings"], "what the GPU does not report is left out"

    def test_the_ids_are_returned_on_request_only(self, programs):
        programs.install("nvidia-smi", NVIDIA_XML)
        (gpu,) = probing.get_nvidia_smi_info()["gpu"]
        assert not {"@id", "serial", "uuid", "board_id"} & set(gpu)

    def test_without_the_stats_nothing_is_left_that_changes_by_itself(self, programs):
        programs.install("nvidia-smi", NVIDIA_XML)
        (gpu,) = probing.get_nvidia_smi_info(include_stats=False)["gpu"]
        assert not {"utilization", "clocks", "fan_speed"} & set(gpu)
        assert gpu["fb_memory_usage"] == {"total": "4096 MiB"}
        assert gpu["temperature"] == {"gpu_temp_max_threshold": "102 C"}
        assert gpu["gpu_power_readings"] == {"current_power_limit": "75.00 W"}
        assert gpu["max_clocks"] == {"sm_clock": "2100 MHz"}

    @pytest.mark.parametrize(
        "answer, warning",
        [
            ({"prints": "not xml at all"}, "nvidia-smi printed something that is no XML (ExpatError: "),
            ({"prints": ""}, "nvidia-smi printed something that is no XML (ExpatError: "),
            ({"prints": "<other/>"}, "nvidia-smi printed an XML document without the element nvidia_smi_log: "),
            ({"prints": "<nvidia_smi_log/>"}, "nvidia-smi printed an XML document without the element nvidia_smi_log: "),
            ({"exit_code": 9, "prints": "NVIDIA-SMI has failed"}, "Error running nvidia-smi: NVIDIA-SMI has failed"),
            ({"error": subprocess.TimeoutExpired("nvidia-smi", 10)}, "nvidia-smi did not respond within 10s"),
        ],
        ids=["no XML", "nothing", "another document", "an empty log", "an exit code", "no answer"],
    )
    def test_an_answer_that_is_none_costs_nothing_but_itself(self, programs, caplog, answer, warning):
        programs.install("nvidia-smi", **answer)
        assert probing.get_nvidia_smi_info() is None
        (message,) = _warnings(caplog)
        assert message.startswith(warning)


class TestTheCudaDetails:
    """The answers are found again by the number that CUDA gives a GPU. nvidia-smi has another order, and the module id is the place on a board."""

    @pytest.fixture(autouse=True)
    def _each_gpu_names_itself(self, monkeypatch):
        monkeypatch.setattr(probing, "get_gpu_cuda_capabilities", lambda number, **kwargs: {"asked for": number})

    def test_a_gpu_is_found_by_its_uuid(self, monkeypatch):
        cuda_numbers(monkeypatch, {"GPU-a": 1, "GPU-b": 0})
        answer = {"gpu": [{"uuid": "GPU-a", "gpu_module_id": 7}, {"uuid": "GPU-b"}]}
        assert probing.get_cuda_gpu_details(answer) == {1: {"asked for": 1}, 0: {"asked for": 0}}

    def test_one_that_cuda_does_not_see_is_left_out(self, monkeypatch):
        cuda_numbers(monkeypatch, {"GPU-b": 0})
        assert probing.get_cuda_gpu_details({"gpu": [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}]}) == {0: {"asked for": 0}}

    @pytest.mark.parametrize("gpus", [[{"gpu_module_id": 1}], [{"gpu_module_id": "1.0"}], [{}]], ids=["module 1", "as text", "no module"])
    def test_a_single_gpu_without_a_uuid_has_the_number_0(self, monkeypatch, gpus):
        cuda_numbers(monkeypatch, {"GPU-a": 0})
        assert probing.get_cuda_gpu_details({"gpu": gpus}) == {0: {"asked for": 0}}

    @pytest.mark.parametrize("nothing", [None, {}, {"gpu": []}])
    def test_without_a_gpu_there_are_none(self, monkeypatch, nothing):
        cuda_numbers(monkeypatch, None)
        assert probing.get_cuda_gpu_details(nothing) == {}


def test_a_share_of_the_memory_is_no_size(monkeypatch):
    """`memoryUtil` was divided by 1024 like the sizes in MiB."""

    class Gpu:
        id, memoryTotal, memoryUsed, memoryUtil, load = 0, 4096.0, 1024.0, 0.25, 0.5  # noqa: N815 -- GPUtil's attribute names

    assert probing._read_gpu_attrs(Gpu(), ["id", "memoryTotal", "memoryUsed", "memoryUtil", "load"]) == {
        "id": 0,
        "memoryTotal": 4.0,
        "memoryUsed": 1.0,
        "memoryUtil": 0.25,
        "load": 50.0,
    }
