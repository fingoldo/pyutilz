"""Behaviour of ``pyutilz.system.hardware_monitor.UtilizationMonitor``: when it samples, what its averages are made of, and which GPUs it looks at."""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from pyutilz.system import hardware_monitor
from pyutilz.system.hardware_monitor import UtilizationMonitor
from tests.probe_support import cuda_numbers


def test_start_and_stop_toggle_the_sampling_thread():
    monitor = UtilizationMonitor(gpu_ids=[], sleep_interval_seconds=0.05)
    monitor.start()
    monitor.stop()
    avg = monitor.get_average_utilization()
    assert isinstance(avg, dict)
    assert avg["cpu_utilizaton_percent"] >= 0


def _gpu(number: int, **readings: Any) -> Dict[str, Any]:
    """What nvidia-smi says about a GPU that reports everything, with the blocks of ``readings`` in place of the usual ones."""
    usual = {
        "uuid": f"GPU-{number}",
        "fb_memory_usage": {"total": "8192 MiB", "free": f"{1024 * (number + 1)} MiB", "used": "512 MiB"},
        "clocks": {"sm_clock": "1500 MHz"},
        "utilization": {"gpu_util": f"{10 * (number + 1)} %"},
        "gpu_power_readings": {"power_draw": "75.50 W"},
        "temperature": {"gpu_temp": "60 C"},
    }
    return {block: fields for block, fields in {**usual, **readings}.items() if fields is not None}


@pytest.fixture
def lists(monkeypatch):
    """Let nvidia-smi list the given GPUs."""
    gpus: List[Dict[str, Any]] = []
    monkeypatch.setattr(hardware_monitor, "get_nvidia_smi_info", lambda include_ids, include_stats: {"gpu": list(gpus)} if gpus else None)
    cuda_numbers(monkeypatch, None)
    return gpus.extend


def _averages(**options: Any) -> Dict[str, Any]:
    """The averages over one sample."""
    monitor = UtilizationMonitor(**options)
    monitor._collect_sample()
    return monitor.get_average_utilization()


class TestTheReadingsOfAGpu:
    AVERAGES = {
        "gpu_ram_free_gb": 1.0,
        "gpu_ram_used_gb": 0.5,
        "gpu_clocks_mhz": 1500.0,
        "gpu_utilizaton_percent": 10.0,
        "gpu_power_draw_watt": 75.5,
        "gpu_temp_celsius": 60.0,
    }

    def test_every_one_arrives_in_its_average(self, lists):
        lists([_gpu(0)])
        averages = _averages()
        assert {name: averages[name] for name in self.AVERAGES} == self.AVERAGES

    @pytest.mark.parametrize(
        ("block", "average"),
        [
            ("clocks", "gpu_clocks_mhz"),
            ("utilization", "gpu_utilizaton_percent"),
            ("gpu_power_readings", "gpu_power_draw_watt"),
            ("temperature", "gpu_temp_celsius"),
        ],
    )
    @pytest.mark.parametrize(
        "absent",
        [None, "N/A", {}, {"sm_clock": "N/A", "gpu_util": "N/A", "power_draw": "N/A", "gpu_temp": "N/A"}],
        ids=["no block", "N/A", "empty", "no value"],
    )
    def test_what_is_not_reported_is_unknown_and_not_zero(self, lists, block, average, absent):
        """It was averaged in as 0, so a card without a power sensor "used 0.0 W"."""
        lists([_gpu(0, **{block: absent})])
        averages = _averages()
        assert averages[average] is None
        assert {name: averages[name] for name in self.AVERAGES if name != average} == {name: value for name, value in self.AVERAGES.items() if name != average}

    @pytest.mark.parametrize(
        "blocks",
        [
            {"gpu_power_readings": {"power_draw": "99.01 W"}},
            {"gpu_power_readings": {"average_power_draw": "99.01 W", "instant_power_draw": "12.00 W"}},
            {"gpu_power_readings": {"average_power_draw": "N/A", "instant_power_draw": "99.01 W"}},
            {"gpu_power_readings": None, "power_readings": {"power_draw": "99.01 W"}},
        ],
        ids=["the new block", "the average", "the moment", "the old block"],
    )
    def test_the_power_is_found_where_each_driver_puts_it(self, lists, blocks):
        lists([_gpu(0, **blocks)])
        assert _averages()["gpu_power_draw_watt"] == 99.01

    def test_only_the_gpus_that_report_a_value_have_a_part_in_its_mean(self, lists):
        lists([_gpu(0, temperature=None), _gpu(1, temperature={"gpu_temp": "80 C"})])
        averages = _averages()
        assert averages["gpu_temp_celsius"] == 80.0
        assert averages["gpu_utilizaton_percent"] == 15.0

    def test_without_nvidia_smi_nothing_is_known(self, lists):
        assert {_averages()[name] for name in self.AVERAGES} == {None}


class TestTheGpusByNumber:
    def test_the_numbers_are_those_of_cuda(self, lists, monkeypatch):
        """nvidia-smi lists by PCI address; the place in its list was taken for the number."""
        cuda_numbers(monkeypatch, {"GPU-0": 1, "GPU-1": 0})
        lists([_gpu(0), _gpu(1)])
        assert _averages(gpu_ids=[1])["gpu_utilizaton_percent"] == 10.0
        assert _averages(gpu_ids=[0])["gpu_utilizaton_percent"] == 20.0
        assert _averages(gpu_ids=[0, 1])["gpu_utilizaton_percent"] == 15.0
        assert _averages()["gpu_utilizaton_percent"] == 15.0

    def test_one_that_does_not_exist_is_named_once(self, lists, monkeypatch, caplog):
        cuda_numbers(monkeypatch, {"GPU-0": 0})
        lists([_gpu(0)])
        monitor = UtilizationMonitor(gpu_ids=[0, 3])
        monitor._collect_sample()
        monitor._collect_sample()
        assert monitor.get_average_utilization()["gpu_utilizaton_percent"] == 10.0
        warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert warnings == ["The monitor was asked for the GPUs [0, 3], but there is no such GPU as [3] here"]


class _Psutil:
    """The load of the CPU as psutil gives it: since the call before in the same thread, and 0.0 for the first one."""

    def __init__(self, load: float) -> None:
        self.load = load
        self._asked_before = threading.local()

    def cpu_percent(self, percpu: bool = False) -> float:
        before, self._asked_before.once = getattr(self._asked_before, "once", False), True
        return self.load if before else 0.0


class TestTheSamples:
    @pytest.fixture(autouse=True)
    def _no_gpus(self, lists):
        """nvidia-smi is not there."""

    def test_the_first_one_is_a_measurement(self, monkeypatch):
        """Every run has a new thread, whose first reading is always 0.0: a run with one sample reported 0 % on a machine under full load."""
        monkeypatch.setattr(hardware_monitor.psutil, "cpu_percent", _Psutil(80.0).cpu_percent)
        monitor = UtilizationMonitor(sleep_interval_seconds=60)
        monitor.start()
        monitor.stop()
        assert list(monitor.cpu_utilizaton) == [80.0]

    def test_a_start_after_a_stop_that_did_not_wait_goes_on_sampling(self, monkeypatch):
        """The thread before was still alive, so start() took the monitor for running, and that thread ended after its sample."""
        may_go_on = threading.Event()
        threads = []

        def slow_nvidia_smi(include_ids, include_stats):
            threads.append(threading.current_thread())
            may_go_on.wait(30)

        monkeypatch.setattr(hardware_monitor, "get_nvidia_smi_info", slow_nvidia_smi)
        monitor = UtilizationMonitor(sleep_interval_seconds=0.01)
        monitor.start()
        _wait_until(lambda: threads)
        monitor.stop(timeout=0.01)
        first = threads[0]
        assert first.is_alive()
        monitor.start()
        may_go_on.set()
        try:
            first.join(30)
            assert not first.is_alive(), "the first run was told to stop"
            samples = monitor.n_samples
            _wait_until(lambda: monitor.n_samples > samples + 2)
        finally:
            monitor.stop(timeout=30)
        assert not monitor.thread.is_alive()

    def test_a_second_start_is_no_second_thread(self):
        monitor = UtilizationMonitor(sleep_interval_seconds=0.01)
        monitor.start()
        try:
            running = monitor.thread
            monitor.start()
            assert monitor.thread is running
        finally:
            monitor.stop(timeout=30)

    def test_the_older_way_to_run_it_still_works(self):
        """``threading.Thread(target=monitor.query_utilization)`` passes no Event."""
        monitor = UtilizationMonitor(sleep_interval_seconds=60)
        monitor.stop_flag.set()
        monitor.query_utilization()
        assert monitor.n_samples == 1


def _wait_until(done, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, "it did not happen"
        time.sleep(0.005)  # wallclock-ok: polls a sampling thread, under a deadline


def test_a_reading_is_the_number_in_front_of_its_unit():
    gpu = {"block": {"a": "1024 MiB", "b": "-5 C", "c": "N/A", "d": "99.01 W", "e": None, "f": "W 5"}, "other": "N/A"}
    readings = {field: hardware_monitor._gpu_reading(gpu, (("missing", "x"), ("other", field), ("block", field))) for field in "abcdef"}
    assert readings == {"a": 1024.0, "b": -5.0, "c": None, "d": 99.01, "e": None, "f": None}


def test_the_frequency_is_optional(monkeypatch, lists):
    without_it = SimpleNamespace(cpu_percent=lambda percpu=False: 5.0, virtual_memory=hardware_monitor.psutil.virtual_memory)
    monkeypatch.setattr(hardware_monitor, "psutil", without_it)
    averages = _averages()
    assert averages["cpu_clocks_mhz"] is None
    assert "cpu_freq" in averages["unavailable_metrics"]
