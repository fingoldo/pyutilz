"""``ensure_idle_devices`` on a made-up machine: which devices it looks at, when it takes them for idle, and how long it waits."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Callable, List, Optional

import pytest

from pyutilz.system.system import ensure_idle_devices, misc
from tests.probe_support import SleepingPassesTime, cuda_numbers

NAN = float("nan")


class _Machine:
    """A clock that only sleeping moves, a CPU with a load, and GPUs as GPUtil lists them: by the numbers of nvidia-smi."""

    def __init__(self) -> None:
        self.clock = SleepingPassesTime()
        self.cpu_load: Callable[[float], float] = lambda now: 1.0
        self.gpus: List[SimpleNamespace] = []
        self._cpu_asked_at: Optional[float] = None

    def cpu_percent(self, percpu: bool = False) -> float:
        """Like psutil: the load since the call before, and 0.0 when there was none or no time has passed since."""
        before, self._cpu_asked_at = self._cpu_asked_at, self.clock.now
        return self.cpu_load(self.clock.now) if before is not None and self.clock.now - before >= 0.1 else 0.0

    def gpu(self, number: int, load: float = 0.01, free_gb: float = 6.0) -> SimpleNamespace:
        """Add a GPU with 8 GB."""
        gpu = SimpleNamespace(id=number, uuid=f"GPU-{number}", load=load, memoryFree=free_gb * 1024, memoryTotal=8192.0)
        self.gpus.append(gpu)
        return gpu

    @property
    def waited(self) -> float:
        """The seconds that have passed, without the short measurement before the first look."""
        return round(self.clock.now - 1000.0 - misc._FIRST_CPU_INTERVAL_S, 6)


@pytest.fixture
def machine(monkeypatch):
    made_up = _Machine()
    monkeypatch.setattr(misc, "_time", made_up.clock)
    monkeypatch.setattr(misc.psutil, "cpu_percent", made_up.cpu_percent)
    monkeypatch.setattr(misc.psutil, "virtual_memory", lambda: SimpleNamespace(total=16 * 1024**3, available=8 * 1024**3))
    monkeypatch.setitem(sys.modules, "GPUtil", SimpleNamespace(getGPUs=lambda: list(made_up.gpus)))
    cuda_numbers(monkeypatch, None)
    return made_up


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


class TestTheStateOfThisMoment:
    """``max_wait_seconds=0``: the devices are looked at once, where they used to be busy in any case."""

    def test_idle_devices_are_idle(self, machine):
        machine.gpu(0)
        assert ensure_idle_devices(duration_seconds=0, max_wait_seconds=0) is True
        assert machine.waited == 0

    def test_a_busy_cpu_is_seen_at_the_first_look(self, machine):
        """The first reading of psutil is always 0.0, so it only starts the measurement."""
        machine.cpu_load = lambda now: 95.0
        assert ensure_idle_devices(duration_seconds=0, max_wait_seconds=0) is False
        assert machine.waited == 0

    def test_a_busy_gpu_is_seen(self, machine):
        machine.gpu(0, load=0.99)
        assert ensure_idle_devices(duration_seconds=0, max_wait_seconds=0) is False

    def test_an_idle_time_that_has_begun_is_watched_to_its_end(self, machine):
        assert ensure_idle_devices(duration_seconds=5, max_wait_seconds=0) is True
        assert machine.waited == pytest.approx(5, abs=1)


class TestTheWait:
    def test_it_ends_when_the_devices_have_been_idle_for_long_enough(self, machine):
        machine.cpu_load = lambda now: 95.0 if now < 1020 else 1.0
        assert ensure_idle_devices(duration_seconds=5, max_wait_seconds=60) is True
        assert machine.waited == pytest.approx(25, abs=2)

    def test_it_is_given_up_after_the_limit(self, machine, caplog):
        machine.cpu_load = lambda now: 95.0
        assert ensure_idle_devices(duration_seconds=5, max_wait_seconds=30) is False
        assert machine.waited == pytest.approx(30, abs=2)
        assert _warnings(caplog)[-1].startswith("ensure_idle_devices: devices still busy after 3")

    def test_a_long_one_is_announced_once_a_minute(self, machine, caplog):
        machine.cpu_load = lambda now: 95.0 if now < 1200 else 1.0
        assert ensure_idle_devices(duration_seconds=1) is True
        assert len(_warnings(caplog)) == 3


class TestTheGpusByNumber:
    @pytest.mark.parametrize(("gpu_ids", "idle"), [([0], False), (None, False), ([7], False), ([0, 7], False)])
    def test_one_that_does_not_exist_is_never_idle(self, machine, caplog, gpu_ids, idle):
        """Nothing was looked at, and nothing is always idle: the answer to [7] was True next to a busy GPU 0."""
        machine.gpu(0, load=0.99)
        assert ensure_idle_devices(duration_seconds=0, min_gpu_free_ram_gb=0, gpu_ids=gpu_ids, max_wait_seconds=0) is idle
        names_the_missing_one = any("there is no GPU 7 here" in text for text in _warnings(caplog))
        assert names_the_missing_one is (7 in (gpu_ids or []))

    def test_one_that_vanishes_while_we_wait_is_not_idle_either(self, machine):
        machine.gpu(0)

        def fall_off_the_bus(now):
            machine.gpus.clear()
            return 1.0

        machine.cpu_load = fall_off_the_bus
        assert ensure_idle_devices(duration_seconds=0, min_gpu_free_ram_gb=0, gpu_ids=[0], max_wait_seconds=0) is False

    @pytest.mark.parametrize(("gpu_ids", "idle"), [([0], True), ([1], False), ([0, 1], False)])
    def test_the_numbers_are_those_of_cuda(self, machine, monkeypatch, gpu_ids, idle):
        """nvidia-smi lists the busy GPU as 0, for CUDA it is 1. ``gpu_dispatch`` names them the way CUDA does."""
        cuda_numbers(monkeypatch, {"GPU-0": 1, "GPU-1": 0})
        machine.gpu(0, load=0.99)
        machine.gpu(1, load=0.01)
        assert ensure_idle_devices(duration_seconds=0, gpu_ids=gpu_ids, max_wait_seconds=0) is idle

    def test_one_that_is_hidden_from_cuda_does_not_exist_for_it(self, machine, monkeypatch):
        cuda_numbers(monkeypatch, {"GPU-1": 0})
        machine.gpu(0)
        machine.gpu(1)
        assert ensure_idle_devices(duration_seconds=0, gpu_ids=[0], max_wait_seconds=0) is True
        assert ensure_idle_devices(duration_seconds=0, gpu_ids=[1], max_wait_seconds=0) is False

    def test_the_free_ram_is_that_of_the_named_gpu(self, machine, monkeypatch):
        cuda_numbers(monkeypatch, {"GPU-0": 1, "GPU-1": 0})
        machine.gpu(0, free_gb=0.5)
        machine.gpu(1, free_gb=6.0)
        assert ensure_idle_devices(duration_seconds=0, min_gpu_free_ram_gb=4, gpu_ids=[0], max_wait_seconds=0) is True
        assert ensure_idle_devices(duration_seconds=0, min_gpu_free_ram_gb=4, gpu_ids=[1], max_wait_seconds=0) is False


class TestAGpuThatDoesNotReportItsLoad:
    """GPUtil gives NaN where nvidia-smi prints N/A, and NaN is not above any limit."""

    def test_it_is_said_that_the_limit_cannot_be_checked(self, machine, caplog):
        machine.gpu(0, load=NAN)
        assert ensure_idle_devices(duration_seconds=5, max_wait_seconds=0) is True
        assert _warnings(caplog) == ["GPU 0 does not report its load, so the limit for it cannot be checked"], "once, and not at every look"

    def test_without_a_limit_there_is_nothing_to_say(self, machine, caplog):
        machine.gpu(0, load=NAN, free_gb=NAN)
        assert ensure_idle_devices(duration_seconds=0, max_gpu_load_percent=100, min_gpu_free_ram_gb=0, max_wait_seconds=0) is True
        assert _warnings(caplog) == []

    def test_what_it_does_report_still_counts(self, machine):
        machine.gpu(0, load=NAN, free_gb=0.5)
        assert ensure_idle_devices(duration_seconds=0, min_gpu_free_ram_gb=1, max_wait_seconds=0) is False
