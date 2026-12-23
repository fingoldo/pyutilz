"""Numbers from the environment: a typo is reported and the default holds, wherever such a number is read."""

from __future__ import annotations

import importlib.util
import math
from types import ModuleType

import pytest

from pyutilz.core.env_number import env_int, env_number, finite_float

NAME = "PYUTILZ_TEST_NUMBER"


@pytest.mark.parametrize("value, number", [("12.5", 12.5), (" 7 ", 7.0), ("1e3", 1000.0), ("-2", -2.0), (3, 3.0), (0, 0.0)])
def test_a_number_is_read(value, number):
    assert finite_float(value) == number


@pytest.mark.parametrize("value", ["", "abc", "5m", "nan", "inf", "-Infinity", "1e999", None, True, [], 10**400], ids=lambda v: repr(v)[:12])
def test_what_is_no_finite_number_gives_none(value):
    assert finite_float(value) is None


@pytest.mark.parametrize("raw", ["", "   "])
def test_an_empty_variable_is_an_unset_one(monkeypatch, caplog, raw):
    monkeypatch.delenv(NAME, raising=False)
    assert (env_number(NAME, 2.5), env_int(NAME, 7)) == (2.5, 7)
    monkeypatch.setenv(NAME, raw)
    assert (env_number(NAME, 2.5), env_int(NAME, 7)) == (2.5, 7)
    assert caplog.records == []


@pytest.mark.parametrize("raw, number", [("0", 0.0), ("0.25", 0.25), (" 60 ", 60.0)])
def test_the_number_of_the_variable_is_used(monkeypatch, caplog, raw, number):
    monkeypatch.setenv(NAME, raw)
    assert env_number(NAME, 5.0) == number
    assert caplog.records == []


@pytest.mark.parametrize("raw", ["5m", "nan", "inf", "-1"])
def test_a_useless_number_is_reported_and_the_default_holds(monkeypatch, caplog, raw):
    monkeypatch.setenv(NAME, raw)
    assert (env_number(NAME, 5.0), env_int(NAME, 5)) == (5.0, 5)
    assert [record.levelname for record in caplog.records] == ["WARNING", "WARNING"]
    assert all(NAME in record.getMessage() and "falling back to 5" in record.getMessage() for record in caplog.records)


def test_the_smallest_sensible_number_can_be_moved(monkeypatch):
    monkeypatch.setenv(NAME, "0.05")
    assert env_number(NAME, 3.0, minimum=0.1) == 3.0
    monkeypatch.setenv(NAME, "-4")
    assert env_number(NAME, 3.0, minimum=-math.inf) == -4.0


@pytest.mark.parametrize("raw, number", [("3", 3), ("3.0", 3), ("1e2", 100), ("2.5", 9)])
def test_a_whole_number(monkeypatch, raw, number):
    monkeypatch.setenv(NAME, raw)
    value = env_int(NAME, 9)
    assert value == number
    assert type(value) is int


#: module, constant, variable, default: numbers that are read while the module is imported.
READ_AT_IMPORT = [
    ("pyutilz.llm._retry", "MAX_RETRY_ATTEMPTS", "PYUTILZ_LLM_MAX_RETRIES", 50),
    ("pyutilz.llm._retry", "BILLING_GRACE_SECONDS", "PYUTILZ_LLM_BILLING_GRACE_SECONDS", 300.0),
    ("pyutilz.llm._retry", "MAX_CALL_SECONDS", "PYUTILZ_LLM_MAX_CALL_SECONDS", 7200.0),
    ("pyutilz.llm._retry", "MAX_CONSECUTIVE_TIMEOUTS", "PYUTILZ_LLM_MAX_CONSECUTIVE_TIMEOUTS", 3),
    ("pyutilz.llm.config", "_SETTINGS_TTL_SECONDS", "PYUTILZ_LLM_SETTINGS_TTL_SECONDS", 60.0),
    ("pyutilz.llm.factory", "_PROVIDER_CACHE_MAX_SIZE", "PYUTILZ_LLM_PROVIDER_CACHE_MAX_SIZE", 128),
    ("pyutilz.llm.token_counter", "_ENCODING_CACHE_MAX_SIZE", "PYUTILZ_TOKEN_ENCODING_CACHE_MAX_SIZE", 256),
    ("pyutilz.llm.openrouter_provider", "_MODELS_CATALOGUE_TTL_SECONDS", "PYUTILZ_OR_CATALOGUE_TTL_SECONDS", 300.0),
]


def _executed_again(name: str) -> ModuleType:
    """The code of module ``name`` run once more, in an object of its own: the imported module stays as it is."""
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("raw", ["big", "nan", "inf"])
@pytest.mark.parametrize("module, constant, variable, default", READ_AT_IMPORT, ids=[row[2] for row in READ_AT_IMPORT])
def test_a_typo_neither_breaks_the_import_nor_switches_a_limit_off(monkeypatch, caplog, module, constant, variable, default, raw):
    monkeypatch.setenv(variable, raw)
    assert getattr(_executed_again(module), constant) == default
    assert f"{variable}='{raw}' is not a number" in caplog.text


@pytest.mark.parametrize("raw", ["soon", "nan"])
def test_the_kernel_sweep_does_not_wait_for_a_time_that_never_comes(monkeypatch, raw):
    from pyutilz.performance.kernel_tuning import benchmark
    from pyutilz.performance.kernel_tuning.cache import cache_base

    for variable in ("HW_BUSY", "BUDGET_SEC", "START_DELAY", "IDLE_MAX_WAIT"):
        monkeypatch.setenv(f"PYUTILZ_KERNEL_SWEEP_{variable}", raw)
    assert benchmark._busy_threshold(None) == benchmark.DEFAULT_HW_BUSY_THRESHOLD
    assert cache_base._sweep_budget_seconds() == cache_base._DEFAULT_SWEEP_BUDGET_SECONDS
    assert (cache_base._async_sweep_start_delay(), cache_base._async_sweep_idle_max_wait()) == (10.0, 120.0)
