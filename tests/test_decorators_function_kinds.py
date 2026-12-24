"""The retry, breaker, timeout and duration decorators with coroutine, generator and partial functions."""

from __future__ import annotations

import asyncio
import functools
import logging

import pytest

from pyutilz.system.monitoring import log_duration, timeout_wrapper
from pyutilz.system.resilience import CircuitBreaker, CircuitOpenError, ErrorCategory, classify_error, retry_with_backoff


def _failing(times: int):
    calls = []

    def call() -> str:
        calls.append(1)
        if len(calls) <= times:
            raise ConnectionError("down")
        return "up"

    return call, calls


def test_a_coroutine_is_awaited_and_retried():
    call, calls = _failing(2)

    @retry_with_backoff(initial_backoff=0.0, jitter=0.0)
    async def ask() -> str:
        return call()

    assert asyncio.run(ask()) == "up"
    assert len(calls) == 3


def test_the_breaker_counts_the_failures_of_a_coroutine():
    breaker = CircuitBreaker("x", failure_threshold=2)

    @breaker.protect
    async def ask() -> None:
        raise ConnectionError("down")

    for _ in range(2):
        with pytest.raises(ConnectionError):
            asyncio.run(ask())
    with pytest.raises(CircuitOpenError):
        asyncio.run(ask())


def test_a_coroutine_is_stopped_at_the_timeout():
    @timeout_wrapper(timeout=0.05)
    async def ask() -> str:
        await asyncio.Event().wait()  # never set: the call ends only by being stopped
        return "late"

    assert asyncio.run(ask()) is None


def test_the_duration_of_a_coroutine_is_that_of_its_work(caplog):
    caplog.set_level(logging.INFO)

    @log_duration(threshold=0.01)
    async def ask() -> int:
        await asyncio.sleep(0.05)  # wallclock-ok: a measured duration is the subject, only its lower bound is asserted
        return 1

    assert asyncio.run(ask()) == 1
    assert "ask() took" in caplog.text


@pytest.mark.parametrize("decorate", [retry_with_backoff(), CircuitBreaker("g").protect, timeout_wrapper(), log_duration()])
def test_a_generator_function_is_refused(decorate):
    def items():
        yield 1

    async def later():
        yield 1

    for func in (items, later):
        with pytest.raises(TypeError, match="generator"):
            decorate(func)


def test_a_partial_is_retried():
    call, calls = _failing(1)
    assert retry_with_backoff(initial_backoff=0.0, jitter=0.0)(functools.partial(call))() == "up"
    assert len(calls) == 2


def test_a_negative_number_of_retries_is_refused():
    with pytest.raises(ValueError, match="max_retries"):
        retry_with_backoff(max_retries=-1)


def test_thousands_of_attempts_end_with_the_error_of_the_caller(monkeypatch):
    pauses: list = []
    monkeypatch.setattr("time.sleep", pauses.append)
    call, _calls = _failing(10**9)
    with pytest.raises(ConnectionError):
        retry_with_backoff(max_retries=1500, max_backoff=5.0)(call)()
    assert max(pauses) <= 5.0


@pytest.mark.parametrize("message, category", [("bad connection string in config", ErrorCategory.VALIDATION), ("Connection refused", ErrorCategory.NETWORK)])
def test_only_a_lost_connection_is_a_network_error(message, category):
    assert classify_error(ValueError(message)) is category
