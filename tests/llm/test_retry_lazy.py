"""Behaviour of the lazily-built tenacity policy in ``pyutilz.llm._retry``."""

from __future__ import annotations

import pytest
from tenacity import stop_after_attempt, wait_fixed

from pyutilz.llm._retry import _LazyRetry, lazy_retry


def _policy(attempts: int) -> dict:
    return dict(stop=stop_after_attempt(attempts), wait=wait_fixed(0), reraise=True)


def test_policy_is_built_on_first_call_and_reused():
    built = []

    def factory() -> dict:
        built.append(1)
        return _policy(3)

    class Client:
        @lazy_retry(factory)
        def call(self, x: int) -> int:
            return x * 2

    assert built == []  # neither the class body nor decoration builds the policy
    client = Client()
    assert client.call(2) == 4
    assert client.call(3) == 6
    assert built == [1]


def test_retries_until_the_call_succeeds():
    attempts = []

    @lazy_retry(lambda: _policy(5))
    def flaky(x: int) -> str:
        attempts.append(x)
        if len(attempts) < 3:
            raise ValueError("transient")
        return "ok"

    assert flaky(1) == "ok"
    assert len(attempts) == 3


def test_gives_up_after_the_policy_attempt_cap():
    attempts = []

    @lazy_retry(lambda: _policy(2))
    def always_fails() -> None:
        attempts.append(1)
        raise ValueError("permanent")

    with pytest.raises(ValueError):
        always_fails()
    assert len(attempts) == 2


def test_class_access_returns_the_descriptor_and_instance_access_binds():
    class Client:
        @lazy_retry(lambda: _policy(1))
        def method(self) -> str:
            return "bound"

    assert isinstance(Client.__dict__["method"], _LazyRetry)
    assert Client.method is Client.__dict__["method"]
    assert Client().method() == "bound"


def test_retry_property_exposes_the_tenacity_retrying_object():
    class Client:
        @lazy_retry(lambda: _policy(7))
        def method(self) -> int:
            return 1

    assert Client().method.retry.stop.max_attempt_number == 7


@pytest.mark.parametrize(("left", "calls"), [(None, 4), (0.0, 1), (12.0, 3), (1000.0, 4)], ids=["no deadline", "none left", "for two pauses", "enough"])
def test_no_attempt_but_the_first_starts_after_the_deadline_of_the_caller(monkeypatch, left, calls):
    """A method that takes ``until`` has a caller with a time of its own. The pauses here are of five seconds."""
    from pyutilz.llm import _retry

    now = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr(_retry, "MAX_RETRY_ATTEMPTS", 4)
    attempts = []

    def sleep(seconds: float) -> None:
        now[0] += seconds

    @lazy_retry(lambda: {"stop": _retry._stop_policy, "wait": wait_fixed(5), "sleep": sleep, "reraise": True})
    def always_fails(*, until: float | None) -> None:
        attempts.append(now[0])
        raise ValueError("busy")

    with pytest.raises(ValueError, match="busy"):
        always_fails(until=None if left is None else now[0] + left)
    assert len(attempts) == calls


@pytest.mark.parametrize("cap, given_up", [(4, [False, False, False, True, True]), (0, [False] * 5)])
def test_a_changed_attempt_cap_holds_for_the_next_failure(monkeypatch, cap, given_up):
    from pyutilz.llm import _retry

    monkeypatch.setattr(_retry, "MAX_RETRY_ATTEMPTS", cap)
    attempts = _retry.ManualAttempts()
    answers = []
    for attempts.attempt_number in range(1, 6):
        answers.append(attempts.give_up_after(ValueError("server error"), 0.0))
    assert answers == given_up
