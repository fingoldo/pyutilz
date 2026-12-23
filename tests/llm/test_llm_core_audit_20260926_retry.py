from __future__ import annotations
from types import SimpleNamespace
import pytest


class ReadTimeout(Exception):  # noqa: N818 -- named like httpx.ReadTimeout on purpose
    """Named like httpx's, which is how the stop policy recognises it."""


def _state(exc: BaseException, elapsed: float, attempt: int) -> SimpleNamespace:
    return SimpleNamespace(outcome=SimpleNamespace(exception=lambda: exc), seconds_since_start=elapsed, attempt_number=attempt)


class TestCallDeadline:
    def test_deadline_stops_retries(self, monkeypatch):
        from pyutilz.llm import _retry

        monkeypatch.setattr(_retry, "MAX_CALL_SECONDS", 100.0)
        assert _retry._stop_policy(_state(ValueError("x"), 99.0, 2)) is False
        assert _retry._stop_policy(_state(ValueError("x"), 100.0, 2)) is True

    def test_zero_disables_the_deadline(self, monkeypatch):
        from pyutilz.llm import _retry

        monkeypatch.setattr(_retry, "MAX_CALL_SECONDS", 0.0)
        assert _retry._stop_policy(_state(ValueError("x"), 10_000_000.0, 2)) is False

    def test_default_deadline_is_bounded_and_fits_two_long_attempts(self):
        from pyutilz.llm import _retry
        from pyutilz.llm._timeouts import DerivedTimeoutMixin

        assert _retry._DEFAULT_MAX_CALL_SECONDS >= 2 * DerivedTimeoutMixin._max_derived_timeout_s
        assert _retry._DEFAULT_MAX_CALL_SECONDS <= 4 * 3600

    def test_consecutive_read_timeouts_stop_and_other_errors_reset_the_streak(self, monkeypatch):
        from pyutilz.llm import _retry

        monkeypatch.setattr(_retry, "MAX_CONSECUTIVE_TIMEOUTS", 3)
        monkeypatch.setattr(_retry, "MAX_CALL_SECONDS", 0.0)
        state = _state(ReadTimeout(), 1.0, 1)
        results = []
        for attempt, exc in enumerate([ReadTimeout(), ReadTimeout(), ValueError("429"), ReadTimeout(), ReadTimeout(), ReadTimeout()], 1):
            state.outcome = SimpleNamespace(exception=lambda e=exc: e)
            state.attempt_number = attempt
            results.append(_retry._stop_policy(state))
        assert results == [False, False, False, False, False, True]

    def test_connect_timeout_is_not_a_read_timeout(self):
        from pyutilz.llm._retry import _is_read_timeout

        class ConnectTimeout(Exception):  # noqa: N818 -- named like httpx.ConnectTimeout on purpose
            pass

        assert _is_read_timeout(ReadTimeout()) is True
        assert _is_read_timeout(TimeoutError()) is True
        assert _is_read_timeout(ConnectTimeout()) is False
        assert _is_read_timeout(None) is False

    def test_a_tenacity_that_plans_the_pause_later_is_asked_for_it(self, monkeypatch):
        """Before 8.3 the state of a call did not tell the next pause, and the last attempt began one whole pause after the deadline."""
        from pyutilz.llm import _retry

        monkeypatch.setattr(_retry, "MAX_CALL_SECONDS", 10.0)
        state = _state(ValueError("x"), 9.0, 4)
        state.retry_object = SimpleNamespace(wait=lambda retry_state: 0.5 if retry_state.attempt_number == 4 else 60.0)
        assert _retry._stop_policy(state) is False
        state.attempt_number = 5
        assert _retry._stop_policy(state) is True

    def test_tenacity_starts_no_attempt_after_the_deadline(self, monkeypatch):
        """The pause counts: at 9 s of a 10 s call, an attempt that would start at 12 s is not waited for."""
        tenacity = pytest.importorskip("tenacity")
        from pyutilz.llm import _retry

        now = [100.0]
        monkeypatch.setattr("time.monotonic", lambda: now[0])
        monkeypatch.setattr(_retry, "MAX_CALL_SECONDS", 10.0)
        started = []

        @tenacity.retry(wait=tenacity.wait_fixed(3.0), stop=_retry._STOP, reraise=True, sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
        def flaky() -> None:
            started.append(now[0] - 100.0)
            raise ValueError("transient")

        with pytest.raises(ValueError, match="transient"):
            flaky()
        assert started == [0.0, 3.0, 6.0, 9.0]
        assert now[0] == 109.0
