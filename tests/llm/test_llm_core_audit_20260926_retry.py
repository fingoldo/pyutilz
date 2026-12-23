from __future__ import annotations
from types import SimpleNamespace
import pytest


class ReadTimeout(Exception):  # noqa: N818 -- named like httpx.ReadTimeout on purpose
    """Named like httpx's, which is how the stop policy recognises it."""


def _state(exc: BaseException, elapsed: float, attempt: int) -> SimpleNamespace:
    return SimpleNamespace(outcome=SimpleNamespace(exception=lambda: exc), seconds_since_start=elapsed, attempt_number=attempt)


def _refused(headers=None, details=None) -> Exception:
    error = Exception("429")
    error.response = SimpleNamespace(headers=headers or {})
    error.details = details
    return error


def _retry_info(delay) -> dict:
    return {"error": {"code": 429, "details": [{"@type": "type.googleapis.com/google.rpc.Help"}, {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]}}


class TestRequestedPause:
    @pytest.mark.parametrize(
        ("error", "seconds"),
        [
            (_refused({"retry-after": "7"}), 7.0),
            (_refused({"retry-after-ms": "1500"}), 1.5),
            (_refused(details=_retry_info("13s")), 13.0),
            (_refused(details=_retry_info("13.482s")), 13.482),
            (_refused({"retry-after": "7"}, _retry_info("13s")), 7.0),
            (_refused(details=_retry_info("soon")), None),
            (_refused(details=_retry_info(None)), None),
            (_refused(details=_retry_info("-5s")), None),
            (Exception("no reply at all"), None),
            (None, None),
        ],
        ids=["header", "milliseconds", "body", "fraction", "header before body", "words", "null", "negative", "no reply", "no error"],
    )
    def test_the_header_counts_and_else_the_body(self, error, seconds):
        from pyutilz.llm._retry import requested_pause

        assert requested_pause(error) == seconds

    @pytest.mark.parametrize(
        "details",
        [None, "busy", [], {}, {"error": "busy"}, {"error": ["busy"]}, {"error": {}}, {"error": {"details": "busy"}}, {"error": {"details": ["busy", None, {}]}}],
        ids=str,
    )
    def test_a_body_of_another_form_names_no_pause(self, details):
        from pyutilz.llm._retry import requested_pause

        assert requested_pause(_refused(details=details)) is None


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

    @pytest.mark.parametrize(
        ("cause", "waited_for_the_model"),
        [("ReadTimeout", True), (None, True), ("ConnectTimeout", False), ("PoolTimeout", False), ("WriteTimeout", False)],
    )
    def test_the_one_timeout_of_an_sdk_is_judged_by_its_cause(self, monkeypatch, cause, waited_for_the_model):
        """The SDK of Anthropic has a single class for all of them. An unreachable server ended a call after three attempts, as if the model were silent."""
        from pyutilz.llm import _retry

        class APITimeoutError(Exception):
            pass

        error = APITimeoutError("Request timed out.")
        error.__cause__ = None if cause is None else type(cause, (Exception,), {})()
        assert _retry._is_read_timeout(error) is waited_for_the_model
        monkeypatch.setattr(_retry, "MAX_CONSECUTIVE_TIMEOUTS", 2)
        state = _state(error, 1.0, 1)
        assert [_retry._stop_policy(state) for _ in range(3)] == [False, waited_for_the_model, waited_for_the_model]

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
