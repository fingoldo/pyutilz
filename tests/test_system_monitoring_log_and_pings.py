"""What ``log_duration`` writes about a slow call, and what a heartbeat tells the monitor."""

from __future__ import annotations

import functools
import logging

import pytest

from pyutilz.system import monitoring


def _slow_log(caplog, func, *args, max_arg_size=1000, **kwargs):
    caplog.set_level(logging.INFO)
    try:
        monitoring.log_duration(threshold=-1.0, max_arg_size=max_arg_size)(func)(*args, **kwargs)
    except TimeoutError:
        pass
    return caplog.text


def _login(user, password, url=""):
    return None


@pytest.mark.parametrize("args, kwargs", [(("bob", "hunter2"), {}), (("bob",), {"password": "hunter2"})])  # pragma: allowlist secret
def test_a_password_is_not_logged(caplog, args, kwargs):
    text = _slow_log(caplog, _login, *args, **kwargs)
    assert "bob" in text and "hunter2" not in text


def test_a_secret_inside_an_argument_is_not_logged(caplog):
    text = _slow_log(caplog, _login, "bob", "x", url="postgresql://bob:s3cretpw@host/db")
    assert "s3cretpw" not in text


@pytest.mark.parametrize("size", [0, 1, 2])
def test_a_tiny_limit_shows_next_to_nothing(caplog, size):
    text = _slow_log(caplog, _login, "a long customer record" * 5, "x", max_arg_size=size)
    assert "customer record" not in text


def test_a_slow_call_that_fails_is_logged(caplog):
    def fail():
        raise TimeoutError

    assert "raised TimeoutError" in _slow_log(caplog, fail)


def test_a_partial_keeps_its_result(caplog):
    caplog.set_level(logging.INFO)
    assert monitoring.log_duration(threshold=-1.0)(functools.partial(int, "7"))() == 7


def test_an_exit_inside_a_timed_call_is_reported(caplog):
    def leave():
        raise SystemExit(3)

    assert monitoring.timeout_wrapper(timeout=5)(leave)() is None
    assert "SystemExit" in caplog.text


def test_cronitor_is_told_of_a_failure():
    _endpoint, _data, params = monitoring._heartbeat_target("job", 2, None, "cronitor.io", "key")
    assert params == {"state": "fail", "status_code": 2}


def test_cronitor_without_a_key_has_no_address():
    assert monitoring._heartbeat_target("job", 0, None, "cronitor.io", None)[0] == ""


def test_a_success_drops_the_pending_failure_of_the_same_job():
    retrier = monitoring._HeartbeatRetrier()
    for job in ("a", "b"):
        item = monitoring._Pending((f"https://x/{job}/1", ""), f"https://x/{job}/1", None, None, "healthchecks.io", job)
        retrier._pending[item.key] = item
    retrier.forget_job("healthchecks.io", "a")
    assert [item.job_id for item in retrier._pending.values()] == ["b"]
