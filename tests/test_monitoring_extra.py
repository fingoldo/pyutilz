import threading
import time

import pytest
from unittest.mock import patch, MagicMock

# ── job_completed (lines 39-72) ──


class TestJobCompleted:
    @patch("pyutilz.system.monitoring.requests")
    def test_healthchecks_with_api_key(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="test-job", status=0, data="ok", provider="healthchecks.io", api_key="mykey")
        mock_req.post.assert_called_once()
        url = mock_req.post.call_args[0][0]
        assert "mykey" in url
        assert "test-job" in url

    @patch("pyutilz.system.monitoring.requests")
    def test_healthchecks_without_api_key(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="abc123", status=0, provider="healthchecks.io")
        url = mock_req.post.call_args[0][0]
        assert "hc-ping.com/abc123/0" in url

    @patch("pyutilz.system.monitoring.requests")
    def test_cronitor_complete(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="cron-job", status=0, data="msg", provider="cronitor.io", api_key="ck")
        call_kwargs = mock_req.post.call_args
        assert "cronitor.link" in call_kwargs[0][0]

    @patch("pyutilz.system.monitoring.requests")
    def test_cronitor_nonzero_status(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="j", status=1, provider="cronitor.io", api_key="k")
        params = mock_req.post.call_args[1].get("params") or mock_req.post.call_args.kwargs.get("params")
        assert (params["state"], params["status_code"]) == ("fail", 1)

    @patch("pyutilz.system.monitoring.requests")
    def test_warning_on_bad_status(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=500, text="server error")
        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            job_completed(job_id="j", status=0, provider="healthchecks.io")
            mock_logger.warning.assert_called_once()

    @patch("pyutilz.system.monitoring.requests")
    def test_no_warning_on_403(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=403)
        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            job_completed(job_id="j", status=0, provider="healthchecks.io")
            mock_logger.warning.assert_not_called()

    @patch("pyutilz.system.monitoring.requests")
    def test_request_exception(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.side_effect = ConnectionError("timeout")
        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            job_completed(job_id="j", status=0, provider="healthchecks.io")
            mock_logger.warning.assert_called_once()

    def test_unknown_provider_no_endpoint(self):
        from pyutilz.system.monitoring import job_completed
        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            job_completed(job_id="j", status=0, provider="unknown.io")
            mock_logger.info.assert_called_once()

    @patch("pyutilz.system.monitoring.requests")
    def test_healthchecks_data_stringified(self, mock_req):
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="j", status=0, data=12345, provider="healthchecks.io")
        call_kwargs = mock_req.post.call_args
        assert call_kwargs[1]["data"] == "12345" or call_kwargs.kwargs.get("data") == "12345"

    @patch("pyutilz.system.monitoring.requests")
    def test_heartbeat_post_has_a_timeout(self, mock_req):
        """Bug: requests.post had no timeout=, so a dead endpoint could hang the caller
        forever. Must use the module's own API_TIMEOUT_SEC constant (already applied
        elsewhere in this file, e.g. timeout_wrapper's default), not a new magic number."""
        from pyutilz.system.monitoring import API_TIMEOUT_SEC, job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="j", status=0, provider="healthchecks.io")
        assert mock_req.post.call_args.kwargs.get("timeout") == API_TIMEOUT_SEC

    @patch("pyutilz.system.monitoring.requests")
    def test_blocking_true_default_returns_only_after_post_completes(self, mock_req):
        """Default (blocking=True) preserves the historical synchronous contract:
        requests.post must already have been called by the time job_completed returns."""
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        job_completed(job_id="j", status=0, provider="healthchecks.io")
        mock_req.post.assert_called_once()

    @patch("pyutilz.system.monitoring.requests")
    def test_blocking_false_submits_to_shared_executor_instead_of_inline_call(self, mock_req):
        """blocking=False must NOT call requests.post on the calling thread; it hands the
        send off to the module's shared _TIMEOUT_EXECUTOR (submit() is patched here so the
        test doesn't depend on background-thread scheduling to observe the dispatch)."""
        from pyutilz.system.monitoring import job_completed
        mock_req.post.return_value = MagicMock(status_code=200)
        with patch("pyutilz.system.monitoring._TIMEOUT_EXECUTOR.submit") as mock_submit:
            job_completed(job_id="j", status=0, provider="healthchecks.io", blocking=False)
            mock_submit.assert_called_once()
            mock_req.post.assert_not_called()
            # The submitted callable is the real send -- invoking it here proves it does
            # the actual POST (this is what the executor's worker thread would run).
            mock_submit.call_args[0][0]()
            mock_req.post.assert_called_once()

    @patch("pyutilz.system.monitoring.requests")
    def test_blocking_false_errors_are_still_logged(self, mock_req):
        """A background-thread failure must still be logged, same as the blocking path."""
        from pyutilz.system.monitoring import job_completed
        mock_req.post.side_effect = ConnectionError("timeout")
        with patch("pyutilz.system.monitoring.logger") as mock_logger, patch("pyutilz.system.monitoring._TIMEOUT_EXECUTOR.submit") as mock_submit:
            job_completed(job_id="j", status=0, provider="healthchecks.io", blocking=False)
            mock_submit.call_args[0][0]()  # run the submitted send inline to observe its error handling
            mock_logger.warning.assert_called_once()


# ── monitored decorator (lines 85-115) ──

class TestMonitored:
    @patch("pyutilz.system.monitoring.job_completed")
    def test_basic_decoration(self, mock_jc):
        from pyutilz.system.monitoring import monitored

        @monitored(job_id="test")
        def my_func():
            return {"key": "value"}

        result = my_func()
        assert result["key"] == "value"
        assert "duration" in result
        mock_jc.assert_called_once()

    @patch("pyutilz.system.monitoring.job_completed")
    def test_none_return_gets_duration(self, mock_jc):
        from pyutilz.system.monitoring import monitored

        @monitored(job_id="t")
        def my_func():
            return None

        result = my_func()
        assert isinstance(result, dict)
        assert "duration" in result

    @patch("pyutilz.system.monitoring.job_completed")
    def test_should_have_data_early_return(self, mock_jc):
        from pyutilz.system.monitoring import monitored

        @monitored(job_id="t", should_have_data=True)
        def my_func():
            return None

        result = my_func()
        assert result is None
        mock_jc.assert_not_called()

    @patch("pyutilz.system.monitoring.job_completed")
    def test_no_duration_field(self, mock_jc):
        from pyutilz.system.monitoring import monitored

        @monitored(job_id="t", duration_field=None)
        def my_func():
            return {"x": 1}

        result = my_func()
        assert "duration" not in result

    @patch("pyutilz.system.monitoring.job_completed")
    def test_fallback_job_id_from_funcname(self, mock_jc):
        from pyutilz.system.monitoring import monitored

        @monitored()
        def special_task():
            return {}

        special_task()
        call_kwargs = mock_jc.call_args
        assert call_kwargs.kwargs.get("job_id") == "special_task" or call_kwargs[1].get("job_id") == "special_task"


# ── timeout_wrapper exception path (lines 141-143) ──

class TestTimeoutWrapperExceptions:
    def test_exception_returns_none(self):
        from pyutilz.system.monitoring import timeout_wrapper

        @timeout_wrapper(timeout=5)
        def failing():
            raise ValueError("boom")

        result = failing()
        assert result is None

    def test_exception_logs_the_real_traceback_not_none(self, caplog):
        """Regression (2026-07-21 audit round 2, HIGH): logger.exception() implicitly reads
        sys.exc_info() from the CURRENT (main/wrapper) thread, but the exception was caught on
        the CHILD thread (_run) -- by the time control reached the log call, the main thread was
        never inside an except clause, so the logged traceback was bogus ("NoneType: None")
        regardless of which real exception occurred. Fixed via exc_info=<the actual exception>."""
        import logging

        from pyutilz.system.monitoring import timeout_wrapper

        @timeout_wrapper(timeout=5)
        def failing():
            raise ValueError("a very specific failure reason")

        with caplog.at_level(logging.ERROR, logger="pyutilz.system.monitoring"):
            result = failing()

        assert result is None
        error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert error_records, "expected an ERROR log for the failed call"
        assert error_records[0].exc_info is not None, "exc_info must be the real exception, not None"
        assert error_records[0].exc_info[0] is ValueError
        assert "a very specific failure reason" in str(error_records[0].exc_info[1])

    def test_report_duration_logs(self):
        from pyutilz.system.monitoring import timeout_wrapper

        @timeout_wrapper(timeout=5, report_actual_duration=True)
        def quick():
            return 42

        with patch("pyutilz.system.monitoring.logger"):
            result = quick()
            assert result == 42

    @pytest.mark.slow  # >3s measured (pytest --durations, 2026-09-02)
    def test_genuine_timeouts_do_not_starve_unrelated_calls(self):
        """Regression sensor: timeout_wrapper must not share a bounded worker pool across calls.

        Pre-fix, every genuinely-timed-out call permanently consumed one slot of the shared
        ``_TIMEOUT_EXECUTOR`` (max_workers=10) -- a Python thread can't be killed, so the worker
        stayed occupied for its full (here: never-ending) run. After more genuine timeouts than
        the pool had workers, an UNRELATED fast call would queue behind the leaked workers and
        spuriously time out itself, returning None instead of its real result -- this is exactly
        what caused the intermittent CI failures in test_timeout_wrapper_parametrized and
        test_report_duration_logs (2026-07-09).
        """
        from pyutilz.system.monitoring import timeout_wrapper

        @timeout_wrapper(timeout=0.2)
        def hangs():
            threading.Event().wait(30)  # a hung call: blocks until the daemon thread dies with the process
            return "should not reach here"

        @timeout_wrapper(timeout=5)
        def quick():
            return 42

        # Saturate more than the old shared pool's capacity (max_workers=10) with genuine timeouts.
        for _ in range(15):
            assert hangs() is None

        # An unrelated fast call must still return its real result promptly, not None.
        elapsed = []
        for _ in range(3):
            start = time.perf_counter()
            result = quick()
            elapsed.append(time.perf_counter() - start)
            assert result == 42, f"quick() should return 42 despite 15 outstanding leaked timeout threads, got {result!r}"
        assert min(elapsed) < 1.0, f"quick() should complete almost immediately, best of 3 took {min(elapsed):.2f}s"


# ── log_duration decorator (lines 157-183) ──

class TestLogDuration:
    def test_fast_function_no_log(self):
        from pyutilz.system.monitoring import log_duration

        @log_duration(threshold=10.0)
        def fast():
            return "ok"

        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            result = fast()
            assert result == "ok"
            mock_logger.info.assert_not_called()

    def test_slow_function_logs(self):
        from pyutilz.system.monitoring import log_duration

        @log_duration(threshold=0.0)
        def any_func(x, y=2):
            return x + y

        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            result = any_func(1, y=3)
            assert result == 4
            mock_logger.info.assert_called_once()
            # Lazy %-format: assert against the expanded message via str(call_args).
            rendered = " ".join(str(a) for a in mock_logger.info.call_args[0])
            assert "any_func" in rendered

    def test_truncation_of_large_args(self):
        from pyutilz.system.monitoring import log_duration

        @log_duration(threshold=0.0, max_arg_size=20)
        def func(data):
            return len(data)

        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            result = func("x" * 1000)
            assert result == 1000
            rendered = " ".join(str(a) for a in mock_logger.info.call_args[0])
            assert "truncated" in rendered

    def test_custom_logger_name(self):
        from pyutilz.system.monitoring import log_duration

        @log_duration(threshold=0.0, logger_name="custom.logger")
        def func():
            return 1

        with patch("logging.getLogger") as mock_get:
            mock_lgr = MagicMock()
            mock_get.return_value = mock_lgr
            func()

        # logger_name routes the message to THAT logger, not to the module-level one.
        mock_get.assert_called_once_with("custom.logger")
        mock_lgr.info.assert_called_once()

    def test_kwargs_formatting(self):
        from pyutilz.system.monitoring import log_duration

        @log_duration(threshold=0.0)
        def func(a=1, b=2):
            return a + b

        with patch("pyutilz.system.monitoring.logger") as mock_logger:
            func(a=10, b=20)
            rendered = " ".join(str(a) for a in mock_logger.info.call_args[0])
            assert "a=" in rendered
            assert "b=" in rendered
