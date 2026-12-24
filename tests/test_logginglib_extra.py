"""Extra tests for logginglib.py — covers uncovered lines."""

import logging
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

# ---------------------------------------------------------------------------
# init_logging — lines 54-90
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import init_logging


def test_init_logging_forced_filename(tmp_path):
    log_file = str(tmp_path / "test")
    result = init_logging(forced_filename=log_file + ".py", log_to_file=False)
    assert isinstance(result, logging.Logger)


def test_init_logging_custom_logger():
    custom = logging.getLogger("custom_test_logger")
    result = init_logging(custom_logger=custom, log_to_file=False)
    assert result is custom


def test_init_logging_with_file(tmp_path, monkeypatch):
    # Force caller_name to something predictable
    monkeypatch.chdir(tmp_path)
    result = init_logging(forced_filename="testlog.py", log_to_file=True)
    assert isinstance(result, logging.Logger)
    assert any(isinstance(h, logging.FileHandler) for h in logging.getLogger().handlers)


# ---------------------------------------------------------------------------
# initialize_function_log — lines 109-110, 120-121
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import initialize_function_log


def test_initialize_function_log():
    result = initialize_function_log()
    assert "module" in result
    assert "function" in result
    assert "results" in result
    assert "timing" in result["results"]


def test_initialize_function_log_explicit_only():
    result = initialize_function_log(explicit_only=True)
    assert "parameters" in result


# ---------------------------------------------------------------------------
# _init_clocks / _stop_clocks — lines 145, 152-153
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import _init_clocks, _stop_clocks


def test_init_and_stop_clocks():
    obj = {}
    _init_clocks(obj)
    assert "started_at" in obj
    duration = _stop_clocks(obj)
    assert duration >= 0
    assert "finished_at" in obj
    assert "duration" in obj


def test_stop_clocks_negative_duration():
    # line 145: duration < 0 -> clamp to 0
    from datetime import timedelta
    obj = {"started_at": datetime.now(timezone.utc) + timedelta(hours=1)}
    duration = _stop_clocks(obj)
    assert duration == 0


# ---------------------------------------------------------------------------
# _message — line 152-153
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import _message

# Need logger to be set for _message to work
import pyutilz.dev.logginglib as _logginglib_mod


def _rendered(mock_logger) -> str:
    """Render the lazy logging call (fmt % args) the way logging would."""
    args, _ = mock_logger.info.call_args
    fmt, *params = args
    return fmt % tuple(params)


def test_message_with_ellipsis():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    _message("Loading data")
    assert _rendered(mock_logger) == "Loading data..."


def test_message_with_punctuation():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    _message("Done!")
    assert _rendered(mock_logger) == "Done!"


def test_message_empty():
    # line 152: activity_name falsy
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    _message("")
    mock_logger.info.assert_not_called()


# ---------------------------------------------------------------------------
# finalize_function_log — lines 171, 176-177, 183
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import finalize_function_log


def test_finalize_function_log_no_db():
    results_log = {"results": {"timing": {"started_at": datetime.now(timezone.utc)}}}
    result = finalize_function_log(results_log)
    assert "duration" in result["results"]["timing"]


def test_finalize_function_log_with_activities():
    results_log = {"results": {"timing": {"started_at": datetime.now(timezone.utc)}, "activities": {"step1": {"started_at": datetime.now(timezone.utc)}}}}
    result = finalize_function_log(results_log)
    assert "finished_at" in result["results"]["activities"]["step1"]


def test_finalize_function_log_verbose(capsys):
    results_log = {"results": {"timing": {"started_at": datetime.now(timezone.utc)}}}
    finalize_function_log(results_log, verbose=True)
    captured = capsys.readouterr()
    assert "results" in captured.out or "timing" in captured.out


# ---------------------------------------------------------------------------
# log_result / log_results — lines 190, 197
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import log_result, log_results


def test_log_result():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    log_result(rl, "count", 42, verbose=True)
    assert rl["results"]["count"] == 42
    mock_logger.info.assert_called()


def test_log_results():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    log_results(rl, {"a": 1, "b": 2}, verbose=True)
    assert rl["results"]["a"] == 1


# ---------------------------------------------------------------------------
# log_activity — line 210
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import log_activity


def test_log_activity():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    log_activity(rl, "step1", verbose=True)
    assert "activities" in rl["results"]
    assert "step1" in rl["results"]["activities"]
    mock_logger.info.assert_called()


def test_log_activity_close_previous():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {"activities": {"step1": {"started_at": datetime.now(timezone.utc)}}}}
    duration = log_activity(rl, "step2", verbose=True)
    assert isinstance(duration, float)
    assert duration >= 0


# ---------------------------------------------------------------------------
# log_loaded_rows — lines 216-236
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import log_loaded_rows


def test_log_loaded_rows_en():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    with patch("pyutilz.dev.logginglib.suffixize", return_value="rows"):
        log_loaded_rows([1, 2, 3], "my_table", source_type="db_table", results_log=rl, lang="en", verbose=True)
    assert rl["results"]["loaded"]["db_table"]["my_table"]["rows"] == 3


def test_log_loaded_rows_ru():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    with patch("pyutilz.dev.logginglib.suffixize", return_value="rows"):
        log_loaded_rows([1], "my_file", source_type="file", results_log=rl, lang="ru", verbose=True)
    assert rl["results"]["loaded"]["file"]["my_file"]["rows"] == 1


def test_log_loaded_rows_picks_up_callers_module_level_reports_language():
    # Regression test: lang=None used to resolve via globals() inside pyutilz.dev.logginglib
    # itself (always "en" in practice, since this module never defines reports_language) rather
    # than the CALLER's module globals -- lookup_in_stack() walks the real call stack instead.
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    globals()["reports_language"] = "ru"
    try:
        with patch("pyutilz.dev.logginglib.suffixize", return_value="rows"):
            log_loaded_rows([1, 2], "my_table", source_type="db_table", results_log=rl, lang=None, verbose=True)
    finally:
        del globals()["reports_language"]
    logged_message = mock_logger.info.call_args[0][1] if mock_logger.info.call_args else ""
    assert "таблицы БД" in logged_message


def test_log_loaded_rows_defaults_to_en_with_no_reports_language_anywhere():
    mock_logger = MagicMock()
    _logginglib_mod.logger = mock_logger
    rl = {"results": {}}
    assert "reports_language" not in globals()
    with patch("pyutilz.dev.logginglib.suffixize", return_value="rows"):
        log_loaded_rows([1], "my_table", source_type="db_table", results_log=rl, lang=None, verbose=True)
    logged_message = mock_logger.info.call_args[0][1] if mock_logger.info.call_args else ""
    assert "DB table" in logged_message


# ---------------------------------------------------------------------------
# logged decorator — lines 251, 270-276
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import logged


def test_logged_decorator(known_address):
    captured = {}

    @logged()
    def my_func(x, y, results_log=None):
        captured["results_log"] = results_log
        return x + y

    result = my_func(1, 2)
    assert result == 3
    assert captured["results_log"]["node"] == {"ip": known_address}


def test_logged_decorator_with_special_vars(known_address):
    captured = {}

    @logged()
    def my_func(x, current_proxy=None, login=None, results_log=None):
        captured["results_log"] = results_log
        return x

    result = my_func(1, current_proxy="http://user:s3cr3t@proxy.host:8080", login="admin")
    assert result == 1

    session = captured["results_log"]["session"]
    # Regression test: special_vars used to be RELOCATED unredacted into results_log["session"]
    # -- same plaintext value, different dict key, zero confidentiality benefit, and that dict
    # is what finalize_function_log() persists/prints.
    assert "s3cr3t" not in session["current_proxy"]
    assert "user" not in session["current_proxy"]
    assert session["current_proxy"] == "http://***@proxy.host:8080"
    assert session["login"] == "ad***in"
    # And special_vars must never leak into ["parameters"] either (pre-existing contract).
    assert "current_proxy" not in captured["results_log"]["parameters"]
    assert "login" not in captured["results_log"]["parameters"]


def test_logged_decorator_explicit_only():
    captured = {}

    @logged(explicit_only=True, include_node_ip=False)
    def my_func(x, results_log=None):
        captured["results_log"] = results_log
        return x

    result = my_func(42)
    assert result == 42
    assert "node" not in captured["results_log"]


# ---------------------------------------------------------------------------
# RedisHandler — lines 301-314
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import RedisHandler


def test_redis_handler_init():
    rc = MagicMock()
    handler = RedisHandler(rc=rc, LOG_DEST="TestLog", LOG_SIZE=500)
    assert handler.LOG_DEST == "TestLog"
    assert handler.LOG_SIZE == 500


def test_redis_handler_emit():
    rc = MagicMock()
    handler = RedisHandler(rc=rc)
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = logging.LogRecord("test", logging.INFO, "", 0, "test msg", (), None)
    with patch("pyutilz.dev.logginglib.random", return_value=0.01):
        handler.emit(record)
    rc.lpush.assert_called_once()
    rc.ltrim.assert_called_once()


def test_redis_handler_emit_no_trim():
    rc = MagicMock()
    handler = RedisHandler(rc=rc)
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = logging.LogRecord("test", logging.INFO, "", 0, "test msg", (), None)
    with patch("pyutilz.dev.logginglib.random", return_value=0.5):
        handler.emit(record)
    rc.lpush.assert_called_once()
    rc.ltrim.assert_not_called()


def test_redis_handler_emit_exception():
    rc = MagicMock()
    rc.lpush.side_effect = Exception("redis down")
    handler = RedisHandler(rc=rc)
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = logging.LogRecord("test", logging.INFO, "", 0, "test msg", (), None)
    handler.emit(record)  # should not raise

    # It really attempted the push (so the swallow is on the redis failure itself, not on some
    # earlier bail-out), and no trim followed on a list that was never written.
    rc.lpush.assert_called_once()
    rc.ltrim.assert_not_called()


# ---------------------------------------------------------------------------
# debugged decorator — lines 327-329
# ---------------------------------------------------------------------------

from pyutilz.dev.logginglib import debugged


def test_debugged_no_exception():
    @debugged()
    def good_func():
        return 42

    assert good_func() == 42
