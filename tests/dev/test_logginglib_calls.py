"""What the log of a call holds: credentials by the name of the parameter, coroutines, activities run twice, and the handlers and helpers around it."""

import asyncio
import inspect
import logging
import threading
import time

import pytest

from pyutilz.dev import logginglib as ll

VALUE = "hunter2" + "leaked"
THIS_FILE = "test_logginglib_calls.py"


@pytest.fixture
def logs(monkeypatch):
    """The finalized logs, in the order of the calls."""
    finalized: list = []
    real = ll.finalize_function_log

    def finalize(results_log, **kwargs):
        """Keep the log that would go to the database."""
        finalized.append(real(results_log))
        return results_log

    monkeypatch.setattr(ll, "finalize_function_log", finalize)
    return finalized


class TestCredentialsByNameOfTheParameter:
    """A password has no shape of its own, so only the name of its parameter tells it."""

    @pytest.mark.parametrize("call", ["positional", "keyword", "mixed"])
    def test_the_way_of_calling_does_not_matter(self, logs, call):
        @ll.logged(include_node_ip=False)
        def login(user, password, retries=3, **_):
            return user

        if call == "positional":
            login("bob", VALUE, 5)
            assert logs[0]["parameters"] == {0: "bob", 1: "hu***ed", 2: 5}
        elif call == "keyword":
            login(user="bob", password=VALUE, retries=5)
            assert logs[0]["parameters"] == {"user": "bob", "password": "hu***ed", "retries": 5}  # pragma: allowlist secret
        else:
            login("bob", password=VALUE)
            assert logs[0]["parameters"] == {0: "bob", "password": "hu***ed"}  # pragma: allowlist secret
        assert VALUE not in repr(logs)

    def test_a_method_and_its_self(self, logs):
        class Client:
            """A class with a logged method."""

            @ll.logged(include_node_ip=False)
            def login(self, user, api_key, **_):
                """The credential is the third positional argument."""

        Client().login("bob", VALUE)
        assert logs[0]["parameters"] == {1: "bob", 2: "hu***ed"}

    def test_every_argument_a_credential_star_parameter_takes(self, logs):
        @ll.logged(include_node_ip=False)
        def unlock(user, *passwords, **_):
            return len(passwords)

        assert unlock("bob", VALUE, VALUE) == 2
        assert logs[0]["parameters"] == {0: "bob", 1: "hu***ed", 2: "hu***ed"}

    def test_positional_session_variables_go_to_the_session_masked(self, logs):
        @ll.logged(include_node_ip=False)
        def fetch(url, login, current_proxy=None, **_):
            return url

        fetch("https://a.example", "alice_the_first", f"http://u:{VALUE}@h:1")
        assert logs[0]["parameters"] == {0: "https://a.example"}
        assert logs[0]["session"] == {"login": "al***st", "current_proxy": "http://***@h:1"}

    @pytest.mark.parametrize("name", ["passphrase", "accessToken", "db_pwd", "credentials", "private_key", "secrets"])
    def test_names_the_vocabulary_has_learned(self, logs, name):
        @ll.logged(include_node_ip=False)
        def call(**_):
            return None

        call(**{name: VALUE})
        assert VALUE not in repr(logs)

    def test_numbers_of_tokens_stay_readable(self, logs):
        @ll.logged(include_node_ip=False)
        def complete(prompt, max_tokens, **_):
            return prompt

        complete("hi", 4096, prompt_tokens=12)
        assert logs[0]["parameters"] == {0: "hi", 1: 4096, "prompt_tokens": 12}

    def test_a_callable_without_a_signature(self):
        class Opaque:
            """What ``inspect.signature`` refuses."""

            __signature__ = "not a signature"

            def __call__(self):
                """Never called here."""

        assert ll._positional_names(Opaque()) == ([], "")

    def test_the_names_come_from_the_signature(self):
        def sample(a, b=1, *rest, c, **more):
            """One parameter of every kind."""

        assert ll._positional_names(sample) == (["a", "b"], "rest")


class TestInitializeFunctionLog:
    """The variant that a function calls for itself takes its arguments from the frame."""

    def test_the_arguments_are_masked(self):
        def login(user, password, url, current_proxy, attempts=2):
            """Log the call from inside."""
            return ll.initialize_function_log()

        log = login("bob", VALUE, f"ftp://u:{VALUE}@h/x", f"http://u:{VALUE}@h:1")
        assert VALUE not in repr(log)
        assert log["parameters"] == {"user": "bob", "password": "hu***ed", "url": "ftp://u:***@h/x", "attempts": 2}  # pragma: allowlist secret
        assert log["session"] == {"current_proxy": "http://***@h:1"}

    def test_explicit_arguments_are_masked_too(self):
        def login(user, **kwargs):
            """Log the keyword arguments only."""
            return ll.initialize_function_log(explicit_only=True)

        log = login("bob", password=VALUE, attempts=2)
        assert log["parameters"] == {"password": "hu***ed", "attempts": 2}  # pragma: allowlist secret
        assert "session" not in log


class TestCoroutines:
    """An ``async def`` function is logged from its first step to its end."""

    def test_the_duration_and_the_result(self, logs):
        @ll.logged(include_node_ip=False)
        async def load(n, password, **_):
            """Take a while."""
            await asyncio.sleep(0.05)  # wallclock-ok: a measured duration is the subject, only its lower bound is asserted
            return n * 2

        assert inspect.iscoroutinefunction(load)
        assert load.__name__ == "load"
        assert asyncio.run(load(2, VALUE)) == 4
        assert len(logs) == 1
        assert logs[0]["results"]["timing"]["duration"] >= 0.04
        assert logs[0]["parameters"] == {0: 2, 1: "hu***ed"}
        assert "error" not in logs[0]["results"]

    def test_the_error_is_recorded_and_raised(self, logs):
        @ll.logged(include_node_ip=False)
        async def load(**_):
            """Fail after a while."""
            await asyncio.sleep(0.02)  # wallclock-ok: a measured duration is the subject, only its lower bound is asserted
            raise RuntimeError("late failure")

        with pytest.raises(RuntimeError, match="late failure"):
            asyncio.run(load())
        assert logs[0]["results"]["error"] == "RuntimeError: late failure"
        assert logs[0]["results"]["timing"]["duration"] >= 0.01

    def test_nothing_is_logged_before_the_coroutine_runs(self, logs):
        @ll.logged(include_node_ip=False)
        async def load(**_):
            """Never awaited."""

        coroutine = load()
        assert logs == []
        coroutine.close()
        assert logs == []

    def test_a_cancelled_call_is_recorded_as_such(self, logs):
        @ll.logged(include_node_ip=False)
        async def load(**_):
            """Longer than the caller waits."""
            await asyncio.Event().wait()  # never set: the call ends only by being stopped

        async def main():
            """Give up on it."""
            await asyncio.wait_for(load(), timeout=0.02)

        with pytest.raises(asyncio.TimeoutError):
            asyncio.run(main())
        assert logs[0]["results"]["error"].startswith("CancelledError")

    def test_the_module_is_the_one_that_awaits(self, logs):
        @ll.logged(include_node_ip=False)
        async def load(**_):
            """Return at once."""

        source = "async def main(load):\n    await load()\n"
        namespace: dict = {}
        exec(compile(source, "awaiting_module.py", "exec"), namespace)  # a caller in a file of another name
        asyncio.run(namespace["main"](load))
        assert logs[0]["module"] == "awaiting_module.py"

    @pytest.mark.parametrize("how", ["run", "task"])
    def test_the_module_is_the_function_s_own_when_the_loop_runs_it(self, logs, how):
        @ll.logged(include_node_ip=False)
        async def load(**_):
            """Return at once."""

        async def main():
            """Leave the call to the event loop."""
            await asyncio.gather(load(), load())

        asyncio.run(load() if how == "run" else main())
        assert {log["module"] for log in logs} == {THIS_FILE}

    def test_a_failing_finalize_keeps_the_result(self, monkeypatch):
        def broken(results_log, **kwargs):
            """The database is down."""
            raise OSError("no connection")

        monkeypatch.setattr(ll, "finalize_function_log", broken)

        @ll.logged(include_node_ip=False)
        async def load(**_):
            """Return a value."""
            return 42

        assert asyncio.run(load()) == 42


class TestInterruptedCalls:
    """An interrupted call is not a successful one."""

    @pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)])
    def test_the_interruption_is_recorded_and_raised(self, logs, error):
        @ll.logged(include_node_ip=False)
        def load(**_):
            """Stop in the middle."""
            raise error

        with pytest.raises(type(error)):
            load()
        assert logs[0]["results"]["error"].startswith(type(error).__name__)


class TestActivitiesRunTwice:
    """A loop logs the same activities for every batch."""

    def test_the_runs_add_up(self):
        log: dict = {"results": {"timing": {}}}
        durations = []
        for pause in (0.03, 0.06):
            ll.log_activity(log, "load", verbose=False)
            time.sleep(pause)  # wallclock-ok: a measured duration is the subject, only its lower bound is asserted
            durations.append(ll.log_activity(log, "process", verbose=False))
        ll.log_activity(log, "", verbose=False)

        load, process = log["results"]["activities"]["load"], log["results"]["activities"]["process"]
        assert load["finished_at"] > load["started_at"]
        assert load["runs"] == 2 and process["runs"] == 2
        assert durations[0] >= 0.02 and durations[1] >= 0.05
        assert load["duration"] == pytest.approx(sum(durations))
        assert process["finished_at"] >= process["started_at"] >= load["finished_at"]

    def test_a_third_run_and_a_restart_without_a_pause(self):
        log: dict = {"results": {"timing": {}}}
        for _ in range(3):
            ll.log_activity(log, "load", verbose=False)
        assert log["results"]["activities"]["load"]["runs"] == 3
        assert "finished_at" not in log["results"]["activities"]["load"]
        ll.finalize_function_log(log)
        assert log["results"]["activities"]["load"]["finished_at"] >= log["results"]["activities"]["load"]["started_at"]

    def test_a_single_run_has_no_number_of_runs(self):
        log: dict = {"results": {"timing": {}}}
        ll.log_activity(log, "load", verbose=False)
        ll.log_activity(log, "", verbose=False)
        assert set(log["results"]["activities"]["load"]) == {"started_at", "finished_at", "duration"}


class _Redis:
    """The two list commands that the handler uses."""

    def __init__(self):
        self.items: list = []

    def lpush(self, name, value):
        """Put ``value`` in front."""
        self.items.insert(0, value)

    def ltrim(self, name, start, end):
        """Keep the items from ``start`` to ``end``, both included."""
        self.items = self.items[start:] if end == -1 else self.items[start : end + 1]


class TestRedisHandler:
    """A log handler must not raise into the code that logs."""

    def _logger(self, handler):
        """A logger with this handler only."""
        logger = logging.Logger("redis_handler_test")
        logger.addHandler(handler)
        return logger

    def test_a_record_with_wrong_arguments_goes_to_handle_error(self, monkeypatch):
        handled: list = []
        handler = ll.RedisHandler(_Redis())
        monkeypatch.setattr(handler, "handleError", handled.append)
        self._logger(handler).info("%d rows", None)
        assert [record.msg for record in handled] == ["%d rows"]

    def test_the_list_keeps_as_many_records_as_asked(self, monkeypatch):
        monkeypatch.setattr(ll, "random", lambda: 0.0)
        redis = _Redis()
        logger = self._logger(ll.RedisHandler(redis, LOG_SIZE=3))
        for i in range(5):
            logger.info("%d", i)
        assert redis.items == ["4", "3", "2"]

    def test_no_limit(self, monkeypatch):
        monkeypatch.setattr(ll, "random", lambda: 0.0)
        redis = _Redis()
        handler = ll.RedisHandler(redis, LOG_SIZE=None)
        monkeypatch.setattr(handler, "handleError", lambda record: pytest.fail("the record was not stored"))
        logger = self._logger(handler)
        for i in range(5):
            logger.info("%d", i)
        assert len(redis.items) == 5


class TestNodeIp:
    """The address is looked up once, and nobody gets None while the lookup runs."""

    @pytest.fixture(autouse=True)
    def _unresolved(self, monkeypatch):
        """Start as in a fresh process."""
        monkeypatch.setattr(ll, "EXTERNAL_IP", None)
        monkeypatch.setattr(ll, "_EXTERNAL_IP_RESOLVED", False)

    def test_concurrent_first_callers_all_get_the_ip(self, monkeypatch):
        import pyutilz.web

        lookups: list = []

        def slow_lookup(**kwargs):
            """Long enough for the other callers to arrive."""
            lookups.append(1)
            time.sleep(0.2)  # wallclock-ok: holds the first caller while the other threads arrive
            return "9.9.9.9"

        monkeypatch.setattr(pyutilz.web, "get_external_ip", slow_lookup)
        found: list = []
        threads = [threading.Thread(target=lambda: found.append(ll.get_node_external_ip())) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert found == ["9.9.9.9"] * 4
        assert len(lookups) == 1

    def test_a_failed_lookup_is_not_repeated(self, monkeypatch):
        import pyutilz.web

        lookups: list = []

        def failing_lookup(**kwargs):
            """No network."""
            lookups.append(1)
            raise OSError("no route")

        monkeypatch.setattr(pyutilz.web, "get_external_ip", failing_lookup)
        assert [ll.get_node_external_ip() for _ in range(3)] == [None, None, None]
        assert len(lookups) == 1


class TestThrottleKeys:
    """Keys are kept for the life of the process, which the docstrings have to say."""

    def test_a_message_for_once_stays_silent_after_many_other_keys(self):
        ll.reset_log_throttles()
        try:
            assert ll.log_throttle("once", ll.ONCE)
            for i in range(20000):
                ll.log_throttle(f"other:{i}", ll.ONCE)
            assert not ll.log_throttle("once", ll.ONCE)
        finally:
            ll.reset_log_throttles()

    @pytest.mark.parametrize("func", [ll.log_throttle, ll.log_throttled])
    def test_the_docstring_warns_about_it(self, func):
        assert "life of the process" in " ".join((func.__doc__ or "").split())
