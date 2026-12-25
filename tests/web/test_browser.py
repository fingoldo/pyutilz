"""Behaviour of ``pyutilz.web.browser`` without a browser: which settings it takes, how it tells a login from a logout, when it tries again and when it gives up,
and how a proxy gets to Chrome. The driver is a stand-in, and selenium need not be installed."""

from __future__ import annotations

import gc
import logging
import os
import socket
import sys
import time
import types
from typing import Optional

import pytest

from pyutilz.web import browser as browser_mod

PASSWORD = "s3cret-word"  # pragma: allowlist secret
PROXY = {"PROXY_HOST": "gate.example.com", "PROXY_PORT": "7000", "PROXY_USER": "user", "PROXY_PASS": PASSWORD}


class _Driver:
    """The part of a Chrome driver that the module uses. ``cookies`` maps a name to what the browser says each time it is asked for it."""

    def __init__(self, title: str = "Inbox", cookies: Optional[dict] = None) -> None:
        self.title = title
        self.cookies = {name: list(values) for name, values in (cookies or {}).items()}
        self.quits = 0
        self.asked_for: list = []

    def get(self, _url: str) -> None:
        """Every page opens."""

    def refresh(self) -> None:
        """The page is still there."""

    def execute_cdp_cmd(self, *_args) -> None:
        """Accepted."""

    def execute_script(self, _script: str) -> str:
        return "agent"

    def find_element(self, by: str, name: str):
        self.asked_for.append(name)
        raise LookupError(f"no {by} {name}")

    def get_cookie(self, name: str):
        values = self.cookies[name]
        value = values.pop(0) if len(values) > 1 else values[0]
        return None if value is None else {"value": value}

    def quit(self) -> None:
        self.quits += 1


@pytest.fixture
def pauses(monkeypatch):
    """The module as after its import, with a home page and a target; pauses take no time and are kept. Fails when somebody goes on waiting."""
    kept: list = []

    def sleep(seconds: float) -> None:
        kept.append(seconds)
        assert len(kept) < 1000, "waits for ever"

    settings = {"browser": None, "home_page": "https://site.example/", "target": "the site", "proxy_server": None, "required_cookies": (), "fixed_cookies": {}}
    settings.update(last_session_updated_at=None, headers={}, TheCookies=None, successful_login_signs=("Inbox",), user_agent=None, data_dir=None)
    for name, value in settings.items():
        monkeypatch.setattr(browser_mod, name, value)
    monkeypatch.setattr(browser_mod, "sleep", sleep)
    monkeypatch.setattr(browser_mod.pythonlib, "imitate_delay", lambda *_args, **_kwargs: None)
    keys = types.SimpleNamespace(Keys=types.SimpleNamespace(CONTROL="", DELETE="", RETURN=""))
    for name in ("selenium", "selenium.webdriver", "selenium.webdriver.common"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "selenium.webdriver.common.keys", keys)
    return kept


class TestSettings:
    def test_a_misspelt_setting_is_refused_and_nothing_is_set(self, pauses):
        with pytest.raises(TypeError, match=r"no setting proxy_sever, undetectible; the settings are .*proxy_server.*undetectable"):
            browser_mod.init(proxy_sever=PROXY, undetectible=True, target="another site")
        assert browser_mod.target == "the site"
        assert not hasattr(browser_mod, "undetectible")

    def test_settings_are_set(self, pauses):
        browser_mod.init(target="another site", proxy_server=PROXY)
        assert (browser_mod.target, browser_mod.proxy_server) == ("another site", PROXY)

    def test_every_name_that_is_accepted_is_a_name_of_the_module(self):
        assert sorted(name for name in browser_mod._SETTINGS if not hasattr(browser_mod, name)) == []


class TestLoginState:
    def test_an_ordinary_page_is_not_taken_for_a_logout(self, pauses, monkeypatch):
        """The default was the text "Sign-In", of which each letter was a sign: the password was typed into nearly every page."""
        driver = _Driver("Inbox")
        monkeypatch.setattr(browser_mod, "browser", driver)
        assert browser_mod.LoginAndGetCookies() is True
        assert driver.asked_for == []

    @pytest.mark.parametrize("sign", ["Please log in", ("Please log in",), ["Please log in"]])
    def test_one_sign_can_be_given_as_a_text(self, pauses, monkeypatch, sign):
        driver = _Driver("Please log in to the site")
        monkeypatch.setattr(browser_mod, "browser", driver)
        browser_mod.init(logout_signs=sign, successful_login_signs="Welcome")
        assert browser_mod.LoginAndGetCookies() is False
        assert driver.asked_for[0] == browser_mod.login_input_name

        driver.title, driver.asked_for = "Come in", []  # has letters of both signs and contains neither
        assert browser_mod.LoginAndGetCookies() is False
        assert driver.asked_for == []
        driver.title = "Welcome back"
        assert browser_mod.LoginAndGetCookies() is True

    @pytest.mark.parametrize("nothing", [(), None, "", ("",)])
    def test_an_empty_sign_is_none(self, nothing):
        assert browser_mod._shows(nothing, "any title") is False

    def test_a_login_that_cannot_be_confirmed_is_reported(self, pauses, monkeypatch, caplog):
        monkeypatch.setattr(browser_mod, "browser", _Driver("Inbox"))
        monkeypatch.setattr(browser_mod, "successful_login_signs", ())
        with caplog.at_level(logging.WARNING, logger=browser_mod.__name__):
            assert browser_mod.LoginAndGetCookies() is False
        assert "successful_login_signs is not set" in caplog.text


class TestSession:
    @pytest.fixture
    def logins(self, pauses, monkeypatch):
        """What the next attempts to log in give; the last one is given again and again."""
        results: list = []
        made: list = []

        def login(**kwargs) -> bool:
            made.append(True)
            result = results.pop(0) if len(results) > 1 else results[0]
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(browser_mod, "LoginAndGetCookies", login)
        return results, made

    def test_after_a_failed_login_the_next_call_tries_again(self, logins, caplog):
        results, made = logins
        results += [False, True]
        with caplog.at_level(logging.WARNING, logger=browser_mod.__name__):
            browser_mod.ensure_session_is_valid()
        assert browser_mod.last_session_updated_at is None
        assert "Not logged in to the site" in caplog.text
        browser_mod.ensure_session_is_valid()
        browser_mod.ensure_session_is_valid()
        assert len(made) == 2

    @pytest.mark.parametrize("failure", [False, RuntimeError("the cookie never came")])
    def test_a_failure_ends_the_session_from_before(self, logins, failure):
        results, made = logins
        results += [True, failure]
        browser_mod.ensure_session_is_valid()
        try:
            browser_mod.ensure_session_is_valid(interval_minutes=0)
        except RuntimeError as e:
            assert e is failure
        assert browser_mod.last_session_updated_at is None
        assert len(made) == 2

    def test_without_signs_an_attempt_counts(self, logins, monkeypatch):
        """No login can be confirmed then, and logging in again on each call would not change that."""
        results, made = logins
        results += [False]
        monkeypatch.setattr(browser_mod, "successful_login_signs", ())
        browser_mod.ensure_session_is_valid()
        browser_mod.ensure_session_is_valid()
        assert len(made) == 1


class TestABrowserThatDies:
    @pytest.fixture
    def drivers(self, pauses, monkeypatch):
        started: list = []

        def start() -> _Driver:
            assert len(started) < 200, "starts browsers for ever"
            started.append(_Driver())
            return started[-1]

        monkeypatch.setattr(browser_mod, "start_selenium", start)
        monkeypatch.setattr(browser_mod, "browser", start())
        return started

    def test_it_is_not_started_again_for_ever(self, drivers, pauses, monkeypatch):
        def no_window(_page: str) -> None:
            raise LookupError("no such window: target window already closed")

        monkeypatch.setattr(browser_mod, "browser_get", no_window)
        with pytest.raises(RuntimeError, match=f"died {browser_mod._MAX_BROWSER_FAILURES} times in a row") as raised:
            browser_mod.LoginAndGetCookies()
        assert isinstance(raised.value.__cause__, LookupError)
        assert len(drivers) == browser_mod._MAX_BROWSER_FAILURES
        assert len(pauses) == len(drivers) - 1
        assert all(driver.quits == 1 for driver in drivers[:-1])

    def test_after_one_death_the_work_goes_on(self, drivers, monkeypatch):
        pages: list = []

        def dead_at_first(page: str) -> None:
            pages.append(page)
            if len(pages) == 1:
                raise LookupError("chrome not reachable")

        monkeypatch.setattr(browser_mod, "browser_get", dead_at_first)
        assert browser_mod.LoginAndGetCookies() is True
        assert (len(pages), len(drivers)) == (2, 2)


class TestRequiredCookies:
    def test_a_cookie_that_comes_late_is_waited_for(self, pauses, monkeypatch):
        """With the default arguments the result was True and the header had no cookie."""
        driver = _Driver(cookies={"sid": [None, "V"], "lang": ["en"]})
        monkeypatch.setattr(browser_mod, "browser", driver)
        monkeypatch.setattr(browser_mod, "required_cookies", ("sid", "lang"))
        assert browser_mod.LoginAndGetCookies(seconds_to_sleep_on_error=7) is True
        assert browser_mod.TheCookies == "sid=V; lang=en; "
        assert browser_mod.headers["cookie"] == browser_mod.TheCookies
        assert pauses == [7]
        assert driver.quits == 0

    @pytest.mark.parametrize("restart, quits", [(False, 0), (True, 3)])
    def test_without_the_cookie_there_is_an_error_and_no_header(self, pauses, monkeypatch, restart, quits):
        driver = _Driver(cookies={"sid": [None]})
        monkeypatch.setattr(browser_mod, "browser", driver)
        monkeypatch.setattr(browser_mod, "start_selenium", lambda: driver)
        monkeypatch.setattr(browser_mod, "required_cookies", ("sid",))
        with pytest.raises(RuntimeError, match="exceeded 3 restart attempts without obtaining required cookie 'sid'"):
            browser_mod.LoginAndGetCookies(restart_on_no_cookie=restart, _max_restart_attempts=3)
        assert (browser_mod.TheCookies, browser_mod.headers) == (None, {})
        assert (len(pauses), driver.quits) == (3, quits)

    def test_no_browser_is_started_without_a_home_page(self, pauses, monkeypatch):
        monkeypatch.setattr(browser_mod, "home_page", None)
        monkeypatch.setattr(browser_mod, "start_selenium", lambda: pytest.fail("a browser was started"))
        with pytest.raises(ValueError, match="home_page must be set"):
            browser_mod.LoginAndGetCookies()


class _Options:
    """In the place of ``ChromeOptions``."""

    def __init__(self) -> None:
        self.arguments: list = []

    def add_argument(self, argument: str) -> None:
        self.arguments.append(argument)

    def __getattr__(self, name: str):
        raise AssertionError(f"options.{name} is used")  # an extension, for example, which Chrome would not load


def _is_open(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
    except OSError:
        return False
    return True


def _closes(port: int) -> bool:
    end = time.monotonic() + 20
    while _is_open(port) and time.monotonic() < end:
        time.sleep(0.02)  # wallclock-ok: polls a port of another process, under a deadline
    return not _is_open(port)


class TestProxy:
    @pytest.fixture
    def options(self, pauses, monkeypatch):
        """What ``start_selenium`` tells Chrome."""
        options = _Options()
        chrome = types.SimpleNamespace(Chrome=lambda **_kwargs: _Driver())
        monkeypatch.setattr(browser_mod, "_create_chrome_options", lambda _kwargs: (chrome, options))
        return options

    def _port(self, options: _Options) -> int:
        """The port on this machine that Chrome was given as its proxy."""
        addresses = [argument.partition("=")[2] for argument in options.arguments if argument.startswith("--proxy-server=")]
        assert len(addresses) == 1 and addresses[0].startswith("127.0.0.1:"), options.arguments
        return int(addresses[0].rpartition(":")[2])

    def test_a_proxy_with_a_password_is_given_to_chrome_on_the_command_line(self, options, monkeypatch):
        """It was given by an extension, which Chrome no longer loads: the browser then used no proxy at all."""
        monkeypatch.setattr(browser_mod, "proxy_server", PROXY)
        browser_mod.start_selenium()
        assert _is_open(self._port(options))
        assert PASSWORD not in str(options.arguments)
        browser_mod.close_browser()
        assert _closes(self._port(options))

    def test_the_relay_goes_with_a_driver_that_the_caller_quits(self, options, monkeypatch):
        monkeypatch.setattr(browser_mod, "proxy_server", PROXY)
        driver = browser_mod.start_selenium()
        driver.quit()
        browser_mod.browser = None  # not with monkeypatch, which would keep the driver to put it back
        assert _is_open(self._port(options))
        del driver
        gc.collect()
        assert _closes(self._port(options))

    def test_a_proxy_without_a_password_is_used_as_it_is(self, options, monkeypatch):
        monkeypatch.setattr(browser_mod, "proxy_server", {**PROXY, "PROXY_PASS": None})
        browser_mod.start_selenium()
        assert "--proxy-server=gate.example.com:7000" in options.arguments
        browser_mod.close_browser()

    @pytest.mark.parametrize("password", [PASSWORD, None])
    @pytest.mark.parametrize("change", [{"PROXY_HOST": None}, {"PROXY_PORT": ""}, {"PROXY_USER": None}, {"PROXY_HOST": None, "PROXY_USER": None}])
    def test_what_is_missing_is_named_without_the_password(self, options, monkeypatch, change, password):
        names = [name for name in change if password or name != "PROXY_USER"]
        proxy = {**PROXY, "PROXY_PASS": password, **change}
        for incomplete in (proxy, {name: value for name, value in proxy.items() if name not in change}):
            monkeypatch.setattr(browser_mod, "proxy_server", incomplete)
            if not names:
                browser_mod.start_selenium()
                continue
            with pytest.raises(ValueError, match=f"proxy_server is missing {', '.join(names)}$"):
                browser_mod.start_selenium()


class TestFindChrome:
    def _installed(self, monkeypatch, *channels: str) -> None:
        for number, name in enumerate(("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")):
            monkeypatch.setenv(name, f"folder{number}")
        monkeypatch.setattr(browser_mod.os.path, "exists", lambda path: any(f"/{channel}/" in path for channel in channels))
        monkeypatch.setattr(browser_mod.os, "access", lambda _path, _mode: True)

    @pytest.mark.parametrize(
        "channels, found", [(("Chrome Canary", "Chrome", "Chrome Beta"), "Chrome"), (("Chrome Canary", "Chrome Beta"), "Chrome Beta"), ((), None)]
    )
    def test_the_stable_channel_comes_first(self, monkeypatch, channels, found):
        """The first of a set was taken, so that it was another browser in another run."""
        self._installed(monkeypatch, *channels)
        expected = found and os.path.normpath(f"folder0/Google/{found}/Application/chrome.exe")
        assert browser_mod.find_chrome_executable() == expected
