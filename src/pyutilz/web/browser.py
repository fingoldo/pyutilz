"""Selenium/undetected_chromedriver browser automation helpers: driver startup, element lookup, login, and cookie extraction."""

# ***************************************************************************************************************************
# IMPORTS
# ***************************************************************************************************************************

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
logger=logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Packages
# ----------------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import os
import weakref

# ----------------------------------------------------------------------------------------------------------------------------
# Typing
# ----------------------------------------------------------------------------------------------------------------------------

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, cast

if TYPE_CHECKING:
    # Type-checking-only: selenium is an optional [web] extra and every runtime import of it in
    # this module is deliberately lazy (see the comment block below), so importing it for real
    # here would break that contract.
    # Chrome's driver, not the generic remote one: start_selenium() always builds either
    # webdriver.Chrome or undetected_chromedriver.Chrome (a subclass), and Chrome-only methods
    # such as execute_cdp_cmd() are used below.
    from selenium.webdriver.chrome.webdriver import WebDriver
    from selenium.webdriver.remote.webelement import WebElement

    from pyutilz.web.proxy.relay import ProxyRelay

# ----------------------------------------------------------------------------------------------------------------------------
# Selenium connectivity
# ----------------------------------------------------------------------------------------------------------------------------
#
# This module's other selenium/undetected_chromedriver imports (start_selenium(), Keys) are all
# lazy, inside the functions that need them, so importing pyutilz.web.browser itself never forces
# a hard selenium dependency -- callers who never touch a browser shouldn't need it installed
# (selenium lives under pyutilz's optional [web] extra). The `By` import below used to be the one
# module-level exception, which broke that contract: any transitive import of pyutilz.web (e.g.
# pyutilz.system.distributed's `from pyutilz.web import web`, which pulls in the whole `web`
# package's __init__) raised ModuleNotFoundError for selenium even when the caller never touches
# a browser -- found 2026-07-09 via mlframe's CI failing ~1300 unrelated tests on exactly this
# chain. Moved to a lazy import inside each of the three functions that actually use it.

# ----------------------------------------------------------------------------------------------------------------------------
# Utilz
# ----------------------------------------------------------------------------------------------------------------------------

from pyutilz.core import pythonlib

from datetime import datetime, timezone
from time import sleep
from random import random

# ***************************************************************************************************************************
# INITS
# ***************************************************************************************************************************

last_session_updated_at: Optional[datetime] = None

version_main = None
login: Optional[str] = None
pwd: Optional[str] = None
# Annotated individually rather than as one six-way tuple unpack: without annotations mypy infers
# the type of each as exactly `None`, which makes every `if browser is not None:` guard in this
# module provably dead to the checker AND removes all checking of selenium/dict attribute access
# on them (a typo in a WebDriver method name would be invisible).
browser: Optional["WebDriver"] = None
headers: Optional[dict] = None
proxy_server: Optional[dict] = None
target: Optional[str] = None
home_page: Optional[str] = None
user_agent: Optional[str] = None
TheCookies: Optional[str] = None
data_dir: Optional[str] = None  # "chrome-data"
logout_signs: Tuple[str, ...] = ("Sign-In",)  # the title of a page that asks to log in contains one of these
successful_login_signs: Tuple[str, ...] = ()  # the same for a page that shows a login; to be set by the user, without it no login can be confirmed
login_input_name = "email"
password_input_name = "password"  # nosec B105 - this is the HTML form field NAME/selector used to locate the password input element, not a literal credential value (the actual secret is the module-level `pwd` variable, supplied by the caller)  # pragma: allowlist secret
use_real_useragent = True
# None = decide automatically (see _should_disable_sandbox): only a uid-0 process, where Chrome
# refuses to start otherwise, gets --no-sandbox. Set True/False via init() to force either way.
no_sandbox: Optional[bool] = None
undetectable = False
find_executable = False
use_subprocess = False
required_cookies: Tuple[Any, ...] = tuple()
fixed_cookies: Dict[str, Any] = {}
basic_headers = {"accept-encoding": "gzip,deflate", "accept-language": "en-US,en;q=0.9", "accept": "*/*"}
# dict(), not an alias: `headers = basic_headers` made browser.headers IS browser.basic_headers at
# import time and kept it so whenever LoginAndGetCookies(default_headers=False) is used or is never
# reached, so any caller mutating browser.headers silently rewrote the documented neutral
# basic_headers default for every other consumer in the process.
headers = dict(basic_headers)

# wait for a manual or slow login to complete.
_LOGIN_WAIT_SECONDS = 120

# short pause for a page to settle.
_PAGE_SETTLE_SECONDS = 2

# base of the exponential session-refresh backoff.
_SESSION_REFRESH_BACKOFF_BASE = 2

# cap on the session-refresh backoff before jitter.
_SESSION_REFRESH_BACKOFF_CAP_SECONDS = 30

# how many times in a row the browser may fail before the caller gets an error.
_MAX_BROWSER_FAILURES = 20

# what init() accepts: the settings above, and the state that a caller may want to put in place or to reset.
_SETTINGS = frozenset(
    {
        "TheCookies",
        "basic_headers",
        "browser",
        "data_dir",
        "find_executable",
        "fixed_cookies",
        "headers",
        "home_page",
        "last_session_updated_at",
        "login",
        "login_input_name",
        "logout_signs",
        "no_sandbox",
        "password_input_name",
        "proxy_server",
        "pwd",
        "required_cookies",
        "successful_login_signs",
        "target",
        "undetectable",
        "use_real_useragent",
        "use_subprocess",
        "user_agent",
        "version_main",
    }
)

def find_element_by_xpath(browser: Any, query: str) -> "WebElement":
    """Locates an element by XPath."""
    from selenium.webdriver.common.by import By

    # Regression fix: the previous `except Exception: browser.find_element_by_xpath(query)`
    # fallback called a method Selenium 4.0+ (this project's own declared floor, pyproject.toml
    # `selenium>=4.0`) removed entirely, not merely deprecated -- confirmed empirically against
    # selenium==4.39.0: WebDriver has no find_element_by_xpath attribute at all. The intended
    # "element genuinely not present" case (find_element() raising NoSuchElementException) was
    # masked by a confusing, unrelated AttributeError from calling a nonexistent method, instead
    # of the real, actionable exception propagating to the caller.
    return cast("WebElement", browser.find_element(By.XPATH, query))

def find_element_by_name(browser: Any, query: str) -> "WebElement":
    """Locates an element by its `name` attribute."""
    from selenium.webdriver.common.by import By

    return cast("WebElement", browser.find_element(By.NAME, query))

def find_element_by_tag_name(browser: Any, query: str) -> "WebElement":
    """Locates an element by its tag name."""
    from selenium.webdriver.common.by import By

    return cast("WebElement", browser.find_element(By.TAG_NAME, query))

def init(**params) -> None:
    """Sets module-level configuration variables (e.g. target, home_page, login, pwd) from keyword arguments.

    A name that is not a setting raises TypeError and nothing is set: a misspelt ``proxy_server`` must not end in a browser without a proxy.
    """
    unknown = sorted(set(params) - _SETTINGS)
    if unknown:
        raise TypeError(f"browser.init() has no setting {', '.join(unknown)}; the settings are {', '.join(sorted(_SETTINGS))}")
    for name in ("logout_signs", "successful_login_signs", "required_cookies"):  # one string is one item, not its letters
        if name in params:
            params[name] = (params[name],) if isinstance(params[name], str) else params[name]
    globals().update(params)

def close_browser() -> None:
    """Closes the active Selenium browser instance if any, swallowing errors, and clears the module-level `browser` reference."""
    global browser
    try:
        if browser is not None:
            # .quit() (not .close()): Selenium's .close() only closes the current window/tab and
            # leaves the WebDriver session (and, in undetectable=True + use_subprocess=True mode,
            # its own OS subprocess) running. Every restart cycle that called .close() then
            # start_selenium() again spawned a brand-new chromedriver/undetected_chromedriver
            # process while the old one was left running (or zombied), accumulating memory and
            # process-table entries without bound over a long-running scraper's lifetime.
            browser.quit()
    except Exception as e:  # nosec B110 - best-effort cleanup on a browser handle that may already be dead/closed; the function unconditionally sets browser=None on the next line regardless
        logger.debug("Ignoring error while closing browser: %s", e)
    close_proxy_relay = getattr(browser, "close_proxy_relay", None)
    if close_proxy_relay is not None:
        close_proxy_relay()
    browser = None

def browser_get(path:str)->None:
    """Navigates the module-level `browser` to `path`, retrying once after a short sleep on transient loading-status errors."""
    if browser is None:
        raise ValueError("pyutilz.web.browser.browser is not initialized; call start_selenium() first")
    try:
        browser.get(path)
    except Exception as e:
        if ("cannot determine loading status" in str(e)) or ("unexpected command response" in str(e)):
            # Regression fix: this previously only slept and returned -- browser.get(path) was
            # never actually called a second time, despite the docstring's "retrying once"
            # claim. A caller relying on browser_get() succeeding (e.g. LoginAndGetCookies())
            # would proceed to inspect browser.title/attempt login while the browser was still
            # on the PREVIOUS page (navigation to `path` never completed), acting on stale
            # content instead of the page it thinks it just loaded.
            sleep(_PAGE_SETTLE_SECONDS)
            browser.get(path)
        else:
            raise(e)

def find_chrome_executable() -> Optional[str]:
    """fix find_chrome_executable for x86 Windows; the stable Chrome wherever it is installed, else Beta, else Canary"""
    folders = [folder for folder in map(os.environ.get, ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")) if folder]  # it happens to be None
    for channel in ("Google/Chrome/Application", "Google/Chrome Beta/Application", "Google/Chrome Canary/Application"):
        for folder in folders:
            candidate = os.sep.join((folder, channel, "chrome.exe"))
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return os.path.normpath(candidate)
    return None

def _should_disable_sandbox() -> bool:
    """Whether to pass Chrome ``--no-sandbox``.

    This library exists to point a browser at arbitrary third-party sites, so the renderer sandbox is
    the one thing standing between a renderer exploit (a hostile ad, a compromised CDN script) and
    code execution as the scraper's OS user -- the same user holding the S3 credentials, the DB DSN
    and the proxy passwords this module handles a few lines up. It used to be passed unconditionally,
    on every platform, with no way to turn it back on (the guard was a commented-out
    ``# if not undetectable:``), while the very next lines hardened the CDP surface -- inconsistent
    within one function.

    It is now passed only where Chrome genuinely refuses to start without it: running as uid 0, which
    is the containerised-as-root deployment the flag was really there for. Anyone else (every Windows
    and macOS caller, and any Linux caller running as a normal user) gets the sandbox back. An
    operator who needs it anyway sets the module-level ``no_sandbox`` via ``init(no_sandbox=True)`` --
    the correct container fix remains a non-root user plus a seccomp profile, not a disabled sandbox.
    """
    if no_sandbox is not None:
        return bool(no_sandbox)
    # os.geteuid is POSIX-only (absent on Windows), so presence-test the attribute rather than
    # branching on platform.system() -- Windows has no uid-0 process to detect in the first place.
    if hasattr(os, "geteuid"):
        return bool(os.geteuid() == 0)  # type: ignore[attr-defined]  # POSIX-only, guarded by the hasattr above
    return False


def _configure_proxy(options: Any, proxy_server: dict) -> "Optional[ProxyRelay]":
    """Make Chrome go through ``proxy_server``; what is returned for a proxy with a password has to stay open as long as the browser runs.

    Chrome takes no user name and password on its command line, so the browser is given the address of a relay on this machine, which adds them. The
    address of the proxy stands on the command line in both cases: if anything about it fails, the pages fail, and Chrome does not go around it.
    """
    # Truthiness, not len(): a present-but-None PROXY_PASS (the JSON way of saying
    # "unauthenticated proxy") made len() raise TypeError.
    with_account = bool(proxy_server.get("PROXY_PASS"))
    needed = ("PROXY_HOST", "PROXY_PORT", "PROXY_USER") if with_account else ("PROXY_HOST", "PROXY_PORT")
    missing = [name for name in needed if not proxy_server.get(name)]
    if missing:
        raise ValueError(f"start_selenium: proxy_server is missing {', '.join(missing)}")  # only the names: the values may contain the password
    host, port = str(proxy_server["PROXY_HOST"]), int(proxy_server["PROXY_PORT"])
    if not with_account:
        options.add_argument(f"--proxy-server={host}:{port}")  # example: "localhost:8118"
        return None

    from pyutilz.web.proxy.relay import ProxyRelay

    relay = ProxyRelay(host, port, str(proxy_server["PROXY_USER"]), str(proxy_server["PROXY_PASS"]))
    options.add_argument(f"--proxy-server={relay.address}")
    return relay


def _create_chrome_options(kwargs: Dict[str, Any]) -> Tuple[Any, Any]:
    """Build the driver module and ChromeOptions for the configured mode, filling ``kwargs`` with driver arguments."""
    if not undetectable:
        logger.info("Standard mode")
        from selenium import webdriver

        return webdriver, webdriver.ChromeOptions()  # webdriver.chrome.options.Options()

    logger.info("Undetectable mode")
    try:
        import undetected_chromedriver as uc_driver
        try:
            uc_driver.install()
        except Exception as e:  # nosec B110 - undetected_chromedriver.install() is a best-effort driver-binary fetch; if it fails (e.g. already installed, offline), webdriver.Chrome() below will still attempt to use whatever driver is on PATH
            logger.debug("undetected_chromedriver install() failed, continuing: %s", e)
        options = uc_driver.ChromeOptions()
        kwargs["version_main"] = version_main
        kwargs["use_subprocess"] = use_subprocess

        if find_executable:
            try:
                uc_driver.find_chrome_executable = find_chrome_executable
            except Exception as e:  # nosec B110 - optional monkeypatch of the driver's executable-finder only applied when find_executable=True; if the attribute assignment fails, the driver's own default lookup still applies
                logger.debug("Could not patch find_chrome_executable, using driver default: %s", e)
        return uc_driver, options
    except Exception as e:  # audit-exempt: log_only_except -- the browser that is started instead still does its work
        logger.exception("undetected_chromedriver cannot be used (%s), so a usual Chrome is started, which sites can recognise as driven by a program", e)
        from selenium import webdriver as selenium_driver

        return selenium_driver, selenium_driver.ChromeOptions()


def start_selenium() -> "WebDriver":
    """Launches a Chrome Selenium webdriver (undetected or standard), applying module-level config (proxy, user agent, data dir), and stores it in the module-level `browser`."""
    global browser

    # if "PROGRAMFILES(X86)" not in os.environ: os.environ["PROGRAMFILES(X86)"] = ""

    logger.info("Starting Selenium for %s", target)
    kwargs: Dict[str, Any] = {}
    webdriver, options = _create_chrome_options(kwargs)

    if user_agent:
        options.add_argument(f"--user-agent={user_agent}")

    if data_dir:
        options.add_argument(f"--user-data-dir={data_dir}")

    relay = _configure_proxy(options, proxy_server) if proxy_server else None

    if _should_disable_sandbox():
        options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    # X-02: no --remote-debugging-port is passed. Selenium's control channel to chromedriver does not use
    # the CDP HTTP endpoint, so nothing here needs it. Earlier "port=0 + 127.0.0.1" settings did NOT close
    # the hole: loopback is shared by every local user, and Chrome writes DevToolsActivePort into the
    # profile dir, so another local user or process could still attach to the logged-in session.
    # Do not re-add a debugging port without a per-user, mode-0700 --user-data-dir.

    kwargs["options"] = options
    # if not data_dir:
    #    path = os.path.dirname(os.path.curdir)
    #    path=os.path.join(path, 'chromedriver')
    #    kwargs["path"]=path

    try:
        started: Any = webdriver.Chrome(**kwargs)
    except BaseException:
        if relay is not None:
            relay.close()
        raise
    if relay is not None:
        # close_browser() calls this. For a caller who quits the returned driver on their own, it runs when the driver object is gone or the program ends.
        started.close_proxy_relay = weakref.finalize(started, relay.close)
    browser = started
    return cast("WebDriver", started)


def ensure_session_is_valid(interval_minutes: Optional[int] = 10) -> None:
    """Re-runs LoginAndGetCookies() if the last login that worked is older than `interval_minutes`, or if there was none."""
    global last_session_updated_at
    do_update = False
    if last_session_updated_at is None:
        do_update = True
    elif interval_minutes is None:
        # Regression fix: interval_minutes is declared Optional[int] specifically to let a
        # caller mean "always re-validate" -- previously `float >= None` raised TypeError the
        # moment a session already existed, an unhandled crash on a value the type annotation
        # explicitly invites.
        do_update = True
    else:
        now_time = datetime.now(timezone.utc)
        if (now_time - last_session_updated_at).total_seconds() / 60 >= interval_minutes:
            do_update = True
    if do_update:
        last_session_updated_at = None  # so that after a failure of any kind the next call tries again
        # Without successful_login_signs no login can be confirmed. The attempt has to do then, or every call would log in again.
        if LoginAndGetCookies() or not successful_login_signs:
            last_session_updated_at = datetime.now(timezone.utc)
        else:
            logger.warning("Not logged in to %s; the next call will try again", target)


def _pause_before_retry(failures: int) -> None:
    """A pause that grows with the number of ``failures`` in a row."""
    sleep(min(_SESSION_REFRESH_BACKOFF_BASE**failures, _SESSION_REFRESH_BACKOFF_CAP_SECONDS) * random())  # nosec B311 - jittered backoff, not security-sensitive


def _ensure_browser() -> None:
    """Start Selenium when no browser exists; otherwise refresh the current page and hide the webdriver flag."""
    global browser
    _session_refresh_attempts = 0
    while True:
        if browser is None:
            browser = start_selenium()
            break
        else:
            try:
                browser.refresh()
                browser.execute_cdp_cmd(  # retry-safe: registering the same page script again changes nothing
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": """
                    Object.defineProperty(navigator, 'webdriver', {
                      get: () => undefined
                    })
                  """},
                )
            except Exception as e:
                logger.exception(e)
                if "window was already closed" in str(e) or "window already closed" in str(e) or "chrome not reachable" in str(e):
                    logger.info("Restarting webdriver")
                    # close_browser(), not `browser = None`: on the "window was already closed"
                    # half of this condition the chromedriver (and, with use_subprocess=True,
                    # Chrome) process is typically still alive, so dropping the handle orphaned one
                    # per restart -- the same leak the sibling browser_get restart path below and
                    # the one at the end of this function already close by quitting first.
                    close_browser()
                else:
                    # Regression fix: any OTHER exception (e.g. InvalidSessionIdException, a
                    # stale-element/timeout error, a non-English driver message) previously fell
                    # through here with no break/sleep/re-raise, looping straight back to the top
                    # of `while True` and immediately retrying the identical failing call --
                    # an unbounded, zero-delay busy loop pinning a CPU core at 100% forever
                    # (with logger.exception re-logging the same traceback every iteration).
                    _session_refresh_attempts += 1
                    if _session_refresh_attempts >= _MAX_BROWSER_FAILURES:
                        raise RuntimeError(
                            f"LoginAndGetCookies: session-refresh failed {_session_refresh_attempts} times "
                            f"in a row with an unrecognized error, giving up: {e}"
                        ) from e
                    _pause_before_retry(_session_refresh_attempts)
            else:
                break


def _navigate_home(page: str) -> bool:
    """Open ``page``, restarting Selenium on a dead window; return False on any other error. RuntimeError when the window dies again and again."""
    global browser
    failures = 0
    while True:
        try:
            browser_get(page)
            pythonlib.imitate_delay(min_delay_seconds=5, max_delay_seconds=10, b_force=True)
        except Exception as e:  # noqa: PERF203 -- per-attempt retry loop; the try/except IS the retry mechanism
            ste = str(e)
            if "not reachable" in ste or "no such window" in ste:
                failures += 1
                if failures >= _MAX_BROWSER_FAILURES:
                    raise RuntimeError(f"LoginAndGetCookies: the browser died {failures} times in a row while it opened the home page, giving up: {e}") from e
                logger.warning("Restarting Selenium instance")  # audit-exempt: unthrottled_hot_loop_log -- at most _MAX_BROWSER_FAILURES times, with a pause after each
                # On the "no such window" half the driver process is typically still alive;
                # overwriting the handle directly orphaned a chromedriver on every restart.
                close_browser()
                _pause_before_retry(failures)
                browser = start_selenium()
            else:
                logger.exception(e)
                return False
        else:
            return True


def _shows(signs: Any, title: str) -> bool:
    """Whether ``title`` contains one of ``signs``. A bare string is one sign, not one for each of its letters."""
    signs = (signs,) if isinstance(signs, str) else signs or ()
    return pythonlib.anyof_elements_in_string([sign for sign in signs if sign], title)


def _submit_credentials(keys: Any) -> bool:
    """Fill the login and password fields and submit them; return True when the title shows a successful login."""
    drv = cast("WebDriver", browser)
    pythonlib.imitate_delay(min_delay_seconds=2, max_delay_seconds=5, b_force=True)
    elem_login = None
    try:
        elem_login = find_element_by_name(drv, login_input_name)
        elem_login.send_keys(keys.CONTROL, "a")
        elem_login.send_keys(keys.DELETE)
        # `login`/`pwd` are module-level Optionals set by the caller; sending None types the literal
        # string "None" into the field, which fails the login with no diagnosis.
        elem_login.send_keys(login or "")
        pythonlib.imitate_delay(min_delay_seconds=2, max_delay_seconds=5, b_force=True)
        elem_login.send_keys(keys.RETURN)
    except Exception as e:  # nosec B110 - best-effort login-by-name-field attempt; the code below explicitly falls back to find_element_by_xpath, and if elem_login stays None it is logged and reported as an error a few lines down
        logger.debug("find_element_by_name login attempt failed, will try xpath fallback: %s", e)
    if elem_login is None:
        try:
            # `login` is a module-level global the caller sets via init(); str() keeps the xpath
            # well-formed (and the lookup merely failing) instead of raising AttributeError out of
            # the fallback when it was never configured.
            elem_login = find_element_by_xpath(drv, "//div[text()='" + str(login).lower() + "']")
        except Exception as e:  # nosec B110 - best-effort xpath fallback for locating the login element; if elem_login is still None afterward it is explicitly checked and logged as an error two lines below
            logger.debug("find_element_by_xpath login fallback failed: %s", e)
    if elem_login is None:
        logger.error("Could not login to %s: elem_login %s not located.", target, login_input_name)
        return False

    pythonlib.imitate_delay(min_delay_seconds=2, max_delay_seconds=5, b_force=True)
    elem_pwd = None
    try:
        elem_pwd = find_element_by_name(drv, password_input_name)
        elem_pwd.send_keys(keys.CONTROL, "a")
        elem_pwd.send_keys(keys.DELETE)
        elem_pwd.send_keys(pwd or "")
    except Exception as e:  # nosec B110 - best-effort password-field lookup/entry; if elem_pwd stays None it is explicitly checked and logged as an error two lines below
        logger.debug("find_element_by_name password attempt failed: %s", e)
    if elem_pwd is None:
        logger.error("Could not login to %s: elem_pwd %s not located.", target, password_input_name)  # audit-exempt: credential_shaped_log_arg -- password_input_name is the NAME of a form field, not its value
        return False

    pythonlib.imitate_delay(min_delay_seconds=0, max_delay_seconds=3, b_force=True)
    elem_pwd.send_keys(keys.RETURN)

    pythonlib.imitate_delay(min_delay_seconds=5, max_delay_seconds=15, b_force=True)

    title = drv.title
    if not _shows(successful_login_signs, title):
        logger.critical("Can't login to %s,got page %s", target, title)
        return False
    logger.info("Logged in to %s", target)
    return True


def _check_login_state(keys: Any) -> bool:
    """Return True when the page shows a successful login, submitting credentials first if a logout sign is shown."""
    drv = cast("WebDriver", browser)
    if _shows("Cloudflare", drv.title):
        logger.warning("Ddos or captcha protection on %s. Waiting for operator to solve it...", target)
        sleep(_LOGIN_WAIT_SECONDS)

    if _shows(logout_signs, drv.title):
        return _submit_credentials(keys)
    if not successful_login_signs:
        logger.warning("successful_login_signs is not set, so it cannot be told whether %s is logged in, and no cookies are taken", target)
    return _shows(successful_login_signs, drv.title)


def _collect_required_cookies(cookies_vals: dict) -> Optional[Any]:
    """Read every required cookie into ``cookies_vals``; return the name of the first one that the browser does not have, or None."""
    drv = cast("WebDriver", browser)
    for c in required_cookies:
        cook = drv.get_cookie(c)
        if cook is None:
            return c
        cookies_vals[c] = cook.get("value")
    return None


def _publish_cookies(cookies_vals: dict, default_headers: bool) -> None:
    """Store the cookie string in ``TheCookies`` and, when ``default_headers``, rebuild the global ``headers``."""
    global TheCookies, headers
    drv = cast("WebDriver", browser)
    TheCookies = ""
    for cookie, val in cookies_vals.items():
        TheCookies = TheCookies + cookie + "=" + str(val) + "; "

    if default_headers:
        # A copy, not the shared global: mutating basic_headers in place left the documented
        # neutral default header set permanently carrying the last session's cookie and
        # Bearer token, and leaked them to every other consumer of it.
        headers = dict(basic_headers)
        # Drop any authorization inherited from a previous login: without this, a session
        # that yields no oauth2_global_js_token keeps sending the PREVIOUS account's token.
        headers.pop("authorization", None)
        if use_real_useragent:
            headers["user-agent"] = drv.execute_script("return navigator.userAgent;")

        headers["cookie"] = TheCookies
        if "oauth2_global_js_token" in cookies_vals:
            headers["authorization"] = "Bearer " + str(cookies_vals["oauth2_global_js_token"])


def LoginAndGetCookies(
    default_headers: bool = True,
    seconds_to_sleep_on_error: int = 60,
    restart_on_no_cookie: bool = False,
    _max_restart_attempts: int = 50,
) -> bool:
    """
    Ensures Selenium is started
    Logins, if not logged in already (detected by opening a home page)
    Extracts (or updates) desired cookies from Selenium browser instance into global headers dict.

    Returns True only if the page shows one of ``successful_login_signs`` and the browser has every cookie of ``required_cookies``. While one of them is
    missing, all of this is repeated after ``seconds_to_sleep_on_error`` seconds, in a new browser if ``restart_on_no_cookie`` is set, and RuntimeError is
    raised if it is still missing after ``_max_restart_attempts`` repetitions (which is not meant to be passed by external callers).
    """
    if home_page is None:
        raise ValueError("pyutilz.web.browser.home_page must be set (e.g. `browser.home_page = url`) before calling LoginAndGetCookies()")

    from selenium.webdriver.common.keys import Keys

    attempt = 0
    while True:
        _ensure_browser()
        if not _navigate_home(home_page) or not _check_login_state(Keys):
            return False
        cookies_vals = fixed_cookies.copy()  # loop-invariant-ok: each attempt fills its own copy
        missing = _collect_required_cookies(cookies_vals)
        if missing is None:
            _publish_cookies(cookies_vals, default_headers)
            return True
        if attempt >= _max_restart_attempts:
            raise RuntimeError(f"LoginAndGetCookies: exceeded {_max_restart_attempts} restart attempts without obtaining required cookie {missing!r} for {target}")
        attempt += 1
        logger.error(  # audit-exempt: unthrottled_hot_loop_log -- at most _max_restart_attempts times, with a pause after each
            "Unexpected: required cookie %s is missing when getting cookies from %s. Sleeping %s seconds...",
            missing,
            target,
            seconds_to_sleep_on_error,
        )
        sleep(seconds_to_sleep_on_error)
        if restart_on_no_cookie:
            logger.warning("Trying to restart Selenium...")  # audit-exempt: unthrottled_hot_loop_log -- as above
            close_browser()
