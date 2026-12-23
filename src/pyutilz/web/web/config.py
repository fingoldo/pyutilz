"""Configuration entry points that install the package-level scraping state: session reset
(``init_vars``), proxy credentials/ports (``connect``/``set_proxy``) and throttling parameters
(``set_params``).

Every global these write lives on the package object, so they are assigned through ``_facade``
rather than with a ``global`` statement -- that is what makes ``pyutilz.web.web.sess`` and friends
observable (and patchable) from the outside exactly as they were before the split.
"""

from typing import Any, Optional

from ._common import _close_session, logger
from .proxy_pool import _draw_proxy, _ProxySettings

# See ipinfo.py for why the parent is reached through `import <parent> as _facade`.
import pyutilz.web.web as _facade


def init_vars() -> None:
    """Reset the module-level session state (session, IP-query counter, headers, proxies, timeout) to defaults."""
    # Regression fix: the old Session (a requests.Session owns a urllib3 connection pool --
    # potentially several open keep-alive sockets) was previously just dropped here with no
    # .close(), leaking its connection pool every time init_vars() runs (e.g. every
    # web.connect() call, including FileMaker's two-calls-per-authentication pattern).
    #
    # Regression fix (meta-test-driven finding, proactive lock-discipline audit): these globals
    # used to be reset here with no lock, unlike get_url()'s snapshot read of the same sess/
    # proxies/headers globals (which does take _state_lock) -- a concurrent get_url() call could
    # observe a torn mix of old and new state. The lock only needs to cover the state mutation,
    # not old_sess.close() (an I/O call with no reason to hold the lock during it).
    with _facade._state_lock:
        old_sess = _facade.sess
        _facade.sess = None
        _facade.num_ip_queries = 0
        _facade.template_headers = None
        _facade.headers = {}
        _facade.proxies = None
        _facade.timeout = 10
    _close_session(old_sess)
    logger.debug("Session cleared")


def connect(  # unused-ok: Deliberate **kwargs sink so a caller forwarding a wider settings dict is not rejected; only the m_* names are configuration this function ow
    m_proxy_user: Optional[str] = None,
    m_proxy_pass: Optional[str] = None,
    m_proxy_server: Optional[str] = None,
    m_proxy_min_port: Optional[str] = None,
    m_proxy_max_port: Optional[str] = None,
    m_template_headers: Optional[Any] = None,
    m_timeout: Optional[int] = 10,
    m_proxy_port: Optional[str] = None,
    m_proxy_type: str = "http",
    **kwargs,  # unused-ok: Deliberate **kwargs sink so a caller forwarding a wider settings dict is not rejected; only the m_* names are configurat
) -> None:
    """Reset session state and set the module-level proxy/header/timeout config from the ``m_*`` arguments (used to configure proxy credentials before fetching)."""
    _facade.init_vars()
    # Regression fix (meta-test-driven finding, proactive lock-discipline audit): this used to
    # write proxy_user/proxy_pass/proxy_server/etc. with no lock, unlike set_proxy()'s write of
    # the identical field group (which does take _state_lock) and get_url()'s locked read of it.
    with _facade._state_lock:
        _store_proxy_settings(_ProxySettings(m_proxy_user, m_proxy_pass, m_proxy_server, m_proxy_min_port, m_proxy_max_port, m_proxy_port, m_proxy_type))
        _facade.template_headers = m_template_headers
        _facade.timeout = m_timeout


def _store_proxy_settings(settings: _ProxySettings) -> None:
    """Put ``settings`` into the package state. The caller holds ``_state_lock``, so that nobody reads half of them."""
    (
        _facade.proxy_user,
        _facade.proxy_pass,
        _facade.proxy_server,
        _facade.proxy_min_port,
        _facade.proxy_max_port,
        _facade.proxy_port,
        _facade.proxy_type,
    ) = settings


def set_proxy(
    m_proxy_user: Optional[str] = None,
    m_proxy_pass: Optional[str] = None,
    m_proxy_server: Optional[str] = None,
    m_proxy_min_port: Optional[int] = None,
    m_proxy_max_port: Optional[int] = None,
    m_proxy_port: Optional[int] = None,
    m_proxy_type: str = "http",
) -> None:
    """Set module-level proxy credentials/port range and immediately obtain a fresh proxy from ``get_new_smartproxy``, storing it in the module-level ``proxies`` dict.

    The user name and the password are given as they are, not percent-encoded (see ``make_proxies_dict``).

    Raises ValueError if ``m_proxy_user``, ``m_proxy_pass`` or ``m_proxy_server`` is None, and :class:`~pyutilz.web.exceptions.NoFreeProxyError` when
    ``set_params`` limits the wait for a proxy and none came free. After either, the settings that were in force before still are.
    """
    if m_proxy_user is None or m_proxy_pass is None or m_proxy_server is None:
        raise ValueError("set_proxy: proxy_user, proxy_pass and proxy_server are required (got None)")
    settings = _ProxySettings(m_proxy_user, m_proxy_pass, m_proxy_server, m_proxy_min_port, m_proxy_max_port, m_proxy_port, m_proxy_type)
    new_proxies = _draw_proxy(settings)
    with _facade._state_lock:
        _store_proxy_settings(settings)
        _facade.proxies = new_proxies


def set_params(
    m_delay: Optional[int] = 0,
    m_max_ip_queries: Optional[int] = 0,
    m_last_used_dict: Optional[dict] = None,
    m_min_idle_interval_minutes: Optional[int] = None,
    m_failed_dict: Optional[dict] = None,
    m_min_failed_idle_interval_minutes: Optional[int] = None,
    m_max_proxy_wait_seconds: Optional[float] = None,
) -> None:
    """Set module-level rate-limiting/throttling parameters: inter-request delay, max IP queries per session, and the proxy-touched/proxy-failed tracking dicts and idle intervals.

    ``m_max_proxy_wait_seconds`` limits each wait for a proxy that is neither resting nor failed. After that ``set_proxy`` raises, and ``get_url`` counts a
    failed attempt. Without a limit (the default) a pool of one port waits after a block for as long as that port rests, a day unless
    ``m_min_failed_idle_interval_minutes`` says otherwise.
    """
    _facade.delay = m_delay
    _facade.max_ip_queries = m_max_ip_queries
    _facade.last_used_dict = m_last_used_dict
    _facade.min_idle_interval_minutes = m_min_idle_interval_minutes
    _facade.failed_dict = m_failed_dict
    _facade.min_failed_idle_interval_minutes = m_min_failed_idle_interval_minutes
    _facade.max_proxy_wait_seconds = m_max_proxy_wait_seconds
