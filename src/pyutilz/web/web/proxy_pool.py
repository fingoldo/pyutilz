"""Proxy-pool primitives: building a ``requests``-style proxies dict, recording last-use/failure
timestamps, picking an eligible (not recently used/failed) port, and recognising a server-side
rotating gateway.

Named ``proxy_pool`` rather than ``proxies`` on purpose: the package exposes a mutable
``proxies`` global, and a submodule of that name would be bound over it as a package attribute
by ordinary import machinery.
"""

from datetime import datetime, timezone
from typing import Any, NamedTuple, Optional, Tuple, cast
from urllib.parse import quote, urlsplit

from ..exceptions import NoFreeProxyError
from ._common import joblib_hash, logger

# See ipinfo.py for why the parent is reached through `import <parent> as _facade` rather than a
# from-import: cycle survival plus patchability of ``make_proxies_dict``/``sleep``/``random``.
import pyutilz.web.web as _facade


class _ProxySettings(NamedTuple):
    """The account, the gateway and the range of ports that proxies are drawn from."""

    user: Optional[str] = None
    password: Optional[str] = None
    server: Optional[str] = None
    min_port: Optional[Any] = None  # the ports come as numbers or as text, see the package state
    max_port: Optional[Any] = None
    port: Optional[Any] = None  # fixed; None draws one from the range
    type: Optional[str] = None


def _settings_in_force() -> _ProxySettings:
    """The proxy settings of the package state. The caller holds ``_state_lock``, so that all of them come from one ``set_proxy`` or ``connect``."""
    return _ProxySettings(
        _facade.proxy_user,
        _facade.proxy_pass,
        _facade.proxy_server,
        _facade.proxy_min_port,
        _facade.proxy_max_port,
        _facade.proxy_port,
        _facade.proxy_type,
    )


def _draw_proxy(settings: _ProxySettings, **options: Any) -> dict:
    """A proxy from ``settings``, which name a server, within the limits of ``set_params``; ``options`` go to :func:`get_new_smartproxy` as they are.

    Raises :class:`NoFreeProxyError` when ``set_params`` limits the wait and no proxy came free in that time.
    """
    proxies: dict = _facade.get_new_smartproxy(
        settings.user,
        settings.password,
        cast(str, settings.server),
        int(settings.min_port) if settings.min_port is not None else 20001,
        int(settings.max_port) if settings.max_port is not None else 37960,
        last_used_dict=_facade.last_used_dict,
        min_idle_interval_minutes=_facade.min_idle_interval_minutes if _facade.min_idle_interval_minutes is not None else 0,
        failed_dict=_facade.failed_dict,
        min_failed_idle_interval_minutes=_facade.min_failed_idle_interval_minutes if _facade.min_failed_idle_interval_minutes is not None else 60 * 24,
        proxy_port=settings.port,
        proxy_type=settings.type if settings.type is not None else "http",
        max_wait_seconds=_facade.max_proxy_wait_seconds,
        **options,
    )
    return proxies


def _port_of(proxies: Optional[dict]) -> Optional[int]:
    """The port of the gateway in a ``requests``-style proxies dict, or None when it does not say."""
    try:
        return urlsplit(str((proxies or {}).get("https") or "")).port
    except ValueError:  # best-effort: not a URL, so there is no port to avoid
        return None


def set_proxy_last_use_time(last_used_dict: Optional[dict], proxies: Optional[dict]) -> None:
    """Record the current UTC time as the last-use timestamp for ``proxies`` (keyed by its joblib hash) in ``last_used_dict``, if it's a dict.

    Nothing is recorded for None, which stands for a request that went out without a proxy.
    """
    if isinstance(last_used_dict, dict) and proxies is not None:
        last_used_dict[joblib_hash(proxies)] = datetime.now(timezone.utc).replace(tzinfo=None)  # naive-UTC is this module's public dict-timestamp convention (see get_new_smartproxy/tests, which store/compare naive-UTC values); switching to aware would break subtraction against caller-supplied entries


def make_proxies_dict(proxy_user: Optional[str], proxy_pass: Optional[str], proxy_server: str, proxy_port: int, proxy_type: str = "https") -> dict:
    """Build a ``requests``-style ``{"http": ..., "https": ...}`` proxy URL dict from the given credentials/server/port/scheme.

    The user name and the password are given as they are, not percent-encoded: characters that mean something in a URL (``/``, ``#``, ``@``, ``%``) are
    encoded here. Unencoded, a ``/`` or ``#`` in the password makes the URL invalid, and the error text then shows the password.
    """
    address = f"{proxy_server}:{proxy_port}"
    if proxy_user and proxy_pass:
        address = f"{quote(str(proxy_user), safe='')}:{quote(str(proxy_pass), safe='')}@{address}"
    url = f"{proxy_type}://{address}"  # url-part-ok: the credentials are quoted above; server and port come from the caller as they are meant
    return {"http": url, "https": url}


def get_new_smartproxy(
    proxy_user: Optional[str],
    proxy_pass: Optional[str],
    proxy_server: str,
    proxy_min_port: int = 20001,
    proxy_max_port: int = 37960,
    job_desc: str = "",
    last_used_dict: Optional[dict] = None,
    min_idle_interval_minutes: float = 0,
    failed_dict: Optional[dict] = None,
    min_failed_idle_interval_minutes: float = 60 * 24,
    warn_after_n_failures: int = 5,
    delay: int = 5,
    proxy_port: Optional[int] = None,
    proxy_type: str = "http",
    verbose: bool = False,
    max_wait_seconds: Optional[float] = None,
    avoid_port: Optional[int] = None,
) -> dict:
    """Pick a proxy (random port within ``[proxy_min_port, proxy_max_port]`` unless ``proxy_port`` is fixed) that hasn't been touched recently per ``last_used_dict``/``failed_dict``.

    Keeps re-rolling a random port and sleeping ``delay`` seconds every ``warn_after_n_failures``
    attempts until an eligible (not recently used/failed within ``min_idle_interval_minutes``)
    proxy dict is found, then returns it. Blocks indefinitely if ``max_wait_seconds`` is None
    (the default, preserving historical behaviour) and no proxy in the range is ever eligible --
    a real risk for a fixed/single-proxy pool (e.g. ``proxy_port`` fixed, or
    ``proxy_min_port == proxy_max_port``, the exact "server-side rotation" pattern
    :func:`is_rotating_proxy` recognizes) after one block marks the sole candidate
    "touched" for up to ``min_failed_idle_interval_minutes`` (default 24h). A wait is always
    logged (not gated on ``verbose``), its beginning as a warning,
    specifically so a stuck wait is diagnosable from logs alone; pass ``max_wait_seconds`` to
    raise :class:`~pyutilz.web.exceptions.NoFreeProxyError` (a :class:`TimeoutError`) instead of blocking forever once that budget is exhausted.

    ``avoid_port`` is a port that has just given trouble: another one is drawn as long as the range has one that is free.
    """
    if failed_dict is None:
        failed_dict = {}
    if last_used_dict is None:
        last_used_dict = {}
    n = 0
    waiting = False
    wait_started_at: Optional[datetime] = None
    # Captured once: rebinding the `proxy_port` PARAMETER inside the loop froze the first random
    # draw forever, so the "keeps re-rolling a random port" contract above never held.
    fixed_port = proxy_port
    while True:
        # Refreshed every iteration: the loop sleeps `delay` seconds every warn_after_n_failures
        # attempts, and with now_time captured once before the loop that wall time was invisible to
        # the eligibility test below -- a cooldown could never expire while the function waited for
        # it, so a single-candidate pool (proxy_min_port == proxy_max_port, or a fixed proxy_port)
        # blocked forever after one transient failure even once the cooldown genuinely elapsed.
        now_time = datetime.now(timezone.utc).replace(tzinfo=None)  # naive-UTC, matching the caller-supplied last_used_dict/failed_dict convention (see set_proxy_last_use_time)
        # ----------------------------------------------------------------------------------------------------------------------------
        # Get random port
        # ----------------------------------------------------------------------------------------------------------------------------
        proxy_port = _pick_port(fixed_port, proxy_min_port, proxy_max_port, avoid_port)

        proxies: dict = _facade.make_proxies_dict(proxy_user, proxy_pass, proxy_server, proxy_port, proxy_type)

        proxy_key = joblib_hash(proxies)
        # Check if it's allowed for immediate use by the policies
        policies = ((failed_dict, min_failed_idle_interval_minutes), (last_used_dict, min_idle_interval_minutes))
        if not _is_on_cooldown(proxy_key, now_time, policies, verbose, proxy_server, proxy_port):
            if verbose:
                logger.info("Got new proxy: %s:%s", proxy_server, proxy_port)  # audit-exempt: credential_shaped_log_arg -- logs a proxy host and port, not a credential
            return proxies
        n = n + 1
        if n > warn_after_n_failures:
            n = 0
            if avoid_port is not None:
                avoid_port = None  # the others are resting; the port that gave trouble is still better than a wait
                continue
            # Unconditional, not gated on verbose=True: every real call site in this module
            # invokes get_new_smartproxy() (directly or via set_proxy()) with the default
            # verbose=False, so this was previously the ONLY diagnostic signal available for
            # a stuck wait -- and it never fired, making an indefinite hang undiagnosable
            # from logs alone (the only other symptom being a silent sleep(delay) every ~5
            # attempts with no output at all).
            (logger.info if waiting else logger.warning)(
                "Could not get an untouched proxy%s after %d attempts, sleeping %s sec.",
                "" if job_desc == "" else " for " + job_desc,
                warn_after_n_failures + 1,
                delay,
            )
            waiting = True
            wait_started_at = _wait_budget_step(wait_started_at, max_wait_seconds, proxy_min_port, proxy_max_port, min_idle_interval_minutes)
            _facade.sleep(_wait_step(delay, wait_started_at, max_wait_seconds))


def _pick_port(fixed_port: Optional[int], proxy_min_port: int, proxy_max_port: int, avoid_port: Optional[int] = None) -> int:
    """Return ``fixed_port`` when given, otherwise a random port within ``[proxy_min_port, proxy_max_port]``, other than ``avoid_port`` if there is one."""
    if fixed_port is not None:
        return fixed_port
    first, last = int(proxy_min_port), int(proxy_max_port)
    n_ports = last - first + 1
    skips_one = avoid_port is not None and n_ports > 1 and first <= avoid_port <= last
    if skips_one:
        n_ports -= 1
    port = first + int(_facade.random() * n_ports)  # nosec B311 - non-cryptographic random port pick within an allowed proxy port range, for load spreading, not security-sensitive
    return port + 1 if skips_one and avoid_port is not None and port >= avoid_port else port


def _is_on_cooldown(
    proxy_key: str,
    now_time: datetime,
    policies: Tuple[Tuple[Optional[dict], float], ...],
    verbose: bool,
    proxy_server: str,
    proxy_port: int,
) -> bool:
    """True when any ``(last_used_dict, min_interval_minutes)`` policy still has ``proxy_key`` inside its cooldown."""
    for dict_to_check, min_interval in policies:
        if dict_to_check is not None and proxy_key in dict_to_check:
            # A failed proxy has its own (much longer) cooldown; comparing it against
            # min_idle_interval_minutes (default 0) handed a just-blocked exit IP straight back.
            if (now_time - dict_to_check[proxy_key]).total_seconds() / 60 < min_interval:
                if verbose:
                    logger.info("Skipping proxy %s:%s, touched recently", proxy_server, proxy_port)  # audit-exempt: credential_shaped_log_arg -- logs a proxy host and port, not a credential
                return True
    return False


def _wait_budget_step(
    wait_started_at: Optional[datetime],
    max_wait_seconds: Optional[float],
    proxy_min_port: int,
    proxy_max_port: int,
    min_idle_interval_minutes: float,
) -> Optional[datetime]:
    """Start the wait clock on first call; raise NoFreeProxyError once ``max_wait_seconds`` has elapsed since then."""
    if max_wait_seconds is None:
        return wait_started_at
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # naive-UTC, matches now_time's convention above
    if wait_started_at is None:
        return now
    if (now - wait_started_at).total_seconds() >= max_wait_seconds:
        raise NoFreeProxyError(
            f"get_new_smartproxy: no eligible proxy found within {max_wait_seconds}s "
            f"(pool [{proxy_min_port}, {proxy_max_port}] may be exhausted or too small "
            f"for min_idle_interval_minutes={min_idle_interval_minutes})"
        )
    return wait_started_at


def _wait_step(delay: float, wait_started_at: Optional[datetime], max_wait_seconds: Optional[float]) -> float:
    """``delay``, or what is left of the wait when that is less."""
    if max_wait_seconds is None or wait_started_at is None:
        return delay
    waited = (datetime.now(timezone.utc).replace(tzinfo=None) - wait_started_at).total_seconds()  # naive-UTC, as above
    return max(0.0, min(delay, max_wait_seconds - waited))


def is_rotating_proxy(proxy_server: dict) -> Optional[bool]:
    """Return True if ``proxy_server`` config identifies Smartproxy's DC gateway with a fixed (non-range) port, i.e. a server-side auto-rotating proxy; otherwise None."""
    # {"PROXY_HOST": "gate.dc.smartproxy.com","PROXY_MIN_PORT": 20001,"PROXY_MAX_PORT": 37960}
    if proxy_server.get("PROXY_HOST", "").lower() == "gate.dc.smartproxy.com":
        if proxy_server.get("PROXY_MIN_PORT") == 20000:
            if proxy_server.get("PROXY_MAX_PORT") == 20000:
                return True
    return None
