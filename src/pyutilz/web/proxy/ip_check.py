"""IP verification utilities for proxy providers.

Shared helpers that work with any HTTP client (``requests``, ``curl_cffi``,
``httpx``, etc.) as long as it has a ``.get(url, **kwargs)`` returning an
object with a ``.text`` attribute.
"""

from __future__ import annotations

import ipaddress
import logging
import sys
from typing import Any, Dict, List, Optional, Tuple

from pyutilz.core import jsonlib
from pyutilz.web.exceptions import ProxyCheckError

_log = logging.getLogger(__name__)

_json_loads = jsonlib.loads
_JSONDecodeError = jsonlib.JSONDecodeError

__all__ = [
    "IP_CHECK_URLS",
    "parse_ip_response",
    "get_ip",
    "check_ip_matches_real",
    "verify_proxy_ip",
]

IP_CHECK_URLS = [
    "https://httpbin.org/ip",
    "https://api.ipify.org?format=json",
    "https://ifconfig.me/ip",
]


def _first_address(text: str) -> str:
    """The first of a comma-separated list if it is an IP address, else ``"?"``: an error code such as ``503`` in the body is not one."""
    candidate = text.split(",")[0].strip()
    try:
        ipaddress.ip_address(candidate)
    except ValueError:  # best-effort: "?" is the documented answer for what is not an address
        return "?"
    return candidate


def parse_ip_response(text: str) -> str:
    """Extract IP from various IP-check service response formats.

    Handles JSON (``{"origin": "..."}`` or ``{"ip": "..."}``) and raw text.
    Comma-separated IPs (load-balanced httpbin) are split, first IP returned.
    Anything that is not an IP address gives ``"?"``.

    >>> parse_ip_response('{"origin": "1.2.3.4"}')
    '1.2.3.4'
    >>> parse_ip_response('{"origin": "1.2.3.4, 5.6.7.8"}')
    '1.2.3.4'
    >>> parse_ip_response("9.10.11.12\\n")
    '9.10.11.12'
    """
    body = text.strip()
    if body.startswith("{"):
        try:
            data = _json_loads(body)
            raw = data.get("origin") or data.get("ip")  # audit-exempt: default_via_or -- empty origin means unset; falling back to the ip field is the intended chain
            # `raw` can be missing/falsy/non-string (e.g. {"origin": null}, {"origin": ""}). Falling back
            # to the raw JSON body text then meant that a garbage/JSON-blob string (equal to neither "?"
            # nor real_ip) reached check_ip_matches_real() as a false-positive "proxy works, IP differs"
            # result. "?" is the same sentinel get_ip() already uses for "unreachable", so the caller
            # correctly treats this the same as every other unusable-response case.
            return _first_address(raw) if isinstance(raw, str) else "?"
        except (_JSONDecodeError, ValueError) as exc:  # audit-exempt: non_neutral_except_fallback -- "?" is the documented answer for a text without an address
            _log.debug("parse_ip_response: the body looks like JSON and is not: %s: %s", type(exc).__name__, exc)
            return "?"
    # Checked here as well: a gateway or captive intermediary answering with an HTML error page
    # ("<html>...503 Service Unavailable...") had that whole string returned as "the exit IP", and
    # check_ip_matches_real() then reported True ("differs from the real IP, proxy works") for a
    # proxy that is dead or leaking.
    return _first_address(body)


def get_ip(session_or_requests: Any, prx: Optional[Dict[str, str]] = None, *, timeout: int = 10) -> str:
    """Try :data:`IP_CHECK_URLS` in order, return first successful IP or ``'?'``."""
    kwargs: Dict[str, Any] = {"timeout": timeout}
    if prx is not None:
        kwargs["proxies"] = prx
    failures: List[Tuple[str, BaseException]] = []
    for url in IP_CHECK_URLS:
        try:
            r = session_or_requests.get(url, **kwargs)
            # No status check at all previously: a 503/407 error BODY was parsed as the exit IP.
            # getattr + isinstance(int), because this module's contract is "any HTTP client object
            # with .get(...) returning something with .text" -- a response object that does not
            # report an integer status (a minimal client, a test double) is not second-guessed
            # here; only a real, stated non-200 is rejected.
            status = getattr(r, "status_code", None)
            if isinstance(status, int) and status != 200:
                failures.append((url, RuntimeError(f"HTTP {status}")))
                continue
            ip = parse_ip_response(r.text)
            if ip == "?":
                failures.append((url, RuntimeError("unparseable IP response")))
                continue
            return ip
        except Exception as e:
            # Regression fix: this module's own docstring promises "any HTTP client (requests,
            # curl_cffi, httpx, etc.)" -- but (OSError, ValueError, KeyError) only actually
            # covers requests/curl_cffi (both raise OSError subclasses); httpx's exceptions
            # (HTTPError and its subclasses ConnectError/TimeoutException/etc.) subclass plain
            # Exception directly, verified against the installed httpx package. An httpx client
            # hitting a transient failure on the FIRST url would previously propagate uncaught
            # instead of falling through to try the next IP_CHECK_URLS entry as documented. The
            # function already degrades gracefully to "?" if every URL fails, so a blanket catch
            # here is safe.
            failures.append((url, e))
            continue
    # Regression fix: per-URL failures were completely silent -- if EVERY IP-check provider
    # failed, the caller only ever saw "?" with no trace of why (DNS/proxy/timeout/etc), matching
    # the same "fault-isolated but invisible when ALL isolated attempts fail" shape fixed
    # elsewhere this round (see openrouter_provider._health's aggregated health-check logging).
    if failures:
        _log.warning("get_ip: all %d IP-check provider(s) failed, e.g. %s: %s", len(failures), failures[0][0], failures[0][1])
    return "?"


def check_ip_matches_real(
    ip: str,
    real_ip: str,
    lib_name: str,
    *,
    exit_on_fail: bool = False,
) -> bool:
    """Return ``True`` if proxy works (IP differs from real).

    Returns ``False`` if the proxy leaks the real IP or all IP-check services
    are unreachable.  Calls ``sys.exit()`` when *exit_on_fail* is True.

    With a *real_ip* of ``"?"`` (the address without the proxy could not be found out) there is nothing to compare with: the result is
    ``True``, because something answered through the session, and a WARNING says that it is not verified whether that was the proxy.
    """
    problem = _proxy_problem(ip, real_ip, lib_name)
    if problem is not None:
        if exit_on_fail:
            sys.exit(problem)
        _log.error(problem)
        return False
    if real_ip == "?":
        _log.warning("[PROXY] %s: NOT VERIFIED, the address without the proxy is unknown: proxy=%s", lib_name, ip)
    else:
        _log.info("[PROXY] OK  %-10s: real=%s  proxy=%s", lib_name, real_ip, ip)
    return True


def _proxy_problem(ip: str, real_ip: str, lib_name: str) -> Optional[str]:
    """What is wrong with a session that is seen as *ip* from outside, or None."""
    if ip == "?":
        return f"[PROXY] {lib_name} via proxy FAILED: all IP check services unreachable"
    if ip == real_ip:
        return f"[PROXY] ERROR: {lib_name} returns real IP {real_ip} -- proxy not working!"
    return None


def verify_proxy_ip(
    proxy_session: Any,
    *,
    no_proxy_session: Any = None,
    lib_name: str = "proxy",
    exit_on_fail: Optional[bool] = None,
    real_ip: Optional[str] = None,
) -> bool:
    """High-level proxy verification: compare proxy IP vs real IP.

    Raises :class:`~pyutilz.web.exceptions.ProxyCheckError` when the proxy does not work, so that a program which ignores the result does
    not go on with its own address. See :func:`check_ip_matches_real` for the case in which the real address cannot be found out.

    Parameters
    ----------
    proxy_session
        HTTP client configured to use the proxy.
    no_proxy_session
        HTTP client without proxy (to detect real IP).  If *None*,
        caller must provide *real_ip*.
    lib_name
        Label for log messages (e.g. ``"curl_cffi"``, ``"requests"``).
    exit_on_fail
        What to do on failure instead of raising: *True* ends the program with ``sys.exit()``, *False* logs the failure and returns ``False``.
    real_ip
        Pre-fetched real IP.  If *None*, fetched via *no_proxy_session*.
    """
    if real_ip is None:
        if no_proxy_session is None:
            raise ValueError("Provide either no_proxy_session or real_ip")
        real_ip = get_ip(no_proxy_session)
    proxy_ip = get_ip(proxy_session)
    if exit_on_fail is None:
        problem = _proxy_problem(proxy_ip, real_ip, lib_name)
        if problem is not None:
            raise ProxyCheckError(problem)
    return check_ip_matches_real(proxy_ip, real_ip, lib_name, exit_on_fail=bool(exit_on_fail))
