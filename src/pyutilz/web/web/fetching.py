"""The retrying, proxy-rotating, session-managing HTTP fetch loop (``get_url``) plus the session
rotation (``get_new_session``) and block-handling (``handle_blocking``) it drives."""

import http
import ssl
from dataclasses import dataclass as _dataclass
from typing import TYPE_CHECKING, Any, Iterator, NamedTuple as _NamedTuple, Optional, Sequence

# Imported for the ``Optional[requests.Response]`` return annotation on get_url() only -- every
# actual call goes through ``_facade.requests`` so that patching ``pyutilz.web.web.requests``
# (which tests do, to swap in a mock Session factory) is honoured here.
if TYPE_CHECKING:  # runtime calls go through _facade.requests
    import requests

from ..url_guard import is_credential_header
from .downloads import follow_redirects
from pyutilz.core._optional import require
from pyutilz.text.secrets_scrub import log_excerpt, redact_secrets

from ..exceptions import NoFreeProxyError, OutcomeUnknownError, WebError
from ._common import _close_session, _missing_bytes, logger
from .proxy_pool import _draw_proxy, _port_of, _ProxySettings, _settings_in_force

# See ipinfo.py for why the parent is reached through `import <parent> as _facade`.
import pyutilz.web.web as _facade

# What ``b_random_ua=True`` sends. It is the same every time: a browser that was current when it was written, in place of the "python-requests" that many
# sites refuse.
_BROWSER_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_9_2) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/52.0.2762.73 Safari/537.36"

# Words in the text of an exception that point at the proxy, or at a connection that another proxy may not lose.
_PROXY_TROUBLE = ("proxy", "timed out", "bad handshake", "connection broken", "sslerror")


class _FetchSnapshot(_NamedTuple):
    """Module-state values captured under ``_state_lock`` for one attempt of ``get_url``."""

    sess: Any = None
    proxies: Optional[dict] = None  # what the request goes through: None when the caller wants no proxy
    headers: Optional[dict] = None
    settings: _ProxySettings = _ProxySettings()


@_dataclass(frozen=True)
class _RequestCtx:
    """Per-call configuration of ``get_url`` shared by its response and exception handlers."""

    url: str
    target: str
    params: Optional[dict]
    data: Optional[dict]
    json: Optional[dict]
    verbose: bool
    b_random_ua: bool
    b_use_proxy: bool
    quit_on_blocking: bool
    blocking_errors: Sequence
    blocking_statuses: Sequence
    retry_statuses: Sequence
    exit_statuses: Sequence
    ratelimiting_statuses: Sequence
    session_expired_statuses: Sequence
    ratelimited_sleep_interval: int
    ratelimited_proxy_sleep_interval: int
    idempotent: bool

    @property
    def name(self) -> str:
        """What a log line calls the request: the target that the caller has named, or else the address without the secrets in it."""
        return self.target if self.target else redact_secrets(self.url)


def _needs_new_session(b_use_proxy: bool) -> bool:
    """True when there is no session, when the present one was made without the proxy that is wanted now, or when it has used up its budget of requests."""
    with _facade._state_lock:
        if _facade.sess is None or (b_use_proxy and _facade.proxy_server and _facade.proxies is None):
            return True
        return bool((_facade.max_ip_queries or 0) > 0 and _facade.num_ip_queries > _facade.cur_max_ip_queries)


def _ensure_session(b_random_ua: bool, b_use_proxy: bool) -> None:
    """Create a new session when none exists or the per-session IP-query budget is spent."""
    # We are trying to fetch some url. Do we need to create new proxy session?
    if not _needs_new_session(b_use_proxy):
        return
    # One thread at a time: of all those that find the budget spent, the first makes the session and the others go on with it. Without the lock each of
    # them drew a proxy and closed the session of the one before.
    with _facade._rotation_lock:
        if not _needs_new_session(b_use_proxy):
            return
        # If there is no session yet or we have downloaded too many items within current session already
        _facade.get_new_session(b_random_ua=b_random_ua, b_use_proxy=b_use_proxy)
        if (_facade.max_ip_queries or 0) > 0:
            with _facade._state_lock:
                _facade.cur_max_ip_queries = int(  # nosec B311 - randomizes the per-session IP-query budget to avoid a fixed rotation pattern; non-cryptographic jitter, not a security control
                    (_facade.max_ip_queries or 0) * (0.6 + 0.4 * _facade.random())
                )
            logger.info("cur_max_ip_queries set to %d", _facade.cur_max_ip_queries)


def _drop_session(session: Any) -> None:
    """Close ``session`` and leave the package without one, so that the next request makes a new one first. Does nothing when it has been replaced already."""
    with _facade._state_lock:
        if session is None or _facade.sess is not session:
            return
        _facade.sess = None
    _close_session(session)


def _take_snapshot(b_use_proxy: bool) -> _FetchSnapshot:
    """Read the session, proxy and header state under ``_state_lock`` as one consistent snapshot."""
    with _facade._state_lock:
        # Regression fix: the except/ratelimiting branches used to read these proxy_* globals directly,
        # unprotected by _state_lock, unlike sess/proxies/headers -- a concurrent set_proxy() call (which DOES take
        # the lock for its writes) could interleave, producing a torn mix of old and new proxy fields (e.g. old
        # proxy_min_port paired with new proxy_type) passed to get_new_smartproxy().
        return _FetchSnapshot(_facade.sess, _facade.proxies if b_use_proxy else None, _facade.headers, _settings_in_force())


def _snapshot_with_session(b_random_ua: bool, b_use_proxy: bool) -> _FetchSnapshot:
    """The state for the next attempt, with a session in it."""
    snap = _FetchSnapshot()
    for _ in range(5):
        _ensure_session(b_random_ua, b_use_proxy)
        snap = _take_snapshot(b_use_proxy)
        if snap.sess is not None:
            break  # otherwise another thread has just dropped the session, because its address got blocked
    return snap


def _prepare_headers(
    custom_headers: Optional[dict],
    base_headers: Optional[dict],
    inject_headers: Optional[dict],
    sort_headers: bool,
    lowercase_headers: bool,
) -> Optional[dict]:
    """Pick the request headers (custom over session), apply injected headers, then sort and lowercase them."""
    headers_to_use = custom_headers if custom_headers else base_headers
    if inject_headers:
        if headers_to_use:
            headers_to_use = headers_to_use.copy()
        else:
            headers_to_use = {}
        for header, value in inject_headers.items():
            headers_to_use[header] = value

    if headers_to_use:
        if sort_headers:
            headers_to_use = dict(sorted(headers_to_use.items()))  # need this to avoid bot detection
        if lowercase_headers:
            headers_to_use = {key.lower(): value for key, value in headers_to_use.items()}
    return headers_to_use


def _pause(seconds: Optional[float]) -> None:
    """Sleep a random part of ``seconds``, so that requests do not come at a fixed pace; not at all for 0 or None."""
    if seconds is not None and seconds > 0:
        _facade.sleep(seconds * _facade.random())  # nosec B311 - random jitter on a pause between requests, not security-sensitive


def _rotate_proxy(ctx: _RequestCtx, snap: _FetchSnapshot) -> None:
    """Replace the proxy that this attempt went through by one on another port, unless another thread has replaced it since.

    The port that failed is only left out of this one draw. It is not put aside for as long as a blocked one: a timeout or a "too many requests" is as often
    the fault of the site, and an hour of trouble there would take every port of a small pool out of use for a day.
    """
    if ctx.verbose:
        logger.warning("Seems to be a bad proxy. Receiving new proxy for %s", ctx.name)
    if _facade.proxies is not snap.proxies:
        return
    try:
        new_proxies = _draw_proxy(snap.settings, avoid_port=_port_of(snap.proxies))
    except NoFreeProxyError as e:
        logger.warning("The proxy for %s stays as it is: %s", ctx.name, e)
        return
    # Regression fix: this assignment used to write straight to the module global with no lock, unlike every OTHER
    # write to `proxies` in this file (see get_new_session/set_proxy) -- two threads hitting a bad proxy around the
    # same time could race here, and whichever assignment landed last silently discarded the other thread's rotation.
    with _facade._state_lock:
        if _facade.proxies is snap.proxies:
            _facade.proxies = new_proxies


def _handle_request_exception(e: Exception, ctx: _RequestCtx, snap: _FetchSnapshot, n_attempt: int, n_attempts: int) -> None:
    """Log a failed attempt, rotate the proxy on proxy-related errors, then sleep the jittered retry delay if another attempt follows."""
    se = str(e)
    # Regression fix: this was the ONLY log statement for the exception, gated behind verbose=False (the default) --
    # every network exception across all max_retries attempts was completely silent, leaving only the generic
    # "Could not get url" warning at the very end with no information about *why* (DNS/TLS/proxy-auth/timeout).
    # verbose now controls only the extra report_params() request dump; the fetch error itself is always logged.
    # Masked, because the text of a network error names the address with its query string and the proxy with its password.
    logger.warning("get_url attempt %d/%d for %s failed: %s", n_attempt, n_attempts, redact_secrets(ctx.url), redact_secrets(se))
    se = se.lower()
    # When there was no free proxy to be had, the wait for one is over already; asking again would only repeat it.
    if any(sign in se for sign in _PROXY_TROUBLE) and not isinstance(e, NoFreeProxyError):
        if ctx.b_use_proxy and snap.settings.server:
            _rotate_proxy(ctx, snap)
    # Regression fix: this loop's only unconditional sleep() previously sat OUTSIDE the while loop (fires once, after
    # the loop exits) -- any exception not already covered by a sleep above (e.g. a bare ConnectionError whose message
    # matches none of the "proxy"/"timed out"/etc substrings) looped back to the top of `while` immediately,
    # firing up to max_retries requests back-to-back with zero backoff/jitter.
    if n_attempt < n_attempts and not isinstance(e, OutcomeUnknownError):
        _pause(_facade.delay)


def _handle_ratelimited(res: Any, ctx: _RequestCtx, snap: _FetchSnapshot, last: bool) -> None:
    """Back off after a rate-limit status, rotating the proxy first when one is in use. After the last attempt there is nothing to wait for."""
    if ctx.verbose:
        logger.warning("Ratelimited [%s] while getting url %s: %s", res.status_code, redact_secrets(ctx.url), log_excerpt(res.text))
    retry_after = None if last else _facade._parse_retry_after(res)
    if ctx.b_use_proxy and snap.settings.server:
        if not last:
            _pause(ctx.ratelimited_proxy_sleep_interval)
        _rotate_proxy(ctx, snap)
        # Rotating the proxy is not a backoff: without this the loop re-hits a 429-ing endpoint max_retries times
        # with no pause at all (the exception and generic-error branches already jitter the same way).
        if retry_after is not None:
            _facade.sleep(retry_after)
        elif not last:
            _pause(_facade.delay)
    elif not last:
        _facade.sleep(retry_after if retry_after is not None else ctx.ratelimited_sleep_interval)


def _handle_blocked(ctx: _RequestCtx, snap: _FetchSnapshot, last: bool) -> bool:
    """Leave the blocked session and proxy behind; return True when the retry loop should stop."""
    _facade.was_blocked = True
    if last or ctx.quit_on_blocking:
        # This call sends nothing more, so the new session is left to the next one: getting a proxy for it can take as long as the blocked ones rest.
        logger.warning("IP %s blocked for %s", _facade._redact_proxy_url((snap.proxies or {}).get("https")), ctx.name)
        _facade.set_proxy_last_use_time(_facade.failed_dict, snap.proxies)
        _drop_session(snap.sess)
        return True
    if _facade.sess is not snap.sess:
        # Another thread has made a new session since, as a rule because of the same block; one more would waste the proxy that it has drawn
        _facade.set_proxy_last_use_time(_facade.failed_dict, snap.proxies)
        _pause(_facade.delay)
        return False
    try:
        _facade.handle_blocking(ctx.target, b_random_ua=ctx.b_random_ua, b_use_proxy=ctx.b_use_proxy, proxies_used=snap.proxies)
    except NoFreeProxyError as e:
        logger.warning("No other proxy for %s: %s", ctx.name, e)
        _drop_session(snap.sess)  # the next attempt then has to draw a proxy before it sends anything, so it cannot go out through the blocked one again
    return False


def _handle_error_status(res: Any, ctx: _RequestCtx, snap: _FetchSnapshot, headers_to_use: Optional[dict], last: bool) -> bool:
    """Handle a non-OK status code; return True when the retry loop should stop."""
    shown_url = redact_secrets(ctx.url)
    if res.status_code in ctx.blocking_statuses:
        logger.info("Error %s while getting %s", res.status_code, shown_url)
        # Regression fix: this used to read the module-global `proxies` directly, unprotected by _state_lock, in a
        # function that otherwise takes pains to snapshot everything under the lock -- another unprotected read
        # alongside the unprotected writes fixed elsewhere in this function.
        _facade.report_params(ctx.url, snap.proxies, ctx.params, ctx.data, ctx.json, headers_to_use, _facade.timeout)
        return _handle_blocked(ctx, snap, last)
    if res.status_code in ctx.session_expired_statuses:
        logger.warning("Session expired while getting url=%s, code=%s, response=%s", shown_url, res.status_code, log_excerpt(res.text))
        return True
    if res.status_code in ctx.exit_statuses:
        if ctx.verbose:
            logger.info("status_code %s", res.status_code)
        return True
    if res.status_code in ctx.ratelimiting_statuses:
        _handle_ratelimited(res, ctx, snap, last)
        return False
    logger.warning("Error %s while getting url %s: %s", res.status_code, shown_url, log_excerpt(res.text))

    # if blocking or exit satuses are specified, we keep retrying on any error (after small pause), but for a request that must not be carried out twice
    if not ctx.idempotent or (len(ctx.blocking_statuses) == 0 and len(ctx.exit_statuses) == 0):
        # unless retry on this status is permitted explicitly
        if res.status_code not in ctx.retry_statuses:
            return True
    # A status explicitly listed in retry_statuses (or blocking_statuses/exit_statuses being non-empty, per the comment
    # above) previously looped back to retry immediately with no delay at all -- same thundering-herd gap as the
    # generic-exception branch above, just for the status-code path.
    if not last:
        _pause(_facade.delay)
    return False


def _is_success(status: int, ctx: _RequestCtx) -> bool:
    """True for 200 and 206, and for every other 2xx (and 304, the answer to ``If-None-Match``) to which the caller has not given a meaning of its own.

    ``retry_statuses=(202,)``, for one, says that the document is not ready yet. Without such a list a 201 or 204 means that the server has done what it was
    asked to do, and sending the request again would do it twice.
    """
    if status in (http.HTTPStatus.OK, http.HTTPStatus.PARTIAL_CONTENT):
        return True
    lists = (ctx.blocking_statuses, ctx.session_expired_statuses, ctx.exit_statuses, ctx.ratelimiting_statuses, ctx.retry_statuses)
    return (200 <= status < 300 or status == http.HTTPStatus.NOT_MODIFIED) and not any(status in statuses for statuses in lists)


def _handle_response(res: Any, ctx: _RequestCtx, snap: _FetchSnapshot, headers_to_use: Optional[dict], last: bool) -> bool:
    """Interpret a received response; return True when the retry loop should stop."""
    if not _is_success(res.status_code, ctx):
        return _handle_error_status(res, ctx, snap, headers_to_use, last)
    if any(t in res.text for t in ctx.blocking_errors):
        return _handle_blocked(ctx, snap, last)
    _facade.set_proxy_last_use_time(_facade.last_used_dict, snap.proxies)
    _facade.was_blocked = False
    return True


def _causes(error: Any) -> Iterator[BaseException]:
    """``error`` and the errors inside it, from the outside in. ``requests`` and ``urllib3`` keep the inner one in an attribute or as the first argument."""
    for _ in range(8):
        if not isinstance(error, BaseException):
            return
        yield error
        inner = (getattr(error, "reason", None), getattr(error, "original_error", None), *error.args[:1])
        error = next((item for item in inner if isinstance(item, BaseException)), None)


def _may_have_arrived(error: Exception, verb: str) -> bool:
    """False when ``error`` proves that the server did not get the request, because no connection to it came about.

    The type of the outer error is no proof: ``requests.exceptions.ProxyError`` also stands for a proxy that took the request and then broke the connection.
    """
    from urllib3.exceptions import ConnectTimeoutError, NewConnectionError  # comes with requests, which is an optional dependency itself

    request = getattr(error, "request", None)
    if request is not None and str(request.method).lower() != verb.lower():
        return True  # the server has answered with a redirect, and it is the page behind it that could not be reached
    for cause in _causes(error):
        if isinstance(cause, (ConnectTimeoutError, NewConnectionError, ssl.SSLCertVerificationError)):
            return False
        if isinstance(cause, OSError) and str(cause).startswith("Tunnel connection failed"):
            return False
    return True


def _send_request(
    url: str,
    verb: str,
    snap: _FetchSnapshot,
    headers_to_use: Optional[dict],
    params: Optional[dict],
    data: Optional[dict],
    json: Optional[dict],
    b_use_session: bool,
    idempotent: bool,
) -> Any:
    """Issue one request through the snapshotted session (or the module ``requests`` facade) with a timeout floor.

    Raises :class:`WebError` when the connection ended before the whole body had arrived. Without ``idempotent`` every error that leaves open whether the
    server got the request becomes an :class:`OutcomeUnknownError`.
    """
    obj = snap.sess if b_use_session else _facade.requests
    method = getattr(obj, verb)

    # requests treats timeout=None as "wait forever", which would hang the retry loop; the
    # urlopen call sites in this module apply the same 10s floor for exactly this reason.
    guarded = any(is_credential_header(str(name)) for name in headers_to_use or {})
    try:
        res = method(
            url,
            headers=headers_to_use,
            params=params,
            data=data,
            json=json,
            proxies=snap.proxies,
            timeout=_facade.timeout if _facade.timeout is not None else 10,
            **({"allow_redirects": False} if guarded else {}),
        )
        if guarded:  # requests takes only Authorization off on the way to another host; an API key would travel on
            res = follow_redirects(obj, res, url, headers_to_use, snap.proxies, _facade.timeout if _facade.timeout is not None else 10)
        missing = _missing_bytes(res)
        if missing:
            raise WebError(f"connection broken: the last {missing} bytes of the answer did not arrive")
    except Exception as e:
        if idempotent or not _may_have_arrived(e, verb):
            raise
        raise OutcomeUnknownError(f"it is not known whether the server has carried out the request, which was sent before this happened: {redact_secrets(str(e))}") from e
    return res


def _count_ip_query() -> None:
    """Increment the per-session IP-query counter under the state lock."""
    with _facade._state_lock:
        _facade.num_ip_queries = _facade.num_ip_queries + 1


def get_url(
    url: str,
    target: str = "",
    params: Optional[dict] = None,
    data: Optional[dict] = None,
    json: Optional[dict] = None,
    max_retries: int = 10,
    exit_statuses: Sequence = (),
    blocking_statuses: Sequence = (),
    retry_statuses: Sequence = (),
    quit_on_blocking: bool = False,
    blocking_errors: Sequence = (),
    verb: str = "get",
    b_random_ua: bool = True,
    b_use_proxy: bool = True,
    b_use_session: bool = True,
    verbose: bool = False,
    custom_headers: Optional[dict] = None,
    inject_headers: Optional[dict] = None,
    sort_headers: bool = True,
    lowercase_headers: bool = True,
    ratelimited_sleep_interval: int = 30,
    ratelimited_proxy_sleep_interval: int = 0,
    ratelimiting_statuses: Sequence = (429,),
    session_expired_statuses: Sequence = (),
    idempotent: bool = True,
) -> Optional["requests.Response"]:
    """Fetch ``url`` (GET/POST/etc per ``verb``) with retries, proxy rotation and rate-limit/blocking handling.

    Manages the module-level session/proxy/header state (creating a new session when needed,
    merging/sorting/lowercasing headers), makes up to ``max_retries`` attempts (at least one) on network errors
    or retryable statuses, rotates to a new proxy on proxy-related errors or when a status in
    ``blocking_statuses``/``ratelimiting_statuses`` is seen, and stops early on statuses in
    ``exit_statuses`` or ``session_expired_statuses``. Any 2xx status and a 304 is an answer that ends the loop,
    unless it stands in one of these lists. Sleeps ``delay`` seconds (jittered) between attempts and once more at the end, before the next call.

    ``b_use_proxy=False`` sends the request without the proxy of ``set_proxy``. ``requests`` still honours ``HTTPS_PROXY`` and the like in the environment.

    Returns the ``requests.Response`` of the last attempt that got one, whatever its status, or None when no attempt did. When the last attempt itself
    failed, a warning that begins with "Could not get url" says so, also if an earlier answer (a 429, say) is returned.

    WARNING -- requests with side effects: on any network exception, or any status in
    ``retry_statuses``, this function re-issues the EXACT SAME request (same ``verb``/``data``/
    ``json``), with no idempotency-key mechanism and no distinction between safe verbs
    (GET/HEAD/PUT/DELETE) and unsafe ones (POST/PATCH). If the server actually processed a POST
    but the response was lost in transit (realistic with proxy rotation, where a mid-response
    connection drop is common), it is submitted again, which can create duplicate side effects
    (e.g. a duplicate order/charge). Pass ``idempotent=False`` for a request that must not be
    carried out twice. It is then repeated only when no connection came about, so that nothing
    was sent, and after a status that you list or that says "too many requests". When the
    connection breaks later, :class:`~pyutilz.web.exceptions.OutcomeUnknownError` is raised at once.
    If the target API supports an idempotency key, a header with one that you generate, given in
    ``inject_headers``/``custom_headers``, makes every repetition safe.
    """
    require(_facade.requests, "requests", "web")  # here, not in the loop: a missing package is no network error
    n_attempts = max(1, max_retries)
    res = None
    failed = True

    # Bound BEFORE the loop: the snapshot is assigned from _take_snapshot() AFTER the get_new_session() call. Any
    # exception out of get_new_session (proxy-gateway outage, bad credentials) lands in the `except` handler, whose
    # "proxy"/"timed out"/"sslerror" substring branch reads the proxy snapshot -- previously an UnboundLocalError on
    # attempt 1, escaping get_url() entirely and bypassing both the retry loop and the Optional[Response] return contract.
    snap = _FetchSnapshot()
    ctx = _RequestCtx(
        url=url,
        target=target,
        params=params,
        data=data,
        json=json,
        verbose=verbose,
        b_random_ua=b_random_ua,
        b_use_proxy=b_use_proxy,
        quit_on_blocking=quit_on_blocking,
        blocking_errors=blocking_errors,
        blocking_statuses=blocking_statuses,
        retry_statuses=retry_statuses,
        exit_statuses=exit_statuses,
        ratelimiting_statuses=ratelimiting_statuses,
        session_expired_statuses=session_expired_statuses,
        ratelimited_sleep_interval=ratelimited_sleep_interval,
        ratelimited_proxy_sleep_interval=ratelimited_proxy_sleep_interval,
        idempotent=idempotent,
    )

    for n_attempt in range(1, n_attempts + 1):
        try:
            snap = _snapshot_with_session(b_random_ua, b_use_proxy)
            headers_to_use = _prepare_headers(custom_headers, snap.headers, inject_headers, sort_headers, lowercase_headers)
            if verbose:
                _facade.report_params(url, snap.proxies, params, data, json, headers_to_use, _facade.timeout)

            res = _send_request(url, verb, snap, headers_to_use, params, data, json, b_use_session, idempotent)
            _count_ip_query()

        except Exception as e:  # noqa: PERF203 -- per-attempt retry loop; the try/except IS the retry mechanism
            failed = True
            _handle_request_exception(e, ctx, snap, n_attempt, n_attempts)
            if isinstance(e, OutcomeUnknownError):
                raise
        else:
            failed = False
            if _handle_response(res, ctx, snap, headers_to_use, last=n_attempt == n_attempts):
                break
    _pause(_facade.delay)

    if failed:
        earlier = "" if res is None else f"; an earlier attempt got status {res.status_code}, and that answer is returned"
        logger.warning("Could not get url %s%s", redact_secrets(url), earlier)
    return res


def get_new_session(b_random_ua: bool = True, b_use_proxy: bool = True) -> None:
    """Create a fresh ``requests.Session``, reset the IP-query counter, set the headers of the template and (if ``b_random_ua``) a browser's user-agent, and (if ``b_use_proxy``) obtain a new proxy -- storing all of it in module-level state.

    When no proxy comes free in the time that ``set_params`` allows, :class:`~pyutilz.web.exceptions.NoFreeProxyError` is raised and nothing has changed.
    """
    # A copy: the template is the caller's own dict, and the user agent of this session has no place in it.
    new_headers = dict(_facade.template_headers or {})
    if b_random_ua:
        new_headers = {name: value for name, value in new_headers.items() if str(name).lower() != "user-agent"}
        new_headers["user-agent"] = _BROWSER_USER_AGENT

    with _facade._state_lock:
        settings = _settings_in_force()
    # Drawn before anything is replaced: the draw can take long and can fail, and until it is done the present session keeps working.
    new_proxies = _draw_proxy(settings) if b_use_proxy and settings.server else None
    new_sess = _facade.requests.Session()

    with _facade._state_lock:
        old_sess = _facade.sess
        _facade.sess = new_sess
        _facade.num_ip_queries = 0
        _facade.headers = new_headers
        if new_proxies is not None:
            _facade.proxies = new_proxies

    # Regression fix: the previous Session (owning its own urllib3 connection pool) was
    # dropped here with no .close() -- get_new_session() is called routinely, by design, every
    # time the per-session request budget is exhausted, so each rotation silently leaked open
    # sockets/connection-pool state with no bound over a long-running scraper.
    _close_session(old_sess)

    logger.debug("Created new web session")
    if new_proxies is not None:
        logger.info("proxy_server=%s", settings.server)  # audit-exempt: credential_shaped_log_arg -- logs a proxy host, not a credential


def handle_blocking(target: str, b_random_ua: bool = True, b_use_proxy: bool = True, proxies_used: Optional[dict] = None) -> None:
    """Log that ``target`` got blocked, mark the proxy as failed, sleep the configured jittered delay, then obtain a fresh session/proxy.

    ``proxies_used`` is the proxy that got blocked, by default the current one; with ``b_use_proxy=False`` there was none, and none is marked.
    """
    if not b_use_proxy:
        proxies_used = None
    elif proxies_used is None:
        proxies_used = _facade.proxies
    if proxies_used is not None:
        # Regression fix: proxies["https"].split("@")[1] raised IndexError for an
        # unauthenticated proxy (make_proxies_dict() builds an "@"-free URL when
        # proxy_user/proxy_pass are falsy -- an explicitly supported configuration).
        logger.warning("IP %s blocked. Receiving new proxy/session for %s", _facade._redact_proxy_url(proxies_used.get("https")), target)
    else:
        logger.warning("IP blocked.")

    _pause(_facade.delay)
    _facade.set_proxy_last_use_time(_facade.failed_dict, proxies_used)
    _facade.get_new_session(b_random_ua=b_random_ua, b_use_proxy=b_use_proxy)
