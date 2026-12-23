"""Bulk and streaming download helpers: a ``grequests``-backed parallel fetcher and a retrying
streaming file downloader.

Both follow redirects themselves instead of leaving that to ``requests``, so that every address is checked before anything is sent to it.

``grequests`` stays a function-local import: it monkeypatches sockets via gevent at import time,
so pulling it in at module scope would impose that on every consumer of ``pyutilz.web``.
"""

import contextlib
import http
import os
import shutil
import uuid
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from pyutilz.core.safe_pickle import _replace_with_retry
from pyutilz.text.secrets_scrub import redact_secrets

from ..exceptions import UnsafeURLError, WebError
from ..url_guard import is_credential_header, keeps_credentials, require_http_url
from ._common import _error_log_throttle, _missing_bytes, logger

# See ipinfo.py for why the parent is reached through `import <parent> as _facade`. The GET itself goes through ``_facade.requests``, so that patching
# ``pyutilz.web.web.requests`` is honoured here.
import pyutilz.web.web as _facade

MAX_REDIRECTS = 5  # X-16: a download follows at most this many redirects

_REDIRECT_STATUSES = frozenset(
    (
        http.HTTPStatus.MOVED_PERMANENTLY,
        http.HTTPStatus.FOUND,
        http.HTTPStatus.SEE_OTHER,
        http.HTTPStatus.TEMPORARY_REDIRECT,
        http.HTTPStatus.PERMANENT_REDIRECT,
    )
)

# Of one batch, that many failed URLs are logged one by one. The "Processed N urls, n_errored=M" line (every report_each URLs) and the final
# "Finished!" summary report the true total either way.
_MAX_LOGGED_ERRORS = 20


class RedirectRefusedError(WebError):
    """A redirect chain that would send a download to a non-https hop, or that is longer than MAX_REDIRECTS."""


class _Hop(NamedTuple):
    """One request of a download: for the address that was asked for, or for one that a redirect led to."""

    url: str
    headers: Optional[dict] = None
    cookies: Any = None  # the jar of what the servers on the way have set; None for the first request
    earlier: Tuple[Any, ...] = ()  # the redirects that led here

    def options(self) -> Dict[str, Any]:
        """The arguments that go into the GET next to the address and the timeout."""
        options: Dict[str, Any] = {"headers": self.headers, "allow_redirects": False}
        if self.cookies is not None:
            options["cookies"] = self.cookies
        return options


def _redirect_of(response: Any) -> Any:
    """The request that ``response`` leads to, as ``requests`` has worked it out from the ``Location`` header, or None when it is not a redirect."""
    return response.next if response.status_code in _REDIRECT_STATUSES else None


def _hop_after(response: Any, hop: _Hop, requested_url: str) -> _Hop:
    """The request that comes after the redirect ``response``, which answered ``hop``.

    Raises :class:`RedirectRefusedError` or :class:`UnsafeURLError` when nothing may be sent there: after :data:`MAX_REDIRECTS` redirects, on the way from
    https down to http, and for any address that is not http(s).
    """
    url = _redirect_of(response).url
    if len(hop.earlier) >= MAX_REDIRECTS:
        raise RedirectRefusedError(f"more than {MAX_REDIRECTS} redirects for {redact_secrets(requested_url)}")
    require_http_url(url)
    if requested_url.strip().lower().startswith("https://") and not url.lower().startswith("https://"):
        raise RedirectRefusedError(f"redirect from https to http for {redact_secrets(requested_url)}")
    cookies = _facade.requests.cookies.RequestsCookieJar()
    cookies.update(hop.cookies or {})
    cookies.update(response.cookies)
    return _Hop(url, _headers_after(response, hop), cookies, (*hop.earlier, response))


def _headers_after(response: Any, hop: _Hop) -> dict:
    """The caller's headers for the request that comes after the redirect ``response``, without the credentials when they must not be seen there."""
    given = dict(hop.headers or {})
    following = _redirect_of(response)
    if not keeps_credentials(hop.url, following.url):
        return {name: value for name, value in given.items() if not is_credential_header(str(name))}
    names = {str(name).lower(): name for name in given}
    account = following.headers.get("Authorization")
    if account and "authorization" not in names:
        given["Authorization"] = account  # from an address with a user name and a password in it, which the redirect does not repeat
    fresh, own = following.headers.get("Cookie"), names.get("cookie")
    if fresh and own is not None and isinstance(given[own], str):
        # requests sends nothing but this header when there is one, so what the servers have set on the way has to go into it
        replaced = {part.partition("=")[0].strip() for part in fresh.split(";")}
        given[own] = "; ".join([part.strip() for part in given[own].split(";") if part.partition("=")[0].strip() not in replaced] + [fresh])
    return given


def download_in_parallel(
    urls_to_process: Optional[Sequence],
    func: Callable,
    headers: Optional[dict] = None,
    nparallel_downloads: int = 3,
    report_each: int = 10,
    request_timeout: Optional[float] = 30,
) -> Optional[List]:
    """Fetch ``urls_to_process`` concurrently via ``grequests`` and call ``func(response, url)`` on each successful (HTTP 200) response.

    Redirects are followed up to :data:`MAX_REDIRECTS` times, but never from https to http, and credentials in ``headers`` do not go to another host.
    ``func`` gets the responses in the order of ``urls_to_process``, after all of them have arrived.

    Returns the list of URLs that errored (non-200 status, exception in ``func``, a refused redirect, a body cut short, or None
    response), or None if ``urls_to_process`` is None/empty.
    """
    import grequests

    if urls_to_process is None:
        return None
    if len(urls_to_process) == 0:
        return None

    n_processed = 0
    errored_urls: List = []
    # X-16: a non-http(s) URL is reported as errored and never requested.
    fetchable: List = []
    for sub_url in urls_to_process:
        try:
            require_http_url(sub_url)
        except UnsafeURLError:  # noqa: PERF203 -- per-URL validation, one check per entry is intentional
            if _error_log_throttle(len(errored_urls), _MAX_LOGGED_ERRORS):
                logger.warning("download_in_parallel: skipping non-http(s) URL %r", sub_url)
            errored_urls.append(sub_url)
        else:
            fetchable.append(sub_url)
    logger.info("Started crawling! nlinks=%d", len(fetchable))
    # pbar=tqdmu(urls_to_process)
    for answer, sub_url in zip(_fetch_all(grequests, fetchable, headers, nparallel_downloads, request_timeout), fetchable):
        n_processed = n_processed + 1
        _handle_parallel_response(answer, sub_url, func, errored_urls)
        if (n_processed % report_each) == 0:
            logger.info("Processed %d urls,n_errored=%d", n_processed, len(errored_urls))
    logger.info("Finished! n_processed=%d,n_errored=%d", n_processed, len(errored_urls))
    return errored_urls


def _fetch_all(grequests: Any, urls: List[str], headers: Optional[dict], size: int, timeout: Optional[float]) -> List[Any]:
    """The answer that each of ``urls`` ends at: a response, None for a request that failed, or the error that says why a redirect was not followed.

    Everything is requested first, then everything that the redirects among the answers lead to, and so on, always ``size`` requests at a time.
    """
    answers: List[Any] = [None] * len(urls)
    waiting = {position: _Hop(url, headers) for position, url in enumerate(urls)}
    while waiting:
        # timeout=: grequests.get() previously had no timeout at all -- a single stalled URL
        # (server accepts the connection but never responds) blocked grequests.map() from ever
        # returning, hanging the whole batch regardless of how many OTHER urls had already succeeded.
        responses = grequests.map((grequests.get(hop.url, verify=True, timeout=timeout, **hop.options()) for hop in waiting.values()), size=size)
        answered, waiting = list(zip(waiting.items(), responses)), {}
        for (position, hop), response in answered:
            answers[position] = response
            # None-check MUST come before touching any attribute of the response: grequests.map() puts None
            # into the results for a request that raised (no exception_handler passed here).
            if response is None:
                continue
            if hop.earlier:
                response.history = list(hop.earlier)  # as requests itself does when it follows the redirects
            if _redirect_of(response) is not None:
                try:
                    waiting[position] = _hop_after(response, hop, urls[position])
                except WebError as e:
                    answers[position] = e
    return answers


def _handle_parallel_response(answer: Any, sub_url: str, func: Callable, errored_urls: List) -> None:
    """Route one answer of :func:`_fetch_all`: call ``func`` on HTTP 200, otherwise record ``sub_url`` in ``errored_urls`` and log the reason."""
    if answer is None:
        problem = "no answer"
    elif isinstance(answer, WebError):
        problem = f"refused, {answer}"
    elif answer.status_code != http.HTTPStatus.OK:
        problem = f"status_code={answer.status_code}"
    elif _missing_bytes(answer):
        problem = f"the last {_missing_bytes(answer)} bytes did not arrive"
    else:
        try:
            func(answer, sub_url)
            return
        except Exception as e:
            problem = f"error while processing it: {type(e).__name__}: {e}"
    errored_urls.append(sub_url)
    if _error_log_throttle(len(errored_urls), _MAX_LOGGED_ERRORS):
        logger.error("Error fetching url %s: %s", redact_secrets(sub_url), redact_secrets(problem))


def download_to_file(
    url: str,
    filename: str,
    rewrite_existing: bool = True,
    timeout: int = 100,
    chunk_size: int = 1024,
    max_attempts: int = 5,
    headers: Optional[dict] = None,
    exit_codes: tuple = (),
    retry_jitter_seconds: float = 10.0,
) -> bool:
    """Dropin replacement for urllib.request.urlretrieve(url, filename) that can hand for indefinitely long.

    Returns True when ``filename`` holds the requested content (including the "already there and
    ``rewrite_existing=False``" skip), False on a fatal ``exit_codes`` status or when all
    ``max_attempts`` failed. Previously every exit returned None, so a caller could not tell a
    completed download from a wholly failed one without stat-ing the file itself; True/False is
    backwards-compatible for the historic `if download_to_file(...) is None` / falsy-value checks
    only in the failure direction, so callers branching on the result should be reviewed.

    ``filename`` appears, or is replaced, only when the whole body has arrived: until then it is written to a hidden ``.part`` file in the same folder,
    which needs room for both. A failed download therefore leaves an older file as it was, and none where there was none.

    ``rewrite_existing=False`` skips the download entirely when ``filename`` already exists, returning True
    without touching the file - the point of the flag is to make a re-run of a large batch cheap, so the
    request must not be issued at all rather than issued and its body discarded.

    Redirects are followed up to :data:`MAX_REDIRECTS` times, but never from https to http, and credentials in ``headers`` do not go to another host.

    Args:
        url: Address to GET.
        filename: Local path the body is written to.
        rewrite_existing: When False and ``filename`` exists, skip the request entirely.
        timeout: Socket timeout in seconds for each request.
        chunk_size: Read size in KiB per streamed chunk.
        max_attempts: Total attempts before giving up, at least one.
        headers: Extra request headers.
        exit_codes: HTTP statuses that fail immediately without retrying.
        retry_jitter_seconds: Upper bound of the random backoff slept between failed attempts (the sleep is
            ``retry_jitter_seconds * random()``). The default of 10.0 is the historical behaviour.

    Returns:
        True when ``filename`` holds the requested content, False otherwise.
    """
    # X-16: only http/https are fetched. A file:// or ftp:// URL built from external data must not be read or
    # fetched. Raises UnsafeURLError before any request is made. The targets of redirects are checked the same way, see _hop_after.
    require_http_url(url)
    shown_url = redact_secrets(url)
    if not rewrite_existing and os.path.exists(filename):
        logger.debug("Skipping download of %s: %s already exists and rewrite_existing=False", shown_url, filename)
        return True
    if headers is None:
        headers = {}
    # Make the actual request, set the timeout for no data to 10 seconds and enable streaming responses so we don't have to keep the large files in memory

    n_attempts = max(1, max_attempts)
    for attempt in range(1, n_attempts + 1):
        try:
            return _download_attempt(url, filename, timeout, chunk_size, headers, exit_codes)
        except Exception as e:
            # Masked and without a traceback: the text of a network error names the address with its query string, and so would the traceback.
            logger.error("download_to_file: attempt %d/%d for %s failed: %s: %s", attempt, n_attempts, shown_url, type(e).__name__, redact_secrets(str(e)))
        if attempt < n_attempts:
            _facade.sleep(retry_jitter_seconds * _facade.random())  # nosec B311 - random jitter on the download-retry backoff sleep, not security-sensitive
            logger.info("Making another attempt")

    logger.error("download_to_file: all %d attempts failed for %s", n_attempts, shown_url)
    return False


def _download_attempt(
    url: str,
    filename: str,
    timeout: int,
    chunk_size: int,
    headers: dict,
    exit_codes: tuple,
) -> bool:
    """One GET-and-write attempt: True once ``filename`` is written, False on a fatal ``exit_codes`` status; raises otherwise."""
    with contextlib.closing(_open(url, headers, timeout)) as response:
        if response.status_code in exit_codes:
            # A caller-designated fatal status (e.g. 404): requests.get() does not raise on
            # 4xx/5xx, so without this the error page's body would be written as the file.
            logger.error("download_to_file: fatal status %s for %s", response.status_code, redact_secrets(url))
            return False
        if not (200 <= response.status_code < 300):
            # Every OTHER non-2xx used to fall straight into the write loop, so a 500/502
            # error PAGE became the file and the function reported exactly what a successful
            # download reports -- a batch behind a flaky gateway ended up with a directory of
            # small HTML files that rewrite_existing=False then skipped forever. Treat it as
            # an attempt failure so the retry path of the caller applies.
            raise WebError(f"unexpected status {response.status_code}")
        # The GET must be re-issued on every attempt: a requests body is a single-use stream,
        # so retrying only the write loop iterates an already-consumed response, yields
        # nothing, and would make an empty file that looks like a successful download.
        _save_body(response, filename, chunk_size)
        return True


def _open(url: str, headers: dict, timeout: int) -> Any:
    """The response that the redirects of ``url`` end at, with its body still to be read; the caller closes it."""
    hop = _Hop(url, headers)
    while True:
        response = _facade.requests.get(hop.url, timeout=timeout, stream=True, **hop.options())
        if _redirect_of(response) is None:
            return response
        with contextlib.closing(response):
            hop = _hop_after(response, hop, url)


def _save_body(response: Any, filename: str, chunk_size: int) -> None:
    """Write the body of ``response`` to ``filename``, which is not touched before the whole of it has arrived."""
    path = os.path.realpath(filename)  # a symbolic link stays one: what it points to is replaced
    if os.path.exists(path) and not _can_be_replaced(path):
        _copy_body(response, path, chunk_size)
        return
    part = os.path.join(os.path.dirname(path), f".{uuid.uuid4().hex}.part")
    try:
        _copy_body(response, part, chunk_size)
        if os.path.exists(path):
            _take_over_rights(path, part)
        _replace_with_retry(part, path)
    finally:
        with contextlib.suppress(OSError):  # it is gone already when all went well
            os.remove(part)


def _can_be_replaced(path: str) -> bool:
    """False for what can only be written into: a device or a pipe, a file that is mounted by itself, a file in a folder that takes no new ones."""
    return os.path.isfile(path) and not os.path.ismount(path) and os.access(os.path.dirname(path), os.W_OK)


def _take_over_rights(path: str, part: str) -> None:
    """Give ``part`` the permissions of the file at ``path``, which it is going to replace, and its owner where the system lets us."""
    chown = getattr(os, "chown", None)  # not on Windows
    if chown is not None:
        info = os.stat(path)
        with contextlib.suppress(OSError):  # only root may give a file away
            chown(part, info.st_uid, info.st_gid)
    shutil.copymode(path, part)


def _copy_body(response: Any, path: str, chunk_size: int) -> None:
    """Write the body of ``response`` to ``path``; raises :class:`WebError` when the connection ended before all of it had arrived."""
    with open(path, "wb") as fh:
        for chunk in response.iter_content(chunk_size * 1024):
            fh.write(chunk)
    missing = _missing_bytes(response)
    if missing:
        raise WebError(f"the last {missing} bytes did not arrive")
