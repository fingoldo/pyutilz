"""Bulk and streaming download helpers: a parallel fetcher and a retrying
streaming file downloader.

Both follow redirects themselves instead of leaving that to ``requests``, so that every address is checked before anything is sent to it.

The parallel one uses threads, not ``grequests`` as it did before. The import of that package replaces ``socket``, ``ssl``, ``time.sleep`` and ``subprocess``
of the whole process by those of gevent, and from then on a connection that one thread has opened fails in another one: in a ``requests.Session`` or a
connection pool of boto3 or redis that several threads share.
"""

from __future__ import annotations

import contextlib
import http
import os
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Deque, Dict, List, NamedTuple, Optional, Sequence, Tuple

from pyutilz.core._optional import require
from pyutilz.core.atomic_write import can_be_replaced, put_in_place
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


def follow_redirects(sender: Any, response: Any, url: str, headers: Optional[dict], proxies: Optional[dict], timeout: float) -> Any:
    """The answer at the end of the redirects that ``response`` to ``url`` starts, sent with the credentials only where they may be seen.

    Refuses the same hops as a download does (see :func:`_hop_after`)."""
    hop = _Hop(url, headers)
    while _redirect_of(response) is not None:
        following = response.next
        hop = _hop_after(response, hop, url)
        sent = {name: value for name, value in (hop.headers or {}).items() if following.body or str(name).lower() not in ("content-type", "content-length")}
        send = getattr(sender, following.method.lower())
        response = send(hop.url, headers=sent, data=following.body, cookies=hop.cookies, proxies=proxies, timeout=timeout, allow_redirects=False)
    return response


def download_in_parallel(
    urls_to_process: Optional[Sequence],
    func: Callable,
    headers: Optional[dict] = None,
    nparallel_downloads: int = 3,
    report_each: int = 10,
    request_timeout: Optional[float] = 30,
) -> Optional[List]:
    """Fetch ``urls_to_process`` in ``nparallel_downloads`` threads and call ``func(response, url)`` on each successful (HTTP 200) response.

    ``func`` runs in the thread of the caller, for one response at a time and in the order of ``urls_to_process``, while later ones are being fetched.
    ``nparallel_downloads=0`` fetches all of them at once.
    Redirects are followed up to :data:`MAX_REDIRECTS` times, but never from https to http, and credentials in ``headers`` do not go to another host.

    Returns the list of URLs that errored (no response, a non-200 status, exception in ``func``, a refused redirect, or a body cut short), or None if
    ``urls_to_process`` is None/empty.
    """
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
    nthreads = nparallel_downloads if nparallel_downloads else max(1, len(fetchable))
    with ThreadPoolExecutor(max_workers=nthreads, thread_name_prefix="download") as pool:
        # request_timeout: without one, a single stalled URL (server accepts the connection but never responds)
        # would block the whole batch, regardless of how many OTHER urls had already succeeded.
        waiting: Deque[Future[Any]] = deque(pool.submit(_open, sub_url, headers, request_timeout, False) for sub_url in fetchable)
        try:
            for sub_url in fetchable:
                n_processed = n_processed + 1
                # Taken out of the queue, so that a response is not kept after ``func`` has seen it: a large batch need not fit into memory
                _handle_parallel_response(waiting.popleft(), sub_url, func, errored_urls)
                if report_each and (n_processed % report_each) == 0:
                    logger.info("Processed %d urls,n_errored=%d", n_processed, len(errored_urls))
        finally:
            for answer in waiting:  # left over when the caller is interrupted: what has not begun yet is not requested any more
                answer.cancel()
    logger.info("Finished! n_processed=%d,n_errored=%d", n_processed, len(errored_urls))
    return errored_urls


def _handle_parallel_response(answer: Future[Any], sub_url: str, func: Callable, errored_urls: List) -> None:
    """Wait for one download and call ``func`` on HTTP 200; otherwise record ``sub_url`` in ``errored_urls`` and log the reason."""
    try:
        response = answer.result()
        if response.status_code != http.HTTPStatus.OK:
            problem = f"status_code={response.status_code}"
        elif _missing_bytes(response):
            problem = f"the last {_missing_bytes(response)} bytes did not arrive"
        else:
            func(response, sub_url)
            return
    except Exception as e:  # of the request, or of ``func``
        problem = f"{type(e).__name__}: {e}"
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
    require(_facade.requests, "requests", "web")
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
    with contextlib.closing(_open(url, headers, timeout, True)) as response:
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


def _open(url: str, headers: Optional[dict], timeout: Optional[float], stream: bool) -> Any:
    """The response that the redirects of ``url`` end at. With ``stream`` its body is still to be read, and the caller closes it."""
    hop = _Hop(url, headers)
    while True:
        response = _facade.requests.get(hop.url, timeout=timeout, stream=stream, **hop.options())
        if _redirect_of(response) is None:
            if hop.earlier:
                response.history = list(hop.earlier)  # as requests itself does when it follows the redirects
            return response
        with contextlib.closing(response):
            hop = _hop_after(response, hop, url)


def _save_body(response: Any, filename: str, chunk_size: int) -> None:
    """Write the body of ``response`` to ``filename``, which is not touched before the whole of it has arrived."""
    path = os.path.realpath(filename)  # a symbolic link stays one: what it points to is replaced
    if os.path.exists(path) and not can_be_replaced(path):
        _copy_body(response, path, chunk_size)
        return
    part = os.path.join(os.path.dirname(path), f".{uuid.uuid4().hex}.part")
    try:
        _copy_body(response, part, chunk_size)
        put_in_place(part, path)
    finally:
        with contextlib.suppress(OSError):  # it is gone already when all went well
            os.remove(part)


def _copy_body(response: Any, path: str, chunk_size: int) -> None:
    """Write the body of ``response`` to ``path``; raises :class:`WebError` when the connection ended before all of it had arrived."""
    with open(path, "wb") as fh:  # atomic-ok: the caller passes the part file
        for chunk in response.iter_content(chunk_size * 1024):
            fh.write(chunk)
    missing = _missing_bytes(response)
    if missing:
        raise WebError(f"the last {missing} bytes did not arrive")
