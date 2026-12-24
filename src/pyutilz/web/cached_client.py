"""Cached, rate-limited HTTP client for polite, resumable API/ingestion workloads.

Extracted from a pattern duplicated 3x across autopsia (``vocab/_http.py``, ``ingest/fetch.py``,
and ``ingest/sim_brazil.py``'s FTP variant): a GET is served from an on-disk cache when present,
throttled PER HOST (not globally -- serializing every request across N unrelated services turns
an I/O-bound job into hours of mostly waiting), retried with exponential backoff (honoring a
``Retry-After`` header when the server sends one), and can run fully offline (cache-only, never
dials out) for reproducible test/CI runs.
"""

from __future__ import annotations

import codecs
import hashlib
import http.client
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Tuple, cast

from pyutilz.core import jsonlib
from pyutilz.core.env_flag import env_flag
from pyutilz.core.retry_after import retry_after_seconds
from pyutilz.core.atomic_write import atomic_write_bytes
from pyutilz.text.secrets_scrub import redact_secrets
from pyutilz.web.exceptions import UnsafeURLError
from pyutilz.web.url_guard import ALLOWED_SCHEMES, require_http_url, urlopen_checked

logger = logging.getLogger(__name__)

_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})

# Refusals that say something about the caller or the moment, not about the document: a key that has expired, a limit, a busy server. Asked again with
# another key or an hour later the answer is another one, so it must not end up in the cache as "there is no such document".
_REFUSALS_THAT_PASS = frozenset({401, 402, 403, 407, 408, 421, 423, 425, 429})

# `Retry-After` is attacker/remote-controlled: a hostile or misconfigured host answering 429 with
# `Retry-After: 999999999` would otherwise park the calling thread in a synchronous, uncancellable
# time.sleep() for decades, hanging a whole batch job on one bad URL. Anything above this cap falls
# back to the local exponential backoff instead.
MAX_RETRY_AFTER_SECONDS = 120.0

# Response bodies are read from the same untrusted party `Retry-After` comes from, so they get the
# same treatment: a bound, not a promise. 64 MiB is far above any JSON/text API payload this client
# targets, and far below what would OOM a worker or fill a cache volume.
DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_READ_CHUNK_BYTES = 256 * 1024

# A cache `tag` becomes a DIRECTORY component of the cache path, so it must not be able to escape
# cache_dir (`..`, absolute paths, separators). Same containment concern as
# ``core.disk_cache._key_path``; here it is enforced by grammar since a tag is meant to be a short
# human-readable label, not a path.
_SAFE_TAG_RE = re.compile(r"\A[A-Za-z0-9_.-]+\Z")


# base of the exponential retry backoff.
_RETRY_BACKOFF_BASE_SECONDS = 2

# UTF-32 first: its little-endian mark begins with the one of UTF-16.
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
# Where a document names its encoding itself: the XML declaration, or a ``meta`` element at the top of an HTML page.
_ENCODING_IN_DOCUMENT_RE = re.compile(
    rb"(?i)(?:\A\s*<\?xml\b[^>]{0,200}?\bencoding\s*=\s*[\"']|<meta\b[^>]{0,200}?\bcharset\s*=\s*[\"']?\s*)([A-Za-z0-9._:-]+)(?=[\s\"'/>;?])"
)
_DOCUMENT_HEAD_BYTES = 1024


class _Answer(NamedTuple):
    """What asking for a document brought."""

    body: Optional[bytes] = None
    charset: Optional[str] = None  # as named in the Content-Type header
    final: bool = False  # the server has answered about this very document, so asking again would bring the same


def _shown(url: str) -> str:
    """``url`` for a log line, without the key or token that many services take in it."""
    return redact_secrets(url)


def _declared_length(resp: Any) -> Optional[int]:
    """How long the body is according to ``Content-Length``, or None when the header is absent, unreadable or overruled by a transfer encoding."""
    headers = getattr(resp, "headers", None)
    if not headers or headers.get("Transfer-Encoding"):
        return None
    try:
        return int(headers.get("Content-Length"))
    except (TypeError, ValueError):  # best-effort: None is the documented answer for a header that is absent or unreadable
        return None


def _declared_charset(resp: Any) -> Optional[str]:
    """The ``charset`` of the ``Content-Type`` header, or None."""
    lookup = getattr(getattr(resp, "headers", None), "get_content_charset", None)
    return cast(Optional[str], lookup()) if callable(lookup) else None


def _decode(body: bytes, charset: Optional[str], markup: bool = False) -> str:
    """``body`` as text. What cannot be read becomes U+FFFD, since one damaged character is no reason to lose the document, let alone the whole batch.

    The encoding is that of the byte order mark, else the one the server names, else, with ``markup``, the one the document names itself, else UTF-8.
    A text with letters outside ASCII that is valid UTF-8 is read as UTF-8 whatever it is called: servers often send a label left over from their
    configuration, and a text in another encoding is as good as never valid UTF-8 by chance.
    """
    names = [name for mark, name in _BYTE_ORDER_MARKS if body.startswith(mark)][:1]
    if not names and not body.isascii():
        try:
            return body.decode("utf-8")
        except UnicodeDecodeError:  # best-effort: another encoding, so what the server and the document say decides
            pass
    if charset:
        names.append(charset)
    found = _ENCODING_IN_DOCUMENT_RE.search(body[:_DOCUMENT_HEAD_BYTES]) if markup else None
    if found:
        named = found.group(1).decode("ascii")
        if not named.lower().startswith(("utf-16", "utf-32")):  # it was just read as ASCII, so it is not in one of those, whatever it says
            names.append(named)
    for name in names:
        try:
            return body.decode(name, errors="replace")
        except (LookupError, ValueError):  # noqa: PERF203 -- a name Python does not know, or one of a codec that is not for text
            logger.debug("cached_client: cannot decode with the charset %r", name)
    return body.decode("utf-8", errors="replace")


class CachedHttpClient:
    """A GET client with disk caching, per-host throttling, and offline mode.

    Each instance owns its own cache directory and throttle state, so multiple clients (e.g. one
    per external service, or one per test) don't contend on a shared lock or collide on cache
    keys. Thread-safe: the per-host throttle is guarded by a lock, so many threads can safely
    share one instance.

    An entry is found by URL and ``tag`` alone; the request headers are no part of its key. So when the answer depends on who asks (an ``Authorization``
    header, a cookie) or on another header (``Accept-Language``), give each of them a tag of its own: with one tag, the second account is served
    what the first one was sent.

    What is cached is an answer: a document, or, where failures are cached, that there is none (a 404, a body that is not JSON). An outage, a server that
    is busy or broken (429, 5xx), a refused login (401, 403) and a body over ``max_bytes`` are never written to the cache, so the next run asks again.

    Args:
        cache_dir: root directory for cache entries (one JSON file per URL+tag).
        user_agent: sent as the ``User-Agent`` header on every request.
        min_interval: minimum seconds between two requests to the same host.
        offline_env_var: name of an environment variable that, when set to a true value as understood by
            :func:`pyutilz.core.env_flag.env_flag` (``1``/``true``/``yes``/``on``), makes :meth:`offline` return True --
            only the cache may be consulted, a cache miss returns ``None`` instead of dialing
            out. Pass ``None`` to disable offline mode entirely (always live).
        allowed_schemes: forwarded to :func:`pyutilz.web.url_guard.urlopen_checked` -- rejects
            any URL whose scheme isn't in this set before a socket is opened.
        max_bytes: reject (and do not cache) any response body larger than this many bytes;
            ``None`` disables the cap and restores the historical unbounded read. Defaults to
            ``DEFAULT_MAX_RESPONSE_BYTES``, comfortably above any JSON/text API payload this
            client is meant for.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        user_agent: str = "pyutilz-cached-client/0.1",
        min_interval: float = 0.12,
        offline_env_var: Optional[str] = None,
        allowed_schemes: FrozenSet[str] = ALLOWED_SCHEMES,
        max_bytes: Optional[int] = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        self.cache_dir = cache_dir
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.offline_env_var = offline_env_var
        self.allowed_schemes = allowed_schemes
        self.max_bytes = max_bytes
        self._last_call: Dict[str, float] = {}
        self._throttle_lock = threading.Lock()

    def __getstate__(self) -> Dict[str, Any]:
        """Drop the unpicklable lock; ``_last_call`` (per-host throttle timestamps) is meaningless
        across a pickle boundary too, so it's cleared rather than shipped."""
        state = self.__dict__.copy()
        del state["_throttle_lock"]
        state["_last_call"] = {}
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._throttle_lock = threading.Lock()

    def offline(self) -> bool:
        """True when only the on-disk cache may be consulted (see ``offline_env_var``)."""
        return self.offline_env_var is not None and env_flag(self.offline_env_var)

    def _throttle(self, url: str) -> None:
        """Block until ``min_interval`` seconds have passed since the last call to ``url``'s host."""
        host = urllib.parse.urlsplit(url).netloc.lower()
        while True:
            with self._throttle_lock:
                now = time.monotonic()
                wait = self.min_interval - (now - self._last_call.get(host, 0.0))
                if wait <= 0:
                    self._last_call[host] = now
                    return
            time.sleep(wait)

    def _cache_path(self, url: str, tag: str, kind: str = "json") -> Path:
        """Content-hash-keyed cache file path for ``url`` under this client's ``tag`` subdirectory.

        ``kind`` participates in the key: get_text() and get_json() store different payload
        shapes ({"text": ...} vs {"data": ...}), so a single URL-only key let a get_text() entry
        satisfy a later get_json() lookup and return a permanent ``None`` for a URL that answers.
        The legacy "json" key stays digest-only so existing on-disk caches remain valid.
        """
        if not _SAFE_TAG_RE.match(tag) or tag in {".", ".."}:
            raise ValueError(f"CachedHttpClient: unsafe cache tag {tag!r}; expected [A-Za-z0-9_.-]+ (it is used as a directory name under cache_dir)")
        keyed = url if kind == "json" else f"{kind}:{url}"
        digest = hashlib.sha256(keyed.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / tag / f"{digest}.json"

    def _write_cache_entry(self, path: Path, payload: Dict[str, Any]) -> None:
        """Atomically write a JSON cache entry, creating parent directories as needed.

        A failure is logged and no more: the document is there, and all that is lost is that the next call has to ask the server again.
        """
        body = jsonlib.dumps_bytes(payload)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(str(path), lambda f: f.write(body))
        except OSError as exc:
            logger.warning("cached_client: the cache entry %s cannot be written: %s", path, exc)

    def _stored(self, path: Path, field: str) -> Tuple[bool, Any]:
        """``(True, value)`` of ``field`` in the cache entry at ``path``; ``(False, None)`` when there is none, or a damaged one, which is fetched again."""
        try:
            payload = jsonlib.loads(path.read_bytes())
        except FileNotFoundError:
            return False, None
        except (ValueError, OSError) as exc:  # not UTF-8 and not JSON are both a ValueError
            logger.warning("cached_client: the cache entry %s cannot be read and is not used: %s", path, exc)
            return False, None
        if not isinstance(payload, dict) or field not in payload:
            return False, None
        return True, payload[field]

    def _read_capped(self, resp: Any, url: str) -> Optional[bytes]:
        """Read at most ``self.max_bytes`` from ``resp``, returning None (with a warning) if the body
        is larger.

        A bare ``resp.read()`` sizes the allocation from the remote side: a hostile or merely broken
        endpoint answering with a multi-gigabyte chunked body (or an effectively endless stream)
        allocates until the process is OOM-killed or the cache volume fills, and neither the per-host
        throttle nor the retry cap helps because it all happens inside ONE successful response. This
        is the same remote-controlled-quantity cap as ``MAX_RETRY_AFTER_SECONDS`` above. The
        ``Content-Length`` pre-check is an optimisation only -- it is remote-supplied and may be
        absent or lie, so the streaming loop is what actually enforces the bound.

        Raises ``http.client.IncompleteRead`` when the connection ended before the declared length. ``read()`` without a size does that by itself; a read
        of a given size returns nothing instead, which looks like the end of the document.
        """
        if self.max_bytes is None:
            return cast(bytes, resp.read())
        declared = _declared_length(resp)
        if declared is not None and declared > self.max_bytes:
            logger.warning("cached_client: %s declares Content-Length=%s > max_bytes=%s; refusing", _shown(url), declared, self.max_bytes)
            return None
        chunks: List[bytes] = []
        total = 0
        # One byte past the cap is read deliberately: it is what distinguishes "exactly at the limit"
        # (valid) from "truncated at the limit" (must be rejected, since a silently short body would
        # be cached as if complete).
        while total <= self.max_bytes:
            chunk = resp.read(min(_READ_CHUNK_BYTES, self.max_bytes - total + 1))
            if not chunk:
                body = b"".join(chunks)
                if declared is not None and total < declared:
                    raise http.client.IncompleteRead(body, declared - total)
                return body
            chunks.append(chunk)
            total += len(chunk)
        logger.warning("cached_client: response from %s exceeds max_bytes=%s; discarding", _shown(url), self.max_bytes)
        return None

    def _open_and_read(self, url: str, headers: Optional[Dict[str, str]], timeout: float) -> _Answer:
        """One request. A new ``Request`` each time: on the way to an https proxy urllib rewrites the one it is given, and the second time it would ask for
        the whole address as if it were a path."""
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent, **(headers or {})})
        with urlopen_checked(request, timeout=timeout, allowed_schemes=self.allowed_schemes) as resp:
            body = self._read_capped(resp, url)
            return _Answer(body, _declared_charset(resp), final=body is not None)

    def _pause_asked_for(self, exc: urllib.error.HTTPError, backoff: float, url: str) -> float:
        """Seconds until the next attempt: what the server's ``Retry-After`` asks for, or ``backoff`` when it asks for nothing or for more than the cap."""
        raw = exc.headers.get("Retry-After") if exc.headers else None
        requested = retry_after_seconds(raw)
        if requested is None:
            return backoff
        if requested > MAX_RETRY_AFTER_SECONDS:
            logger.warning(
                "cached_client: server asked for Retry-After=%ss (> cap %ss) on %s; using local backoff %.0fs instead",
                raw, MAX_RETRY_AFTER_SECONDS, _shown(url), backoff,
            )
            return backoff
        return requested

    def _fetch(self, url: str, headers: Optional[Dict[str, str]], timeout: float, retries: int) -> _Answer:
        """Throttled GET with exponential backoff, ``retries`` attempts in all and at least one. Without a body when there is none to be had."""
        require_http_url(url, self.allowed_schemes)  # raises: a wrong scheme in the caller's own URL is a mistake to be seen, not a missing document
        attempts = max(1, retries)
        problem: object = None
        for attempt in range(attempts):
            pause = float(_RETRY_BACKOFF_BASE_SECONDS**attempt)
            self._throttle(url)
            try:
                return self._open_and_read(url, headers, timeout)
            except urllib.error.HTTPError as exc:  # best-effort: the status is an answer too, and the caller gets it as "there is no document"
                if exc.code not in _RETRYABLE_HTTP_CODES:
                    logger.debug("cached_client: HTTP %s for %s", exc.code, _shown(url))
                    return _Answer(final=400 <= exc.code < 500 and exc.code not in _REFUSALS_THAT_PASS)
                problem = f"HTTP {exc.code}"
                pause = self._pause_asked_for(exc, pause, url)
            except (UnsafeURLError, http.client.InvalidURL, UnicodeError) as exc:
                # A redirect to ftp://, a space or a letter outside ASCII in the address: no attempt can succeed, and the rest of the batch goes on.
                logger.warning("cached_client: %s cannot be requested: %s", _shown(url), _shown(str(exc)))
                return _Answer()
            # `OSError` catches a connection reset DURING the response read (WinError 10054 on
            # Windows), which surfaces as a bare `ConnectionResetError` -- an `OSError` that is
            # neither a `URLError` nor a `TimeoutError` and would otherwise escape this handler and
            # abort the caller on a transient network blip. `URLError` is listed explicitly rather
            # than relying on its `OSError` ancestry, since that hierarchy isn't a guaranteed
            # contract to depend on silently. `HTTPException` is the family of a body that was cut short and of a reply that is not HTTP.
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                problem = exc
            if attempt < attempts - 1:
                logger.debug("cached_client: attempt %d of %d for %s failed: %s", attempt + 1, attempts, _shown(url), problem)
                time.sleep(pause)
        logger.warning("cached_client: no answer from %s after %d attempts: %s", _shown(url), attempts, problem)
        return _Answer()

    def get_json(
        self,
        url: str,
        tag: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30,
        retries: int = 3,
        cache_failures: bool = True,
    ) -> Any:
        """GET a JSON document, served from cache when present.

        Returns ``None`` on a failure (404, malformed body, outage, offline+no-cache) so
        callers can treat "no result" and "service unavailable" the same way -- neither should
        abort a batch job. By default (``cache_failures=True``) the answer that there is no such document is cached too,
        so a term/URL no service has an answer for doesn't re-pay the round trip every run. Pass
        ``cache_failures=False`` where "no" must be asked again each time: nothing but a document is stored then, and a stored "no" is not used.
        An outage is not an answer and is never stored, whatever this says; it is logged as a warning.

        ``retries`` is the number of attempts in all, at least one. See the class for what ``tag`` has to tell apart.
        """
        path = self._cache_path(url, tag)
        stored, data = self._stored(path, "data")
        if stored and (data is not None or cache_failures):
            return data
        if self.offline():
            logger.debug("cached_client %s: offline, no cache entry for %s", tag, _shown(url))
            return None
        answer = self._fetch(url, headers={"Accept": "application/json", **(headers or {})}, timeout=timeout, retries=retries)
        data = None
        if answer.body is not None:
            try:
                data = jsonlib.loads(_decode(answer.body, answer.charset).lstrip("\ufeff"))  # a byte order mark is no part of the document
            except (ValueError, RecursionError) as exc:
                logger.debug("cached_client %s: invalid JSON for %s: %s", tag, _shown(url), exc)
        if data is not None or (cache_failures and answer.final):
            self._write_cache_entry(path, {"url": url, "data": data})
        return data

    def get_text(
        self,
        url: str,
        tag: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30,
        retries: int = 3,
        cache_failures: bool = False,
    ) -> Optional[str]:
        """GET a non-JSON document (XML, CSV, HTML), same cache/throttle/offline/retry rules as
        :meth:`get_json`. ``cache_failures`` defaults to False here: with True, the answer that there is no such document (a 404) is stored and
        used as well. An outage is not stored in either case.

        The text is decoded as the server or the document itself says (``charset`` in the header, the XML declaration, a ``meta`` element), else as UTF-8.
        """
        path = self._cache_path(url, tag, kind="text")
        stored, text = self._stored(path, "text")
        if stored and (isinstance(text, str) or (text is None and cache_failures)):
            return cast(Optional[str], text)
        if self.offline():
            logger.debug("cached_client %s: offline, no cache entry for %s", tag, _shown(url))
            return None
        answer = self._fetch(url, headers=headers, timeout=timeout, retries=retries)
        text = _decode(answer.body, answer.charset, markup=True) if answer.body is not None else None
        if text is not None or (cache_failures and answer.final):
            self._write_cache_entry(path, {"url": url, "text": text})
        return cast(Optional[str], text)
