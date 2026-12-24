"""Logging, URL-scheme guarding, credential redaction and small response-header parsing helpers
shared by the ``pyutilz.web.web`` submodules.

Nothing here reads or writes the package's mutable scraping state (session/proxy/header globals):
that state lives in the package ``__init__`` and is reached through the ``_facade`` indirection
documented there, so this module can be imported by every sibling without any cycle.
"""

import logging
from typing import Any, Optional


def joblib_hash(value: Any) -> Any:
    """``joblib.hash``, with joblib (and numpy, which it imports) loaded at the first call."""
    from joblib import hash as _hash

    return _hash(value)

from pyutilz.core.retry_after import retry_after_seconds
from pyutilz.text.secrets_scrub import CREDENTIAL_NAME_RE, log_excerpt, redact_secrets

from ..url_guard import is_credential_header, require_http_url

# ``__package__`` is "pyutilz.web.web" -- the name the historic flat module logged under. Spelling it
# this way rather than ``__name__`` (which would be "pyutilz.web.web._common") keeps every log record,
# and every caplog/logging-config lookup keyed on that name, behaving exactly as before the split.
logger = logging.getLogger(__package__)

# Kept as a re-exported public-ish constant (pyutilz.web.web binds it); the authoritative
# allow-list now lives in pyutilz.web.url_guard.ALLOWED_SCHEMES, which _ensure_http_scheme uses.
_ALLOWED_URL_SCHEMES = ("http", "https")

# A hostile or buggy server that answers `Retry-After: 999999999` must not park the caller for hours.
_MAX_RETRY_AFTER_SECONDS = 300.0
# How much of the parameters or of the body of a request report_params shows.
_MAX_LOGGED_PARAMS = 1000


def _ensure_http_scheme(url: str) -> str:
    """Raise ValueError unless ``url`` uses http(s) AND names a host -- guards
    ``urllib.request.urlopen`` against a caller-supplied ``file:///etc/passwd``-style scheme
    (local file disclosure) or other unexpected custom scheme.

    Delegates to :func:`pyutilz.web.url_guard.require_http_url` rather than keeping a second,
    drifting copy of the same rule: that one also rejects a hostless URL and tolerates
    surrounding whitespace / ``HTTP://``. ``UnsafeURLError`` is a ``ValueError`` subclass, so
    every existing ``pytest.raises(ValueError)`` / ``except ValueError`` call site is unaffected.
    """
    return require_http_url(url)


def _redact_proxy_url(proxy_url: Optional[str]) -> Optional[str]:
    """Strip embedded ``user:pass@`` credentials from a proxy URL for safe logging, keeping the
    host:port for diagnostic value. Returns the input unchanged if it isn't URL-shaped (e.g. no
    ``@`` at all -- an unauthenticated proxy, per make_proxies_dict()'s own credential-less branch)."""
    if not proxy_url or "@" not in proxy_url:
        return proxy_url
    scheme_sep = proxy_url.find("://")
    prefix = proxy_url[: scheme_sep + 3] if scheme_sep != -1 else ""
    rest = proxy_url[len(prefix) :]
    _, _, host_part = rest.rpartition("@")
    return f"{prefix}***@{host_part}"


def _redact_proxies_dict(proxies_dict: Optional[dict]) -> Optional[dict]:
    """Apply :func:`_redact_proxy_url` to every value of a ``requests``-style proxies dict."""
    if not proxies_dict:
        return proxies_dict
    return {scheme: _redact_proxy_url(url) for scheme, url in proxies_dict.items()}


def _redact_headers(headers_dict: Optional[dict]) -> Optional[dict]:
    """Mask the values of credential headers (``Authorization``, ``Cookie``, ``X-Api-Key`` and the like) for safe logging, and secrets inside the others."""
    if not headers_dict:
        return headers_dict
    return {k: "***" if is_credential_header(str(k)) else redact_secrets(v) if isinstance(v, str) else v for k, v in headers_dict.items()}


def _mask_params(value: Any) -> Any:
    """``value`` (the parameters or the body of a request: a dict, a list of pairs, a text) with everything masked that stands under the name of a credential."""
    if isinstance(value, dict):
        return {key: "***" if CREDENTIAL_NAME_RE.search(str(key)) else _mask_params(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[0], str) and CREDENTIAL_NAME_RE.search(value[0]):  # one field of a form that is given as pairs
            return (value[0], "***")
        return [_mask_params(item) for item in value]
    return value


def report_params(url: str, proxies: Any, params: Any, data: Any, json: Any, headers_to_use: Any, timeout: Any) -> None:
    """Log a request's url/proxies/params/data/json/headers/timeout at INFO level, for debugging a fetch.

    Credentials are masked wherever they can be recognised: in the proxy URL, in headers, in the query string, and under names such as ``password`` or
    ``api_key`` in the parameters and the body, which are also cut to a readable length. ``get_url`` calls this for every blocking status, not
    only with ``verbose=True``, so a login form would otherwise be written to the log as soon as the site refuses it.
    """
    logger.info(
        "url=%s, proxies=%s, params=%s, data=%s, json=%s, headers=%s, timeout=%s",
        redact_secrets(url),
        str(_redact_proxies_dict(proxies)),
        log_excerpt(_mask_params(params), _MAX_LOGGED_PARAMS),
        log_excerpt(_mask_params(data), _MAX_LOGGED_PARAMS),
        log_excerpt(_mask_params(json), _MAX_LOGGED_PARAMS),
        _redact_headers(headers_to_use),
        timeout,
    )


def _error_log_throttle(n_errored: int, max_logged: int) -> bool:
    """True while per-URL error logging in ``download_in_parallel`` is still under its cap --
    a batch with a large fraction of failing URLs would otherwise log one ERROR line per failed
    URL with no limit, compounding into thousands of lines for a large batch."""
    return n_errored <= max_logged


def _parse_retry_after(res: Any) -> Optional[float]:
    """Return the ``Retry-After`` delay in seconds, or None when the header is absent/unusable.

    Only the delta-seconds form is honoured; the HTTP-date form is rare in rate-limit responses
    and a mis-parsed date would produce a wildly wrong sleep. Absurd values are clamped so a
    hostile or buggy upstream cannot park the caller for hours.
    """
    try:
        raw = res.headers.get("Retry-After")
    except Exception as e:
        logger.warning("Response object exposes no readable headers mapping (%s); ignoring Retry-After.", e)
        return None
    return retry_after_seconds(raw, max_seconds=_MAX_RETRY_AFTER_SECONDS)


def _missing_bytes(res: Any) -> int:
    """How much of the body the server announced and did not send; 0 when it is complete or its length was never stated.

    urllib3 raises for such a body from version 2 on. Version 1.26, which ``requests`` accepts as well, only keeps the count.
    """
    left = getattr(getattr(res, "raw", None), "length_remaining", None)
    return left if isinstance(left, int) and left > 0 else 0


def _close_session(session: Any) -> None:
    """Close a ``requests.Session`` that has been replaced; without that its pool of connections stays open for as long as somebody refers to it."""
    if session is not None:
        try:
            session.close()
        except Exception as e:
            logger.exception(e)
