"""Typed exceptions for the web domain, mirroring pyutilz.llm.exceptions's pattern.

Lets callers discriminate error conditions via ``except SpecificError`` instead of string-matching
a generic ``RuntimeError``/``ValueError`` message. Not a full hierarchy for every condition --
just the highest-traffic ones.
"""

from __future__ import annotations


class WebError(Exception):
    """Root of the web domain's exception hierarchy.

    Exists so ``except WebError`` reliably catches every error this package raises on purpose.
    Each concrete subclass keeps its original builtin base as a SECOND base, so code written
    against ``except RuntimeError``/``except ValueError`` keeps working unchanged.
    """


class ProxyConfigurationError(WebError, RuntimeError):
    """A required proxy credential/setting (API key, host, port) is missing or malformed."""


class ProxyFetchError(WebError, RuntimeError):
    """A proxy-provider API call (subscriptions, endpoint list) failed against every endpoint tried."""


class ProxyCheckError(WebError, RuntimeError):
    """A proxy is not in effect or cannot be reached: the outside sees the machine's own address, or no address could be found out through it."""


class NoFreeProxyError(WebError, TimeoutError):
    """Every proxy of the pool was in use or put aside after a failure, and none became free within the time the caller allowed."""


class OutcomeUnknownError(WebError, RuntimeError):
    """A request that must not be carried out twice was sent, but no complete answer came back: the server may have carried it out or not.

    Not an ``OSError``, although a broken connection is the cause: whatever repeats a call after a network error would repeat this request too.
    """


class UnsafeURLError(WebError, ValueError):
    """Raised when a URL's scheme is not one the caller is permitted to open.

    A ``ValueError`` subclass because that is what callers building a URL from untrusted data
    already guard against, and because it must NOT be an ``OSError``: retry-on-transient-network-
    fault logic typically retries ``OSError``, and retrying a rejected scheme would only delay the
    same refusal. Lives here rather than in ``url_guard`` so the web domain has exactly one
    exception home; ``pyutilz.web.url_guard.UnsafeURLError`` still resolves via re-export.
    """
