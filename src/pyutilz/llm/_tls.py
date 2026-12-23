"""One TLS context for all HTTP clients of this package."""

from __future__ import annotations

import functools
import os
import ssl


def tls_context() -> ssl.SSLContext:
    """What httpx would make for each client by itself: the certificates of certifi, or those that ``SSL_CERT_FILE`` or ``SSL_CERT_DIR`` names.

    To read them takes from some tens of milliseconds to half a second, a hundred times as long as the rest of a client does, and every event loop gets a
    client of its own (see ``PerLoopHTTPClient``). Any number of clients, threads and event loops can share one context.
    """
    return _context_for(os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR"))


@functools.lru_cache(maxsize=4)
def _context_for(_cert_file: str | None, _cert_dir: str | None) -> ssl.SSLContext:
    """The context for these values of the two variables, which httpx reads itself."""
    import httpx

    return httpx.create_ssl_context()
