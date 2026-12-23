"""One TLS context for all HTTP clients of this package, and the client of a single lookup."""

from __future__ import annotations

import contextlib
import functools
import os
import ssl
from typing import Any, Iterator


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


@contextlib.contextmanager
def lookup_client(client: Any, **options: Any) -> Iterator[Any]:
    """``client`` as it is, or when it is None a new ``httpx.Client`` with ``options``, closed at the end.

    A lookup that must not raise enters it inside its ``try``: no client can be made while the environment names a proxy or a certificate file that httpx
    cannot use.
    """
    if client is not None:
        yield client
        return
    import httpx

    with contextlib.closing(httpx.Client(verify=tls_context(), **options)) as own:
        yield own
