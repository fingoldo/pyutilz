"""A single checked entry point for outbound HTTP requests built from untrusted data.

Any pipeline that builds request URLs from data it did not author (an API payload's embedded
``image_url``, a registry's ``Source.url``, a query-string built by interpolating an external id)
is one `file:///etc/passwd` or `ftp://` value away from turning "fetch a resource" into a local
file read -- ``urllib.request.urlopen`` honours whatever scheme it is handed. Route every such
call through :func:`urlopen_checked` (or check with :func:`require_http_url` first) instead of
adding a scheme check at each call site individually -- a per-site check is a rule the next call
site silently opts out of.

The rule for what a redirect may carry along lives here too (:func:`is_credential_header`, :func:`keeps_credentials`), for this module's own opener and
for the downloads that go through ``requests``.

Ported from a downstream project's own single-purpose SSRF guard module.
"""

from __future__ import annotations

import re
import urllib.parse
import urllib.request
from typing import Any, Dict, FrozenSet, Iterable, Optional, Union

from pyutilz.text.secrets_scrub import CREDENTIAL_NAME_RE

# Re-exported (not defined here): the class now lives with its siblings in pyutilz.web.exceptions,
# while ``from pyutilz.web.url_guard import UnsafeURLError`` -- the historic path -- keeps working.
from .exceptions import UnsafeURLError

# Deliberately narrow: not a denylist of known-bad schemes (which a new one walks around) but the
# complete list of schemes a typical HTTP-fetch pipeline has a reason to speak.
ALLOWED_SCHEMES: FrozenSet[str] = frozenset({"http", "https"})

_DEFAULT_PORTS = {"http": 80, "https": 443}

# ``Ocp-Apim-Subscription-Key`` and ``X-Functions-Key`` are credentials whose name does not say so; the two names left out are not.
_KEY_HEADER_RE = re.compile(r"(?i)(?<!idempotency)(?<!websocket)[-_]key\Z")


def require_http_url(url: str, allowed_schemes: Union[FrozenSet[str], str] = ALLOWED_SCHEMES) -> str:
    """Return ``url`` unchanged when its scheme is in ``allowed_schemes`` (default http/https),
    else raise :class:`UnsafeURLError`.

    Parsed with ``urllib.parse.urlsplit`` rather than a string-prefix test, so ``HTTP://``,
    surrounding whitespace, and a scheme-relative ``//host/path`` (no scheme at all -- ``urlopen``
    would reject it later with a message naming urllib rather than the caller) all resolve to the
    same verdict here.
    """
    if isinstance(allowed_schemes, str):  # ("https") is a string: "http" would be found inside it
        allowed_schemes = frozenset((allowed_schemes,))
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in allowed_schemes:
        raise UnsafeURLError(f"refusing to open non-HTTP(S) URL (scheme {scheme!r}): {url!r}")
    if not parsed.netloc:
        raise UnsafeURLError(f"refusing to open URL with no host: {url!r}")
    return url


def is_credential_header(name: str) -> bool:
    """True when the header ``name`` carries a credential: ``Authorization``, ``Cookie``, and any other whose name says so (``X-Api-Key``, ``X-Auth-Token``).

    A session cookie counts, because whoever has it is logged in; browsers do not send one to another site after a redirect either.
    """
    return bool(CREDENTIAL_NAME_RE.search(name) or _KEY_HEADER_RE.search(name))


def _port_of(address: urllib.parse.SplitResult) -> Optional[int]:
    """The port that ``address`` names, or else the usual one of its scheme."""
    return address.port if address.port is not None else _DEFAULT_PORTS.get(address.scheme.lower())


def keeps_credentials(old_url: str, new_url: str) -> bool:
    """True when a redirect from ``old_url`` to ``new_url`` may take the caller's credentials along.

    It may on the same scheme, host and port, and on the step from http to https of that host. Another host or port may not see them, and neither may
    the plain-text connection of the same host after https.
    """
    old, new = urllib.parse.urlsplit(old_url), urllib.parse.urlsplit(new_url)
    old_scheme, new_scheme = old.scheme.lower(), new.scheme.lower()
    if old.hostname != new.hostname or (old_scheme != new_scheme and (old_scheme, new_scheme) != ("http", "https")):
        return False
    try:
        old_port, new_port = _port_of(old), _port_of(new)
    except ValueError:  # best-effort: the server named a port that is not a number, and nothing can be sent there anyway
        return False
    return old_port == new_port or (old_port, new_port) == (_DEFAULT_PORTS["http"], _DEFAULT_PORTS["https"])


class _CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-applies the scheme allow-list to every redirect hop, not just the first URL.

    ``urllib``'s stock handler permits a redirect to ``http``, ``https`` OR ``ftp``, so a checked
    ``https://`` fetch could still be bounced to ``ftp://internal-host/...`` -- the allow-list this
    module exists to enforce would hold for hop 0 only. Host/IP-range filtering (localhost, RFC1918,
    169.254.169.254) is explicitly OUT of scope here: this module gates schemes, and a redirect to
    an internal ``http://`` address is still allowed.

    It also takes the credentials out of the request when :func:`keeps_credentials` says that the next address must not see them. urllib's stock
    ``redirect_request`` copies every header onto the new request and compares no hosts at all, so a caller passing
    ``headers={"Authorization": "Bearer <token>"}`` had that token sent on to whatever host the server named in ``Location``, with no error and no log
    line. A redirect within the host keeps the headers, so an API that adds a trailing slash or moves the caller to https keeps working.
    """

    def __init__(self, allowed_schemes: FrozenSet[str] = ALLOWED_SCHEMES, secret_headers: Iterable[str] = ()) -> None:
        self.allowed_schemes = allowed_schemes
        self.secret_headers = frozenset(name.lower() for name in secret_headers)

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        """The request for the next address, without the caller's credentials when they must not go there.

        Raises :class:`UnsafeURLError` for a ``newurl`` whose scheme is not allowed.
        """
        require_http_url(newurl, self.allowed_schemes)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and not keeps_credentials(req.full_url, new_req.full_url):
            for name in [n for n in new_req.headers if is_credential_header(n) or n.lower() in self.secret_headers]:
                del new_req.headers[name]
        return new_req


def urlopen_checked(
    target: Union[str, urllib.request.Request],
    timeout: float = 30,
    allowed_schemes: FrozenSet[str] = ALLOWED_SCHEMES,
    *,
    proxies: Optional[Dict[str, str]] = None,
    secret_headers: Iterable[str] = (),
) -> Any:
    """``urllib.request.urlopen`` with the scheme validated first -- on the supplied URL AND on every
    redirect hop. Accepts a URL string or a prepared ``Request``.

    Returns the raw ``urlopen`` context manager, so an existing ``with urlopen(...) as resp:``
    call site keeps working unchanged once swapped to call this instead.

    ``proxies`` controls the ROUTE, which for a metered pool is a billing decision rather than a
    connectivity one:

    * ``None`` (default) -- unchanged behaviour: urllib's usual ``ProxyHandler`` reads
      ``http_proxy``/``https_proxy`` from the environment.
    * ``{}`` -- NO proxy, whatever the environment says. This is urllib's equivalent of
      ``requests``' ``proxies={}, trust_env=False``, and it is the only way a caller can make
      "direct" a property of the call rather than of the machine it happens to run on.
    * a mapping -- exactly those proxies, environment ignored.

    Headers that carry a credential do not follow a redirect to another host or from https to http. They are recognised by name (see
    :func:`is_credential_header`); ``secret_headers`` names the ones that cannot be.
    """
    url = target if isinstance(target, str) else target.full_url
    require_http_url(url, allowed_schemes)
    # A dedicated opener (not the module-level default) so the redirect check applies here without
    # mutating global urllib state that other libraries in the process share.
    handlers: list = [_CheckedRedirectHandler(allowed_schemes, secret_headers)]
    if proxies is not None:
        # FIRST in the chain and explicit: `build_opener` adds a default `ProxyHandler` only when
        # the caller supplies none, so passing one -- including an empty one -- is what suppresses
        # the environment lookup.
        handlers.insert(0, urllib.request.ProxyHandler(proxies))
    opener = urllib.request.build_opener(*handlers)
    # nosec B310 - the call above raises UnsafeURLError unless the scheme is allowed, and the opener
    # re-checks each redirect target; this is the one audited urlopen call bandit cannot see the
    # guard through.
    return opener.open(target, timeout=timeout)  # nosec B310  # audit-exempt: resource_handle_safety -- returns the handle as its public API; the caller owns closing it
