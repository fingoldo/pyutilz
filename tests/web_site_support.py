"""A network of prepared replies for the tests of ``pyutilz.web.web``.

:func:`serve` puts a :class:`Site` in the place of the transport adapter of ``requests``. Everything above it is the real thing: sessions, the merging of
headers, cookies, and the way ``requests`` works out where a redirect leads. No test that uses it opens a connection.
"""

from __future__ import annotations

import http.client
import io
import types
from typing import Any, Dict, List, NamedTuple, Optional
from urllib.parse import urlsplit

import requests
import urllib3

import pyutilz.web.web as web

# What the package holds after its import; a test starts from it and leaves it behind unchanged.
_DEFAULTS: Dict[str, Any] = {
    "cur_max_ip_queries": -1,
    "delay": 0,
    "failed_dict": None,
    "headers": {},
    "last_used_dict": None,
    "max_ip_queries": 0,
    "max_proxy_wait_seconds": None,
    "min_failed_idle_interval_minutes": None,
    "min_idle_interval_minutes": None,
    "num_ip_queries": 0,
    "proxies": None,
    "proxy_max_port": None,
    "proxy_min_port": None,
    "proxy_pass": None,
    "proxy_port": None,
    "proxy_server": None,
    "proxy_type": None,
    "proxy_user": None,
    "sess": None,
    "template_headers": None,
    "timeout": 10,
    "was_blocked": False,
}


class Sent(NamedTuple):
    """One request as it went out."""

    method: str
    url: str
    headers: Dict[str, str]
    port: Optional[int]  # of the proxy it went through


class _Socket:
    """The receiving end of a connection on which everything has already arrived."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def makefile(self, *_args: Any, **_kwargs: Any) -> io.BytesIO:
        return io.BytesIO(self._data)


class Reply(NamedTuple):
    """What the other side answers; ``missing`` is how many bytes of the announced length never arrive."""

    status: int = 200
    body: bytes = b"ok"
    headers: tuple = ()
    missing: int = 0

    def raw(self, method: str) -> urllib3.HTTPResponse:
        """The reply as ``urllib3`` hands it on. It does not check the length itself, as version 1.26 does not."""
        head = [f"HTTP/1.1 {self.status} reason", f"Content-Length: {len(self.body) + self.missing}", *self.headers, "", ""]
        received = http.client.HTTPResponse(_Socket("\r\n".join(head).encode("latin-1") + self.body), method=method)
        received.begin()
        return urllib3.HTTPResponse(
            body=received,
            headers=urllib3.HTTPHeaderDict(received.headers.items()) if hasattr(urllib3, "HTTPHeaderDict") else dict(received.headers.items()),
            status=received.status,
            preload_content=False,
            original_response=received,
            enforce_content_length=False,
            request_method=method,
        )


def redirect(to: str, *headers: str, status: int = 302) -> Reply:
    return Reply(status, b"moved", (f"Location: {to}", *headers))


class Site:
    """Gives the prepared replies and keeps the requests.

    ``replies`` is a mapping from address to reply, or a list that is used up one after another, whatever the address; the last one is given again and again.
    A reply can also be an exception, which is raised, or a function of the prepared request that returns one of these.
    """

    def __init__(self, replies: Any) -> None:
        self._replies = replies if isinstance(replies, dict) else list(replies)
        self.sent: List[Sent] = []

    def send(self, adapter: requests.adapters.HTTPAdapter, request: requests.PreparedRequest, **options: Any) -> requests.Response:
        """In the place of ``HTTPAdapter.send``."""
        parts = urlsplit(request.url)
        url = parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()  # the real adapter leaves the account out as well
        proxy = (options.get("proxies") or {}).get(parts.scheme)
        self.sent.append(Sent(request.method, url, dict(request.headers), urlsplit(proxy).port if proxy else None))
        if isinstance(self._replies, dict):
            reply = self._replies[url]
        else:
            reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, types.FunctionType):
            reply = reply(request)
        if isinstance(reply, Exception):
            raise reply
        return adapter.build_response(request, reply.raw(request.method))

    @property
    def urls(self) -> List[str]:
        return [sent.url for sent in self.sent]

    @property
    def ports(self) -> List[Optional[int]]:
        return [sent.port for sent in self.sent]


def serve(monkeypatch: Any, replies: Any) -> Site:
    """Replace the network by a :class:`Site` until the end of the test."""
    site = Site(replies)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", lambda adapter, request, **options: site.send(adapter, request, **options))
    return site


class Pauses(list):
    """In the place of ``sleep``: keeps the lengths of the pauses and takes no time. Code that would go on waiting for ever fails instead of hanging the run."""

    def __call__(self, seconds: float) -> None:
        self.append(seconds)
        assert len(self) < 1000, "the code under test does not stop waiting"


def fresh_state(monkeypatch: Any) -> Pauses:
    """Give the package the state it has after its import, for this test only. Pauses take no time; the list returned here shows them."""
    for name, value in _DEFAULTS.items():
        monkeypatch.setattr(web, name, value, raising=False)
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    pauses = Pauses()
    monkeypatch.setattr(web, "sleep", pauses)
    return pauses
