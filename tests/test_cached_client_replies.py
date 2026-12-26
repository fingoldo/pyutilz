"""What ``CachedHttpClient`` makes of the replies that real servers send: bodies cut short, outages, refusals, pages that are not UTF-8, damaged cache entries.

The replies are real ``http.client.HTTPResponse`` objects that read from memory, since a hand-written stand-in does not end a cut body the way http.client
does. No test opens a connection.
"""

from __future__ import annotations

import http.client
import io
import logging
import urllib.error

import pytest

from pyutilz.core import jsonlib
from pyutilz.core.env_flag import FALSE_SPELLINGS, TRUE_SPELLINGS
from pyutilz.web import cached_client
from pyutilz.web.cached_client import CachedHttpClient
from pyutilz.web.exceptions import UnsafeURLError

URL = "https://example.org/x"
RUSSIAN = "Привет, мир"


class _Socket:
    """The receiving end of a connection on which everything has already arrived."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def makefile(self, *_args, **_kwargs):
        return io.BytesIO(self._data)


def _reply(body: bytes, *headers: str) -> http.client.HTTPResponse:
    """The reply with exactly these headers and this much of the body, however long the headers say it is."""
    head = "".join(f"{line}\r\n" for line in ("HTTP/1.1 200 OK", *headers, ""))
    response = http.client.HTTPResponse(_Socket(head.encode("latin-1") + body))
    response.begin()
    return response


def _full(body: bytes, *headers: str) -> http.client.HTTPResponse:
    return _reply(body, f"Content-Length: {len(body)}", *headers)


def _refusal(code: int, **headers: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(URL, code, "msg", {name.replace("_", "-"): value for name, value in headers.items()}, None)


class _Server:
    """Gives the prepared replies one after another, the last one again and again, and keeps the requests and pauses it has seen."""

    def __init__(self, *replies) -> None:
        self._replies = replies
        self.requests: list = []
        self.pauses: list = []

    def open(self, request, **_kwargs):
        self.requests.append(request)
        reply = self._replies[min(len(self.requests), len(self._replies)) - 1]
        if callable(reply):
            reply = reply()
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def serve(monkeypatch):
    """Puts a :class:`_Server` with the given replies in the place of the network; pauses take no time."""

    def _serve(*replies) -> _Server:
        server = _Server(*replies)
        monkeypatch.setattr(cached_client, "urlopen_checked", server.open)
        monkeypatch.setattr(cached_client.time, "sleep", server.pauses.append)
        return server

    return _serve


@pytest.fixture
def client(tmp_path):
    return CachedHttpClient(tmp_path, min_interval=0)


def _entries(client: CachedHttpClient) -> list:
    return [jsonlib.loads(path.read_bytes()) for path in client.cache_dir.rglob("*.json")]


def _declared() -> http.client.HTTPResponse:
    return _reply(b"<doc>first half", "Content-Length: 1000")


def _chunked() -> http.client.HTTPResponse:
    return _reply(b"5\r\n<doc>\r\nff\r\nfirst half", "Transfer-Encoding: chunked")


class TestBodyCutShort:
    """The connection breaks in the middle of the body."""

    @pytest.mark.parametrize("cut", [_declared, _chunked], ids=["declared", "chunked"])
    @pytest.mark.parametrize("max_bytes", [cached_client.DEFAULT_MAX_RESPONSE_BYTES, None], ids=["capped", "uncapped"])
    def test_the_document_is_asked_for_again(self, client, serve, cut, max_bytes):
        client.max_bytes = max_bytes
        server = serve(cut, lambda: _full(b"<doc>whole</doc>"))
        assert client.get_text(URL, "tag") == "<doc>whole</doc>"
        assert len(server.requests) == 2

    @pytest.mark.parametrize("cut", [_declared, _chunked], ids=["declared", "chunked"])
    def test_half_a_document_is_neither_returned_nor_stored(self, client, serve, cut):
        server = serve(cut)
        assert client.get_text(URL, "tag") is None
        assert client.get_json(URL, "tag") is None
        assert len(server.requests) == 6
        assert _entries(client) == []

    def test_a_complete_body_is_accepted_with_and_without_a_declared_length(self, client, serve):
        serve(lambda: _full(b"abc"), lambda: _reply(b"abc", "Connection: close"), lambda: _reply(b"3\r\nabc\r\n0\r\n\r\n", "Transfer-Encoding: chunked"))
        assert [client.get_text(URL, tag) for tag in ("one", "two", "three")] == ["abc", "abc", "abc"]

    def test_an_unreadable_declared_length_is_no_length(self, client, serve):
        """`"²".isdigit()` is true and `int("²")` raises, so a test for digits is not enough."""
        serve(lambda: _reply(b"abc", "Content-Length: \xb2", "Connection: close"))
        assert client.get_text(URL, "tag") == "abc"


class TestOutageIsNotAnAnswer:
    OUTAGES = [
        urllib.error.URLError("no route"),
        TimeoutError("slow"),
        ConnectionResetError("reset"),
        http.client.BadStatusLine("nonsense"),
        *(_refusal(code) for code in (429, 500, 502, 503, 504)),
    ]
    REFUSALS_THAT_PASS = [_refusal(code) for code in (401, 403, 407, 408)]

    @pytest.mark.parametrize("problem", [*OUTAGES, *REFUSALS_THAT_PASS, _refusal(501)], ids=repr)
    def test_it_is_not_stored_and_the_next_call_gets_the_document(self, client, serve, problem):
        serve(problem)
        assert client.get_json(URL, "tag") is None
        assert client.get_text(URL, "tag", cache_failures=True) is None
        assert _entries(client) == []
        serve(lambda: _full(b'{"a": 1}'))
        assert client.get_json(URL, "tag") == {"a": 1}

    @pytest.mark.parametrize("problem", OUTAGES, ids=repr)
    def test_giving_up_is_reported_as_a_warning(self, client, serve, caplog, problem):
        serve(problem)
        with caplog.at_level(logging.WARNING):
            client.get_json(URL, "tag", retries=2)
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert record.getMessage().startswith(f"cached_client: no answer from {URL} after 2 attempts: ")

    def test_a_body_over_the_cap_is_not_stored_as_no_document(self, client, serve):
        client.max_bytes = 5
        serve(lambda: _full(b'{"a": 1}'))
        assert client.get_json(URL, "tag") is None
        assert _entries(client) == []
        client.max_bytes = 50
        assert client.get_json(URL, "tag") == {"a": 1}

    @pytest.mark.parametrize("answer", [_refusal(404), _refusal(410), lambda: _full(b"<html>no such page</html>"), lambda: _full(b"[" * 100_000)], ids=["404", "410", "html", "nested"])
    def test_the_answer_that_there_is_no_document_is_stored(self, client, serve, answer):
        server = serve(answer)
        assert client.get_json(URL, "tag") is None
        assert client.get_json(URL, "tag") is None
        assert len(server.requests) == 1

    def test_a_stored_no_is_not_used_where_it_must_be_asked_again(self, client, serve):
        serve(_refusal(404), lambda: _full(b'{"a": 1}'))
        assert client.get_json(URL, "tag") is None
        assert client.get_json(URL, "tag", cache_failures=False) == {"a": 1}
        assert client.get_json(URL, "tag") == {"a": 1}

    def test_get_text_stores_and_uses_the_no_as_well(self, client, serve):
        server = serve(_refusal(404))
        assert [client.get_text(URL, "tag", cache_failures=True) for _ in range(3)] == [None, None, None]
        assert len(server.requests) == 1
        assert client.get_text(URL, "tag") is None
        assert len(server.requests) == 2


class TestAttempts:
    @pytest.mark.parametrize("retries", [0, -1, 1])
    def test_there_is_at_least_one(self, client, serve, retries):
        server = serve(lambda: _full(b'{"a": 1}'))
        assert client.get_json(URL, "tag", retries=retries) == {"a": 1}
        assert len(server.requests) == 1

    def test_each_one_sends_a_request_of_its_own(self, client, serve):
        """urllib rewrites the request on its way to an https proxy; sent a second time, it asks for the whole address as if that were a path."""
        server = serve(_refusal(503), _refusal(503), lambda: _full(b"{}"))
        client.get_json(URL, "tag", headers={"X-Own": "1"})
        assert len({id(request) for request in server.requests}) == 3
        assert [(request.full_url, request.get_header("X-own")) for request in server.requests] == [(URL, "1")] * 3

    @pytest.mark.parametrize("asked", ["²", "nan", "-5", "inf", ""])
    def test_a_senseless_retry_after_leaves_the_usual_pause(self, client, serve, asked):
        server = serve(_refusal(429, Retry_After=asked), lambda: _full(b"{}"))
        assert client.get_json(URL, "tag") == {}
        assert server.pauses == [1.0]

    @pytest.mark.parametrize("url", ["http://127.0.0.1:9/a b", "http://127.0.0.1:9/ы"])
    def test_an_address_that_cannot_be_sent_does_not_end_the_batch(self, client, caplog, url):
        with caplog.at_level(logging.WARNING):
            assert client.get_json(url, "tag") is None
        assert [record.getMessage().split(" cannot be requested: ")[0] for record in caplog.records] == [f"cached_client: {url}"]
        assert _entries(client) == []

    def test_a_redirect_to_another_scheme_does_not_end_the_batch(self, client, serve, caplog):
        server = serve(UnsafeURLError("refusing to open non-HTTP(S) URL (scheme 'ftp'): 'ftp://example.org/x'"))
        with caplog.at_level(logging.WARNING):
            assert client.get_json(URL, "tag") is None
        assert len(server.requests) == 1
        assert "cannot be requested: refusing to open" in caplog.text


class TestEncoding:
    HTML = f'<html><head><meta charset="windows-1251"><title>{RUSSIAN}</title>'
    HTML_4 = f'<html><head><meta http-equiv="Content-Type" content="text/html; charset=windows-1251"><title>{RUSSIAN}</title>'
    XML = f'<?xml version="1.0" encoding="windows-1251"?><a>{RUSSIAN}</a>'

    @pytest.mark.parametrize(
        "text, encoding, header",
        [
            (RUSSIAN, "windows-1251", "Content-Type: text/html; charset=windows-1251"),
            (RUSSIAN, "utf-8", "Content-Type: text/html"),
            (RUSSIAN, "utf-8", "Content-Type: text/html; charset=iso-8859-1"),
            (RUSSIAN, "utf-16", "Content-Type: text/csv"),
            (RUSSIAN, "utf-8-sig", "Content-Type: text/csv"),
            (HTML, "windows-1251", "Content-Type: text/html"),
            (HTML_4, "windows-1251", "Content-Type: text/html"),
            (HTML, "windows-1251", "Content-Type: text/html; charset=no-such-encoding"),
            (XML, "windows-1251", "Content-Type: application/xml"),
            ("日本語", "iso2022_jp", "Content-Type: text/html; charset=iso-2022-jp"),
        ],
    )
    def test_a_text_is_read_as_the_server_or_the_document_says(self, client, serve, text, encoding, header):
        serve(lambda: _full(text.encode(encoding), header))
        assert client.get_text(URL, "tag") == text
        assert client.get_text(URL, "tag") == text  # the stored one

    def test_a_document_that_misnames_its_encoding_is_still_read(self, client, serve):
        text = '<?xml version="1.0" encoding="utf-16"?><a>plain</a>'
        serve(lambda: _full(text.encode()))
        assert client.get_text(URL, "tag") == text

    @pytest.mark.parametrize("charset", ["base64", "no-such-encoding", "idna"])
    def test_an_encoding_that_cannot_be_used_costs_one_character_and_not_the_batch(self, client, serve, charset):
        serve(lambda: _full(b"abc\xe9", f"Content-Type: text/plain; charset={charset}"))
        assert client.get_text(URL, "tag") == "abc�"

    @pytest.mark.parametrize("encoding, header", [("utf-8-sig", ""), ("windows-1251", "; charset=windows-1251"), ("utf-16", "")])
    def test_json_is_read_with_a_byte_order_mark_and_in_the_encoding_of_the_header(self, client, serve, encoding, header):
        serve(lambda: _full(f'{{"a": "{RUSSIAN}"}}'.encode(encoding), f"Content-Type: application/json{header}"))
        assert client.get_json(URL, "tag") == {"a": RUSSIAN}


class TestStoredEntries:
    @pytest.mark.parametrize("damaged", [b"\xff\xfe\x00{", b"[1, 2]", b"null", b'{"url": "x"}', b'{"data": '], ids=repr)
    def test_a_damaged_entry_is_fetched_again(self, client, serve, damaged):
        serve(lambda: _full(b'{"a": 1}'))
        for kind in ("json", "text"):
            path = client._cache_path(URL, "tag", kind=kind)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(damaged)
        assert client.get_json(URL, "tag") == {"a": 1}
        assert client.get_text(URL, "tag") == '{"a": 1}'
        assert client._stored(client._cache_path(URL, "tag"), "data") == (True, {"a": 1})

    def test_a_tag_for_each_account_keeps_their_answers_apart(self, client, serve):
        server = serve(lambda: _full(b'{"account": "a"}'), lambda: _full(b'{"account": "b"}'))
        assert client.get_json(URL, "account-a", headers={"Authorization": "Bearer A"}) == {"account": "a"}
        assert client.get_json(URL, "account-b", headers={"Authorization": "Bearer B"}) == {"account": "b"}
        assert [request.get_header("Authorization") for request in server.requests] == ["Bearer A", "Bearer B"]


@pytest.mark.parametrize("spelling, on", [*((s, True) for s in sorted(TRUE_SPELLINGS)), *((s, False) for s in sorted(FALSE_SPELLINGS)), ("", False), (" ON ", True)])
def test_the_offline_switch_is_spelled_like_every_other_one(tmp_path, monkeypatch, spelling, on):
    monkeypatch.setenv("MY_OFFLINE", spelling)
    assert CachedHttpClient(tmp_path, offline_env_var="MY_OFFLINE").offline() is on


@pytest.mark.parametrize("reply", [_refusal(404), _refusal(429, Retry_After="999"), lambda: _full(b"{bad"), lambda: _full(b"x" * 99), urllib.error.URLError("no route")], ids=["404", "429", "bad_json", "too_long", "no_route"])
def test_no_log_line_shows_the_key_in_the_address(client, serve, caplog, monkeypatch, reply):
    key = "k3y" * 11  # pragma: allowlist secret
    serve(reply)
    client.max_bytes = 50
    with caplog.at_level(logging.DEBUG):
        client.get_json(f"{URL}?q=1&api_key={key}", "tag")
        monkeypatch.setenv("MY_OFFLINE", "1")
        client.offline_env_var = "MY_OFFLINE"
        client.get_text(f"{URL}?q=1&api_key={key}", "tag")
    assert len(caplog.records) >= 2
    assert "q=1" in caplog.text
    assert key not in caplog.text


class TestACacheThatCannotBeWritten:
    def test_the_document_is_returned_all_the_same(self, serve, client, monkeypatch, caplog):
        """It had been fetched, and the caller got the PermissionError of the cache file in its place."""
        serve(lambda: _full(b'{"a": 1}'))

        def refused(*_args, **_kwargs):
            raise PermissionError(13, "in use")

        monkeypatch.setattr(cached_client, "atomic_write_bytes", refused)
        with caplog.at_level(logging.WARNING, logger=cached_client.logger.name):
            assert client.get_json(URL, "tag") == {"a": 1}
            assert client.get_text(URL, "tag") == '{"a": 1}'
        assert [message for message in caplog.messages if "cannot be written: [Errno 13] in use" in message] == caplog.messages and len(caplog.messages) == 2
