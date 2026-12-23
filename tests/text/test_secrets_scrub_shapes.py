"""The shapes a credential comes in: names, header lines, quoted values, tokens without a label, private keys, connection strings.

``VALUE`` stands for the credential. Real tokens are told by their shape, so the ones here are put together from parts: a scanner of this repository, and
of any service it is pushed to, would otherwise report them.
"""

import time

import pytest

from pyutilz.text.secrets_scrub import CREDENTIAL_NAME_RE, redact_secrets, sanitize_dsn

VALUE = "Zq7leaked"
BS = "\\"
BODY_LINE = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIB" + "AQC7VJTUt9Us8cKj"


def _header(kind: str = "RSA ") -> str:
    """The first line of a private key block."""
    return "-----BEGIN " + kind + "PRIVATE KEY-----"


def _footer(kind: str = "RSA ") -> str:
    """The last line of a private key block."""
    return "-----END " + kind + "PRIVATE KEY-----"


CREDENTIAL_NAMES = [
    "password", "passwords", "PASSWORD", "db_password", "mypassword", "userPassword", "password_v2", "passwd", "pwd", "db_pwd", "passphrase", "pass_phrase", "passcode", "passkey",
    "pass", "db_pass", "smtp.pass", "smtpPass", "pass2", "secret", "secrets", "client_secret", "clientSecret", "aws_secret_access_key", "credential", "credentials", "aws_credentials",
    "token", "access_token", "accessToken", "token_v2", "next_page_token", "auth", "authorization", "auth_header", "oauth2", "api_key", "api-key", "apikey", "apiKey", "X-Api-Key", "api_keys",
    "private_key", "privateKey", "access_key", "accessKeyId", "signing_key", "encryption_key", "master_key", "account_key", "shared_key", "cookie", "cookies", "session_cookie", "set-cookie",
]  # fmt: skip
ORDINARY_NAMES = [
    "author", "authors", "co_author", "authority", "authenticated", "WWW-Authenticate", "secretary", "tokenizer", "tokenizer_name", "tokenize", "tokenised", "cookiecutter",
    "bypass", "passed", "passes", "passing", "pass_rate", "compass", "passenger", "passive", "key", "keys", "monkey", "hotkey", "primary_key", "public_key", "username", "host",
]  # fmt: skip


class TestNamesInText:
    """``name=value`` and ``name: value``."""

    @pytest.mark.parametrize("name", CREDENTIAL_NAMES)
    @pytest.mark.parametrize("form", ["{}={}", "{}: {}", "{} = {}", "'{}': '{}'", '"{}": "{}"', "{} := {}", "'{}' => '{}'"])
    def test_the_value_of_a_credential_is_masked(self, name, form):
        out = redact_secrets("before " + form.format(name, VALUE) + ", after=1")
        assert VALUE not in out
        assert out.startswith("before ")
        a_header_line = form == "{}: {}" and name in ("authorization", "cookie", "set-cookie")
        assert out.endswith(": ***" if a_header_line else "after=1")

    @pytest.mark.parametrize("name", ORDINARY_NAMES)
    def test_the_value_of_an_ordinary_name_stays(self, name):
        text = f"{name}={VALUE}, {name}: {VALUE}, '{name}': '{VALUE}'"
        assert redact_secrets(text) == text

    @pytest.mark.parametrize("name", ["api key", "API key", "private key", "access key", "encryption key"])
    def test_a_name_of_two_words(self, name):
        assert redact_secrets(f"the {name}: {VALUE} was refused") == f"the {name}=*** was refused"

    @pytest.mark.parametrize(
        "text",
        [
            "max_tokens=4096", "max_tokens: 4096", '{"prompt_tokens": 12, "completion_tokens": 7}', "{'total_tokens': 19}", "token_count=10", "tokenCount: 10", "token_limit=1_000", "token budget: 5",
            "tokens: 1,234", "tokens=0.5", "cookies: 5 found", '"max_tokens": "4096"',
        ],
    )  # fmt: skip
    def test_a_number_of_tokens_is_not_a_token(self, text):
        assert redact_secrets(text) == text

    @pytest.mark.parametrize("text", [f"tokens={VALUE}", "max_tokens=4096abc", "token=123456", "auth_tokens: 1a2b"])
    def test_a_token_is_masked_when_the_value_is_no_count(self, text):
        assert redact_secrets(text).endswith("=***")

    @pytest.mark.parametrize(
        "text",
        [
            "and oauth flows here", "Unexpected token in response", "the session of the user ended", "your password was changed", "a secret between us", "PASS: test_login", "PASSED: 5, FAILED: 1",
            "Missing password:\nTraceback (most recent call last):", "bypass the cookie banner",
        ],
    )  # fmt: skip
    def test_prose_stays(self, text):
        assert redact_secrets(text) == text


class TestHeaderLines:
    """``Authorization`` and ``Cookie``, as a server or an HTTP client prints them."""

    @pytest.mark.parametrize("scheme", ["Token", "ApiKey", "Api-Key", "Bearer", "Basic", "Negotiate", "NTLM", "token"])
    def test_a_credential_of_one_word_goes_and_the_rest_of_the_line_stays(self, scheme):
        assert redact_secrets(f"Authorization: {scheme} {VALUE}9= refused") == f"Authorization: {scheme} *** refused"

    @pytest.mark.parametrize(
        "value",
        [
            f'Digest username="u", realm="r", response="{VALUE}"',
            f"AWS4-HMAC-SHA256 Credential=x/20230101/us-east-1, SignedHeaders=host, Signature={VALUE}",
            f'OAuth oauth_consumer_key="k", oauth_signature="{VALUE}"',
            f"Hawk id=1, mac={VALUE}",
        ],
    )
    def test_a_credential_of_several_fields_goes_to_the_end_of_the_line(self, value):
        assert redact_secrets(f"Authorization: {value}\nHost: a.example") == f"Authorization: {value.split()[0]} ***\nHost: a.example"

    @pytest.mark.parametrize("value", [VALUE, f"{VALUE} {VALUE}", f"Unheard-Of {VALUE}"])
    def test_a_first_word_that_is_no_known_scheme_goes_too(self, value):
        assert redact_secrets(f"Authorization: {value}\nHost: a.example") == "Authorization: ***\nHost: a.example"

    @pytest.mark.parametrize("name", ["Proxy-Authorization", "X-Authorization", "HTTP_AUTHORIZATION", "authorization", "AUTHORIZATION"])
    def test_the_names_an_authorization_header_has(self, name):
        assert redact_secrets(f"{name}: Token {VALUE} x") == f"{name}: Token *** x"

    @pytest.mark.parametrize("name", ["Cookie", "Set-Cookie", "cookie", "HTTP_COOKIE"])
    def test_every_cookie_of_a_cookie_header_goes(self, name):
        assert redact_secrets(f"> {name}: a=1; session={VALUE}; Path=/\n> Host: a.example") == f"> {name}: ***\n> Host: a.example"

    @pytest.mark.parametrize("quote", ["'", '"'])
    def test_a_header_in_a_command_line_ends_at_its_quote(self, quote):
        text = f"curl -H {quote}Authorization: Token {VALUE}{quote} -H {quote}Cookie: a=1; b={VALUE}{quote} https://a.example/x"
        assert redact_secrets(text) == f"curl -H {quote}Authorization: Token ***{quote} -H {quote}Cookie: ***{quote} https://a.example/x"

    def test_a_request_printed_as_a_repr_loses_the_headers_only(self):
        text = repr(f"GET / HTTP/1.1\r\nAuthorization: Digest a={VALUE}, b={VALUE}\r\nCookie: a=1; b={VALUE}\r\nHost: a.example\r\n")
        assert redact_secrets(text) == repr("GET / HTTP/1.1\r\nAuthorization: Digest ***\r\nCookie: ***\r\nHost: a.example\r\n")

    @pytest.mark.parametrize("quote", ["'", '"'])
    def test_headers_in_a_mapping(self, quote):
        q = quote
        text = f"{{{q}Authorization{q}: {q}Token {VALUE} {VALUE}{q}, {q}Cookie{q}: {q}a=1; b={VALUE}{q}, {q}Host{q}: {q}h{q}}}"
        assert redact_secrets(text) == f"{{{q}Authorization{q}=***, {q}Cookie{q}=***, {q}Host{q}: {q}h{q}}}"

    @pytest.mark.parametrize("scheme", ["Token", "ApiKey", "Bearer", "Negotiate"])
    def test_a_header_as_an_environment_variable(self, scheme):
        out = redact_secrets(f"HTTP_AUTHORIZATION={scheme} {VALUE} HOME=/root")
        assert VALUE not in out and out.endswith(" HOME=/root")

    @pytest.mark.parametrize("text", ["Authorization:", "Authorization:   ", "Cookie: \r\nHost: x", "the 'authorization:' header is missing", 'WWW-Authenticate: Bearer realm="x"', 'WWW-Authenticate: Basic realm="x"'])
    def test_a_header_without_a_credential_stays(self, text):
        assert redact_secrets(text) == text


class TestSchemeWordsInProse:
    """``Bearer`` and ``Basic`` are ordinary words too."""

    @pytest.mark.parametrize("text", ["Basic usage: run the tool", "Basic auth is off", "BASIC HTTP auth", "Basic v2 plan", "a Bearer token is needed", "Bearer authentication failed", "the bearer of this"])
    def test_a_sentence_stays(self, text):
        assert redact_secrets(text) == text

    @pytest.mark.parametrize("value", ["dXNlcjpwYXNz", "YWJjZA==", "abc123", "a+b/c="])
    def test_a_basic_credential_goes(self, value):
        assert redact_secrets(f"sent Basic {value} twice") == "sent Basic *** twice"

    @pytest.mark.parametrize("value", [VALUE, "plainword", f'"{VALUE}"', f"'{VALUE}'", "a.b-c_d~e+f/g="])
    def test_a_bearer_credential_goes(self, value):
        assert redact_secrets(f"sent Bearer {value} twice") == "sent Bearer *** twice"


class TestValues:
    """Where a value ends."""

    @pytest.mark.parametrize("quote", ["'", '"'])
    @pytest.mark.parametrize("inside", ["a{bs}{q}leak", "a{bs}{q} leak", "{bs}{q}leak", "leak{bs}{bs}", "a{bs}{bs}{bs}{q}leak", "a leak, b: leak", ""])
    def test_a_quoted_value_goes_whole(self, quote, inside):
        value = inside.format(bs=BS, q=quote)
        assert redact_secrets(f"{{password: {quote}{value}{quote}, x: 1}}") == "{password=***, x: 1}"

    @pytest.mark.parametrize("password", ['a"leak', 'a"b"leak', "a" + BS, "a b leak", "it's leak"])
    def test_a_json_text_and_its_repr(self, password):
        import json

        text = json.dumps({"password": password, "x": 1})
        assert redact_secrets(text) == '{"password"=***, "x": 1}'
        if "'" not in password:
            assert redact_secrets(repr(text)) == """'{"password"=***, "x": 1}'"""

    @pytest.mark.parametrize("password", ["leak", "a leak", 'a"leak', 'a"b"leak'])
    def test_a_json_text_inside_a_json_string(self, password):
        import json

        inner = json.dumps({"password": password, "x": 1})
        out = redact_secrets(json.dumps({"body": inner}))
        assert out == '{"body": "{' + BS + '"password' + BS + '"=***, ' + BS + '"x' + BS + '": 1}"}'

    @pytest.mark.parametrize("start", ['"', "'", 'b"', "b'", BS + '"'])
    def test_a_value_cut_off_before_its_closing_quote_goes_to_the_end_of_the_line(self, start):
        assert redact_secrets(f"password={start}a leak, b leak\nnext line") == "password=***\nnext line"

    @pytest.mark.parametrize("value", ["{'user': 'a', 'x': 'leak'}", "{a: {b: leak}, c: leak}", "['a', 'leak']", "[[a, leak], [leak]]"])
    def test_a_mapping_or_a_list_of_credentials_goes_whole(self, value):
        assert redact_secrets(f"credentials={value} next") == "credentials=*** next"

    @pytest.mark.parametrize(
        "text",
        [
            f'{{"password": "{VALUE}", "x": 1}}', f"Authorization: Token {VALUE} x", f"x Cookie: a={VALUE}", f"token: Bearer {VALUE} x", f"api_key={VALUE}, x=1", f"https://a.example/?password={VALUE}&x=1",
            f"ftp://u:{VALUE}@h/x", "{" + BS + '"password' + BS + '": ' + BS + f'"{VALUE}' + BS + '", x', f"{_header()}\n{BODY_LINE}\n{_footer()} x",
        ],
    )  # fmt: skip
    def test_a_second_pass_changes_nothing(self, text):
        once = redact_secrets(text)
        assert VALUE not in once and "x" in once
        assert redact_secrets(once) == once


class TestTokensWithoutALabel:
    """Tokens told by their prefix."""

    @pytest.mark.parametrize(
        "parts",
        [
            ("gh", "p_", "a1" * 20), ("gh", "s_", "a1" * 20), ("github", "_pat_", "11ABCDE0" * 5), ("AK", "IA", "ABCDEFGH23456789"), ("AS", "IA", "ABCDEFGH23456789"), ("sk", "-", "a1" * 20),
            ("sk", "-proj-", "a1" * 20), ("sk", "-ant-api03-", "a1_-" * 10), ("sk", "-or-v1-", "a1" * 20), ("xa", "i-", "a1" * 30), ("gs", "k_", "a1" * 25), ("hf", "_", "aB" * 17), ("AI", "za", "a1_-B" * 7),
            ("sk", "_live_", "a1" * 12), ("rk", "_test_", "a1" * 12), ("xo", "xb-", "123456789012-123456789012-a1b2"), ("xo", "xp-", "1234567890-a1b2"), ("gl", "pat-", "a1_-" * 5),
            ("ey", "JhbGciOiJIUzI1NiJ9", ".eyJzdWIiOiIxMjM0NTY3ODkwIn0", ".dozjgNryP4J3jVmN"), ("123456789", ":", "AAF-_" * 7),
        ],
        ids=lambda parts: "".join(parts)[:9],
    )  # fmt: skip
    def test_a_known_shape_goes_whole(self, parts):
        assert redact_secrets("key " + "".join(parts) + " end") == "key *** end"

    @pytest.mark.parametrize("text", ["sk-short", "sku-1234567890123456789012", "hf_model", "eyJ.a.b", "at 12345678:90", "AIza is a prefix", "xox-1234567890", "task-force-one-two-three-four"])
    def test_what_only_looks_like_one_stays(self, text):
        assert redact_secrets(text) == text


class TestPrivateKeys:
    """Blocks with a label before them, without a footer, on one line."""

    @pytest.mark.parametrize("label", ["", "JWT_SECRET=", "GITHUB_AUTH_KEY=", "token: ", "key: ", 'private_key="'])
    @pytest.mark.parametrize("line_end", ["\n", "\r\n", BS + "n", " "])
    def test_no_line_of_a_complete_block_stays(self, label, line_end):
        block = line_end.join([_header(), BODY_LINE, BODY_LINE, "leak=", _footer()])
        out = redact_secrets(f"before {label}{block}\nafter")
        assert BODY_LINE not in out and "leak" not in out and "PRIVATE KEY" not in out
        assert out.startswith("before ") and out.endswith("\nafter")

    @pytest.mark.parametrize("kind", ["", "RSA ", "EC ", "ENCRYPTED ", "OPENSSH "])
    def test_every_kind_of_key(self, kind):
        assert redact_secrets(f"a {_header(kind)}\n{BODY_LINE}\n{_footer(kind)} b") == "a <private-key-redacted> b"

    def test_a_pgp_block(self):
        block = f"{_header('PGP ')[:-5]} BLOCK-----\nVersion: 1\n\n{BODY_LINE}\n=abcd\n{_footer('PGP ')[:-5]} BLOCK-----"
        assert redact_secrets(f"a {block} b") == "a <private-key-redacted> b"

    @pytest.mark.parametrize("line_end", ["\n", "\r\n", BS + "n"])
    @pytest.mark.parametrize("last", ["", "leak", "leakleakleakleakleak", BODY_LINE])
    def test_a_block_cut_off_inside_its_body(self, line_end, last):
        assert redact_secrets("a " + line_end.join([_header(), BODY_LINE, last])).rstrip("\r\n" + BS + "n") == "a <private-key-redacted>"

    @pytest.mark.parametrize("mark", ["...", "\u2026", "..."])
    def test_a_block_cut_off_with_a_mark(self, mark):
        assert redact_secrets(f"a {_header()}\n{BODY_LINE}\nleak{mark} (cut)") == f"a <private-key-redacted>{mark} (cut)"

    def test_a_block_cut_off_in_its_first_line(self):
        assert redact_secrets(f"{_header()}\nMIIEpAIBAAKCAQEA0leak\n") == "<private-key-redacted>\n"

    def test_an_encrypted_block_without_a_footer(self):
        text = f"{_header()}\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0A1B2C3D\n\n{BODY_LINE}\nleak=\nRetrying in 5 s"
        assert redact_secrets(text) == "<private-key-redacted>\nRetrying in 5 s"

    @pytest.mark.parametrize("rest", [" is the first line of a key", "\nRetrying in 5 s, then the job stops"])
    def test_what_follows_a_bare_header_stays(self, rest):
        assert redact_secrets(_header() + rest) == "<private-key-redacted>" + rest

    def test_a_cut_off_block_before_a_complete_one(self):
        text = f"{_header()}\n{BODY_LINE}\n{_header()}\n{BODY_LINE}\n{_footer()}\nend"
        assert redact_secrets(text) == "<private-key-redacted>\n<private-key-redacted>\nend"

    def test_a_public_key_stays(self):
        text = f"-----BEGIN PUBLIC KEY-----\n{BODY_LINE}\n-----END PUBLIC KEY-----"
        assert redact_secrets(text) == text


class TestConnectionStrings:
    """``scheme://user:password@host``."""  # pragma: allowlist secret

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("ftp://u:p@h/x", "ftp://u:***@h/x"),
            ("ftp://u:p@ss@h/x", "ftp://u:***@h/x"),
            ("ftp://u:p://q@h/x", "ftp://u:***@h/x"),
            ("ftp://:p@h/x", "ftp://:***@h/x"),
            ("ftp://u:@h/x", "ftp://u:@h/x"),
            ("ftp://u@h/x", "ftp://u@h/x"),
            ("ftp://h:21/x mail a@b.example", "ftp://h:21/x mail a@b.example"),
            ("a ftp://u:p1@h1/x and\tftp://u2:p2@h2/y", "a ftp://u:***@h1/x and\tftp://u2:***@h2/y"),  # pragma: allowlist secret
            ("url=ftp://u:p@h/x;", "url=ftp://u:***@h/x;"),
            ("a@b://u:p@h/x", "a@b://u:***@h/x"),
        ],
    )
    def test_the_password_goes_and_the_rest_stays(self, text, expected):
        assert sanitize_dsn(text) == expected


NAMES_OF_VALUES = [*CREDENTIAL_NAMES, "proxy", "proxies", "http_proxy", "httpProxy", "refresh_tokens", "access_tokens"]


class TestNamesOfValues:
    """``CREDENTIAL_NAME_RE``: the name a value arrives under decides whether it is shown."""

    @pytest.mark.parametrize("name", NAMES_OF_VALUES)
    def test_a_credential(self, name):
        assert CREDENTIAL_NAME_RE.search(name)

    @pytest.mark.parametrize("name", [*ORDINARY_NAMES, "max_tokens", "prompt_tokens", "tokens", "token_count", "tokenLimit", "proximity", "approximate"])
    def test_no_credential(self, name):
        assert not CREDENTIAL_NAME_RE.search(name)


class TestLongTexts:
    """A long text without spaces, or full of the first half of a pattern, must not hold up the caller."""

    @pytest.mark.parametrize(
        "unit",
        ["a://b:", "a://b:c@", "password=", 'password="', "password='a ", "secret={", "secret=[ ", "secret={{}", "authorization: ", "'authorization:", "Bearer ", BS, BS + '"', _header() + "\n", "eyJaaaaaaaaa-", "a.b-c_d", " ", "\n"],
        ids=repr,
    )
    def test_the_time_stays_within_reach_of_ordinary_text(self, unit):
        size = 100_000

        def took(text: str) -> float:
            """The best of three runs, in seconds."""
            samples = []
            for _ in range(3):
                started = time.perf_counter()
                redact_secrets(text)
                samples.append(time.perf_counter() - started)
            return min(samples)

        ordinary = took("token of the request 12 was read: ok, " * (size // 38))
        assert took(unit * (size // len(unit))) < 60 * ordinary
