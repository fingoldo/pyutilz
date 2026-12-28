"""Canonical secret-redaction helpers.

Leaf module (stdlib ``re`` only -- no other pyutilz imports), so it can be imported from anywhere
without creating a cycle. Ported from a downstream project's consolidated scrubber, itself the
union of 5+ independently-drifted regex pairs that had accumulated across that codebase (a DSN
scrubber that didn't know about API tokens, a token scrubber that didn't know about DSNs, etc.)
with no shared test suite to catch the drift -- this is meant to be the one place new secret
shapes get added going forward, for every downstream project.

Two entry points, matching two genuinely different use cases:

* :func:`sanitize_dsn` -- mask *only* the password portion of a DSN, preserving the rest
  (host/port/db) for operational debugging. Connection-retry logs want the host visible so
  operators can tell environments apart.
* :func:`redact_secrets` -- the general-purpose "this arbitrary exception text might contain ANY
  secret shape" scrubber for log lines and values about to be persisted. Fully redacts an embedded
  DSN (no host preserved) since callers of this function are handling free-form crash text, not a
  connection string they need to keep partially readable.
"""

from __future__ import annotations

import re
from typing import Optional

# ---------------------------------------------------------------------------
# The words that name a credential.
# ---------------------------------------------------------------------------
# One list for both uses below: a ``key=value`` pair inside a text, and the name a value arrives under. A word counts anywhere in a longer name
# (``aws_secret_access_key``, ``clientSecret``, ``apiKeys``), so ordinary words that contain one are excluded one by one: author, authority, authenticate,
# secretary, tokenizer, cookiecutter.
_CREDENTIAL_WORDS = (
    r"pass[_-]?(?:word|wd|phrase|code|key)|pwd"
    r"|(?:api|private|access|account|signing|encryption|master|shared)[ _-]?key"
    r"|secret(?!ar[iy])|credential|cookie(?!cutter)|auth(?!or(?!i[sz]ation)|enticate)"
)
# How many there are is not a secret: ``max_tokens=4096``, ``token_count: 12``, ``cookies: 3``.
_COUNT = r"(?:tokens|cookies|token[ _-]?(?:count|limit|budget|usage|length|size|rate|cost|price|window))"
# ``pass`` is a part of too many words (bypass, passed, compass), so it counts only as the last word of a name: ``db_pass``, ``smtpPass``, ``pass2``.
_LAST_WORD_PASS = r"(?:(?<![A-Za-z])|(?-i:(?<=[a-z])(?=P)))pass[0-9]*"

# ---------------------------------------------------------------------------
# DSN credentials, "scheme://user:pass@host" form (any scheme).  # pragma: allowlist secret
# ---------------------------------------------------------------------------
# The password ends at the LAST ``@`` of the same run of non-whitespace. This is deliberate: it guarantees the credential is
# ALWAYS fully masked, even when the password itself contains ``@`` (e.g. ``user:p@ss@host``). The trade-off is
# cosmetic over-masking when an unrelated ``@`` (e.g. an email address) appears later in the same
# token -- that errs on the safe side (never under-masks / never leaks the password) over stopping
# at the first ``@``, which would leak the tail of the password.
# The username part is ``*`` not ``+``: ``redis://:password@host`` (empty user) is the standard
# password-only Redis/valkey URL form, and the old ``[^:]+`` skipped it entirely.
# Two patterns, not one: ``://user:`` followed by ``\S+@`` reads the rest of the run again from every ``://`` in it, which took 1.5 s
# on 24 KB of them. The first pattern starts only where a run starts, so every run is read once.
_RUN_WITH_AT_RE = re.compile(r"(?<!\S)\S+@")
_DSN_USER_RE = re.compile(r"://[^:@/\s]*:")
# The one-pattern form, for callers that substitute it themselves (``.sub(r"\1***\2", text)``). ``redact_secrets`` does not use it: on a long run of ``://``
# it reads the rest of the run again from each one.
DSN_PASSWORD_RE = re.compile(r"(://[^:@/\s]*:)[^\s]+(@)")

# libpq also accepts the password as a query-string parameter (``?password=...``); without this,
# DSNs using that form leak in full.
DSN_PASSWORD_QUERY_RE = re.compile(r"([?&]password=)[^&\s]+", re.I)

# Scheme-qualified belt-and-suspenders DSN pattern -- catches a raw DSN embedded mid-sentence in
# free-form exception text, fully redacting it (host included) rather than trying to preserve
# DSN shape.
# ``*`` on the username for the same empty-username reason as DSN_PASSWORD_RE above; redis/amqp
# are the schemes where the password-only DSN form is the common case.
DSN_SCHEME_RE = re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb|rediss?|amqps?)://[^\s:@/]*:[^\s@/]+@\S+")

# ---------------------------------------------------------------------------
# Telegram bot tokens / Bearer / Authorization headers / token & api_key query params.
# ---------------------------------------------------------------------------
# Both scheme names are ordinary words too. After ``Bearer`` everything is masked but the words that follow it in a sentence; after ``Basic``, whose
# credential is always base64, everything that is not a plain word. ``realm=`` follows them in ``WWW-Authenticate``, the question a server asks.
_AFTER_BEARER = r"tokens?|auth|authentication|authorization|schemes?|headers?|credentials?|realm|formats?|types?|of|is|was|has|or|and|in|for|with|must|not"
TELEGRAM_TOKEN_RE = re.compile(
    r"/bot[A-Za-z0-9:_-]+/"
    r"|(?<=[?&])token=[^&\s]+"
    r"|(?<=[?&])api[_-]?key=[^&\s]+"
    rf"|\bBearer[ \t]+(?!(?:{_AFTER_BEARER})\b)(?:\"[^\"\s]+\"|'[^'\s]+'|[^\s\"'\\]+)"
    r"|\bBasic[ \t]+(?!realm=|(?-i:[A-Z]?[a-z]+|[A-Z]+)(?![A-Za-z0-9+/=_-]))[^\s\"'\\]{4,}",
    re.IGNORECASE,
)

# ``Authorization`` and ``Cookie`` header lines. The value goes on to the end of the line, to a ``\r\n`` written out in a repr, or to the quote that
# opened before the name (``curl -H "Authorization: Token abc" https://host``): a scheme other than Bearer or Basic is followed by several fields, and a
# cookie header by several cookies. A quoted name (``{"Authorization": "Token abc"}``) is left to the key=value rule.
_HEADER_NAME = r"(?:http[_-])?(?:(?:proxy|x)[_-])?authorization|(?:http[_-])?(?:set-)?cookie"
CREDENTIAL_HEADER_RE = re.compile(
    rf"([\"'])({_HEADER_NAME}):[ \t]*(?=\S)(?!\1)((?:\\.|(?!\1)[^\r\n\\])+)"
    rf"|(?:(?<![A-Za-z0-9_.\"'-])|(?<=\\n))({_HEADER_NAME}):[ \t]*(?=\S)((?:(?!\\[rn])[^\r\n])+)",
    re.IGNORECASE,
)
# Schemes whose credential is one word, so that the rest of the line can stay, and schemes with several fields.
_ONE_WORD_SCHEMES = frozenset(("bearer", "basic", "token", "apikey", "api-key", "negotiate", "ntlm"))
_SCHEMES = _ONE_WORD_SCHEMES | {"digest", "oauth", "hawk", "signature", "aws4-hmac-sha256"}

# ---------------------------------------------------------------------------
# Generic "key=value" / "key: value" secret-shaped fields.
# ---------------------------------------------------------------------------
# Separator: REQUIRES a literal ``:`` or ``=`` (optionally padded with whitespace) between the
# key and the value -- whitespace ALONE as a separator is a real false-positive trap once a broad
# key like "auth" is included: plain English text like "...and oauth flows" or "Unexpected token
# in response" would have a bare space after "auth"/"token" and get spuriously redacted. Requiring
# the punctuation is strictly safer.
#
# A value that is masked already is left alone: this rule runs after the ones for headers and for ``Bearer``, and a text may pass through here twice.
# Key AFFIXES: the keyword alternation is wrapped in optional ``[A-Za-z0-9_.-]*`` runs on each side,
# so a key that merely CONTAINS one of the keywords matches too -- without them ``secret_key=``,
# ``aws_secret_access_key=`` and ``api_key_id=`` all passed through in the clear (only keys ENDING in
# a bare keyword, e.g. ``client_secret=``, were redacted).
# The affix runs are BOUNDED ({0,64}) and the whole key is preceded by a negative lookbehind so a
# match can only start at a token boundary: an unbounded leading ``*`` re-scanned the rest of the
# line from every offset, which is quadratic on a long unbroken identifier run.
# Separator padding is ``[ \t]*``, NOT ``\s*``: ``\s`` matches a newline, so a line ending in a bare
# ``password:`` label swallowed the line break AND the first token of the following line (the first
# frame of a traceback).
# QUOTED keys and QUOTED values: the key may be wrapped in matching ``"``/``'`` (group 1, back-
# referenced after the key so ``"password'`` is not treated as a quoted key), because a JSON body,
# a Python ``repr()`` of a config dict and a quoted TOML/YAML key all put the quote BETWEEN the
# keyword and the separator -- ``{"password": "s3cret"}`` passed through completely unredacted
# while the identical unquoted ``password=s3cret`` was caught. The value alternation tries a
# quoted run first so the closing quote is consumed as part of the secret rather than left
# dangling (``"s3cret"`` -> ``***``, not ``***"``). An escaped quote belongs to the value, also when its backslash is doubled, as in the
# repr of a JSON text (``"a\\"b"``): more of the word follows it there, which a closing quote never has. A value whose closing quote is missing, because
# the text was cut off, goes on to the end of the line. In JSON inside a JSON string the quotes themselves are escaped, ``\"password\": \"s3cret\"``.
# Then come a mapping or a list of credentials, with one more level inside. The fallback for bare values is ``\S+``, with the scheme word before it:
# ``HTTP_AUTHORIZATION=Token abc``.
_AFFIX = r"[A-Za-z0-9_.-]{0,64}"
_SEPARATOR = r"[ \t]*(?:[:=]=|=>|[:=])[ \t]*"
_AFTER_QUOTE = r"(?:[\s,;:)\]}>&|\"'\\]|\Z)"
SECRET_KEY_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])((?:\\{0,7}[\"'])?)"
    # The cheap check first: most words of a text have no separator after them. A key can be two words: ``api key: ...``.
    r"(?=[A-Za-z0-9_.-]+(?: [A-Za-z0-9_.-]+)?\\{0,7}[\"']?[ \t]*[:=])"
    # Not a count, not a header line (masked before this rule), not a test result (``PASS: test_login``).
    rf"(?!(?i:{_AFFIX}{_COUNT}{_AFFIX})\1{_SEPARATOR}[\"']?[-+]?[0-9][0-9_]*(?:\.[0-9]+)?[\"']?(?![^\s,;)\]}}&]))"
    rf"(?!(?:(?<=\\)n)?(?i:{_HEADER_NAME}):|PASS:)"
    rf"((?i:{_AFFIX}(?:{_CREDENTIAL_WORDS}|token(?!i[sz])){_AFFIX}|{_AFFIX}{_LAST_WORD_PASS}))\1"
    rf"{_SEPARATOR}(?!(?:(?:Bearer|Basic)[ \t]+)?\*\*\*)"
    r"(?:(\\{1,7}[\"'])(?:(?!(?<!\\)\3)[^\r\n])*(?:\3)?"
    rf"|[bBuU]?\"(?:[^\"\\]|\\\\\"(?!{_AFTER_QUOTE})|\\[\s\S])*\"|[bBuU]?'(?:[^'\\]|\\\\'(?!{_AFTER_QUOTE})|\\[\s\S])*'"
    r"|[bBuU]?[\"'][^\r\n]*"
    r"|\{(?:[^{}]|\{[^{}]*\})*\}|\[(?:[^\[\]]|\[[^\[\]]*\])*\]"
    r"|(?:(?i:token|api-?key|negotiate|ntlm|digest|oauth)[ \t]+)?\S+)"
)

# ---------------------------------------------------------------------------
# Credential-shaped NAMES (a variable/parameter/column name, not a text run).
# ---------------------------------------------------------------------------
# The patterns above match a secret by its SHAPE inside free text; this one matches by the NAME a
# value arrives under, for callers holding a mapping (a decorator's kwargs, a config dict, a row)
# where the value itself may be an unremarkable-looking string. It lives here rather than being
# re-declared per consumer because a second copy of this vocabulary is exactly the drift this
# module was extracted to end; ``duplicate_credential_regex`` in ``py_ci_shared.code_audit`` flags one.
CREDENTIAL_NAME_RE = re.compile(
    rf"(?i){_CREDENTIAL_WORDS}|(?!{_COUNT})token(?!i[sz])"
    r"|(?:access|refresh|auth|api|bearer|session|bot|device|personal)[ _-]?tokens"
    rf"|{_LAST_WORD_PASS}\Z"
    r"|(?:(?<![A-Za-z0-9])|(?-i:(?<=[a-z0-9])(?=P)))prox(?:y|ies)(?-i:(?![a-z]))"
)


# ---------------------------------------------------------------------------
# Standalone high-entropy credential shapes (no ``key=`` label needed).
# ---------------------------------------------------------------------------
# These appear bare in pasted logs, env dumps and commit diffs, where the generic key=value pattern
# has no label to anchor on. Every alternative is a fixed literal prefix followed by ONE bounded
# character class -- no nested quantifier, so there is no catastrophic backtracking on a long
# non-matching run.
HIGH_ENTROPY_TOKEN_RE = re.compile(
    r"\bgh[pousr]_[A-Za-z0-9]{36,}|\bgithub_pat_[A-Za-z0-9_]{22,}"  # GitHub personal-access / OAuth / server / user / refresh tokens
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"  # AWS access key id, long-lived or temporary
    r"|\bsk-[A-Za-z0-9_-]{20,}"  # OpenAI-style secret keys, including sk-proj-..., sk-ant-... and sk-or-...
    r"|\b(?:xai-|gsk_|hf_)[A-Za-z0-9]{30,}|\bAIza[0-9A-Za-z_-]{35}"  # xAI, Groq, Hugging Face, Google
    r"|\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"  # Stripe
    r"|\bxox[abeoprs]-[A-Za-z0-9-]{10,}"  # Slack
    r"|\bglpat-[A-Za-z0-9_-]{20,}"  # GitLab
    r"|\beyJ[A-Za-z0-9_-]{8,1024}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"  # JSON web token: header, claims and signature
    r"|\b[0-9]{8,12}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])"  # Telegram bot token outside of its URL
)

# PEM private-key blocks are redacted whole (header, body and footer): a partial key body in a log is
# still a leak. A block whose footer is missing, because the text was cut off, loses its header and the lines after it that look like key material:
# full lines, then the shorter last one. What else follows a bare header stays. The body stops at the next header, so a text full of headers is read once.
_NEW_LINE = r"(?:\s|\\[rnt])+"
PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY(?: BLOCK)?-----"
    r"(?:(?:(?!-----(?:BEGIN|END) )[\s\S])*-----END (?:[A-Z ]+ )?PRIVATE KEY(?: BLOCK)?-----"
    rf"|(?:{_NEW_LINE}[A-Za-z][A-Za-z-]*: [^\r\n\\]*)*(?:{_NEW_LINE}[A-Za-z0-9+/=]{{40,}})*"
    r"(?:(?:[\r\n]|\\[rn])+(?:[A-Za-z0-9+/=]{16,}|[A-Za-z0-9+/=]+(?=\s*(?:[\r\n\\\"']|\Z)|\.\.|\u2026)))?)"
)

# A text without any of these has nothing for the rules that go by a word, which are the slow ones. No word here has an ``i``, since a case-insensitive
# pattern also takes the dotless one for it, and ``str.casefold`` does not.
_WORDS_TO_LOOK_FOR = ("pass", "pwd", "key", "secret", "cred", "cook", "auth", "token", "bearer", "bas", "/bot")


def _mask_dsn_password(m: "re.Match[str]") -> str:
    """Substitution callback for :data:`_RUN_WITH_AT_RE`: mask from the first ``://user:`` of the run up to its last ``@``."""
    run = m.group(0)
    user = _DSN_USER_RE.search(run)
    if user is None or user.end() == len(run) - 1:  # no DSN, or an empty password
        return run
    return f"{run[: user.end()]}***@"


def sanitize_dsn(text: str) -> str:
    """Mask passwords in DSN strings to prevent credential leakage in logs.

    Preserves the rest of the DSN (host/port/db) so operators can still tell environments apart
    in a connection-retry log line -- only the password itself is masked.

    >>> sanitize_dsn("postgresql://user:s3cret@host/db")  # pragma: allowlist secret
    'postgresql://user:***@host/db'
    >>> sanitize_dsn("OperationalError('connection refused')")
    "OperationalError('connection refused')"
    >>> sanitize_dsn("postgresql://host/db?user=u&password=s3cret&sslmode=require")
    'postgresql://host/db?user=u&password=***&sslmode=require'
    >>> sanitize_dsn("postgresql://user:p@ss@host/db")  # pragma: allowlist secret
    'postgresql://user:***@host/db'
    """
    if "://" in text:
        text = _RUN_WITH_AT_RE.sub(_mask_dsn_password, text)
    text = DSN_PASSWORD_QUERY_RE.sub(r"\1***", text)
    return text


def _mask_header(m: "re.Match[str]") -> str:
    """Substitution callback for :data:`CREDENTIAL_HEADER_RE`: ``Authorization: Token ***``, ``Cookie: ***``.

    Keeps a scheme word that is known (any other first word can be the credential itself) and, after a credential of one word, the rest of the line.
    """
    quote, quoted_name, quoted_value, name, value = m.groups()
    label = f"{quote or ''}{quoted_name or name}:"
    scheme, *fields = (quoted_value or value).split(None, 1)
    if "cookie" in label.lower() or not fields or scheme.lower() not in _SCHEMES:
        return f"{label} ***"
    rest = "" if scheme.lower() not in _ONE_WORD_SCHEMES else fields[0][len(fields[0].split(None, 1)[0]) :]
    return f"{label} {scheme} ***{rest}"


def _telegram_sub(m: "re.Match[str]") -> str:
    """Substitution callback for :data:`TELEGRAM_TOKEN_RE`.

    Preserves a leading ``Bearer``/``Basic`` label so the scrubbed text stays
    readable (``"Bearer ***"`` instead of a bare ``"***"``); the bot-URL-path and
    ``token=``/``api_key=`` query-param alternatives have no useful label to preserve, so they
    collapse to a bare ``"***"``.
    """
    lower = m.group(0).lower()
    if lower.startswith("bearer"):
        return "Bearer ***"
    if lower.startswith("basic"):
        return "Basic ***"
    return "***"


def redact_secrets(text: object, limit: Optional[int] = None) -> str:
    """Redact every secret-shaped substring in ``text`` -- the one canonical scrubber for
    arbitrary exception/error text destined for a log line OR a persisted (DB) field. Returns
    ``""`` for falsy input.

    Applies, in order: PEM private-key blocks, scheme-qualified DSN (full redaction), generic ``user:pass@`` DSN, DSN
    ``?password=`` query param, ``Authorization`` and ``Cookie`` header lines, Telegram bot-token and Bearer/Basic forms, then generic
    ``key=value`` secret fields and standalone high-entropy token shapes (``ghp_``/``AKIA``/``sk-``, a JSON web token). Order matters: a rule that takes one
    word would cut the beginning off a longer secret and leave the rest without the shape by which the rule for it finds it. So a private key goes before
    ``JWT_SECRET=`` in front of it, and ``Authorization: Token abc`` before the generic pass, which would stop after ``Token``.

    >>> redact_secrets("postgresql://user:s3cret@host/db")  # pragma: allowlist secret
    '<dsn-redacted>'
    >>> redact_secrets("connect to postgres://admin:s3cret@db.example.com/prod fast")  # pragma: allowlist secret
    'connect to <dsn-redacted> fast'
    >>> redact_secrets("Send Bearer ghp_secret_TOKEN123 to authenticate.")  # pragma: allowlist secret
    'Send Bearer *** to authenticate.'
    >>> redact_secrets("call failed: api_key=sk-super-secret-123 token: deadbeefcafe")  # pragma: allowlist secret
    'call failed: api_key=*** token=***'
    >>> redact_secrets('{"api_key": "sk-live-abc"}')  # pragma: allowlist secret
    '{"api_key"=***}'
    >>> redact_secrets("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI")  # pragma: allowlist secret
    'AWS_SECRET_ACCESS_KEY=***'
    >>> redact_secrets("max_tokens=4096, author: John")
    'max_tokens=4096, author: John'
    >>> redact_secrets("")
    ''
    >>> redact_secrets(None)
    ''
    """
    if not text:
        return ""
    s = PEM_PRIVATE_KEY_RE.sub("<private-key-redacted>", str(text))
    s = DSN_SCHEME_RE.sub("<dsn-redacted>", s)
    s = sanitize_dsn(s)
    folded = s.casefold()
    if any(word in folded for word in _WORDS_TO_LOOK_FOR):
        if "author" in folded or "cook" in folded:
            s = CREDENTIAL_HEADER_RE.sub(_mask_header, s)
        s = TELEGRAM_TOKEN_RE.sub(_telegram_sub, s)
        # The key's own quotes (group 1) are preserved around the key so a redacted JSON/dict line stays
        # recognisable as the field it came from: ``{"password"=***, ...}``.
        s = SECRET_KEY_VALUE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(1)}=***", s)
    s = HIGH_ENTROPY_TOKEN_RE.sub("***", s)
    if limit is not None:
        s = s[:limit]
    return s


# How much text beyond the shown part is scrubbed with it, so that a secret that runs over the edge is recognised as a whole.
_EXCERPT_OVERLAP = 4096


def log_excerpt(text: object, limit: int = 200) -> str:
    """The first ``limit`` characters of ``text`` for a log line: secrets masked, line breaks turned into spaces, and the full length when it was cut.

    For what the other side sent. An error page can be megabytes long, and it often repeats the cookies and tokens of the request.

    >>> log_excerpt("Internal error\\n  password=hunter2")  # pragma: allowlist secret
    'Internal error password=***'
    >>> log_excerpt("x" * 5000, limit=5)
    'xxxxx... (5000 characters)'
    """
    whole = text if isinstance(text, str) else str(text)
    shown = " ".join(redact_secrets(whole[: limit + _EXCERPT_OVERLAP], limit=None).split())
    if len(shown) <= limit and len(whole) <= limit + _EXCERPT_OVERLAP:
        return shown
    return f"{shown[:limit]}... ({len(whole)} characters)"
