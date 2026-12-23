"""Meta-test proposed after the 2026-07-21 audit: every retry predicate in this codebase names
specific third-party SDK exception classes (``anthropic.RateLimitError``,
``google.genai.errors.ServerError``, ``redis.exceptions.AuthenticationError``, ...) and, in two of
the three real cases the audit found, got that class hierarchy WRONG -- either naming a class that
doesn't exist in the actually-installed SDK version (google.genai.errors), or missing that a
"permanent failure" class is secretly a SUBCLASS of the "transient, always retry" class it's
sibling to in the same except clause (redis AuthenticationError is a ConnectionError subclass).
Both bugs are invisible from reading the retry predicate's own source -- they only surface by
introspecting the REAL installed SDK's class hierarchy at runtime, exactly what this test does.

Guards every check with ``pytest.importorskip`` -- these are all optional dependencies; a CI run
without one installed skips that provider's check rather than failing on an unrelated missing
package (matches this repo's optional-dependency-isolation convention elsewhere in test_meta/).
"""
from __future__ import annotations

import pytest


def test_anthropic_retry_classes_exist_and_status_code_predicate_holds():
    """``_anthropic_answer.may_pass`` knows the errors of the SDK by two classes: ``APIStatusError`` with its ``status_code``, and ``APIConnectionError``,
    which ``APITimeoutError`` has to belong to. If the installed SDK renames one of them, moves the timeout elsewhere or drops the attribute, this fails
    loudly instead of the predicate silently going stale (the exact "SDK moved, predicate didn't" shape the 2026-07-21 audit found for
    OverloadedError/ServiceUnavailableError/DeadlineExceededError -- separate APIStatusError siblings, not InternalServerError subclasses)."""
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    from pyutilz.llm._anthropic_answer import may_pass

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    for status, passes in {400: False, 401: False, 404: False, 413: False, 429: True, 500: True, 503: True, 504: True, 529: True}.items():
        error = anthropic.APIStatusError("x", response=httpx.Response(status, request=request), body=None)
        assert may_pass(error) is passes, f"an anthropic.APIStatusError for HTTP {status} is taken for {'a permanent' if passes else 'a passing'} failure"
    siblings = [cls for cls in vars(anthropic).values() if isinstance(cls, type) and issubclass(cls, anthropic.APIStatusError)]
    assert anthropic.RateLimitError in siblings, "anthropic.RateLimitError is no APIStatusError any more, so may_pass does not see its status"
    for name, cause in {"APIConnectionError": httpx.ConnectError("refused"), "APITimeoutError": httpx.ReadTimeout("silent")}.items():
        failed = getattr(anthropic, name)(request=request)
        failed.__cause__ = cause  # as the SDK has it. Without one the error says that the request cannot be sent, see _anthropic_answer.never_goes_out
        assert may_pass(failed), f"anthropic.{name} is not taken for a connection that failed"


def test_gemini_retryable_error_classes_exist_in_installed_sdk():
    """gemini_provider.py's ``_is_retryable_genai_error`` names ``google.genai.errors.ClientError``/
    ``ServerError``. The original regression (2026-07-21 audit) was the predicate referencing a
    DIFFERENT library's (google.api_core.exceptions) classes entirely, matching nothing a real
    google-genai call ever raises -- so 429/5xx responses were silently never retried. This
    verifies the classes this module's own ``except ImportError`` guard depends on are real."""
    errors_mod = pytest.importorskip("google.genai.errors")
    assert hasattr(errors_mod, "ClientError"), "google.genai.errors.ClientError no longer exists in the installed SDK"
    assert hasattr(errors_mod, "ServerError"), "google.genai.errors.ServerError no longer exists in the installed SDK"

    from pyutilz.llm.gemini_provider import _is_retryable_genai_error

    for name, status, passes in (("ServerError", 503, True), ("ServerError", 501, False), ("ClientError", 429, True), ("ClientError", 400, False)):
        error = getattr(errors_mod, name)(status, {"error": {"code": status, "message": "x", "status": "y"}})
        assert _is_retryable_genai_error(error) is passes, f"a {name} for HTTP {status} is taken for {'a permanent' if passes else 'a passing'} failure"


def test_redis_authentication_error_is_a_connection_error_subclass():
    """redislib.py's retry loop relies on this exact, non-obvious fact: redis-py's
    AuthenticationError is a SUBCLASS of ConnectionError -- so a bare ``except ConnectionError:``
    retry branch would catch a permanent wrong-password failure too, looping forever. The fix
    (2026-07-21 audit) added a dedicated ``except AuthenticationError:`` branch placed BEFORE the
    ConnectionError branch specifically because of this subclass relationship. If a future redis-py
    release ever breaks this inheritance, this test fails loudly instead of the ordering-dependent
    fix silently becoming a no-op (dead branch never reached, or -- if inheritance is REMOVED --
    the exclusion redislib.py relies on simply stops applying)."""
    redis_exceptions = pytest.importorskip("redis.exceptions")
    assert issubclass(redis_exceptions.AuthenticationError, redis_exceptions.ConnectionError), (
        "redis.exceptions.AuthenticationError is no longer a subclass of ConnectionError -- "
        "redislib.py's except-AuthenticationError-before-except-ConnectionError ordering was built "
        "on this fact; verify the retry logic still classifies auth failures as permanent."
    )
