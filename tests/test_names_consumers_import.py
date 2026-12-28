"""Names other projects import from pyutilz stay importable after internal moves."""

from __future__ import annotations

from pyutilz.core import _log_throttle
from pyutilz.dev import logginglib
from pyutilz.text.secrets_scrub import DSN_PASSWORD_RE


def test_the_throttle_state_is_the_same_object_through_logginglib():
    """A consumer's test clears these through ``logginglib``; a copy would leave the real throttle untouched."""
    assert logginglib._log_throttle_last is _log_throttle._log_throttle_last
    assert logginglib._log_throttle_lock is _log_throttle._log_throttle_lock
    assert logginglib._log_throttle_counts is _log_throttle._log_throttle_counts


def test_the_dsn_password_pattern_masks_only_the_password():
    """The password goes, also one holding ``@``; scheme, user, host and database stay."""
    dsn = "postgres://bob:p@ss@db.local:5432/jobs"  # pragma: allowlist secret
    assert DSN_PASSWORD_RE.sub(r"\1***\2", dsn) == "postgres://bob:***@db.local:5432/jobs"
    assert DSN_PASSWORD_RE.sub(r"\1***\2", "redis://:hunter2@cache") == "redis://:***@cache"  # pragma: allowlist secret
