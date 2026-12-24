"""A secret handed to a helper that logs its arguments is in no log record, whether it is passed by keyword, by position or nested."""

import logging

import pytest

from pyutilz.dev.logginglib import logged
from pyutilz.system.monitoring import log_duration

MARKER = "Zq7leaked"

_CALLS = {
    "keyword": ((), {"password": MARKER}),
    "positional": ((MARKER,), {}),
    "nested": ((), {"options": {"api_key": MARKER}}),
}


def _login(password=None, options=None):
    return True


def _texts(records) -> str:
    return "\n".join(f"{record.getMessage()} {record.args!r} {record.exc_text or ''}" for record in records)


@pytest.mark.parametrize("shape", sorted(_CALLS))
@pytest.mark.parametrize("decorator", [log_duration(threshold=0.0), logged(include_node_ip=False)], ids=["log_duration", "logged"])
def test_the_secret_is_in_no_record(decorator, shape, caplog):
    args, kwargs = _CALLS[shape]
    caplog.set_level(logging.DEBUG)
    results: dict = {}
    wrapped = decorator(_login if decorator.__qualname__.startswith("log_duration") else lambda password=None, options=None, results_log=None: results.update(results_log or {}))
    wrapped(*args, **kwargs)
    assert MARKER not in _texts(caplog.records)
    assert MARKER not in repr(results.get("parameters"))
