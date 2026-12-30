"""Meta-test proposed after the 2026-07-21 audit round 2 meta-test review: ``logger.exception()``
must only ever be called from WITHIN an active ``except`` handler (lexically) -- calling it
anywhere else means ``sys.exc_info()`` is empty or stale by the time it runs, silently logging
"NoneType: None" instead of the real traceback.

Class this catches: this generalizes the ``system/monitoring.py`` bug fixed earlier this round,
where a heartbeat callback captured/logged an exception from a context that could run on a
DIFFERENT thread (or after the original handler had already returned) than the one that caught
it -- ``sys.exc_info()`` is thread-local and stack-scoped, so ``logger.exception()`` called from
that deferred context produced a useless, traceback-less log line while looking, at a glance,
like it was doing the right thing.

Note: an earlier, broader design for this test also flagged ``except`` handlers that log the
bound exception variable via ``logger.warning``/``error``/``critical`` WITHOUT a paired
``logger.exception()``/``exc_info=``. Implementing and running that check against this codebase
surfaced 38 matches; spot-checking a representative sample (``database.db``'s ``DuplicateTable``
vs ``InternalError`` handlers logging the identical way except for severity+traceback,
``web.web``'s deliberately-terse retry-loop warning, ``cloud.cloud``'s S3-download retry) showed
the overwhelming majority are a DELIBERATE, existing convention distinguishing expected/routine
failures (log tersely, no traceback needed) from unexpected/serious ones (already correctly using
``.exception()``) -- not a bug class an AST shape check can reliably tell apart from intentional
style. That check was dropped rather than shipped as a high-noise gate; this file keeps only the
half that measured near-zero false positives against the current codebase.

Mechanism: AST-walk every ``.py`` file for ``ast.Call`` nodes shaped ``<logger>.exception(...)``
where ``<logger>`` is a bare name or attribute access ending in ``logger``/``log``/``_logger``
(filters out unrelated ``.exception()`` methods on other objects, e.g.
``concurrent.futures.Future.exception()`` / tenacity's ``RetryCallState.outcome.exception()``,
which produced a false positive during design). For each match, walk up the PARENT chain until hitting either an ``ast.ExceptHandler``
(pass) or a ``FunctionDef``/``AsyncFunctionDef``/``Module`` boundary with no ``ExceptHandler`` in
between (fail) -- a lexically nested function called asynchronously (a thread-pool submission, a
callback, a scheduled task) is exactly the shape that produces a stale/empty ``sys.exc_info()``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of, parent_of
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_SRC_DIR = Path(pyutilz.__file__).resolve().parent

_LOGGER_NAMES = {"logger", "log", "_logger"}


def _is_logger_receiver(value: ast.expr) -> bool:
    if isinstance(value, ast.Name):
        return value.id.lower() in _LOGGER_NAMES
    if isinstance(value, ast.Attribute):
        return value.attr.lower() in _LOGGER_NAMES
    return False


def _has_enclosing_handler(tree: ast.Module, node: ast.AST) -> bool:
    cur: "ast.AST | None" = node
    while cur is not None:
        if isinstance(cur, ast.ExceptHandler):
            return True
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            return False
        cur = parent_of(tree, cur)
    return False


def _exception_calls_outside_handlers_in(parsed: ParsedFile) -> list[Finding]:
    return [
        Finding(parsed.rel, node.lineno, "exception-outside-handler", f"src/pyutilz/{parsed.rel}:{node.lineno}")
        for node in nodes_of(parsed.tree, ast.Call)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "exception" and _is_logger_receiver(node.func.value) and not _has_enclosing_handler(parsed.tree, node)
    ]


def _find_exception_calls_outside_handlers(root: Path, min_files: int) -> list[str]:
    return [one.message for one in findings_over(root, _exception_calls_outside_handlers_in, min_files=min_files, allow_unparsed=False, use_git=None)]


def test_no_logger_exception_calls_outside_an_active_handler():
    found = _find_exception_calls_outside_handlers(_SRC_DIR, min_files=150)
    if found:
        pytest.fail(
            f"{len(found)} logger.exception() call(s) with no enclosing except handler in the "
            f"same lexical function. sys.exc_info() is thread-local and stack-scoped -- calling "
            f"logger.exception() from a nested function that gets invoked asynchronously (a "
            f"thread-pool submission, a deferred callback, a different thread) after the "
            f"original handler's frame is gone produces a useless 'NoneType: None' traceback "
            f"instead of the real one. Either call logger.exception() synchronously inside the "
            f"except block, or capture the exception object explicitly (`except Exception as e:`) "
            f"and pass it to the deferred callback so it can log with `exc_info=e`:\n  " + "\n  ".join(found)
        )


def test_the_scan_finds_a_call_without_an_active_handler(tmp_path):
    (tmp_path / "beat.py").write_text(
        "try:\n    beat()\nexcept OSError:\n    logger.exception('in the handler')\n    def later():\n        self._logger.exception('its traceback is gone')\nfuture.exception()\n",
        encoding="utf-8",
    )
    assert _find_exception_calls_outside_handlers(tmp_path, min_files=1) == ["src/pyutilz/beat.py:6"]
