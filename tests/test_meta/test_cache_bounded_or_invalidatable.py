"""Meta-test proposed after the 2026-07-21 audit round 2 meta-test review: every
``@lru_cache``/``@functools.cache``-decorated function in this package must be either bounded
(a finite ``maxsize``) or, if it caches forever by design (``maxsize=None`` / bare ``@cache``,
or a zero-argument "singleton settings" shape), have some documented way to invalidate it.

Class this catches: unbounded/TTL-less process-lifetime caches. Four of seven findings in the
2026-07-21 audit's concurrency/caching report were exactly this shape -- ``llm.factory``'s
``_provider_cache`` (unbounded dict, not even ``lru_cache``, see the sibling
``test_dict_cache_has_eviction.py``), ``llm.config``'s ``get_llm_settings()`` (a bare
``@lru_cache`` on a zero-arg singleton getter -- an API-key rotation never took effect without a
process restart), ``performance.kernel_tuning.registry``'s ``_choice_cache``, and the OpenRouter
model catalogue. All four are now fixed with an explicit bound (LRU eviction, TTL, or both) --
this test is the forward guard so the NEXT one gets caught before an audit has to find it.

Two independent checks:

1. ``maxsize=None`` (or bare ``@functools.cache``/``@cache``) is ALWAYS unconditionally flagged --
   there is no legitimate reason for a truly unbounded cache in this codebase; every current
   ``@lru_cache`` use already passes an explicit finite ``maxsize``, so this starts at zero
   findings and any future occurrence is a real regression, not a style nit.
2. A ZERO-ARGUMENT function decorated with ``@lru_cache(maxsize=N)`` (the "cache the one
   settings/probe result forever" shape) must have SOME invalidation story: either a
   ``<funcname>.cache_clear()`` call somewhere in src/ or tests/ (proves a reset path exists and
   is exercised), or a freshness/TTL-shaped identifier (case-insensitive ``ttl``/``freshness``/
   ``expir``/``max_age``) anywhere in the SAME module (proves the module's caching story has some
   time-based invalidation, even if it lives in a sibling function -- this is deliberately
   coarse; per-function dataflow proof is out of scope for an AST walk). Verified against the
   current codebase: ``cache_base.py``'s ``_cpu_model_slug()`` (CPU model is invariant for the
   process, no invalidation is ever needed) and ``hw_fingerprint()`` (has both an explicit
   ``cache_clear()`` call site in tests AND a documented 7-day on-disk freshness window) both
   satisfy this -- the check starts at zero findings too.
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, nodes_of
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_REPO_ROOT = Path(pyutilz.__file__).resolve().parents[2]
_SRC_DIR = Path(pyutilz.__file__).resolve().parent
_TESTS_DIR = _REPO_ROOT / "tests"
_MIN_FILES = 150

_CACHE_CLEAR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.cache_clear\(")
_FRESHNESS_RE = re.compile(r"ttl|freshness|expir|max_age", re.IGNORECASE)


def _is_lru_cache_or_cache_decorator(node: ast.expr) -> tuple[bool, bool]:
    """Return (is_cache_decorator, is_unbounded) for one decorator expression."""
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
        if name != "lru_cache":
            return False, False
        for kw in node.keywords:
            if kw.arg == "maxsize" and isinstance(kw.value, ast.Constant) and kw.value.value is None:
                return True, True
        return True, False
    if isinstance(node, ast.Attribute):
        return node.attr == "cache", True
    if isinstance(node, ast.Name):
        return node.id == "cache", True
    return False, False


def _param_count(fn: ast.FunctionDef) -> int:
    a = fn.args
    return len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs) + (1 if a.vararg else 0) + (1 if a.kwarg else 0)


def _cached_functions_in(parsed: ParsedFile) -> list[Finding]:
    """The functions with a cache decorator that need a look, in one file.

    Rule ``unbounded``: maxsize=None or a bare @cache. Rule ``no-arguments``: a function without parameters under a BOUNDED
    @lru_cache(maxsize=N), in a module that names nothing about freshness.
    """
    found: list[Finding] = []
    is_fresh = bool(_FRESHNESS_RE.search(parsed.source))
    for node in nodes_of(parsed.tree, ast.FunctionDef, ast.AsyncFunctionDef):
        for dec in node.decorator_list:
            is_cache, is_unbounded = _is_lru_cache_or_cache_decorator(dec)
            if is_cache and is_unbounded:
                found.append(Finding(parsed.rel, node.lineno, "unbounded", node.name))
            elif is_cache and _param_count(node) == 0 and not is_fresh:
                found.append(Finding(parsed.rel, node.lineno, "no-arguments", node.name))
    return found


@lru_cache(maxsize=4)
def _cached_functions(root: Path, min_files: int = _MIN_FILES) -> tuple[Finding, ...]:
    return tuple(findings_over(root, _cached_functions_in, min_files=min_files, allow_unparsed=False, use_git=None))


def _of_rule(rule: str, found: tuple[Finding, ...]) -> list[Finding]:
    return [one for one in found if one.rule == rule]


def _cleared_functions_in(parsed: ParsedFile) -> list[Finding]:
    """The names with a ``<name>.cache_clear(`` call in one file."""
    return [Finding(parsed.rel, 1, "cleared", name) for name in sorted(set(_CACHE_CLEAR_RE.findall(parsed.source)))]


def _cleared_function_names(*roots: Path, min_files: int = _MIN_FILES) -> set[str]:
    return {one.message for root in roots for one in findings_over(root, _cleared_functions_in, min_files=min_files, allow_unparsed=False, use_git=None)}


def _without_a_reset(found: tuple[Finding, ...], cleared: set[str]) -> list[str]:
    return [f"src/pyutilz/{one.path}:{one.line} {one.message}" for one in _of_rule("no-arguments", found) if one.message not in cleared]


def test_no_unbounded_lru_cache():
    unbounded = [f"src/pyutilz/{one.path}:{one.line} {one.message} (unbounded: maxsize=None / bare @cache)" for one in _of_rule("unbounded", _cached_functions(_SRC_DIR))]
    if unbounded:
        pytest.fail(
            f"{len(unbounded)} unbounded cache decorator(s) found. ``maxsize=None`` / bare "
            f"``@functools.cache`` grows without limit for the life of the process -- give it an "
            f"explicit finite ``maxsize=N``, or if it's a zero-arg singleton getter, an "
            f"OrderedDict+LRU-eviction or TTL scheme like llm.config.get_llm_settings():\n  " + "\n  ".join(unbounded)
        )


def test_zero_arg_lru_cache_has_invalidation_story():
    unresolved = _without_a_reset(_cached_functions(_SRC_DIR), _cleared_function_names(_SRC_DIR, _TESTS_DIR))
    if unresolved:
        pytest.fail(
            f"{len(unresolved)} zero-argument @lru_cache function(s) with no visible "
            f"invalidation story (no `<funcname>.cache_clear()` call anywhere in src/tests, and "
            f"no ttl/freshness/expir/max_age identifier in the same module). This is the "
            f"get_llm_settings() bug shape -- a cache that can never pick up a config/env/API-key "
            f"change without a process restart. Add a `.cache_clear()` call site (production code "
            f"or at least a test that exercises resetting it), or a documented TTL/freshness "
            f"window, or explain in a comment why this value is truly invariant for the process "
            f"lifetime (like cache_base.py's _cpu_model_slug -- CPU model never changes):\n  " + "\n  ".join(unresolved)
        )


def test_the_scan_tells_a_cache_without_a_bound_or_a_reset(tmp_path):
    (tmp_path / "caches.py").write_text(
        "@lru_cache(maxsize=None)\ndef endless(key): ...\n\n@cache\ndef bare(): ...\n\n@lru_cache(maxsize=1)\ndef settings(): ...\n\n"
        "@lru_cache(maxsize=1)\ndef probe(): ...\n\n@lru_cache(maxsize=8)\ndef bounded(key): ...\n",
        encoding="utf-8",
    )
    (tmp_path / "fresh.py").write_text("TTL = 5\n\n@lru_cache(maxsize=1)\ndef timed(): ...\n", encoding="utf-8")
    (tmp_path / "resets.py").write_text("probe.cache_clear()\n", encoding="utf-8")
    found = _cached_functions(tmp_path, min_files=1)
    assert [one.message for one in _of_rule("unbounded", found)] == ["endless", "bare"]
    assert _without_a_reset(found, _cleared_function_names(tmp_path, min_files=1)) == ["src/pyutilz/caches.py:8 settings"]
