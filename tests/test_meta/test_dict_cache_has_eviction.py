"""Meta-test proposed after the 2026-07-21 audit round 2 meta-test review: a module-level
``dict``/``OrderedDict`` that's actually WRITTEN TO at runtime (not just declared once and read)
must show SOME evidence of bounding or cleanup, or it grows forever for the life of the process.

This is the ``_provider_cache``-shape bug class -- not just the ``@lru_cache`` variant covered by
the sibling ``test_cache_bounded_or_invalidatable.py``, but plain hand-rolled dicts used as an
insert-only cache. Writing this test surfaced two GENUINE new instances beyond the original audit
(proving the proactive-meta-test premise): ``core.safe_pickle._path_locks`` (one ``threading.Lock``
per distinct path ever ``safe_dump``/``safe_load``'d, no eviction -- fixed with reference-counted
cleanup rather than a plain LRU bound, since evicting a lock a thread is still blocked on would be
unsafe) and ``llm.token_counter._encoding_cache`` (one entry per distinct model-name string ever
resolved -- fixed with the same OrderedDict+LRU pattern as ``_provider_cache``).

Mechanism: find every module-level ``name = {}``/``dict()``/``OrderedDict()`` (or annotated
equivalent). If the same module also contains an INSERT site for that name
(``name[...] = ...``, ``name.update(``, or ``name.setdefault(``), require evidence of a bound or
cleanup path scoped to that specific name: a removal site (``name.pop(``, ``del name[``,
``name.popitem(``) or a comparison with ``len(name)``. A time to live does not count: it limits
the age of an entry, not the number of entries. Flag if neither exists.

FP risk (confirmed by running this against the current codebase before finalizing): pure
registration registries (``code_audit.registry._SCANNERS``, ``kernel_tuning.registry._REGISTRY``)
match the "insert site with no removal" shape structurally, but their key space is bounded by a
small, fixed, developer-controlled set (the number of scanner/tuner modules registered at
import/discovery time), not unbounded runtime/user input -- the actual bug class this test guards
against. Hand-curated whitelist (same idiom as ``test_no_module_reload.py``'s
``_PERMITTED_RELOAD_SITES``), not an auto-refreshed baseline, since a future dict that matches this
shape should require the SAME deliberate "is this really a bounded registry?" review, not silently
inherit a pass because some earlier, unrelated dict happened to be in the baseline.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile, SourceError, parse_file
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_REPO_ROOT = Path(pyutilz.__file__).resolve().parents[2]
_SRC_DIR = Path(pyutilz.__file__).resolve().parent

# "path/to/file.py:name" -> reason this dict's insert-only shape is safe (bounded key space by
# construction, not unbounded runtime/user input).
_PERMITTED_UNBOUNDED_DICTS: dict[str, str] = {
    "src/pyutilz/performance/kernel_tuning/registry.py:_REGISTRY": "tuner-spec registry "
    "populated by register_tuner_spec() at module discovery time -- key space is 'number of "
    "kernel-tuning modules', not runtime/user-driven input.",
    "src/pyutilz/llm/_anthropic_request.py:_LEARNED_THINKING_MODE": "one entry per model name that the API has answered about",
    "src/pyutilz/llm/openrouter_speech.py:_catalogue_cache": "one entry per base URL the program is configured with",
    "src/pyutilz/performance/gpu_hw_launch.py:_PROPS_BY_ID": "one entry per CUDA device of the machine",
}


def _is_dict_like(value: ast.expr) -> bool:
    if isinstance(value, ast.Dict):
        return True
    if isinstance(value, ast.Call):
        func = value.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        return name in ("dict", "OrderedDict")
    return False


def _module_level_dict_names(tree: ast.Module) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for node in tree.body:
        targets: list[ast.expr] = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target] if node.target else [], node.value
        if value is None or not _is_dict_like(value):
            continue
        for t in targets:
            if isinstance(t, ast.Name):
                out.append((t.id, node.lineno))
    return out


def _has_insert_site(src: str, name: str) -> bool:
    esc = re.escape(name)
    pattern = re.compile(rf"\b{esc}\s*\[[^\]]*\]\s*=(?!=)|\b{esc}\.update\(|\b{esc}\.setdefault\(")
    return bool(pattern.search(src))


def _has_removal_or_bound_evidence(src: str, name: str) -> bool:
    esc = re.escape(name)
    removal = re.compile(rf"\b{esc}\.pop\(|\bdel\s+{esc}\s*\[|\b{esc}\.popitem\(|\b{esc}\.move_to_end\(")
    size_check = re.compile(rf"\blen\(\s*{esc}\s*\)\s*[<>=]")
    return bool(removal.search(src) or size_check.search(src))


def _unbounded_dicts_in(parsed: ParsedFile) -> list[Finding]:
    """The module-level dicts of one file that something is put into and nothing is taken out of."""
    return [
        Finding(parsed.rel, lineno, "unbounded-dict", name)
        for name, lineno in _module_level_dict_names(parsed.tree)
        if _has_insert_site(parsed.source, name) and not _has_removal_or_bound_evidence(parsed.source, name)
    ]


def _find_unbounded_dict_caches(root: Path, min_files: int) -> list[str]:
    found = findings_over(root, _unbounded_dicts_in, min_files=min_files, allow_unparsed=False, use_git=None)
    return [f"src/pyutilz/{one.path}:{one.line} {one.message}" for one in found if f"src/pyutilz/{one.path}:{one.message}" not in _PERMITTED_UNBOUNDED_DICTS]


def test_no_unbounded_module_level_dict_caches():
    found = _find_unbounded_dict_caches(_SRC_DIR, min_files=150)
    if found:
        pytest.fail(
            f"{len(found)} module-level dict/OrderedDict used as an insert-only cache with no "
            f"visible eviction/removal path. This is the _provider_cache bug shape -- one entry "
            f"per distinct key ever seen, kept forever. Either add a bound (OrderedDict + "
            f"popitem(last=False) LRU eviction, a TTL check, or reference-counted cleanup if "
            f"entries are synchronization primitives whose identity matters -- see "
            f"core.safe_pickle._path_locks), OR if the key space is genuinely small and "
            f"developer-controlled (a registration registry, not runtime/user-driven input), add "
            f"a reviewed entry to _PERMITTED_UNBOUNDED_DICTS:\n  " + "\n  ".join(found)
        )


def test_permitted_unbounded_dicts_still_exist():
    """A stale whitelist entry hides that the dict is gone or renamed -- clean up after the
    underlying edit so the whitelist stays an accurate record."""
    missing = []
    for key in _PERMITTED_UNBOUNDED_DICTS:
        rel_path, name = key.rsplit(":", 1)
        py = _REPO_ROOT / rel_path
        if not py.exists():
            missing.append(f"{key} (file no longer exists)")
            continue
        try:
            tree = parse_file(py)
        except SourceError:
            missing.append(f"{key} (file unreadable/unparsable)")
            continue
        names = {n for n, _ in _module_level_dict_names(tree)}
        if name not in names:
            missing.append(key)
    if missing:
        pytest.fail(f"_PERMITTED_UNBOUNDED_DICTS has entries for dict(s) that no longer exist -- clean up after rename/removal:\n  " + "\n  ".join(missing))


def test_the_scan_finds_a_dict_that_only_grows(tmp_path):
    (tmp_path / "caches.py").write_text(
        "_grows = {}\n_bounded = OrderedDict()\n_table = {'a': 1}\n\ndef put(key, value):\n    _grows[key] = value\n    _bounded[key] = value\n    if len(_bounded) > 9:\n        _bounded.popitem()\n",
        encoding="utf-8",
    )
    assert _find_unbounded_dict_caches(tmp_path, min_files=1) == ["src/pyutilz/caches.py:1 _grows"]
