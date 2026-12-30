"""Meta-test proposed after the 2026-07-21 audit round 2 meta-test review: a module whose public
top-level functions are predominantly ``snake_case`` should not also expose a PascalCase/camelCase
one -- undiscoverable via the IDE-autocomplete convention the rest of the module trains a caller
to expect.

Class this catches: ``database.db.__init__``'s ``EnsurePgTableExists``/``ReadTableIntoDic``/
``ReadTableIntoDicReversed``/``GetIdByKeyFieldAndInsertIfNeeded`` mixed in with ~28 modern
snake_case functions (the original HIGH-severity audit finding, fixed with snake_case primaries +
deprecated PascalCase aliases). Running this check surfaced one more real instance beyond the
original audit -- ``database.db.sql_helpers.MakeSetExcludedClause`` (Hungarian-notation params
``sFields``/``bAddUpdatedAtTimestamp``, same TypeError-from-mismatched-keyword risk as the
original finding) -- now fixed the same way (renamed to ``make_set_excluded_clause``, old name
kept as a deprecated, warning wrapper).

Mechanism: per module, classify each public top-level function name against
``^[a-z_][a-z0-9_]*$``. If a module has BOTH matching and non-matching names, flag the
non-matching ones.

Baseline-JSON snapshot (same idiom as ``test_logger_lazy_formatting.py``), not an unconditional fail: the
5 non-conforming names currently in this codebase are all DELIBERATE, reviewed exceptions --
- ``EnsurePgTableExists``/``ReadTableIntoDic``/``ReadTableIntoDicReversed``/
  ``GetIdByKeyFieldAndInsertIfNeeded``/``MakeSetExcludedClause``: intentionally-kept, thin,
  ``DeprecationWarning``-emitting backward-compat aliases for their snake_case primaries -- they
  will ALWAYS match this check's shape (a PascalCase top-level def next to snake_case siblings) by
  design, since removing them is the actual backward-compat break this test elsewhere protects
  against (see ``test_api_stability.py``).
- ``web.browser.LoginAndGetCookies``: reviewed and deliberately NOT renamed -- unlike the cases
  above, its parameters are already fully modern/snake_case (``default_headers``,
  ``seconds_to_sleep_on_error``, ...), so there's no Hungarian-notation TypeError-from-keyword
  risk, only the function name's capitalization. A safe rename would additionally require
  threading a new name through a SELF-RECURSIVE call site (its own retry logic calls itself) and
  updating two test files' ``monkeypatch.setattr(browser_mod, "LoginAndGetCookies", ...)`` targets
  -- a disproportionate amount of churn/risk for a purely cosmetic inconsistency with no
  functional footgun, unlike the Hungarian-notation cases this check exists to catch.
A NEW module hitting this shape needs the SAME review (is this a deliberate, low-risk backward-
compat shim, or a genuine oversight?) before being grandfathered in.
"""

from __future__ import annotations

import ast
from pyutilz.core import jsonlib
import re
import sys
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_SRC_DIR = Path(pyutilz.__file__).resolve().parent
_BASELINE_PATH = Path(__file__).resolve().parent / "_naming_convention_baseline.json"

# Declared exceptions (owner decision, 2026-10-15): each name is kept on purpose, with its reason.
_DECLARED_NAMING_EXCEPTIONS = {
    "src/pyutilz/database/db/__init__.py EnsurePgTableExists": "deprecated PascalCase alias kept for backward compatibility; the snake_case name is the API and the legacy wrapper warns",
    "src/pyutilz/database/db/__init__.py GetIdByKeyFieldAndInsertIfNeeded": "deprecated PascalCase alias kept for backward compatibility; the snake_case name is the API",
    "src/pyutilz/database/db/__init__.py ReadTableIntoDic": "deprecated PascalCase alias kept for backward compatibility; the snake_case name is the API",
    "src/pyutilz/database/db/__init__.py ReadTableIntoDicReversed": "deprecated PascalCase alias kept for backward compatibility; the snake_case name is the API",
    "src/pyutilz/database/db/sql_helpers.py MakeSetExcludedClause": "deprecated PascalCase alias kept for backward compatibility; the snake_case name is the API",
    "src/pyutilz/web/browser.py LoginAndGetCookies": "public login helper; renaming breaks callers, a snake_case alias is the follow-up if the owner wants it",
}

_SNAKE_CASE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def _refresh_requested() -> bool:
    return "--refresh-naming-convention-baseline" in sys.argv


def _odd_names_in(parsed: ParsedFile) -> list[Finding]:
    """The public functions of one file that are not in snake_case, when another one is."""
    public = [node for node in parsed.tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_")]
    odd = [node for node in public if not _SNAKE_CASE_RE.match(node.name)]
    return [Finding(parsed.rel, node.lineno, "naming", f"src/pyutilz/{parsed.rel} {node.name}") for node in odd] if len(odd) < len(public) else []


def _build_findings(root: Path, min_files: int) -> set[str]:
    return {one.message for one in findings_over(root, _odd_names_in, min_files=min_files, allow_unparsed=False, use_git=None)}


def test_no_new_naming_convention_inconsistency():
    current = _build_findings(_SRC_DIR, min_files=150)

    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(jsonlib.dumps(sorted(current), indent=True), encoding="utf-8")
        pytest.skip(f"naming-convention baseline refreshed at {_BASELINE_PATH.name} ({len(current)} finding(s))")

    baseline = set(jsonlib.loads(_BASELINE_PATH.read_text(encoding="utf-8"))) | set(_DECLARED_NAMING_EXCEPTIONS)
    new = sorted(current - baseline)
    fixed = sorted(baseline - current)

    if fixed:
        sys.stderr.write(
            f"\n[test_no_new_naming_convention_inconsistency] {len(fixed)} site(s) DRAINED:\n  "
            + "\n  ".join(fixed[:15])
            + (f"\n  ... and {len(fixed) - 15} more" if len(fixed) > 15 else "")
            + "\n  Refresh: pytest ... --refresh-naming-convention-baseline\n"
        )

    if new:
        pytest.fail(
            f"{len(new)} non-snake_case public function(s) mixed into an otherwise snake_case "
            f"module. Either rename to snake_case (keeping the old name as a deprecated, "
            f"warning-emitting alias if it's an established public API -- see "
            f"database.db.sql_helpers.make_set_excluded_clause), OR if it's a reviewed, "
            f"low-risk exception, refresh the baseline after documenting why:\n  "
            + "\n  ".join(new[:30])
            + (f"\n  ... and {len(new) - 30} more" if len(new) > 30 else "")
        )


def test_the_scan_finds_a_name_that_differs_from_its_siblings(tmp_path):
    (tmp_path / "mixed.py").write_text("def read_table(): ...\ndef ReadTable(): ...\ndef _Private(): ...\n", encoding="utf-8")
    (tmp_path / "old_style.py").write_text("def ReadTable(): ...\n", encoding="utf-8")
    assert _build_findings(tmp_path, min_files=1) == {"src/pyutilz/mixed.py ReadTable"}
