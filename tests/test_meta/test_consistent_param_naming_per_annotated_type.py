"""Meta-test proposed after the 2026-07-21 audit round 2 meta-test review: within one module,
public top-level functions whose FIRST parameter carries the SAME concrete (dotted/attribute)
type annotation should spell that parameter the same way.

Class this catches: this automates the hand-curated pins already established this round --
``pandaslib.frames``'s ``df``/``X``/``ref_df`` split for the identical "a pandas DataFrame"
concept (fixed: renamed to ``df`` everywhere), and ``system.parallel``'s ``n_jobs``/``n_cores``/
``nworkers`` split for "degree of parallelism" (fixed: standardized on ``n_jobs``). Running this
check surfaced one more real, previously-unnoticed instance: ``pandaslib.dtypes``'s
``get_categorical_columns_indices(ds: pd.DataFrame)`` -- every OTHER function in that module
spells the identical role ``df`` -- now renamed (no caller used the keyword form, confirmed via
grep, so this was a safe, non-breaking rename).

Mechanism: per module, group public top-level functions by the exact string form of their FIRST
parameter's annotation -- restricted to dotted/attribute annotations (``pd.DataFrame``,
``pl.DataFrame``), deliberately excluding bare builtin annotations (``int``, ``str``) which are
far too generic a role to imply "same concept, must share a name" (a function's first ``int``
parameter could mean a row count, a port number, or a retry budget -- nothing in common). If 2+
distinct parameter names occur for the same annotation group, flag.

FP risk (confirmed empirically before finalizing): the SAME concrete type can legitimately play
DIFFERENT ROLES within one module -- ``polarslib.py``'s ``entropy_for_column``/``mi_for_column``
both take ``bins: pl.DataFrame`` (a pre-binned/discretized frame, a distinct concept from "the raw
input frame" that every sibling function in the same file calls ``df``); ``numpylib.py``'s
``smart_ratios(a, b, ...)`` (two ratio operands, not "give me an array" the way
``get_topk_indices(arr)`` is); ``stats.normality``'s public ``normality_verdict(sample, ...)``
deliberately uses a clearer, domain-specific name than its internal ``dagostino_k2(x)``/
``anderson_darling_normal(x)`` helpers' terser statistical convention. Baseline-JSON snapshot
(same idiom as ``test_logger_lazy_formatting.py``), not a hand-curated whitelist -- these three are
reviewed and safe, but a NEW group hitting this shape needs the same "is this really one role,
just spelled two ways, or two genuinely different roles that happen to share a type?" review
before being grandfathered in.
"""

from __future__ import annotations

import ast
from pyutilz.core import jsonlib
import sys
from collections import defaultdict
from pathlib import Path

import pytest
from py_ci_shared._core import Finding, ParsedFile
from py_ci_shared._core.gate_scan import findings_over

import pyutilz

_SRC_DIR = Path(pyutilz.__file__).resolve().parent
_BASELINE_PATH = Path(__file__).resolve().parent / "_param_naming_baseline.json"

# Declared exceptions (owner decision, 2026-10-15): public helpers whose parameter names are part of the keyword API.
_DECLARED_PARAM_NAMING_EXCEPTIONS = {
    "src/pyutilz/data/numpylib.py np.ndarray::get_topk_indices(arr)": "public numpy helper; the parameter name is part of its keyword API",
    "src/pyutilz/data/numpylib.py np.ndarray::smart_ratios(a)": "public numpy helper; the parameter name is part of its keyword API",
    "src/pyutilz/data/polarslib/binning.py pl.DataFrame::bin_numerical_columns(df)": "public polars helper; the parameter name is part of its keyword API",
    "src/pyutilz/data/polarslib/binning.py pl.DataFrame::entropy_for_column(bins)": "public polars helper; the parameter name is part of its keyword API",
    "src/pyutilz/data/polarslib/binning.py pl.DataFrame::mi_for_column(bins)": "public polars helper; the parameter name is part of its keyword API",
    "src/pyutilz/stats/normality.py np.ndarray::anderson_darling_normal(x)": "statistical convention (x is the sample); renaming breaks keyword callers",
    "src/pyutilz/stats/normality.py np.ndarray::dagostino_k2(x)": "statistical convention (x is the sample); renaming breaks keyword callers",
    "src/pyutilz/stats/normality.py np.ndarray::normality_verdict(sample)": "public helper; the parameter name is part of its keyword API",
}


def _refresh_requested() -> bool:
    return "--refresh-param-naming-baseline" in sys.argv


def _dotted_annotation(ann: ast.expr | None) -> str | None:
    if ann is None:
        return None
    if isinstance(ann, ast.Attribute):
        parts = []
        cur: ast.expr = ann
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
        return None
    if isinstance(ann, ast.Subscript):
        return _dotted_annotation(ann.value)
    return None


def _differing_names_in(parsed: ParsedFile) -> list[Finding]:
    """The public functions of one file whose first parameter has the type of a sibling's and another name."""
    groups: dict[str, set[tuple[str, str, int]]] = defaultdict(set)
    for node in parsed.tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("_"):
            continue
        params = [*node.args.posonlyargs, *node.args.args]
        if params and params[0].arg == "self":
            params = params[1:]
        ann = _dotted_annotation(params[0].annotation) if params else None
        if ann is not None:
            groups[ann].add((node.name, params[0].arg, node.lineno))
    return [
        Finding(parsed.rel, line, "param-naming", f"src/pyutilz/{parsed.rel} {ann}::{function}({param})")
        for ann, items in groups.items()
        if len({param for _, param, _ in items}) > 1
        for function, param, line in sorted(items)
    ]


def _build_findings(root: Path, min_files: int) -> set[str]:
    return {one.message for one in findings_over(root, _differing_names_in, min_files=min_files, allow_unparsed=False, use_git=None)}


def test_no_new_param_naming_inconsistency_per_annotated_type():
    current = _build_findings(_SRC_DIR, min_files=150)

    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(jsonlib.dumps(sorted(current), indent=True), encoding="utf-8")
        pytest.skip(f"param-naming baseline refreshed at {_BASELINE_PATH.name} ({len(current)} finding(s))")

    baseline = set(jsonlib.loads(_BASELINE_PATH.read_text(encoding="utf-8"))) | set(_DECLARED_PARAM_NAMING_EXCEPTIONS)
    new = sorted(current - baseline)
    fixed = sorted(baseline - current)

    if fixed:
        sys.stderr.write(
            f"\n[test_no_new_param_naming_inconsistency_per_annotated_type] {len(fixed)} site(s) DRAINED:\n  "
            + "\n  ".join(fixed[:15])
            + (f"\n  ... and {len(fixed) - 15} more" if len(fixed) > 15 else "")
            + "\n  Refresh: pytest ... --refresh-param-naming-baseline\n"
        )

    if new:
        pytest.fail(
            f"{len(new)} function(s) whose first parameter shares a concrete annotated type with "
            f"a sibling in the same module but spells it differently. Either rename to match the "
            f"module's established spelling for that concept (see "
            f"pandaslib.dtypes.get_categorical_columns_indices, renamed ds->df), OR if this "
            f"parameter genuinely plays a DIFFERENT role despite sharing a type (see "
            f"polarslib.py's entropy_for_column/mi_for_column ``bins``), refresh the baseline "
            f"after reviewing:\n  " + "\n  ".join(new[:30]) + (f"\n  ... and {len(new) - 30} more" if len(new) > 30 else "")
        )


def test_the_scan_finds_two_names_for_one_type(tmp_path):
    (tmp_path / "frames.py").write_text("def a(df: pd.DataFrame): ...\ndef b(ds: pd.DataFrame): ...\ndef c(x: pl.DataFrame): ...\ndef d(n: int): ...\ndef e(k: int): ...\n", encoding="utf-8")
    (tmp_path / "even.py").write_text("def a(df: pd.DataFrame): ...\ndef b(df: pd.DataFrame): ...\n", encoding="utf-8")
    assert _build_findings(tmp_path, min_files=1) == {"src/pyutilz/frames.py pd.DataFrame::a(df)", "src/pyutilz/frames.py pd.DataFrame::b(ds)"}
