"""Meta-test: run py_ci_shared.code_audit's TEST-QUALITY scanners against ``tests/`` itself.

Companion to :mod:`test_code_audit_baseline`, which scans ``src/pyutilz`` only. The 2026-09-02
test-suite audit (F01) found that the repo ships test-quality scanners with full unit coverage
and never points a single one of them at its own test suite -- so nine ``except Exception:
pytest.skip(...)`` sites that silently reclassified genuine API breaks as environment skips sat
unnoticed. pyutilz is the reference wiring every downstream consumer copies; its own suite
should not be the one directory exempt from it.

Scope is a deliberate SUBSET of the registry rather than every scanner, because most checks are
written for production code and misfire wholesale on test code:

* ``redundant_test_fit_call`` flags ~100 ordinary ``obj = _helper()`` lines in this suite.
* ``duplicate_function_body`` flags ~30 identical-by-design fixtures, ``_set_parents`` AST
  helpers and one-line parametrised bodies.
* ``bare_except`` / ``broad_except_swallow`` / ``mutable_default`` etc. already have their own
  dedicated meta-tests with their own baselines.

The checks kept below are the ones whose whole point is "this test does not actually test
anything" -- exactly the failure class the audit was about.

``nondiscriminating_test`` and ``source_text_assertion`` joined the list on 2026-09-03 (audit
F01/F02). Both are registered, neither is ``OPT_IN_ONLY``, and both were written specifically to
flag test code -- but the list is a hand-maintained literal, so each landed unwired and its findings accumulated silently. NOTE FOR THE NEXT SCANNER OF
THIS CLASS: a new test-quality check must be added to ``_TEST_QUALITY_CHECKS`` in the same change that registers it, or this happens again -- the list does
not derive itself from the registry.

Refresh the baseline with ``--refresh-code-audit-baseline`` only after reviewing each new entry. Every entry of ``_code_audit_tests_baseline.json`` needs its
reason stored next to it in the JSON; none are summarised here, so that nothing goes stale.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# py-ci-shared requires python>=3.9, so tests/conftest.py ignores this module on the 3.8 legs; on every other leg a
# missing install fails collection instead of skipping the gate.
from py_ci_shared.code_audit_meta import assert_no_new_code_audit_findings

TESTS_DIR = Path(__file__).resolve().parent.parent
_BASELINE_PATH = Path(__file__).resolve().parent / "_code_audit_tests_baseline.json"

_TEST_QUALITY_CHECKS = [
    "deleted_attribute_read_unconditionally",
    "except_skip_masks_call_under_test",
    "hardcoded_absolute_path_in_test",
    "sleep_then_assert",
    "nondiscriminating_test",
    "source_text_assertion",
    "stale_test_spy_arity",
    "tautological_is_not_none_only_test",
    "unenforced_docstring_invariant",
    "vacuous_assertion",
    "vacuous_empty_pattern_match",
    "wall_clock_assertion",
]


@pytest.mark.xdist_group("code_audit_production_tree")
def test_no_new_test_quality_findings_in_the_test_suite(request):
    assert_no_new_code_audit_findings(
        root=TESTS_DIR,
        baseline_path=_BASELINE_PATH,
        checks=_TEST_QUALITY_CHECKS,
        request=request,
    )
