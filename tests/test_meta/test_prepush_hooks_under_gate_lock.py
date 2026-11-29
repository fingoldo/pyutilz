"""The heavy pre-push hooks run behind the host gate lock.

Several sessions push to different repositories at once, and a hook that starts mypy or a pytest run reserves commit for its whole address
space; a dozen of them used up the Windows commit limit. Fix a failure with
``python -m py_ci_shared.wrap_prepush_hooks . --write``.
"""

from __future__ import annotations

from pathlib import Path

from py_ci_shared.wrap_prepush_hooks import assert_pre_push_hooks_under_lock

REPO_ROOT = Path(__file__).resolve().parents[2]
_ALSO = ()


def test_every_heavy_pre_push_hook_is_behind_the_host_gate_lock() -> None:
    """A heavy pre-push hook added without the lock puts the commit-limit exhaustion back, so this fails it."""
    assert_pre_push_hooks_under_lock(REPO_ROOT / ".pre-commit-config.yaml", also=_ALSO)
