"""Symbolic links for tests. Windows lets only administrators, and accounts in developer mode, make them."""

from __future__ import annotations

from pathlib import Path

import pytest

_PRIVILEGE_NOT_HELD = 1314  # what Windows answers to any other account


def _was_made(link: Path, target: Path) -> bool:
    """Make ``link`` point to ``target``; False when this account may not. Every other error is one of the test."""
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as e:
        if getattr(e, "winerror", None) != _PRIVILEGE_NOT_HELD:
            raise
        return False
    return True


def make_link(link: Path, target: Path) -> Path:
    """Make ``link`` point to ``target`` and return it. The test is skipped when this account may not make links."""
    if not _was_made(link, target):
        pytest.skip("this Windows account may not make symbolic links")
    return link
