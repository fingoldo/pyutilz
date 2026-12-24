"""Behaviour of ``pyutilz.data._polars_env``: freed memory goes back to the system unless the user has settings of their own, and the import of
``pyutilz.data.polarslib`` keeps those settings. The import is checked in a process of its own, because polars reads the variable only once."""

from __future__ import annotations

import os
import subprocess  # nosec B404 - runs this interpreter with a fixed argument
import sys
from pathlib import Path

import pyutilz
from pyutilz.data import _polars_env

NAME = "_RJEM_MALLOC_CONF"


class TestSetAllocatorDefaults:
    def test_freed_memory_is_given_back_at_once(self, monkeypatch):
        monkeypatch.setenv(NAME, "placeholder")  # so that the variable is removed again after the test
        monkeypatch.delenv(NAME)
        _polars_env.set_allocator_defaults()
        given_back = os.environ[NAME] == "muzzy_decay_ms:0"
        assert given_back

    def test_a_setting_of_the_user_is_kept(self, monkeypatch):
        monkeypatch.setenv(NAME, "background_thread:true")
        _polars_env.set_allocator_defaults()
        kept = os.environ[NAME] == "background_thread:true"
        assert kept


class TestImport:
    def test_polarslib_keeps_the_setting_of_the_user(self):
        """polars puts its own defaults in front of what it finds."""
        env = {**os.environ, NAME: "background_thread:true", "PYTHONPATH": str(Path(pyutilz.__file__).resolve().parents[1])}
        code = f"import os, pyutilz.data.polarslib; print(os.environ[{NAME!r}])"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env, check=True)  # nosec B603 - fixed argv, no shell
        assert run.stdout.strip().endswith("background_thread:true")
