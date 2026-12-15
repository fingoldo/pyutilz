"""The SDK path puts the system prompt in argv; on Windows a long one goes to a file, because the whole command line may hold 32767 characters."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from pyutilz.llm import claude_code_provider as ccp
from pyutilz.llm.claude_code_cli import WINDOWS_ARGV_BUDGET, cached_system_prompt_file, system_prompt_argv_to_file

LONG = ("A rule that runs on.\n" * 1600)[: WINDOWS_ARGV_BUDGET + 2000]


def _cmd(system: str) -> list[str]:
    return ["claude", "--output-format", "stream-json", "--system-prompt", system, "--model", "sonnet", "--tools", ""]


def test_a_long_system_prompt_moves_to_a_file_holding_exactly_that_text():
    out = system_prompt_argv_to_file(_cmd(LONG))
    assert "--system-prompt" not in out and "--system-prompt-file" in out
    path = out[out.index("--system-prompt-file") + 1]
    with open(path, "rb") as handle:
        assert handle.read() == LONG.encode("utf-8")
    assert out[:3] == ["claude", "--output-format", "stream-json"] and out[-4:] == ["--model", "sonnet", "--tools", ""]
    assert sum(len(a) + 1 for a in out) < WINDOWS_ARGV_BUDGET


def test_a_short_system_prompt_stays_in_argv():
    cmd = _cmd("be brief")
    assert system_prompt_argv_to_file(cmd) == cmd


def test_a_command_without_the_flag_or_with_the_flag_last_is_left_alone():
    bare = ["claude", "x" * (WINDOWS_ARGV_BUDGET + 10)]
    assert system_prompt_argv_to_file(bare) == bare
    dangling = ["claude", "x" * (WINDOWS_ARGV_BUDGET + 10), "--system-prompt"]
    assert system_prompt_argv_to_file(dangling) == dangling


def test_the_same_prompt_gets_the_same_file_and_a_different_one_a_different_file():
    first, second = cached_system_prompt_file(LONG), cached_system_prompt_file(LONG)
    assert first == second and os.path.isfile(first)
    assert cached_system_prompt_file(LONG + "!") != first


def test_a_prompt_with_line_feeds_is_not_rewritten_with_carriage_returns():
    path = cached_system_prompt_file("a\nb\n" * 5)
    with open(path, "rb") as handle:
        assert b"\r" not in handle.read()


@pytest.mark.skipif(not hasattr(ccp, "_patched_build"), reason="command-builder patch needs claude-code-sdk installed and supported")
class TestPatchedBuilderOnWindows:
    def test_on_windows_the_builder_returns_the_command_with_the_file_flag(self, monkeypatch):
        monkeypatch.setattr(ccp, "_orig_build", lambda self: _cmd(LONG))
        monkeypatch.setattr(sys, "platform", "win32")
        out = ccp._patched_build(SimpleNamespace(_is_streaming=True))
        assert "--system-prompt-file" in out and "--system-prompt" not in out

    def test_elsewhere_the_builder_keeps_the_prompt_in_argv(self, monkeypatch):
        monkeypatch.setattr(ccp, "_orig_build", lambda self: _cmd(LONG))
        monkeypatch.setattr(sys, "platform", "linux")
        out = ccp._patched_build(SimpleNamespace(_is_streaming=True))
        assert "--system-prompt" in out and "--system-prompt-file" not in out


def test_a_file_of_the_same_name_with_other_content_is_replaced_not_trusted() -> None:
    text = "planted-check " * 40
    path = cached_system_prompt_file(text)
    with open(path, "wb") as handle:
        handle.write(b"x" * len(text.encode("utf-8")))
    again = cached_system_prompt_file(text)
    with open(again, "rb") as handle:
        assert handle.read() == text.encode("utf-8")
