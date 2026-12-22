"""The SDK path puts the system prompt in argv; it goes to a file instead, because cmd.exe cuts a command at a newline and one argument is limited in length."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pyutilz.llm import claude_code_provider as ccp
from pyutilz.llm.claude_code_cli import cached_system_prompt_file, system_prompt_argv_to_file

LONG = ("A rule that runs on.\n" * 1600)[:26_000]


def _cmd(system: str) -> list[str]:
    return ["claude", "--output-format", "stream-json", "--system-prompt", system, "--model", "sonnet", "--tools", ""]


def test_a_long_system_prompt_moves_to_a_file_holding_exactly_that_text():
    out = system_prompt_argv_to_file(_cmd(LONG))
    assert "--system-prompt" not in out and "--system-prompt-file" in out
    path = out[out.index("--system-prompt-file") + 1]
    with open(path, "rb") as handle:
        assert handle.read() == LONG.encode("utf-8")
    assert out[:3] == ["claude", "--output-format", "stream-json"] and out[-4:] == ["--model", "sonnet", "--tools", ""]
    assert sum(len(a) + 1 for a in out) < 1000


@pytest.mark.parametrize("system", ["be brief", "first line\nsecond line", 'say "A & B" | 100%'])
def test_a_short_system_prompt_moves_to_a_file_too(system):
    out = system_prompt_argv_to_file(_cmd(system))
    assert "--system-prompt" not in out
    with open(out[out.index("--system-prompt-file") + 1], "rb") as handle:
        assert handle.read() == system.encode("utf-8")
    assert not any(set(arg) & set('&|<>^"%\r\n') for arg in out)


def test_an_empty_system_prompt_stays_in_argv():
    assert system_prompt_argv_to_file(_cmd("")) == _cmd("")


def test_a_command_without_the_flag_or_with_the_flag_last_is_left_alone():
    bare = ["claude", "x" * 24_010]
    assert system_prompt_argv_to_file(bare) == bare
    dangling = ["claude", "x" * 24_010, "--system-prompt"]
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
class TestPatchedBuilder:
    @pytest.mark.parametrize("platform", ["win32", "linux"])
    @pytest.mark.parametrize("system", ["two\nlines", LONG, "x" * 140_000], ids=["two-lines", "long", "over-128-KiB"])
    def test_the_builder_returns_the_command_with_the_file_flag(self, monkeypatch, platform, system):
        monkeypatch.setattr(ccp, "_orig_build", lambda self: _cmd(system))
        monkeypatch.setattr(sys, "platform", platform)
        out = ccp._patched_build(SimpleNamespace(_is_streaming=True))
        assert "--system-prompt-file" in out and "--system-prompt" not in out

    def test_a_batch_launcher_with_an_unsafe_argument_is_refused(self, monkeypatch):
        monkeypatch.setattr(ccp, "_orig_build", lambda self: ["claude.CMD", "--append-system-prompt", "A & B"])
        with pytest.raises(ValueError, match="shell-significant"):
            ccp._patched_build(SimpleNamespace(_is_streaming=True))

    def test_the_same_argument_to_a_real_executable_is_allowed(self, monkeypatch):
        cmd = ["claude.exe", "--append-system-prompt", "A & B"]
        monkeypatch.setattr(ccp, "_orig_build", lambda self: cmd)
        assert ccp._patched_build(SimpleNamespace(_is_streaming=True)) == cmd


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe parses the arguments of a .cmd only on Windows")
def test_every_flag_after_a_multi_line_prompt_survives_a_cmd_launcher(tmp_path):
    (tmp_path / "echo_argv.py").write_text("import json, sys; print(json.dumps(sys.argv[1:]))", encoding="utf-8")
    launcher = tmp_path / "claude.cmd"
    launcher.write_text(f'@"{sys.executable}" "%~dp0echo_argv.py" %*\r\n', encoding="utf-8")

    def arrived(cmd):
        return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout)

    raw = [str(launcher), *_cmd("first line\nsecond line")[1:]]
    assert "--model" not in arrived(raw), "cmd.exe no longer cuts at a newline; this test's premise is gone"
    assert arrived(system_prompt_argv_to_file(raw))[-4:] == ["--model", "sonnet", "--tools", ""]


def test_a_file_of_the_same_name_with_other_content_is_replaced_not_trusted() -> None:
    text = "planted-check " * 40
    path = cached_system_prompt_file(text)
    with open(path, "wb") as handle:
        handle.write(b"x" * len(text.encode("utf-8")))
    again = cached_system_prompt_file(text)
    with open(again, "rb") as handle:
        assert handle.read() == text.encode("utf-8")
