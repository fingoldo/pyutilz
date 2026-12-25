"""Claude Code provider: each test is a failure that the audit of 2026-12-22 described. No CLI and no SDK is needed."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone

import pytest

from pyutilz.llm import _claude_code_files as files
from pyutilz.llm import claude_code_cli as cli
from pyutilz.llm import claude_code_provider as prov
from pyutilz.llm._claude_code_guards import _assert_model_served, _strip_json_fence
from pyutilz.llm.exceptions import ClaudeCodeCallError, ClaudeCodeModelMismatchError


def _provider(**kwargs) -> prov.ClaudeCodeProvider:
    return prov.ClaudeCodeProvider(backend="cli", **kwargs)


def test_images_are_refused_and_not_turned_into_paths_the_model_cannot_open():
    with pytest.raises(NotImplementedError, match="no vision path"):
        asyncio.run(_provider().generate("Describe the chart", images=["data:image/png;base64,iVBORw0KGgo="]))


def test_a_child_that_never_reads_a_long_prompt_is_ended_by_the_deadline(tmp_path):
    outlived = tmp_path / "outlived"
    child = "import sys, time; time.sleep(30); open(sys.argv[1], 'w')"
    with pytest.raises(subprocess.TimeoutExpired):
        cli.run_cli([sys.executable, "-c", child, str(outlived)], "x" * 2_000_000, dict(os.environ), os.getcwd(), 2.0, [], threading.Event())
    assert not outlived.exists(), "the write of the prompt blocked until the child had finished"


def test_a_child_that_exits_before_reading_the_prompt_reports_its_own_stderr():
    with pytest.raises(ClaudeCodeCallError, match="no such option"):
        cli.run_cli(
            [sys.executable, "-c", "import sys; sys.stderr.write('no such option'); sys.exit(2)"], "x" * 2_000_000, dict(os.environ), os.getcwd(), 30.0, [], threading.Event()
        )


def test_backticks_inside_a_json_string_are_not_taken_for_a_fence():
    answer = '{"code": "```python\\nprint(1)\\n```"}'
    assert _strip_json_fence(answer) == answer
    assert _strip_json_fence("```json\n" + answer + "\n```") == answer


def test_cache_miss_tokens_are_the_uncached_input():
    provider = _provider()
    provider.total_prompt_tokens, provider.total_cache_read_input_tokens, provider.total_cache_creation_input_tokens = 100, 10000, 0
    assert provider.get_session_cost()["cache_miss_tokens"] == 100


@pytest.mark.parametrize("message", ["resets 25 (UTC)", "resets 10:75"])
def test_an_impossible_reset_time_is_no_reset_time(message):
    assert cli._parse_reset_wait_seconds(message) is None


@pytest.mark.parametrize("name", ["UTC", "GMT"])
def test_a_reset_in_utc_is_not_read_as_local_time(name):
    assert cli._reset_timezone(f"resets 3am ({name})") is timezone.utc


def test_a_reset_that_has_just_passed_waits_minutes_and_not_a_day(monkeypatch):
    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 3, 5, 10, 0, 30, tzinfo=tz)

    monkeypatch.setattr(cli, "datetime", _Clock)
    assert cli._parse_reset_wait_seconds("resets 10am") == 60
    assert cli._parse_reset_wait_seconds("resets Mar 5, 9:30am") == 60


def test_the_alias_of_a_zero_minor_version_names_the_same_model():
    _assert_model_served("claude-sonnet-4-0", "claude-sonnet-4-20250514")
    with pytest.raises(ClaudeCodeModelMismatchError):
        _assert_model_served("claude-sonnet-4-5", "claude-sonnet-4-20250514")


def test_the_last_allowed_attempt_is_not_followed_by_a_pause_and_keeps_its_cause(monkeypatch):
    slept = []

    async def _sleep(seconds):
        slept.append(seconds)

    async def _fail(*args, **kwargs):
        raise ConnectionError("reset by peer")

    monkeypatch.setattr(prov, "MAX_RETRY_ATTEMPTS", 1)
    monkeypatch.setattr(prov.asyncio, "sleep", _sleep)
    provider = _provider()
    monkeypatch.setattr(provider, "_generate_cli", _fail)
    with pytest.raises(ClaudeCodeCallError, match="exceeded 1 retry attempts") as raised:
        asyncio.run(provider.generate("hello"))
    assert slept == []
    assert isinstance(raised.value.__cause__, ConnectionError)


def test_a_batch_request_keeps_json_mode_and_names_an_unknown_key(monkeypatch, caplog):
    seen = []

    async def _generate(**kwargs):
        seen.append(kwargs)
        return "{}"

    provider = _provider()
    monkeypatch.setattr(provider, "generate", _generate)

    async def _run():
        return [item async for item in provider.generate_batch([{"id": 1, "prompt": "p", "json_mode": True, "sampling_heat": 0.1}])]

    with caplog.at_level(logging.WARNING):
        asyncio.run(_run())
    assert seen[0]["json_mode"] is True
    assert "sampling_heat" in caplog.text


def test_a_wait_past_the_deadline_is_a_timeout_and_the_context_is_the_callers():
    import contextvars

    seen: contextvars.ContextVar[str] = contextvars.ContextVar("seen", default="")

    async def _sets():
        seen.set("yes")
        return "done"

    async def _run():
        result = await cli.within_deadline(_sets(), 5, "sdk")
        kept = seen.get()
        with pytest.raises(subprocess.TimeoutExpired):
            await cli.within_deadline(asyncio.Event().wait(), 0.05, "sdk")
        await asyncio.sleep(0)  # the task is not left cancelled
        return result, kept

    assert asyncio.run(_run()) == ("done", "yes")


def test_the_sdk_stderr_is_read_from_the_start_and_only_its_end_is_kept():
    class _Transport:
        pass

    async def _stream():
        for _ in range(100):
            yield "x" * 5000
        yield "the end"

    async def _run():
        transport = _Transport()
        transport._stderr_stream = _stream()
        cli.start_stderr_drain(transport)
        return await cli.sdk_stderr_text(transport)

    text = asyncio.run(_run())
    assert len(text) == 2000 and text.endswith("the end")


def test_old_prompt_files_go_and_a_reused_one_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(files.tempfile, "gettempdir", lambda: str(tmp_path))
    first = files.cached_system_prompt_file("one")
    os.utime(first, (1, 1))
    assert files.cached_system_prompt_file("one") == first  # reused: its time is refreshed
    old = os.path.join(os.path.dirname(first), "stale.txt")
    with open(old, "w", encoding="utf-8") as handle:
        handle.write("old")
    os.utime(old, (1, 1))
    second = files.cached_system_prompt_file("two")
    assert os.path.isfile(first) and os.path.isfile(second) and not os.path.exists(old)


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="the temporary directory is per user on Windows")
def test_a_prompt_folder_of_another_user_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setattr(files.tempfile, "gettempdir", lambda: str(tmp_path))
    foreign = os.path.dirname(files.cached_system_prompt_file("one"))
    owner = os.getuid()
    monkeypatch.setattr(files.os, "getuid", lambda: owner + 1)
    assert os.path.dirname(files.cached_system_prompt_file("two")) != foreign


def test_taskkill_is_named_by_its_full_path():
    assert os.path.isabs(cli._taskkill()) or sys.platform != "win32"
