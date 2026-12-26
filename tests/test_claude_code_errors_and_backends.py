"""The Claude Code provider's failures are one domain error, a usage limit can stop the caller, and both backends start the CLI in the same confined way."""

from __future__ import annotations

import asyncio
import io
import os
import queue
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm import claude_code_cli as cli
from pyutilz.llm import claude_code_provider as ccp
from pyutilz.llm.exceptions import ClaudeCodeCallError, ClaudeCodeRateLimitError, LLMProviderError

#: The SDK path counts the tokens of an answer that came without usage; the published encoding would be downloaded.
pytestmark = pytest.mark.usefixtures("every_byte_is_a_token")

LIMIT = "You've hit your limit \u00b7 resets 3am (Europe/Berlin)"


class _Proc:
    """A finished CLI process with a scripted transcript; remembers what was written to its stdin."""

    def __init__(self, stdout: str = "", stderr: str = "") -> None:
        self.returncode = 0
        self.args = ["claude"]
        self.received: "list[str]" = []
        self.stdin = SimpleNamespace(write=self.received.append, close=lambda: None)
        self.stdout = io.StringIO(stdout)
        self.stderr = io.StringIO(stderr)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):  # unused-ok: keeps the signature of Popen.wait
        return self.returncode

    def kill(self):
        """Already finished."""


def _result(**fields) -> str:
    return jsonlib.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "pong", **fields}) + "\n"


@pytest.fixture
def spawned(monkeypatch):
    """Every spawn answers with ``spawned.stdout``; the commands and the processes are kept."""
    seen = SimpleNamespace(stdout=_result(), commands=[], environments=[], procs=[])

    def _popen(cmd, **kwargs):
        seen.commands.append(list(cmd))
        seen.environments.append(kwargs["env"])
        seen.procs.append(_Proc(seen.stdout))
        return seen.procs[-1]

    monkeypatch.setattr(subprocess, "Popen", _popen)
    monkeypatch.setattr(ccp, "_find_claude_executable", lambda: "claude")
    return seen


class _Options:
    """Stands in for ``ClaudeCodeOptions``."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


class _SdkResult:
    def __init__(self, text="pong", is_error=False):
        self.result, self.is_error, self.subtype = text, is_error, "success"
        self.usage, self.total_cost_usd, self.session_id, self.num_turns = None, None, None, None


@pytest.fixture
def sdk(monkeypatch):
    """The SDK path without the SDK: ``sdk.messages`` are what the next call streams (an exception is raised in its place)."""
    seen = SimpleNamespace(messages=[_SdkResult()], options=None, during=lambda _options: None, closed=0)

    async def _query(prompt=None, options=None):  # unused-ok: the signature of claude_code_sdk.query
        seen.options = options
        try:
            for message in seen.messages:
                seen.during(options)
                if isinstance(message, Exception):
                    raise message
                yield message
        finally:
            seen.closed += 1

    monkeypatch.setattr(ccp, "cc_query", _query, raising=False)
    monkeypatch.setattr(ccp, "ClaudeCodeOptions", _Options, raising=False)
    monkeypatch.setattr(ccp, "ResultMessage", _SdkResult, raising=False)
    monkeypatch.setattr(ccp, "_HAS_SDK", True)
    return seen


# ---- the prompt ----------------------------------------------------------------------------------------------------------------------------


def test_the_cli_gets_the_prompt_on_stdin_and_no_dash_in_its_arguments(spawned):
    """The CLI read ``-`` as a prompt: every call began with a line holding a dash, and one whose stdin arrived empty was answered as if the dash were the question."""
    assert asyncio.run(ccp.ClaudeCodeProvider(backend="cli").generate("the question", system="the rules")) == "pong"
    assert "-" not in spawned.commands[0] and "the question" not in spawned.commands[0]
    assert spawned.procs[0].received == ["the question"]


def test_neither_backend_lets_the_cli_buy_a_session_title(spawned, sdk):
    """The SDK path sent each prompt a second time, to Haiku, for the title of a session that is not kept."""
    for backend in ("cli", "sdk"):
        asyncio.run(ccp.ClaudeCodeProvider(backend=backend).generate("the question"))

    assert spawned.environments[0]["CLAUDE_CODE_DISABLE_TERMINAL_TITLE"] == "1"
    keeps_the_rest = os.environ.keys() - ccp.ClaudeCodeProvider._NESTED_BLOCK_VARS <= spawned.environments[0].keys()
    assert keeps_the_rest, "the child keeps the rest of the environment"
    assert sdk.options.env["CLAUDE_CODE_DISABLE_TERMINAL_TITLE"] == "1"


# ---- one kind of error ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stdout", [_result(is_error=True, result="API Error: 500"), "", _result(result="  ")], ids=["an error result", "no result", "an empty answer"])
def test_a_failed_cli_call_is_the_domains_error(spawned, stdout):
    spawned.stdout = stdout
    with pytest.raises(ClaudeCodeCallError):
        asyncio.run(ccp.ClaudeCodeProvider(backend="cli").generate("q"))


def test_a_cli_that_exits_with_an_error_code_is_the_domains_error(monkeypatch, spawned):
    monkeypatch.setattr(ccp, "run_cli", lambda *_args: (1, "", "no such model", None))
    with pytest.raises(ClaudeCodeCallError, match="no such model"):
        asyncio.run(ccp.ClaudeCodeProvider(backend="cli").generate("q"))


@pytest.mark.parametrize(
    "messages", [[Exception("Command failed with exit code 1")], [_SdkResult("API Error: 500", is_error=True)], []], ids=["a bare exception", "an error result", "no result"]
)
def test_a_failed_sdk_call_is_the_domains_error(sdk, messages):
    sdk.messages = messages
    with pytest.raises(ClaudeCodeCallError):
        asyncio.run(ccp.ClaudeCodeProvider().generate("q"))


def test_the_sdks_exception_is_kept_with_what_the_cli_wrote_to_stderr(sdk):
    failure = Exception("Command failed with exit code 1")
    failure.stderr = "error: invalid model"  # type: ignore[attr-defined]
    sdk.messages = [failure]
    with pytest.raises(ClaudeCodeCallError, match="invalid model") as caught:
        asyncio.run(ccp.ClaudeCodeProvider().generate("q"))
    assert caught.value.__cause__ is failure


def test_a_failure_to_start_the_cli_keeps_its_own_type_for_the_retry_logic(sdk):
    sdk.messages = [FileNotFoundError("Claude CLI not found")]
    with pytest.raises(FileNotFoundError):
        asyncio.run(ccp.ClaudeCodeProvider().generate("q"))


def test_a_line_of_the_stream_that_is_no_event_is_skipped():
    """A JSON number or list on stdout ended a paid call with an AttributeError."""
    lines: "queue.Queue[str | None]" = queue.Queue()
    for line in ("42", "[1, 2]", '"text"', "null", _result()):
        lines.put(line)
    assert cli._consume_cli_stream(lines, timeout=5)[0] == "pong"


# ---- the usage limit -----------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def no_sleep(monkeypatch):
    async def _sleep(_seconds):
        raise AssertionError("the call waited")

    monkeypatch.setattr(ccp.asyncio, "sleep", _sleep)


@pytest.mark.parametrize("backend", ["cli", None])
def test_a_usage_limit_is_raised_with_the_time_to_its_reset(spawned, sdk, no_sleep, backend):
    spawned.stdout = _result(is_error=True, result=LIMIT, total_cost_usd=0.0)
    sdk.messages = [_SdkResult(LIMIT, is_error=True)]
    with pytest.raises(ClaudeCodeRateLimitError, match="hit your limit") as caught:
        asyncio.run(ccp.ClaudeCodeProvider(backend=backend, on_rate_limit="raise").generate("q"))
    assert isinstance(caught.value, LLMProviderError)
    assert caught.value.reset_in_seconds is not None and 0 < caught.value.reset_in_seconds <= 24 * 3600 + 60
    assert caught.value.details["reset_in_seconds"] == caught.value.reset_in_seconds


def test_a_limit_without_a_time_says_so(spawned, no_sleep):
    spawned.stdout = _result(is_error=True, result="usage limit reached")
    with pytest.raises(ClaudeCodeRateLimitError) as caught:
        asyncio.run(ccp.ClaudeCodeProvider(backend="cli", on_rate_limit="raise").generate("q"))
    assert caught.value.reset_in_seconds is None
    assert caught.value.details["result_event"]["result"] == "usage limit reached", "the details of the failure behind it are kept"


def test_another_failure_is_not_a_usage_limit(spawned, no_sleep):
    spawned.stdout = _result(is_error=True, result="API Error: 500")
    with pytest.raises(ClaudeCodeCallError) as caught:
        asyncio.run(ccp.ClaudeCodeProvider(backend="cli", on_rate_limit="raise").generate("q"))
    assert not isinstance(caught.value, ClaudeCodeRateLimitError)


@pytest.mark.parametrize(
    ("text", "is_limit"),
    [
        ("You've hit your limit \u00b7 resets 3am", True),
        ("You've hit your session limit \u00b7 resets 3pm", True),
        ("You've hit your weekly limit", True),
        ("5-hour limit reached \u2219 resets 3pm", True),
        ("Context limit reached \u00b7 /compact or /clear to continue", False),
        ("You've hit your monthly spend limit.", False),
    ],
)
def test_the_limits_that_reset_within_days_are_recognised(text, is_limit):
    assert cli._is_rate_limit_error(RuntimeError(text)) is is_limit


# ---- the backend ---------------------------------------------------------------------------------------------------------------------------


def test_the_cli_backend_is_used_although_the_sdk_is_installed(spawned, sdk):
    asyncio.run(ccp.ClaudeCodeProvider(backend="cli").generate("q"))
    assert len(spawned.commands) == 1 and sdk.options is None


def test_the_sdk_is_the_default_when_it_is_installed(spawned, sdk):
    asyncio.run(ccp.ClaudeCodeProvider().generate("q"))
    assert spawned.commands == [] and sdk.options is not None


@pytest.mark.parametrize("wrong", [{"backend": "api"}, {"on_rate_limit": "skip"}])
def test_an_unknown_choice_is_refused(wrong):
    with pytest.raises(ValueError, match="must be one of"):
        ccp.ClaudeCodeProvider(**wrong)


def test_the_sdk_backend_is_refused_without_a_supported_sdk(monkeypatch):
    monkeypatch.setattr(ccp, "_HAS_SDK", False)
    with pytest.raises(ImportError, match=r"claude-code-sdk.*backend='cli'"):
        ccp.ClaudeCodeProvider(backend="sdk")
    assert ccp.ClaudeCodeProvider(backend="cli").backend == "cli", "the advice of the error works"


# ---- the SDK path is confined as the CLI path is -------------------------------------------------------------------------------------------


def test_the_sdk_call_runs_in_an_empty_directory_that_is_removed(sdk):
    """In the caller's directory the CLI read the CLAUDE.md of the repository into the prompt of every call."""
    found = []
    sdk.during = lambda options: found.append((os.path.isdir(options.cwd), os.listdir(options.cwd)))
    asyncio.run(ccp.ClaudeCodeProvider().generate("q"))
    assert found == [(True, [])]
    assert not os.path.exists(sdk.options.cwd)


def test_the_sdk_call_bypasses_no_permission_and_stores_no_session(sdk):
    asyncio.run(ccp.ClaudeCodeProvider().generate("q"))
    assert not hasattr(sdk.options, "permission_mode")
    args = sdk.options.extra_args
    assert args["restricted"] is None and args["permission-prompts"] == "none" and args["no-session-persistence"] is None
    assert list(args)[-1] == "tools", "--tools is variadic: a flag after it could be taken for a tool"


def test_an_error_inside_the_stream_ends_the_sdks_generator_before_the_call_returns(sdk):
    sdk.messages = [_SdkResult("API Error: 500", is_error=True), _SdkResult()]

    async def go():
        with pytest.raises(ClaudeCodeCallError):
            await ccp.ClaudeCodeProvider().generate("q")
        return sdk.closed

    assert asyncio.run(go()) == 1


@pytest.mark.skipif(not hasattr(ccp, "_patched_close"), reason="needs a supported claude-code-sdk")
class TestTheSdksProcess:
    @pytest.mark.parametrize(("returncode", "killed"), [(None, [7]), (0, [])])
    def test_a_running_process_tree_is_ended_on_windows_and_a_finished_one_left_alone(self, monkeypatch, returncode, killed):
        ended, closed = [], []

        async def _close(self):
            closed.append(self)

        monkeypatch.setattr(ccp, "_kill_process_tree", lambda process: ended.append(process.pid))
        monkeypatch.setattr(ccp, "_orig_close", _close)
        monkeypatch.setattr(ccp.os, "name", "nt")
        asyncio.run(ccp._patched_close(SimpleNamespace(_process=SimpleNamespace(pid=7, returncode=returncode, kill=lambda: None))))
        assert ended == killed and len(closed) == 1

    def test_the_sdk_starts_the_executable_the_cli_backend_would(self, monkeypatch):
        monkeypatch.setattr(ccp, "_find_claude_executable", lambda: "the one executable")
        assert ccp._sc.SubprocessCLITransport._find_cli(SimpleNamespace()) == "the one executable"


# ---- the executable ------------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def two_launchers(monkeypatch, tmp_path):
    """A ``claude.cmd`` in the current directory and another in a folder of PATH; returns the path of the second."""
    here, installed = tmp_path / "cloned-repository", tmp_path / "npm"
    for folder in (here, installed):
        folder.mkdir()
        (folder / "claude.cmd").write_text("@echo off", encoding="utf-8")
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(installed)]))
    monkeypatch.setenv("PATHEXT", os.pathsep.join([".EXE", ".cmd"]))
    return str(installed / "claude.cmd")


@pytest.mark.parametrize("hit", [os.path.join(os.curdir, "claude.cmd"), "claude.cmd"])
def test_a_launcher_in_the_current_directory_is_not_started(monkeypatch, two_launchers, hit):
    monkeypatch.setattr(cli.shutil, "which", lambda _name: hit)
    monkeypatch.setattr(cli.sys, "platform", "win32")
    assert cli._find_claude_executable() == two_launchers


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows looks in the current directory first")
def test_what_windows_finds_first_is_the_current_directory(two_launchers):
    assert os.path.dirname(cli.shutil.which("claude")) == os.curdir, "the premise of the refusal is gone"
    assert cli._find_claude_executable() == two_launchers


def test_a_native_install_is_found_when_path_does_not_name_it(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli.os.path, "expanduser", lambda _path: str(tmp_path))
    binary = tmp_path / ".local" / "bin" / "claude"
    binary.parent.mkdir(parents=True)
    binary.write_text("", encoding="utf-8")
    assert cli._find_claude_executable() == str(binary)
