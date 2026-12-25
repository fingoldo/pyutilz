"""Pure guards for the Claude Code CLI path: attempt budget, JSON fence stripping and argv safety."""

import re

from pyutilz.llm.exceptions import ClaudeCodeCallError, ClaudeCodeModelMismatchError


def _check_attempt_budget(attempt: int, max_attempts: int) -> None:
    """Raise once ``attempt`` exceeds ``max_attempts`` (0 means unlimited)."""
    if max_attempts != 0 and attempt > max_attempts:
        raise ClaudeCodeCallError(f"ClaudeCodeProvider: exceeded {max_attempts} retry attempts")


def _strip_json_fence(text: str) -> str:
    """The body of a ```json fence that wraps the whole of ``text``, else ``text`` unchanged."""
    if not text:
        return text
    stripped = text.strip()
    # Only a fence that opens the answer and one that closes it: a ``` inside a string value of the JSON is content, not a fence.
    fence_match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _assert_argv_shell_safe(cmd: list) -> None:
    """Refuse a CLI argv carrying a shell-significant character (the prompt and system prompt never go in argv)."""
    unsafe_argv = set('&|<>^"%\r\n')
    for arg in cmd[1:]:
        if unsafe_argv & set(arg):
            raise ValueError(
                f"refusing to spawn the CLI with a shell-significant character in argv: {arg!r}. "
                "Prompt content belongs on stdin and the system prompt in a file."
            )


def _assert_batch_launcher_safe(cmd: list) -> None:
    """:func:`_assert_argv_shell_safe` for a command whose executable is a ``.cmd``/``.bat`` (an npm install on Windows), which cmd.exe runs and parses."""
    if str(cmd[0]).lower().endswith((".cmd", ".bat")):
        _assert_argv_shell_safe(cmd)


_FAMILY_ALIASES = frozenset({"haiku", "sonnet", "opus", "fable"})


def _bare_model_id(model: str) -> str:
    """``model`` without its context suffix (``[1m]``), vendor prefix, version tag and date: ``claude-haiku-4-5-20251001`` is ``claude-haiku-4-5``."""
    bare = re.sub(r"\[[^\]]*\]$", "", model.strip().lower())
    start = bare.find("claude-")
    bare = bare[start:] if start > 0 else bare
    undated = re.sub(r"(?:[-@]\d{8}|-latest)$", "", re.sub(r"-v\d+(?::\d+)?$", "", bare))
    return re.sub(r"-0$", "", undated)  # ``claude-sonnet-4-0`` is the alias of ``claude-sonnet-4``


def _assert_model_served(requested: str, served: object) -> None:
    """Raise :class:`ClaudeCodeModelMismatchError` when an assistant message names another model than ``requested``.

    A family alias (``sonnet``) accepts any model of that family. A message without a model id, the CLI's own ``<synthetic>`` messages, and a requested
    name that is neither an alias nor a ``claude-`` id (``default``) are not judged.
    """
    if not isinstance(served, str) or "claude-" not in served.lower():
        return
    want, got = _bare_model_id(requested), _bare_model_id(served)
    if want in _FAMILY_ALIASES:
        matches = want in got.split("-")
    else:
        matches = want == got or not want.startswith("claude-")
    if not matches:
        raise ClaudeCodeModelMismatchError(
            f"Claude Code answered with {served!r} although {requested!r} was requested: the model flag did not reach the CLI, "
            "or the CLI fell back to another model after a refusal"
        )
