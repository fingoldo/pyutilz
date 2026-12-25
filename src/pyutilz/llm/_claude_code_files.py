"""The files that carry a system prompt to the Claude CLI."""

from __future__ import annotations

import contextlib
import getpass
import hashlib
import logging
import os
import tempfile
import time

logger = logging.getLogger("pyutilz.llm.claude_code_cli")

__all__ = ["cached_system_prompt_file", "system_prompt_argv_to_file", "write_system_prompt_file"]


#: A cached prompt file that nothing has asked for this long is removed when another one is written.
_STALE_PROMPT_SECONDS = 24 * 3600


def _private_prompt_dir() -> str:
    """The per-user folder of the cached prompt files; a new private one when that folder cannot be trusted.

    The name is predictable and the temporary directory is shared on POSIX, so another local user can create it first, or make it a link, and then replace the
    prompt the CLI reads.
    """
    directory = os.path.join(tempfile.gettempdir(), f"pyutilz-claude-system-{getpass.getuser()}")
    os.makedirs(directory, mode=0o700, exist_ok=True)  # audit-exempt: uncached_constant_cost_probe -- the temporary directory can be cleaned between calls
    getuid = getattr(os, "getuid", None)
    if getuid is None:  # Windows: the temporary directory is per user
        return directory
    if os.path.islink(directory) or os.lstat(directory).st_uid != getuid():
        logger.warning("%s is a link or belongs to another user; the system prompt goes into a new private folder instead", directory)
        return tempfile.mkdtemp(prefix="pyutilz-claude-system-")
    os.chmod(directory, 0o700)
    return directory


def _remove_stale_prompts(directory: str, keep: str) -> None:
    """Delete the files of ``directory`` not used for ``_STALE_PROMPT_SECONDS``, so one prompt per item of a long run does not pile up."""
    limit = time.time() - _STALE_PROMPT_SECONDS
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    if entry.path != keep and entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < limit:
                        os.remove(entry.path)
                except OSError as exc:  # noqa: PERF203 -- one file that cannot be removed must not stop the others
                    logger.debug("stale prompt file %s not removed: %s", entry.name, exc)
    except OSError as exc:
        logger.debug("cannot list %s for stale prompt files: %s", directory, exc)


def cached_system_prompt_file(system: str) -> str:
    """Path of a file holding ``system`` exactly, named by its SHA-256 and written once.

    The SDK path reuses one system prompt for every call of a run, so a content-addressed file is written the first time and shared afterwards; no caller removes it, which
    keeps two concurrent calls from deleting each other's prompt. The bytes are the UTF-8 of ``system`` with no newline translation, so the CLI reads the prompt that was hashed and
    sent. The write goes through a temporary name and ``os.replace``, so a reader never sees half a prompt. A reused file gets a new modification time.
    """
    data = system.encode("utf-8")
    directory = _private_prompt_dir()
    path = os.path.join(directory, hashlib.sha256(data).hexdigest() + ".txt")
    if os.path.isfile(path):
        with open(path, "rb") as existing:
            if existing.read() == data:
                with contextlib.suppress(OSError):
                    os.utime(path)
                return path
    descriptor, staging = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        os.replace(staging, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(staging)
        raise
    _remove_stale_prompts(directory, keep=path)
    return path


def system_prompt_argv_to_file(cmd: list[str]) -> list[str]:
    """``cmd`` with ``--system-prompt <text>`` replaced by ``--system-prompt-file <path>``, whatever the length of the text and the platform.

    An npm install on Windows is started through ``claude.cmd``: cmd.exe ends the command at the first newline of the text, so every later flag (the model, the
    disabled tools, the MCP restriction) is lost, and it runs what follows an ``&`` or ``|`` as a command. One argument is also limited in length: 8191
    characters in cmd.exe, 32767 in CreateProcess, 128 KiB on Linux. A command without the flag, or with no text after it, comes back unchanged.
    """
    if "--system-prompt" not in cmd:
        return cmd
    index = cmd.index("--system-prompt")
    if index + 1 >= len(cmd) or not cmd[index + 1]:
        return cmd
    return [*cmd[:index], "--system-prompt-file", cached_system_prompt_file(cmd[index + 1]), *cmd[index + 2 :]]


def write_system_prompt_file(system: str) -> str:
    """Write ``system`` to a temporary file and return its path; the CALLER removes the file, but a failed write removes it here.

    The system prompt goes in a FILE, not in argv.

    2026-09-06: Windows caps a whole command line at 32767 characters (CreateProcess), and a real system prompt blows past that on its own -- the
    measured case was 48378 characters, which failed with WinError 206 "the filename or extension is too long" on every attempt, was retried
    thirteen times as though it were transient, and burned a 40-minute budget before the caller gave up. There is no size threshold to pick here
    and no need for one: the CLI takes --system-prompt-file, so the file path is what argv carries whatever the prompt's length. The prompt itself
    already goes through stdin.

    ``delete=False``, because the subprocess has to be able to open the file after this function closes the handle. ``newline=""``: text mode on
    Windows rewrites every LF as CRLF, so the file the CLI reads would not be the prompt we built, hashed and stored -- different bytes, a different
    cached prefix, and an archived system prompt that does not match what the model was actually sent.
    """
    path = ""
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", suffix=".txt", prefix="claude-system-", delete=False) as handle:
            # Bound before the write, not after: the write can fail (a full disk, an encoding error) and the cleanup below is keyed on this variable.
            path = handle.name
            handle.write(system)
    except BaseException:
        if path:
            with contextlib.suppress(OSError):
                os.unlink(path)
        raise
    return path
