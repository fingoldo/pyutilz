"""What ``ClaudeCodeProvider`` says about tokens and the subscription, apart from generating text."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pyutilz.llm._claude_models import CLAUDE_CODE_ALIASES

logger = logging.getLogger("pyutilz.llm.claude_code_provider")


class ClaudeCodeAccountMixin:
    """Token counting, credits and account limits of the Claude Code provider."""

    model: str

    def _claude_executable(self) -> str:
        """Path of the CLI this provider starts."""
        raise NotImplementedError

    async def count_tokens(self, text: str) -> int:
        """Count tokens via Anthropic's native ``messages.count_tokens`` API when a usable
        Anthropic client/API key is available -- Claude Code runs real Claude models, so tiktoken
        (OpenAI's tokenizer, wrong for Claude's BPE for >5% of typical text -- see
        AnthropicProvider.count_tokens()'s docstring) is only an approximation, not "accurate".

        Falls back to the tiktoken/len//4 approximation whenever no Anthropic API key is
        configured (the common case for Claude Code, which authenticates via CLI subscription,
        not an API key) or the API call fails for any other reason -- this must never hard-require
        an API key just to count tokens.
        """
        try:
            import anthropic as _anthropic

            # Closed on exit: one un-closed client (and its httpx connection pool) per call used to leak.
            async with _anthropic.AsyncAnthropic() as client:  # picks up ANTHROPIC_API_KEY from env, if set
                # A CLI alias is not an API model id; the counting endpoint needs the id it stands for.
                model = CLAUDE_CODE_ALIASES.get(self.model, self.model)
                result = await client.messages.count_tokens(model=model, messages=[{"role": "user", "content": text}])
            return int(result.input_tokens)
        except Exception as exc:
            logger.debug("Claude Code count_tokens via Anthropic API unavailable (%s); falling back to tiktoken approximation.", exc)
            from pyutilz.llm.token_counter import count_tokens
            return count_tokens(text)

    async def get_account_credits(self) -> dict:
        """Always raise ``NotImplementedError``: Claude Code runs on a Max subscription with no per-token credit balance to fetch."""
        # Claude Code uses the Max subscription rather than per-token credits —
        # there is no "balance" concept. Usage is rate-limited within the
        # subscription's session windows (5h / weekly), surfaced by the CLI
        # itself, not via an API endpoint.
        raise NotImplementedError(
            "Claude Code uses a Max subscription — no per-token balance to fetch. " "Subscription usage windows surface in the CLI's own status output."
        )

    async def check_account_limits(self) -> dict:
        """Shell out to ``claude /status`` for subscription window info.

        Claude Code uses Max-subscription session windows (5h burn,
        weekly cap) rather than per-token limits. The CLI's
        ``/status`` command renders these; we capture its raw output
        and parse the obvious numeric markers (sessions left, reset
        time).

        Returns ``{"raw_text": <CLI output>, "session_summary":
        <parsed-best-effort dict>}``. Raises NotImplementedError when
        the CLI isn't available locally.
        """
        try:
            claude_path = self._claude_executable()
        except Exception as exc:
            raise NotImplementedError(f"Claude Code CLI not on PATH ({exc}); cannot query /status.")

        proc = await asyncio.create_subprocess_exec(
            claude_path, "/status",
            stdin=asyncio.subprocess.DEVNULL,  # it would otherwise read the caller's console
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=15.0,
            )
        except asyncio.TimeoutError:
            raise NotImplementedError("claude /status timed out; CLI may be hung.")
        finally:
            # Also when the caller cancels this coroutine or bounds it with a shorter timeout of its own.
            if proc.returncode is None:
                proc.kill()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except Exception as reap_exc:
                    logger.warning("Failed to reap the claude /status process (pid=%s): %s", proc.pid, reap_exc)
        if proc.returncode != 0:
            # Previously silently fell through to a best-effort parse of empty/garbage stdout on
            # failure -- the caller had no way to tell "no limit info in the output" apart from
            # "the CLI itself failed" (found 2026-07-09: stderr was captured but never read).
            raise NotImplementedError(f"claude /status exited with code {proc.returncode}: {(stderr or b'').decode(errors='replace').strip() or '(no stderr)'}")  # audit-exempt: default_via_or -- empty stderr means no stderr text; the placeholder is intended
        text = (stdout or b"").decode(errors="replace")

        # Best-effort parse of common markers; CLI output format isn't
        # versioned-stable so we always include the raw text.
        summary: dict[str, Any] = {}
        for line in text.splitlines():
            ln = line.strip()
            if "session" in ln.lower() and "remain" in ln.lower():
                summary["session_remaining_hint"] = ln
            elif "reset" in ln.lower():
                summary["reset_hint"] = ln

        return {"raw_text": text, "session_summary": summary}
