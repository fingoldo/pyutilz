"""What a Claude Code call used and cost: the record of one call, the session totals, and the summary of the last call.

Carved out of ``claude_code_provider`` (at its 1000-line budget) together with :meth:`UsageAccountingMixin.last_call_summary`, which reports a call in the
fields ``OpenRouterProvider.last_call_summary`` uses, so a cost ledger or an attempt archive reads both providers the same way.
"""

from __future__ import annotations

from typing import Any

from pyutilz.llm import _reasoning
from pyutilz.llm.base import PerCallAttr
from pyutilz.llm.claude_code_cli import usage_int, usage_thinking_tokens

__all__ = ["UsageAccountingMixin", "cost_by_model"]

#: Claude's stop reasons in the words every other provider's ``finish_reason`` uses; one that is not listed (``refusal``) is passed on as it is.
_FINISH_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


def cost_by_model(model_usage: Any) -> dict[str, float]:
    """``{model id: USD}`` from the ``modelUsage`` block of a CLI result; empty when the CLI sent none.

    One call can be served by two models: the CLI may ask a small one for a session title, which has cost more than the answer did.
    """
    if not isinstance(model_usage, dict):
        return {}
    costs = {str(model): entry.get("costUSD") for model, entry in model_usage.items() if isinstance(entry, dict)}
    return {model: float(cost) for model, cost in costs.items() if isinstance(cost, (int, float)) and not isinstance(cost, bool)}


class UsageAccountingMixin:
    """Token, cost and identity bookkeeping of :class:`~pyutilz.llm.claude_code_provider.ClaudeCodeProvider`."""

    # Set by the provider; declared here for the type checker.
    model: str
    _call_count: int
    _successful_call_count: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_reasoning_tokens: int
    total_cost_usd: float
    total_cache_creation_input_tokens: int
    total_cache_read_input_tokens: int

    # Per-call "last successful call" state -- contextvar-backed via PerCallAttr, NOT plain
    # instance attributes (2026-09-03 audit F08). generate_batch() fires N concurrent
    # self.generate() calls on ONE shared, factory-cached provider; as plain attributes the
    # ResultMessage and its cost/cache figures leaked between in-flight calls, so a call could
    # bill another call's cost twice or fall back to tiktoken estimates for its own.
    _last_usage: PerCallAttr = PerCallAttr(lambda: {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0})
    _last_result_message: PerCallAttr = PerCallAttr(lambda: None)
    last_cost_usd: PerCallAttr = PerCallAttr(lambda: 0.0)
    last_cache_creation_input_tokens: PerCallAttr = PerCallAttr(lambda: 0)
    last_cache_read_input_tokens: PerCallAttr = PerCallAttr(lambda: 0)
    last_session_id: PerCallAttr = PerCallAttr(lambda: None)
    last_num_turns: PerCallAttr = PerCallAttr(lambda: None)
    #: The model id of the last assistant message: the one that wrote the answer, or the refusal, of this call. Set also when the call then raised.
    last_served_model: PerCallAttr = PerCallAttr(lambda: None)

    def get_session_cost(self) -> dict:
        """Return cost data, sourced from ResultMessage.usage when SDK path
        ran, falling back to tiktoken estimates for the CLI path.

        ``total_cost_usd`` is what Claude's SDK reports for this session,
        even on Max subscription -- subscription users still pay nothing
        out-of-pocket, but the underlying API cost is informative for
        understanding session burn against weekly limits.
        """
        return {
            "calls": self._call_count,
            "successful_calls": self._successful_call_count,
            "prompt_tokens": self.total_prompt_tokens,
            "cache_hit_tokens": self.total_cache_read_input_tokens,
            "cache_miss_tokens": self.total_prompt_tokens + self.total_cache_creation_input_tokens,  # the CLI's input count excludes cache reads and writes
            "cache_creation_input_tokens": self.total_cache_creation_input_tokens,
            "cache_read_input_tokens": self.total_cache_read_input_tokens,
            "completion_tokens": self.total_completion_tokens,
            "reasoning_tokens": self.total_reasoning_tokens,
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "total_cost_usd": self.total_cost_usd,
        }

    def _reported_cost(self) -> float | None:
        """What the CLI reported this call to cost, None when it reported nothing."""
        message = self._last_result_message
        cost = getattr(message, "total_cost_usd", None)
        if not getattr(message, "cost_reported", True) or isinstance(cost, bool) or not isinstance(cost, (int, float)):
            return None
        return float(cost)

    @property
    def last_actual_cost_reported(self) -> bool:
        """Whether the last call came with a cost; ``pyutilz.dev.attempt_archive`` files an unreported one as unknown, not as free."""
        return self._reported_cost() is not None

    def last_call_summary(self) -> dict[str, Any]:
        """What is known of the most recent ``generate()``, under the names ``OpenRouterProvider.last_call_summary`` uses. Read it in the task that made the call.

        ``upstream_model`` is the model that answered. ``input_tokens`` is the WHOLE prompt, cached or not, as on every other provider; ``cache_hit_tokens`` and
        ``cache_write_tokens`` are its parts read from and written to the prompt cache. ``cost_usd`` is the figure the CLI meters, which a subscription does not bill
        (``cost_is_notional``), over every model the call used; ``cost_by_model_usd`` splits it. A figure the CLI did not report is None, never 0: a call that died
        may have been paid for.
        """
        message = self._last_result_message
        usage = getattr(message, "usage", None)
        stop_reason = getattr(message, "stop_reason", None)
        tokens: dict[str, int | None] = dict.fromkeys(("input_tokens", "output_tokens", "reasoning_tokens", "cache_hit_tokens", "cache_write_tokens"))
        if usage is not None:
            read, written = usage_int(usage, "cache_read_input_tokens"), usage_int(usage, "cache_creation_input_tokens")
            tokens = {
                "input_tokens": usage_int(usage, "input_tokens") + read + written,
                "output_tokens": usage_int(usage, "output_tokens"),
                "reasoning_tokens": self._reasoning_tokens_of(usage),
                "cache_hit_tokens": read,
                "cache_write_tokens": written,
            }
        return {
            "requested_model": self.model,
            "upstream_model": self.last_served_model,
            "session_id": getattr(message, "session_id", None),
            "finish_reason": _FINISH_REASONS.get(stop_reason, stop_reason) if isinstance(stop_reason, str) else None,
            "native_finish_reason": stop_reason,
            "cost_usd": self._reported_cost(),
            "cost_is_notional": True,
            "cost_by_model_usd": cost_by_model(getattr(message, "model_usage", None)),
            **tokens,
        }

    def _reasoning_tokens_of(self, usage: Any) -> int:
        """The billed thinking tokens when the result carries them (the CLI withholds the thinking TEXT, so an estimate from it is 0), else the estimate."""
        reported = usage_thinking_tokens(usage) if usage is not None else None
        return reported if reported is not None else _reasoning.estimate_tokens(getattr(self, "last_reasoning_text", None))

    def _record_call_usage(self, prompt: str, system: str | None, result: str) -> None:
        """Record token counts, cost and session metadata for a finished call (SDK ResultMessage when present, else tiktoken)."""
        # Prefer the SDK's ResultMessage usage / cost over a
        # tiktoken estimate (wrong tokenizer for Claude). Falls
        # back to tiktoken on the CLI path or if the SDK didn't
        # surface a ResultMessage with usage.
        rm = getattr(self, "_last_result_message", None)
        rm_usage = getattr(rm, "usage", None) if rm is not None else None
        if rm_usage is not None:
            in_tok = usage_int(rm_usage, "input_tokens")
            out_tok = usage_int(rm_usage, "output_tokens")
            cache_create = usage_int(rm_usage, "cache_creation_input_tokens")
            cache_read = usage_int(rm_usage, "cache_read_input_tokens")
            cost = float(getattr(rm, "total_cost_usd", 0.0) or 0.0)
            sid = getattr(rm, "session_id", None)
            nturns = getattr(rm, "num_turns", None)
            self.last_cache_creation_input_tokens = cache_create
            self.last_cache_read_input_tokens = cache_read
            self.total_cache_creation_input_tokens += cache_create
            self.total_cache_read_input_tokens += cache_read
            self.last_cost_usd = cost
            self.total_cost_usd += cost
            if isinstance(sid, str):
                self.last_session_id = sid
            if isinstance(nturns, int):
                self.last_num_turns = nturns
        else:
            from pyutilz.llm.token_counter import count_tokens as _count_tok
            in_tok = _count_tok(prompt) + _count_tok(system or "")
            out_tok = _count_tok(result)
            self.last_cache_creation_input_tokens = 0
            self.last_cache_read_input_tokens = 0
        reasoning_tok = self._reasoning_tokens_of(rm_usage)
        self._last_usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reasoning_tok,
            "cache_creation_input_tokens": self.last_cache_creation_input_tokens,
            "cache_read_input_tokens": self.last_cache_read_input_tokens,
        }
        self.total_prompt_tokens += in_tok
        self.total_completion_tokens += out_tok
        self.total_reasoning_tokens += reasoning_tok
