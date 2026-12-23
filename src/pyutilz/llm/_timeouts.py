"""How long to wait for a model, derived from what was asked of it rather than from its name.

Carved out of ``openai_compat`` for the 1000-line budget; the policy is one coherent unit and every
number in it was set by a measurement that a guess had already got wrong. Mixed into
``OpenAICompatibleProvider``, which supplies ``_get_timeout`` and ``model_name``.
"""

from __future__ import annotations
import logging

from typing import Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

logger = logging.getLogger(__name__)

#: Seconds for making a connection. A server that cannot be reached would otherwise hold a call for as long as an answer may take, which is up to 50 minutes.
CONNECT_TIMEOUT_S = 10.0

#: The efforts at which a model starts to answer soon.
_SHORT_EFFORTS = frozenset({"none", "minimal", "low"})


def _section(body: dict[str, Any], name: str) -> dict[str, Any]:
    """The object ``name`` of a request body, or an empty one when the body has none."""
    section = body.get(name)
    return section if isinstance(section, dict) else {}


def _separate_reasoning_budget(body: dict[str, Any]) -> float:
    """Tokens of reasoning ``body`` budgets outside ``max_tokens``, or 0 when it states none."""
    total = 0.0
    for section, key in (("reasoning", "max_tokens"), ("thinking", "budget_tokens")):
        value = _section(body, section).get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            continue
        total += float(value)
    return total


class DerivedTimeoutMixin:
    """The request-timeout policy: a model-name floor, raised by how much output the body asks for."""

    model_name: str

    def _get_timeout(self, model: str) -> float:  # pragma: no cover - supplied by the provider
        """The model-name timeout floor; the provider this mixes into supplies it."""
        raise NotImplementedError

    #: Seconds of headroom to allow per requested output token. A 30 tok/s floor is deliberately
    #: pessimistic: the cost of guessing low is every long generation dying at the same wall.
    _seconds_per_output_token: float = 1.0 / 30.0

    #: Hard ceiling on the DERIVED half of the timeout. `max_tokens` is a ceiling, not a target, and
    #: deriving a timeout from it as though the model will use all of it was measured 2026-09-08 to cost
    #: 71 minutes per stalled attempt on a 128,000-token cap, with ten retries behind it.
    #:
    #: The value must clear the largest answer that actually ARRIVES, or it cuts real work: set to 20
    #: minutes on first writing, it killed every `qwen/qwen3.8-flash` capture, because that model emits
    #: 70,783 tokens and needs 39 of them. The largest clean emission measured across a 19-model fleet is
    #: 85,694 (`z-ai/glm-5.3-flash`, `finish_reason="stop"`), which needs 2,856 s at the pessimistic
    #: 30 tok/s floor - so 3,000 s, sized from that measurement rather than from what feels patient.
    #:
    #: The trade is stated rather than hidden: a route that has gone silent now holds an attempt for up to
    #: 50 minutes. That is the wrong side to economise on, because a truncated answer is indistinguishable
    #: from a model that cannot do the task, while a slow one merely costs wall-clock. The model-name floor
    #: is never clamped, so a slow-tier model keeps whatever `_get_timeout` grants it.
    _max_derived_timeout_s: float = 3000.0

    #: The least that a request waits which lets the model think at length. Nothing arrives meanwhile, unless the API sends signs of life, and a request
    #: that is cut then is paid for and sent again, up to three times. OpenAI's own client waits 10 minutes, and Google asks for 15 on its largest model.
    _thinking_timeout_s: float = 1200.0

    def _thinks_unasked(self) -> bool:
        """Whether the model thinks at length when the request does not say anything about it. False where that is not known."""
        return False

    def _thinks_for_long(self, body: dict[str, Any]) -> bool:
        """Whether ``body`` lets the model think at length without a number of tokens, from which the derived timeout would follow."""
        reasoning, thinking = _section(body, "reasoning"), _section(body, "thinking")
        effort = body.get("reasoning_effort", reasoning.get("effort"))
        if isinstance(effort, str):
            return effort not in _SHORT_EFFORTS
        if _separate_reasoning_budget(body):
            return False
        if "type" in thinking:
            return bool(thinking["type"] != "disabled")
        return bool(reasoning["enabled"]) if "enabled" in reasoning else self._thinks_unasked()

    def _request_timeout(self, body: dict[str, Any]) -> Any:
        """The ``timeout=`` of one request: :meth:`_timeout_for` for the answer, and ``CONNECT_TIMEOUT_S`` for the connection."""
        return httpx.Timeout(self._timeout_for(body), connect=CONNECT_TIMEOUT_S)

    def _timeout_for(self, body: dict[str, Any]) -> float:
        """Request timeout in seconds, taking the LARGER of the model heuristic and what this body asks for.

        `_get_timeout` classifies by model NAME, which cannot see how much output was requested: a
        `z-ai/glm-5.3-flash` asked for 54,853 tokens matches no "slow tier" substring and got the 240 s
        default, so every one of nine captures died in a ReadTimeout storm while the model was still
        generating - 35,185 tokens on the one that finished, which no 240 s budget could ever cover. The
        floor stays: a small request on a slow-tier model keeps its long allowance.

        A model name cannot see TIME TO FIRST TOKEN either, which is the same defect in another
        direction: z-ai/glm-5.3-flash thinks for 393 s before emitting any content (measured
        2026-09-13), so a streamed call left on the 240 s constructor timeout died mid-thought with the
        model working normally. Both transports take their timeout from here for that reason.

        The DERIVED half is capped by `_max_derived_timeout_s`, because a ceiling is not a target: pinning
        an arena to one upstream route asks for that route's full cap, and deriving 71 minutes per attempt
        from a 128,000-token cap turned one quiet route into an hours-long stall. Only the derived half is
        clamped - `_get_timeout`'s own answer still wins outright when it is larger.

        A request that asks for a level of thinking, or whose model thinks by itself, waits at least `_thinking_timeout_s`:
        neither the name nor `max_tokens` tells how long the model is silent before its first word.
        """
        base = self._get_timeout(self.model_name)
        if self._thinks_for_long(body):
            base = max(base, self._thinking_timeout_s)
        # Read with explicit None checks, never `or`: 0 is not an absent budget but the "model's real ceiling" sentinel
        # that generate() resolves to max_output_tokens, and `or` used to turn it into "no size stated" and the name default.
        requested = body.get("max_tokens")
        if requested is None:
            requested = body.get("max_completion_tokens")
        if requested is None:
            thinking_only = _separate_reasoning_budget(body)
            if thinking_only:
                return max(base, min(thinking_only * self._seconds_per_output_token, self._max_derived_timeout_s))
            return base
        try:
            tokens = float(requested)
        except (TypeError, ValueError) as exc:
            logger.warning("_timeout_for: requested timeout is not a number, base timeout used: %s: %s", type(exc).__name__, exc)
            return base
        if tokens <= 0:
            ceiling = getattr(self, "max_output_tokens", None)
            if ceiling is None:
                return base
            tokens = float(ceiling)
        # A reasoning budget stated SEPARATELY from max_tokens (OpenRouter ``reasoning.max_tokens``, Anthropic-style
        # ``thinking.budget_tokens``) is generated before the answer, so a small answer budget with a large think
        # otherwise got the name default and timed out mid-thought.
        tokens += _separate_reasoning_budget(body)
        needed = tokens * self._seconds_per_output_token
        return max(base, min(needed, self._max_derived_timeout_s))
