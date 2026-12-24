"""How a caller's ``thinking=`` becomes whatever the upstream actually wants.

Carved out of ``openai_compat.py`` when that module reached this project's 1,000-line split
threshold (``tests/test_architecture_audit_20260902.py``). One subject, two seams, and both are
overridden by the same subclasses -- OpenRouter maps an effort string onto ``reasoning.effort``,
DeepSeek V4 collapses it to a ``thinking.type`` flag.

A MIXIN rather than free functions, because ``_thinking_request_field`` is a hook: subclasses
override it and callers reach it as ``self._thinking_request_field(...)``. Moving it to a module
function would have been a rename disguised as a refactor.
"""

from __future__ import annotations

import logging
import numbers
import re
from collections.abc import Collection
from typing import Any

from pyutilz.core._log_throttle import ONCE, log_throttle
from pyutilz.llm._gemini_models import gemini_model_spec
from pyutilz.llm.base import normalize_thinking

logger = logging.getLogger(__name__)

#: Extended-thinking budget per effort level, shared by the two Claude providers (API and Claude Code) of the shared vocabulary (see ``pyutilz.llm.base.normalize_thinking``).
#: Anthropic takes a token BUDGET where the rest of this package takes an effort string. ``True`` means "on, provider
#: default", which normalises to medium.
THINKING_BUDGETS: dict[str, int] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 4096,
    "high": 8192,
    # The two levels above ``high`` that the effort API added (``output_config.effort`` on Claude, ``--effort`` on the
    # Claude Code CLI). Budget-only models need a number for them too, or ``thinking="xhigh"`` would be refused there.
    "xhigh": 16384,
    "max": 32768,
}
#: Anthropic's minimum accepted budget; the answer needs at least as much again.
MIN_THINKING_BUDGET = 1024

#: Every level of thinking that a vendor has a word for, in rising order. No model takes all of them.
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
#: How OpenAI ends the refusal of a level: "Supported values are: 'none', 'low', 'medium', and 'high'."
_NAMED_LEVELS = re.compile(r"supported values are:?([^.]*)", re.IGNORECASE)


def nearest_level(effort: str, levels: Collection[str]) -> str | None:
    """The one of a model's ``levels`` for ``effort``: the same one, else the next one above it, else the highest. None for a word that no vendor has."""
    if effort not in EFFORT_ORDER or not levels:
        return None
    above = [level for level in EFFORT_ORDER[EFFORT_ORDER.index(effort) :] if level in levels]
    return above[0] if above else max(levels, key=EFFORT_ORDER.index)


def levels_named_in(refusal: str) -> tuple[str, ...]:
    """The levels that a refusal says the model takes, in rising order. Empty when it names none."""
    named = _NAMED_LEVELS.search(refusal)
    words = set(re.findall(r"[a-z]+", named[1].lower())) if named is not None else set()
    return tuple(level for level in EFFORT_ORDER if level in words)


def thinking_tokens(thinking: bool | str | int | None) -> int | None:
    """The number of tokens that a caller allows for thinking, or None when ``thinking`` is a switch or a level."""
    number: Any = thinking  # an integer of numpy is no ``int``, but it is a number of tokens too
    return int(number) if not isinstance(number, bool) and isinstance(number, numbers.Integral) and int(number) > 0 else None


def thinking_budget(thinking: bool | str | int | None) -> int | None:
    """The tokens behind an enabled ``thinking=``, for a model that takes a number: the caller's own, or those of the level. None for an unknown level."""
    tokens = thinking_tokens(thinking)
    if tokens is not None:
        return tokens
    _enabled, effort = normalize_thinking(thinking)
    return THINKING_BUDGETS.get("medium" if effort is None else effort)


def thinking_level(thinking: bool | str | int | None, model: str, levels: tuple[str, ...]) -> tuple[bool, str | None]:
    """:func:`normalize_thinking` for a model that takes one of ``levels`` (in rising order) and no number of tokens.

    A number counts as the level whose budget in ``THINKING_BUDGETS`` is nearest to it. One warning for each model says so, since a level
    is no limit: the model can think for more tokens than the number. A word is returned as it is, known or not.
    """
    enabled, effort = normalize_thinking(thinking)
    wanted = thinking_tokens(thinking)
    if wanted is None:
        return enabled, effort
    level = min((name for name in levels if name in THINKING_BUDGETS), key=lambda name: abs(THINKING_BUDGETS[name] - wanted))
    if log_throttle(f"llm.thinking.tokens_as_level:{model}", ONCE):
        logger.warning("%s takes a level of thinking, not a number of tokens; %d tokens count as %r.", model, wanted, level)
    return enabled, level


#: The caller's effort vocabulary onto Claude's ``output_config.effort`` / ``--effort`` levels
#: (https://platform.claude.com/docs/en/build-with-claude/effort: low, medium, high, xhigh, max). Claude has no
#: ``minimal``; its nearest level is ``low``.
CLAUDE_EFFORTS: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}
#: The same levels in rising order.
CLAUDE_EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")


def claude_effort(effort: str | None, *, model: str = "") -> str | None:
    """Claude's effort level for a normalised effort string; None for "provider default" or an unknown effort.

    An unknown effort is warned about and dropped rather than guessed: sending a different level than the caller
    asked for bills reasoning they did not request while they believe their setting took effect.
    """
    if effort is None:
        return None
    level = CLAUDE_EFFORTS.get(effort)
    if level is None:
        logger.warning("Unknown thinking effort %r for %s; not sending an effort level. Known: %s", effort, model if model else "Claude", sorted(CLAUDE_EFFORTS))
    return level


def claude_code_effort(thinking: bool | str | int | None) -> str | None:
    """The ``--effort`` level for a ``thinking=`` request, or None when there is no explicit effort to send.

    The Claude Code CLI (2.1.263) takes ``--effort low|medium|high|xhigh|max``, and the models behind its aliases think
    adaptively, where a token budget is not the control. ``True`` (on, provider default) and off both return None here:
    off is expressed through ``claude_code_thinking_tokens`` returning 0.
    """
    if thinking is None:
        return None
    enabled, effort = thinking_level(thinking, "claude-code", CLAUDE_EFFORT_ORDER)
    if not enabled:
        return None
    return claude_effort(effort, model="claude-code")


def claude_code_thinking_tokens(thinking: bool | str | int | None) -> int | None:
    """The MAX_THINKING_TOKENS value for a ``thinking=`` request, or None to leave the CLI's own default.

    The budgets are the Anthropic API provider's (``THINKING_BUDGETS``), so one effort name means one budget whichever
    of the two Claude providers serves it. An effort the table does not know takes the medium budget and says so,
    rather than silently running at the CLI default the caller did not ask for. A number of tokens is taken as it is,
    from the least that the API accepts.
    """
    if thinking is None:
        return None
    if not normalize_thinking(thinking)[0]:
        return 0
    budget = thinking_budget(thinking)
    if budget is None:
        logger.warning("Unknown thinking effort %r for claude-code; using the medium budget %d", thinking, THINKING_BUDGETS["medium"])
        return THINKING_BUDGETS["medium"]
    return max(budget, MIN_THINKING_BUDGET)


def gemini_thinking_config(thinking: bool | str | int | None, model: str) -> dict[str, Any] | None:
    """The ``ThinkingConfig`` keyword arguments for a ``thinking=`` request, or None to send no thinking config.

    Gemini 3 and later, and Gemma, are steered by ``thinking_level`` and cannot switch thinking off: "off" becomes the lowest level that the model
    documents (``minimal``, or ``low`` where there is none). A number of tokens counts as the nearest level, and a level that the model lacks becomes
    the next one above it. The 2.5 models keep the budget form, see :func:`gemini_thinking_budget`.
    """
    if thinking is None:
        return None
    levels = gemini_model_spec(model).levels
    if not levels:
        budget = gemini_thinking_budget(thinking, model)
        return None if budget is None else {"thinking_budget": budget}
    enabled, effort = thinking_level(thinking, model, levels)
    if not enabled:
        return {"thinking_level": levels[0]}
    level = nearest_level("medium" if effort is None else effort, levels)
    if level is None:
        level = nearest_level("medium", levels)
        logger.warning("Unknown thinking effort %r for %s; using %s", effort, model, level)
    return {"thinking_level": level}


def gemini_thinking_budget(thinking: bool | str | int | None, model: str) -> int | None:
    """The ``thinking_budget`` for a ``thinking=`` request, or None to send no thinking config.

    The effort budgets are the Claude providers' (``THINKING_BUDGETS``), so one effort name costs about the same
    reasoning on each. A number of tokens is the budget itself. Either is moved into the range that the model takes.
    Off is budget 0, except on 2.5 Pro, which cannot turn thinking off (the API rejects 0):
    there the request is not sent and a warning says the model thinks anyway.
    """
    if thinking is None:
        return None
    spec = gemini_model_spec(model)
    if not normalize_thinking(thinking)[0]:
        if not spec.takes_budget_0:
            logger.warning("%s cannot turn thinking off; thinking=%r is not sent and the model uses its default", model, thinking)
            return None
        return 0
    budget = thinking_budget(thinking)
    if budget is None:
        logger.warning("Unknown thinking effort %r for %s; using the medium budget %d", thinking, model, THINKING_BUDGETS["medium"])
        return THINKING_BUDGETS["medium"]
    least, most = spec.budget
    fitted = min(max(budget, least), most)
    if fitted != budget:
        logger.info("%s takes a thinking budget from %d to %d; sending %d instead of %d", model, least, most, fitted, budget)
    return fitted


class ThinkingControlMixin:
    """The reasoning-effort seams shared by every OpenAI-compatible provider."""

    def _thinking_request_field(self, thinking: bool | str | int) -> dict[str, Any] | None:  # unused-ok: Base-class hook: vanilla OpenAI-compatible upstreams have no thinking-mode field, so the default returns None; subclasse
        """Return the request-body fragment that toggles thinking mode.

        ``thinking`` accepts BOTH a plain bool (legacy) AND an effort
        string (``"low"`` / ``"medium"`` / ``"high"`` / ``"minimal"``),
        AND a number of tokens.
        Subclasses normalise to the upstream's actual schema:

          * Effort-string upstreams (OpenRouter's unified ``reasoning``
            field, OpenAI ``reasoning_effort``) consume the literal
            string; ``True`` is mapped to a sensible default
            (``"medium"``).
          * Boolean-flag upstreams (DeepSeek V4 ``thinking.type``)
            coerce a non-empty effort string to ``True`` so
            ``thinking="high"`` still enables on those models.
          * An upstream with a budget field (OpenRouter's
            ``reasoning.max_tokens``) gets the number of tokens; the
            others get the nearest level (:func:`thinking_level`).

        Provider-specific. Default returns ``None`` so callers see
        vanilla OpenAI-compatible behavior (no thinking control).
        DeepSeek V4 overrides to return ``{"thinking": {"type": ...}}``;
        OpenRouter overrides to return
        ``{"reasoning": {"effort": ...}}``.
        """
        return None

    @staticmethod
    def _normalize_thinking(thinking: bool | str | int) -> tuple[bool, str | None]:
        """Delegates to :func:`pyutilz.llm.base.normalize_thinking` -- kept as a
        method so existing subclass overrides and call sites keep working."""
        return normalize_thinking(thinking)
