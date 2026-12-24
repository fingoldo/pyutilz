"""What goes into a Messages request, by model: the ``thinking`` fields, the ``temperature``, what a refusal has taught about both, and the form of the SDK.

Free functions, because the rules are the same whoever asks: ``AnthropicProvider`` for one request or for a batch, or a caller that drives the SDK by itself.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pyutilz.core._log_throttle import ONCE, log_throttle
from pyutilz.llm._claude_models import claude_model_spec
from pyutilz.llm._client_errors import section
from pyutilz.llm._messages import build_anthropic_content
from pyutilz.llm._thinking import CLAUDE_EFFORT_ORDER, CLAUDE_EFFORTS, MIN_THINKING_BUDGET, claude_effort, thinking_budget, thinking_level
from pyutilz.llm.base import normalize_thinking

logger = logging.getLogger("pyutilz.llm.anthropic_provider")

__all__ = [
    "anthropic_temperature",
    "anthropic_thinking_field",
    "anthropic_thinking_request",
    "learn_from_refusal",
    "message_fields",
    "sdk_arguments",
    "uses_adaptive_thinking",
    "version_headers",
]

#: The fields of a request that ``messages.create`` has as parameters in every release of the SDK. 0.41 does not know ``thinking`` or ``output_config`` yet, and
#: from 1.0 on there is no ``temperature`` any more.
_SDK_PARAMETERS = ("model", "max_tokens", "messages", "system")
#: The version of the API whose models up to 4.6 take a ``temperature``. The SDK asks for 2026-10-21 from 2.0 on, and there every model answers one with a 400.
_VERSION_WITH_TEMPERATURE = "2023-06-01"

#: Models whose API refused a ``temperature`` although the model table says that they take one. Learned at runtime by :func:`learn_from_refusal`, never written
#: down here. Process-local by design: it is a cache of an API fact, not configuration, and it must not outlive a deployment that upgrades.
_MODELS_REJECTING_TEMPERATURE: set[str] = set()

#: Models whose thinking mode was LEARNED from a 400 to differ from what the model table says: model -> True when the
#: model turned out to need adaptive thinking, False when it turned out to need the manual budget form. Process-local
#: for the same reason as ``_MODELS_REJECTING_TEMPERATURE``: a cache of an API fact, never configuration.
_LEARNED_THINKING_MODE: dict[str, bool] = {}

#: How the API refuses a kind of thinking: '"thinking.type.enabled" is not supported for this model. Use "thinking.type.adaptive" and ...'
#: (https://platform.claude.com/docs/en/build-with-claude/extended-thinking/troubleshooting), 'adaptive thinking is not supported on this model'
#: (https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting). The words between the name and "not supported" must name no other kind.
_REFUSED_THINKING = re.compile(
    r"thinking\.type[^a-z]{1,8}(enabled|adaptive)\b(?:(?!thinking\.type).)*?(?:not supported|unsupported)|\b(adaptive) thinking is not supported", re.DOTALL
)
#: How it refuses an effort altogether. Claude Code 2.1.357 looks for these two sentences.
_REFUSED_EFFORT = ("does not support the effort parameter", "output_config.effort: extra inputs are not permitted")


def _is_temperature_rejection(status: int | None, text: str) -> bool:
    """Is this the specific 400 that says the model will not accept `temperature`?

    Matched narrowly on BOTH the status and the message. A broad test for a 400 would take every other one
    for it -- an over-long prompt, a malformed tool block -- and send the request again identically, turning
    one clear error into two and a confusing log. "Extra inputs are not permitted" is what the API says about a field that it does not know at all.
    """
    return status == 400 and "temperature" in text and any(words in text for words in ("deprecated", "not supported", "unsupported", "not permitted"))


def _refused_thinking(status: int | None, text: str) -> str | None:
    """The kind of thinking that a 400 says this model does not take: ``enabled``, which has a budget, or ``adaptive``. None if it is not that 400.

    A model without an effort thinks within a budget only, so the refusal of an effort is one of ``adaptive``. That of ``disabled`` or ``between_tools``
    says nothing about the two, although it advises to use one of them.
    """
    if status != 400:
        return None
    if any(words in text for words in _REFUSED_EFFORT):
        return "adaptive"
    named = _REFUSED_THINKING.search(text)
    return None if named is None else named[1] or named[2]


def learn_from_refusal(fields: dict[str, Any], status: int | None, text: str) -> bool:
    """Whether a request with ``fields``, refused with ``status`` and ``text``, has to be built anew: the model takes another ``temperature`` or thinking mode.

    What the refusal says is kept, so the next request for this model is right at once: the cost is one refused request per model per process, and one more
    for each that was on its way at the same time. LEARNED, not hardcoded: a list here would be wrong again the next time Anthropic ships a model. Discovered
    2026-09-03 the expensive way, when a project switched its pipeline to claude-opus-5 and every call would have failed in production.
    """
    model, text = fields["model"], text.lower()
    if "temperature" in fields and _is_temperature_rejection(status, text):
        if model not in _MODELS_REJECTING_TEMPERATURE:
            logger.info("%s rejects `temperature`; asking again without it and omitting it for the rest of this process", model)
            _MODELS_REJECTING_TEMPERATURE.add(model)
        return True
    refused = _refused_thinking(status, text)
    # The mode that THIS request was sent in counts. Another one may have learned the right mode in the meantime, and this one still has to be built anew.
    if refused is None or section(fields, "thinking").get("type") != refused:
        return False
    wants_adaptive = refused == "enabled"
    if _LEARNED_THINKING_MODE.get(model) != wants_adaptive:
        logger.info("%s rejects this thinking mode; using %s thinking for the rest of this process", model, "adaptive" if wants_adaptive else "budgeted")
        _LEARNED_THINKING_MODE[model] = wants_adaptive
    return True


def uses_adaptive_thinking(model: str) -> bool:
    """Does ``model`` take ``{"type": "adaptive"}`` (True) or the manual budget form (False)?

    An empty model name is the legacy call shape (``anthropic_thinking_field(effort, max_tokens)`` with no model) and
    keeps the budget form it always produced.
    """
    if not model:
        return False
    learned = _LEARNED_THINKING_MODE.get(model)
    if learned is not None:
        return learned
    return claude_model_spec(model, provider_label="Anthropic").adaptive_thinking


def anthropic_temperature(temperature: float | None, *, model: str, thinks: bool) -> float | None:
    """The ``temperature`` to send for ``model``, or None to send none.

    From 4.7 on a model takes nothing but the default, 1, and so does any other while it thinks. A field that would be refused is left out rather than sent:
    callers pass a low temperature for determinism, or this library's own default, and cannot know which model answers that with a 400.
    A model that nobody lists is taken for one of the newest, and the log says that this is an assumption.
    """
    if temperature is None or model in _MODELS_REJECTING_TEMPERATURE:
        return None
    spec = claude_model_spec(model, provider_label="Anthropic")
    if spec.takes_temperature and not thinks:
        return float(temperature)  # JSON does not take the numbers of numpy
    if temperature != 1 and log_throttle(f"llm.anthropic.temperature:{model}", ONCE):
        if spec.assumed:
            logger.warning("%s is not in the Claude model table and is assumed to take no temperature, like the newest models; %s is not sent", model, temperature)
        else:
            when = " while it thinks" if spec.takes_temperature else ""
            logger.info("%s takes no temperature%s; %s is not sent, and it answers at its default of 1", model, when, temperature)
    return None


def _thinking_off(model: str) -> dict[str, Any] | None:
    """The ``thinking`` fragment that keeps ``model`` from thinking; None where nothing has to be sent, or where nothing helps.

    The models from Claude 5 on think when a request does not mention it, and what they think is billed and counts towards ``max_tokens``. The effort is left
    alone where thinking cannot be turned off: it governs the answer as well, so a lower one is for the caller to ask for (``thinking="low"``).
    """
    if not model:
        return None
    spec = claude_model_spec(model, provider_label="Anthropic")
    if spec.thinking_off is None and log_throttle(f"llm.anthropic.always_thinks:{model}", ONCE):
        if spec.assumed:
            logger.warning("%s is not in the Claude model table and is assumed to think always, like the newest models; thinking=False has no effect on it", model)
        else:
            logger.info("%s cannot answer without thinking, so thinking=False has no effect on it; thinking='low' makes it think least", model)
    return {"type": spec.thinking_off} if spec.thinking_off else None


def _no_such_effort(effort: str | None, model: str) -> dict[str, Any] | None:
    """What is sent for a word that names no effort: what keeps ``model`` from thinking, or nothing where that is not possible or not necessary."""
    kind = claude_model_spec(model, provider_label="Anthropic").thinking_off if model else ""
    outcome = "nothing is sent, so it thinks as it does by default" if kind is None else "leaving extended thinking off"
    logger.warning("Unknown thinking effort %r for %s; %s. Known: %s", effort, model if model else "the request", outcome, sorted(CLAUDE_EFFORTS))
    return {"type": kind} if kind else None


def anthropic_thinking_field(thinking: bool | str | int | None, max_tokens: int, *, model: str = "") -> dict[str, Any] | None:
    """The ``thinking`` fragment for a Messages request, or None to send none.

    Free-standing because the rule is the same whoever asks: ``AnthropicProvider._thinking_request_field`` delegates
    to it, and a caller that drives the SDK directly imports it rather than reimplementing the arithmetic and
    drifting from it.

    Two shapes, chosen per model. Claude 4.6 and later think ADAPTIVELY (``{"type": "adaptive"}``), and 4.7 and later
    reject the manual ``{"type": "enabled", "budget_tokens": N}`` form with a 400, so on every current model the budget
    form failed the whole call. The depth control for adaptive thinking is ``output_config.effort``, which
    :func:`anthropic_thinking_request` adds alongside this fragment. ``None`` leaves the choice to the model, while ``False`` sends
    what turns thinking off where the model would think unasked.

    A word that names no effort leaves reasoning off, as ``False`` does, rather than guessing: silently substituting a
    different budget than the caller asked for is worse than leaving reasoning off, because the cost shows up on the
    bill either way while the caller believes their setting took effect. The budget is carved OUT of ``max_tokens``,
    so one at or above it would leave no room for the answer and the API would reject the request; ``model`` only
    names the request in the warnings and picks the shape. A number of tokens is the budget itself, within the same limits.
    """
    if thinking is None:
        return None
    enabled, effort = normalize_thinking(thinking)
    if not enabled:
        return _thinking_off(model)
    if effort is not None and effort not in CLAUDE_EFFORTS:
        return _no_such_effort(effort, model)
    if uses_adaptive_thinking(model):
        return {"type": "adaptive"}
    budget = thinking_budget(thinking)
    if budget is None:  # only for the type checker: every effort has one
        return None
    headroom = max_tokens - MIN_THINKING_BUDGET
    if headroom < MIN_THINKING_BUDGET:
        logger.warning(
            "max_tokens=%d leaves no room for an extended-thinking budget (minimum %d plus an equal allowance for the answer); leaving it off",
            max_tokens,
            MIN_THINKING_BUDGET,
        )
        return None
    fitted = min(max(budget, MIN_THINKING_BUDGET), headroom)
    if fitted != budget:
        logger.info(
            "%s: sending a thinking budget of %d instead of %d (at least %d, and max_tokens=%d has to leave as much for the answer)",
            model if model else "the request",
            fitted,
            budget,
            MIN_THINKING_BUDGET,
            max_tokens,
        )
    return {"type": "enabled", "budget_tokens": fitted}


def anthropic_thinking_request(thinking: bool | str | int | None, max_tokens: int, *, model: str) -> dict[str, Any]:
    """Every top-level request field a ``thinking=`` value maps to: ``thinking`` and, where the model takes it,
    ``output_config.effort``. Empty when nothing has to be sent. A model that thinks adaptively takes no
    budget, so a number of tokens becomes the nearest effort there."""
    field = anthropic_thinking_field(thinking, max_tokens, model=model)
    if field is None:
        return {}
    out: dict[str, Any] = {"thinking": field}
    if field["type"] not in ("adaptive", "enabled"):
        return out
    spec, adaptive = claude_model_spec(model, provider_label="Anthropic"), field["type"] == "adaptive"
    levels = spec.effort_levels if spec.effort_levels else CLAUDE_EFFORT_ORDER
    _enabled, effort = thinking_level(thinking, model, levels) if adaptive else normalize_thinking(thinking)
    level = claude_effort(effort, model=model)
    # Of the models that think within a budget only Opus 4.5 takes an effort, and its row says both. One that turned out to be such a model has a wrong row.
    if level is not None and spec.supports_effort and (adaptive or not spec.adaptive_thinking):
        out["output_config"] = {"effort": _supported_effort(level, spec.effort_levels, model)}
    return out


def _supported_effort(level: str, supported: tuple[str, ...], model: str) -> str:
    """``level`` if the model takes it, else the highest level it takes below it (``xhigh`` -> ``high`` on 4.6).

    ``GET /v1/models`` lists the levels per model; sending one outside them is a 400 that fails the whole call.
    """
    if level in supported or not supported:
        return level
    rank = CLAUDE_EFFORT_ORDER.index(level) if level in CLAUDE_EFFORT_ORDER else len(CLAUDE_EFFORT_ORDER)
    below = [lvl for lvl in CLAUDE_EFFORT_ORDER[:rank] if lvl in supported]
    clamped = below[-1] if below else supported[0]
    logger.info("%s does not take effort %r; sending %r", model, level, clamped)
    return clamped


def _schema_body(json_schema: dict[str, Any]) -> dict[str, Any]:
    """The bare JSON schema out of either shape callers pass: OpenAI's ``{"name", "strict", "schema"}`` wrapper
    (what ``OpenAICompatibleProvider.generate`` takes) or the schema itself."""
    inner = json_schema.get("schema")
    return inner if isinstance(inner, dict) and ("name" in json_schema or "strict" in json_schema) else json_schema


def message_fields(
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    system: str | None,
    temperature: float | None,
    thinking: bool | str | int | None,
    images: list[str] | None,
    json_schema: dict[str, Any] | None,
    cache_ttl: str,
) -> dict[str, Any]:
    """The fields of one Messages request, in the form of the API. ``cache_ttl`` says how long it is to keep the system prompt."""
    # A plain string where there are no images, so that the body of a text-only request stays what it has always been.
    fields: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": build_anthropic_content(prompt, images)}]}
    fields.update(anthropic_thinking_request(thinking, max_tokens, model=model))
    thinks = fields.get("thinking", {}).get("type") in ("adaptive", "enabled")
    accepted = anthropic_temperature(temperature, model=model, thinks=thinks)
    if accepted is not None:
        fields["temperature"] = accepted
    if json_schema is not None:
        if claude_model_spec(model, provider_label="Anthropic").supports_structured_output:
            fields["output_config"] = {**fields.get("output_config", {}), "format": {"type": "json_schema", "schema": _schema_body(json_schema)}}
        elif log_throttle(f"llm.anthropic.no_schema:{model}", ONCE):
            logger.warning("%s does not support structured outputs; json_schema is not sent (shape NOT enforced)", model)
    if system:
        lifetime = {"ttl": "1h"} if cache_ttl == "1h" else {}
        fields["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral", **lifetime}}]
    return fields


def version_headers(*requests: dict[str, Any]) -> dict[str, str] | None:
    """The header with the version of the API that takes the fields of all ``requests``; None where the one that the SDK asks for does."""
    return {"anthropic-version": _VERSION_WITH_TEMPERATURE} if any("temperature" in fields for fields in requests) else None


def sdk_arguments(fields: dict[str, Any]) -> dict[str, Any]:
    """``fields`` as arguments of ``messages.create`` for every release of the SDK: what is not a parameter in all of them goes through ``extra_body``."""
    others = {name: value for name, value in fields.items() if name not in _SDK_PARAMETERS}
    return {**{name: fields[name] for name in _SDK_PARAMETERS if name in fields}, "extra_body": others, "extra_headers": version_headers(fields)}
