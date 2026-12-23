"""Per-model facts for Claude, shared by the Anthropic API provider and the Claude Code provider.

A module of its own, with no SDK import, because both providers need the same numbers and the Claude
Code provider must stay importable without the ``anthropic`` package. One table instead of the three
the API provider used to keep (pricing, output limit, and a context window hard-coded to 200K for every
model), which drifted apart: the pricing table named IDs that do not exist (``claude-haiku-3-20240307``
for the real ``claude-3-haiku-20240307``), so Haiku 3 was billed at Sonnet rates, and no current model
was listed at all.

Sources, fetched 2026-09-26:
    https://platform.claude.com/docs/en/about-claude/models/overview   (IDs, context, max output, thinking mode)
    https://platform.claude.com/docs/en/about-claude/pricing            (base, cache-read multipliers)
    https://platform.claude.com/docs/en/build-with-claude/effort        (which models take ``output_config.effort``)
    https://platform.claude.com/docs/en/build-with-claude/structured-outputs  (which take ``output_config.format``)
    https://platform.claude.com/docs/en/models/{opus-4-5,sonnet-4-5,sonnet-4-6,opus-5,fable-5}/overview
The retired Claude 3.x rows are the last published figures, kept so historical logs still price.

Re-checked 2026-10-03 against ``GET /v1/models`` (``max_input_tokens``, ``max_tokens``, ``capabilities.effort`` and
``capabilities.thinking.types`` per model) and the pricing page: Sonnet 5.5 was missing (priced as an unknown model at
the Opus fallback, twice its real rate), Sonnet 4.5's context is 1M, and the effort levels differ per model.

Read again 2026-12-23 for the 5.2 and 5.6 models, the cached reads of Sonnet 5.5, the long prompts of Haiku 5.5, and:
    https://platform.claude.com/docs/en/build-with-claude/thinking/turn-off   (what turns thinking off, and where nothing does)
    https://platform.claude.com/docs/en/api/migration-2026-10-21              (which models take a ``temperature``)
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, replace
from typing import Any

from pyutilz.llm._pricing import LongContextTier

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClaudeModelSpec:
    """What the API documents for one Claude model."""

    input_per_1m: float
    output_per_1m: float
    max_output: int
    context_window: int
    # Cache hits are 0.1x base input on most models, 0.05x on Opus and Sonnet from 5.5 on, and 0.025x on Fable and Mythos from 5.1 on.
    cache_read_multiplier: float = 0.10
    # Adaptive thinking (``thinking: {"type": "adaptive"}`` + ``output_config.effort``). Models from 4.7 on
    # reject the manual ``{"type": "enabled", "budget_tokens": N}`` form with a 400; 4.6 accepts it but it is
    # deprecated; 4.5 and earlier accept ONLY the manual form and 400 on ``adaptive``.
    adaptive_thinking: bool = True
    supports_effort: bool = True
    supports_structured_output: bool = True
    # The ``output_config.effort`` levels the model accepts, as ``GET /v1/models`` reports them under
    # ``capabilities.effort`` (read live 2026-10-03): 4.6 has no ``xhigh``, Opus 4.5 neither ``xhigh`` nor ``max``.
    effort_levels: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
    # The ``thinking.type`` that turns thinking off. Empty where a request without the field does not think. None where the model always thinks:
    # it answers every such value with a 400.
    thinking_off: str | None = None
    # From 4.7 on the API takes no ``temperature`` but its default, 1.
    takes_temperature: bool = False
    # Dearer rates for every token of a request whose prompt is longer than the threshold.
    long_prompt: LongContextTier | None = None


_1M = 1_000_000
_200K = 200_000

#: What the models up to 4.6 have in common: they think only when asked to, and take a temperature.
_UP_TO_4_6: dict[str, Any] = {"thinking_off": "", "takes_temperature": True}
#: Up to 4.5 thinking takes a budget, and up to 4.1 there are no structured outputs either.
_UP_TO_4_5: dict[str, Any] = {**_UP_TO_4_6, "adaptive_thinking": False}
_UP_TO_4_1: dict[str, Any] = {**_UP_TO_4_5, "supports_effort": False, "supports_structured_output": False}

# Keys are the dateless API IDs (from 4.6 on the dateless ID IS the pinned snapshot) or, for older models,
# the alias a dated snapshot extends: ``claude-opus-4-5`` matches ``claude-opus-4-5-20251101``.
# Verified 2026-12-23 against https://platform.claude.com/docs/en/about-claude/pricing and the other pages named at the top of this module.
CLAUDE_MODELS: dict[str, ClaudeModelSpec] = {
    "claude-fable-5-2": ClaudeModelSpec(8.0, 40.0, 128_000, _1M, cache_read_multiplier=0.025),
    "claude-mythos-5-2": ClaudeModelSpec(8.0, 40.0, 128_000, _1M, cache_read_multiplier=0.025),
    "claude-fable-5-1": ClaudeModelSpec(10.0, 50.0, 128_000, _1M, cache_read_multiplier=0.025),
    "claude-mythos-5-1": ClaudeModelSpec(10.0, 50.0, 128_000, _1M, cache_read_multiplier=0.025),
    "claude-fable-5": ClaudeModelSpec(10.0, 50.0, 128_000, _1M),
    "claude-mythos-5": ClaudeModelSpec(10.0, 50.0, 128_000, _1M),
    "claude-opus-5-6": ClaudeModelSpec(4.0, 20.0, 128_000, _1M, cache_read_multiplier=0.05),
    "claude-opus-5-5": ClaudeModelSpec(4.0, 20.0, 128_000, _1M, cache_read_multiplier=0.05),
    "claude-opus-5": ClaudeModelSpec(5.0, 25.0, 128_000, _1M, thinking_off="disabled"),
    "claude-opus-4-8": ClaudeModelSpec(5.0, 25.0, 128_000, _1M, thinking_off=""),
    "claude-opus-4-7": ClaudeModelSpec(5.0, 25.0, 128_000, _1M, thinking_off=""),
    "claude-opus-4-6": ClaudeModelSpec(5.0, 25.0, 128_000, _1M, effort_levels=("low", "medium", "high", "max"), **_UP_TO_4_6),
    "claude-sonnet-5-6": ClaudeModelSpec(2.0, 10.0, 128_000, _1M, cache_read_multiplier=0.05),
    "claude-sonnet-5-5": ClaudeModelSpec(2.0, 10.0, 128_000, _1M, cache_read_multiplier=0.05, thinking_off="between_tools"),
    "claude-sonnet-5": ClaudeModelSpec(2.0, 10.0, 128_000, _1M, thinking_off="disabled"),
    "claude-sonnet-4-6": ClaudeModelSpec(3.0, 15.0, 128_000, _1M, effort_levels=("low", "medium", "high", "max"), **_UP_TO_4_6),
    # $0.10 / $0.50 for a prompt of up to 100K tokens, $0.50 / $2.50 for a longer one, its cached part included.
    "claude-haiku-5-5": ClaudeModelSpec(0.10, 0.50, 128_000, _1M, thinking_off="disabled", long_prompt=LongContextTier(100_000, 5.0, 5.0, 5.0, 5.0)),
    # Extended-thinking-only generation. Opus 4.5 is the one of them that also takes ``effort``.
    "claude-opus-4-5": ClaudeModelSpec(5.0, 25.0, 64_000, _200K, effort_levels=("low", "medium", "high"), **_UP_TO_4_5),
    # ``GET /v1/models`` reports ``max_input_tokens: 1000000`` for claude-sonnet-4-5-20250929 (2026-10-03).
    "claude-sonnet-4-5": ClaudeModelSpec(3.0, 15.0, 64_000, _1M, supports_effort=False, **_UP_TO_4_5),
    "claude-haiku-4-5": ClaudeModelSpec(1.0, 5.0, 64_000, _200K, supports_effort=False, **_UP_TO_4_5),
    # Retired on the first-party API (still served on Bedrock / Google Cloud).
    "claude-opus-4-1": ClaudeModelSpec(15.0, 75.0, 32_000, _200K, **_UP_TO_4_1),
    "claude-opus-4": ClaudeModelSpec(15.0, 75.0, 32_000, _200K, **_UP_TO_4_1),
    "claude-sonnet-4": ClaudeModelSpec(3.0, 15.0, 64_000, _200K, **_UP_TO_4_1),
    "claude-3-7-sonnet": ClaudeModelSpec(3.0, 15.0, 64_000, _200K, **_UP_TO_4_1),
    "claude-3-5-haiku": ClaudeModelSpec(0.80, 4.0, 8_192, _200K, **_UP_TO_4_1),
    "claude-3-haiku": ClaudeModelSpec(0.25, 1.25, 4_096, _200K, **_UP_TO_4_1),
    "claude-3-opus": ClaudeModelSpec(15.0, 75.0, 4_096, _200K, **_UP_TO_4_1),
}

# Used for an ID the table does not know, always with a warning. The current-generation shape: every model
# released after this table was written is adaptive, 1M-context and at least 64K-output, and the price is the
# current Opus tier, so an unknown model is neither silently capped at a legacy limit nor priced at zero.
UNKNOWN_CLAUDE_MODEL = ClaudeModelSpec(4.0, 20.0, 64_000, _1M)

# ``claude-haiku-5-5`` is listed above since Anthropic documents its price. A model the table lacks is priced from the OpenRouter catalogue (the live
# listing of the same model, :func:`_openrouter_claude_spec`); only when that lists no row either does the unknown-model default apply. The default's
# own max-output and context figures are ours and are NOT a cap sent to the model; the Claude Code provider never sends max_tokens. The CLI reported
# the Haiku 5.5 limits too (``modelUsage``, 2026-10-12, CLI 2.1.296): ``maxOutputTokens`` 128,000 and ``contextWindow`` 1,000,000.

# Claude Code's model aliases, as the CLI resolves them (``claude --model opus``). Verified 2026-09-26 against
# CLI 2.1.263 by reading ``modelUsage`` off a live ``--output-format json`` result: ``opus`` is Opus 5, not the
# newer Opus 5.5, so the alias cannot be derived from the API lineup and is pinned from the measurement.
CLAUDE_CODE_ALIASES: dict[str, str] = {
    "opus": "claude-opus-5",
    "sonnet": "claude-sonnet-5",
    "haiku": "claude-haiku-4-5",
    "fable": "claude-fable-5-1",
}

# A suffix that still names the SAME model: a snapshot date, ``-latest``, a Vertex ``@date`` or a Bedrock ``-v1:0``.
_SNAPSHOT_SUFFIX = re.compile(r"^(?:-\d{8}|-latest)?(?:-v\d+(?::\d+)?)?$")
#: On Bedrock the place where a model runs stands first: ``us.``, ``eu.``, ``apac.``, ``global.``, ``us-gov.``.
_PLATFORM_PREFIX = re.compile(r"^(?:[a-z][a-z-]*\.)?anthropic[./]")
#: With ``[1m]``, as in ``opus[1m]``, Claude Code is asked for the window of a million tokens. The models that have one have it in the table.
_WINDOW_SUFFIX = re.compile(r"\[[^\[\]]*\]$")

_warned_unknown: set[str] = set()


def resolve_claude_model(model: str) -> tuple[str, ClaudeModelSpec] | None:
    """The table key and spec for ``model``, or None when the table does not know it.

    Matches the key exactly or followed by a snapshot suffix only. Deliberately NOT a bare longest-prefix match:
    ``claude-opus-4`` is a prefix of ``claude-opus-4-9``, and pricing a future model from the legacy $15/$75 row
    without a word is the failure this table exists to stop.
    """
    name = _normalised_name(model)
    name = CLAUDE_CODE_ALIASES.get(name, name)
    spec = CLAUDE_MODELS.get(name)
    if spec is not None:
        return name, spec
    best: tuple[str, ClaudeModelSpec] | None = None
    for key, candidate in CLAUDE_MODELS.items():
        if name.startswith(key) and _SNAPSHOT_SUFFIX.match(name[len(key) :]) and (best is None or len(key) > len(best[0])):
            best = (key, candidate)
    return best


#: OpenRouter lookups already made, by the normalised model name; None is a name the catalogue does not list.
_OPENROUTER_LOOKUPS_MAX_SIZE = 256
_openrouter_specs: dict[str, tuple[str, ClaudeModelSpec] | None] = {}
# Guards the check-evict-insert sequence below: two threads racing at the size cap would otherwise evict the same key.
_openrouter_specs_lock = threading.Lock()


def _normalised_name(model: str) -> str:
    """The lower-case name the table and the OpenRouter listing are both matched by, without the prefix of a platform and the mark for a long window."""
    return _WINDOW_SUFFIX.sub("", _PLATFORM_PREFIX.sub("", (model or "").strip().lower())).replace("@", "-")


def _listing_spec(entry: dict) -> ClaudeModelSpec | None:
    """The spec of one OpenRouter listing entry: per-token prices scaled to per 1M, the ceiling and context it states; None without prices."""
    pricing = entry.get("pricing") or {}
    try:
        input_per_1m = float(pricing["prompt"]) * _1M
        output_per_1m = float(pricing["completion"]) * _1M
        cached = pricing.get("input_cache_read")
        cache_read = float(cached) * _1M / input_per_1m if cached is not None and input_per_1m else ClaudeModelSpec.cache_read_multiplier
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("_listing_spec: listing entry has unusable pricing, entry dropped: %s: %s", type(exc).__name__, exc)
        return None
    top = entry.get("top_provider") or {}
    stated_max = top.get("max_completion_tokens")
    max_output = int(stated_max if stated_max is not None else UNKNOWN_CLAUDE_MODEL.max_output)
    stated_context = entry.get("context_length")
    context = int(stated_context if stated_context is not None else UNKNOWN_CLAUDE_MODEL.context_window)
    return ClaudeModelSpec(input_per_1m, output_per_1m, max_output, context, cache_read_multiplier=cache_read)


def _openrouter_claude_spec(name: str) -> tuple[str, ClaudeModelSpec] | None:
    """The OpenRouter listing of Claude model ``name`` as ``(listing id, spec)``, or None.

    Matches only ``anthropic/<name>`` (dots read as dashes, so ``claude-haiku-5.5`` is ``claude-haiku-5-5``), with an optional
    snapshot suffix. Variants such as ``:batch`` and aliases such as ``~anthropic/claude-haiku-latest`` are NOT the model's own
    price and never match. Without a catalogue the answer holds for this call only: a fetch can fail, and on the event loop there is none.
    """
    try:
        # EAFP, not `in` + index: another thread may evict the key between the two steps.
        return _openrouter_specs[name]
    except KeyError:
        pass
    from pyutilz.llm.openrouter_provider._catalogue import _fetch_models_catalogue  # lazy: the catalogue module imports this package

    try:
        catalogue = _fetch_models_catalogue()
    except Exception as exc:  # a failed lookup falls back to the default row, it never breaks a call
        logger.debug("OpenRouter catalogue unavailable for %r: %s", name, exc)
        return None
    if not catalogue:
        return None
    found = None
    for listing_id, entry in catalogue.items():
        if not listing_id.startswith("anthropic/"):
            continue
        bare = listing_id[len("anthropic/") :].replace(".", "-")
        if bare != name and not (bare.startswith(name) and _SNAPSHOT_SUFFIX.match(bare[len(name) :])):
            continue
        spec = _listing_spec(entry)
        if spec is not None:
            found = (listing_id, spec)
            break
    with _openrouter_specs_lock:
        if len(_openrouter_specs) >= _OPENROUTER_LOOKUPS_MAX_SIZE and name not in _openrouter_specs:
            # bounded FIFO: evict the oldest name, which costs at most one re-lookup
            _openrouter_specs.pop(next(iter(_openrouter_specs)), None)
        _openrouter_specs[name] = found
    return found


def claude_model_listed_price(model: str) -> tuple[float, float] | None:
    """``(input, output)`` USD per 1M for ``model``: its table row, else OpenRouter's listing of it; None when neither lists it.

    Unlike :func:`claude_model_spec` there is no default, so a caller that prices a call can tell "not listed" from a price.
    """
    resolved = resolve_claude_model(model)
    if resolved is not None:
        return resolved[1].input_per_1m, resolved[1].output_per_1m
    listed = _openrouter_claude_spec(_normalised_name(model))
    return None if listed is None else (listed[1].input_per_1m, listed[1].output_per_1m)


def claude_model_spec(model: str, *, provider_label: str = "Claude") -> ClaudeModelSpec:
    """The spec for ``model``: the table's row, else OpenRouter's listing of it, else :data:`UNKNOWN_CLAUDE_MODEL` (warned once per ID)."""
    resolved = resolve_claude_model(model)
    if resolved is not None:
        return resolved[1]
    listed = _openrouter_claude_spec(_normalised_name(model))
    if listed is not None:
        if model not in _warned_unknown:
            _warned_unknown.add(model)
            logger.info(
                "%s model %r is not in the Claude model table; priced from the OpenRouter listing %r at $%.4g/$%.4g per 1M, %d max output.",
                provider_label, model, listed[0], listed[1].input_per_1m, listed[1].output_per_1m, listed[1].max_output,
            )  # fmt: skip
        return listed[1]
    if model not in _warned_unknown:
        _warned_unknown.add(model)
        logger.warning(
            "%s model %r is not in the Claude model table and OpenRouter does not list it; assuming $%s/$%s per 1M, %d max output, %d context. "
            "Add it to pyutilz.llm._claude_models.CLAUDE_MODELS to price and size it correctly.",
            provider_label,
            model,
            UNKNOWN_CLAUDE_MODEL.input_per_1m,
            UNKNOWN_CLAUDE_MODEL.output_per_1m,
            UNKNOWN_CLAUDE_MODEL.max_output,
            UNKNOWN_CLAUDE_MODEL.context_window,
        )
    return replace(UNKNOWN_CLAUDE_MODEL)
