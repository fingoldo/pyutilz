"""What xAI documents for each Grok model: prices, the context window, and how much a model can be asked to reason.

One row for a model. A name that xAI has retired and answers with another model has the row of that one. The table has no limit of the output, since the API
has none: "Defaults to 128,000 when unset; set a larger value to allow longer generations."
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

from pyutilz.llm._model_names import known_model
from pyutilz.llm._pricing import LongContextTier


@dataclass(frozen=True)
class XAIModelSpec:
    """What xAI documents for one model. Prices are in USD per 1M tokens, for a prompt that ``XAI_LONG_PROMPT`` does not apply to."""

    input_per_1m: float
    output_per_1m: float
    cached_per_1m: float
    context_window: int
    #: The ``reasoning_effort`` values that the model takes, in rising order. Empty: it takes none.
    efforts: tuple[str, ...] = ()
    #: Whether it reasons when a request says nothing about that. The names with "non-reasoning" in them do not, whatever their row says.
    reasons: bool = True
    #: The day on which xAI switched the model off. None: no such day is announced.
    shutdown: date | None = None


#: "Requests whose prompt reaches 200k tokens are billed at the higher rate for all tokens in the request": twice every price, on every model.
XAI_LONG_PROMPT = LongContextTier(200_000, 2.0, 2.0, 2.0, 2.0, inclusive=True)

_LOW_TO_XHIGH = ("low", "medium", "high", "xhigh")
# 4.5 takes ``xhigh`` and reads it as ``high``.
_GROK_4_5 = XAIModelSpec(2.00, 6.00, 0.30, 500_000, _LOW_TO_XHIGH)
_GROK_4_3 = XAIModelSpec(1.25, 2.50, 0.20, 1_000_000, ("none", *_LOW_TO_XHIGH))
_GROK_BUILD = XAIModelSpec(1.00, 2.00, 0.20, 256_000, reasons=False, shutdown=date(2026, 11, 19))

# Prices per 1M tokens: input, output, cached input. Verified 2026-12-23 against
#   https://docs.grok.com/developers/pricing                              (prices, long prompts)
#   https://docs.grok.com/developers/models/<model>                       (context window, efforts, other names of the model)
#   https://docs.grok.com/developers/migration/may-15-retirement          (names that are answered by another model at its price)
#   https://docs.grok.com/developers/release-notes                        (what is switched off)
XAI_MODELS: dict[str, XAIModelSpec] = {
    "grok-4.7": XAIModelSpec(2.00, 6.00, 0.50, 500_000, _LOW_TO_XHIGH),
    "grok-4.6": XAIModelSpec(2.00, 6.00, 0.50, 500_000, _LOW_TO_XHIGH),
    "grok-4.5": _GROK_4_5,
    "grok-build-latest": _GROK_4_5,
    "grok-4.3": _GROK_4_3,
    # Three releases at one price: reasoning, non-reasoning, and multi-agent. The last one takes an effort too, but for the number of its agents.
    "grok-4.20": XAIModelSpec(1.25, 2.50, 0.20, 1_000_000),
    # Answered by 4.3 since 2026-05-15, with reasoning at ``low``, or without it where the name says so, unless the request asks for another effort.
    "grok-4-1-fast": _GROK_4_3,
    "grok-4-fast": _GROK_4_3,
    "grok-4": _GROK_4_3,
    "grok-3": replace(_GROK_4_3, reasons=False),
    # ``grok-code-fast-1`` was answered by ``grok-build-0.1`` until this one was switched off too.
    "grok-build-0.1": _GROK_BUILD,
    "grok-code-fast-1": _GROK_BUILD,
    # No longer listed.
    "grok-3-mini": XAIModelSpec(0.30, 0.50, 0.07, 131_072, reasons=False),
}

#: What a model is taken for that has no relative in the table. Always with a warning.
UNKNOWN_XAI_MODEL = "grok-4.7"

# Endings that do not make it a model with another row: ``-latest``, a release such as ``-0309``, a date, and the variants of 4.20 and of the fast models.
_SAME_MODEL = re.compile(r"-(?:latest|beta|experimental|gv2|\d{4}|\d{8}|\d{4}-\d{2}-\d{2}|reasoning|non-reasoning|multi-agent)$")


def known_xai_model(model: str) -> str | None:
    """The key in the table of the model that ``model`` names, as it is or with a release behind it; None for a model that the table lacks."""
    return known_model(model, XAI_MODELS, _SAME_MODEL)


def xai_row_name(model: str) -> str:
    """The key in the table that stands for ``model``: its own one, that of the model whose id it continues, or ``UNKNOWN_XAI_MODEL``."""
    known = known_xai_model(model)
    if known is not None:
        return known
    return max((name for name in XAI_MODELS if model.startswith(f"{name}-")), key=len, default=UNKNOWN_XAI_MODEL)


def xai_model_spec(model: str) -> XAIModelSpec:
    """The row that stands for ``model``, see :func:`xai_row_name`."""
    return XAI_MODELS[xai_row_name(model)]
