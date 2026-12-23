"""What Google documents for each model of the Gemini API: prices, the changes of price that it has announced, limits, and how thinking is steered.

One row for a model. A name that Google no longer serves itself but answers with another model has the prices of that other one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

from pyutilz.llm._model_names import known_model, nearest_model
from pyutilz.llm._pricing import CACHE_WRITE_5M_MULT, LongContextTier, Pricing


@dataclass(frozen=True)
class GeminiModelSpec:
    """What Google documents for one model. Prices are in USD per 1M tokens."""

    input_per_1m: float
    #: Thinking is billed as output.
    output_per_1m: float
    #: Tokens that were read from a cache. The storage of an explicit cache is billed by the hour besides, which no estimate here includes.
    cached_per_1m: float
    #: The ``thinking_level`` values that the model takes, in rising order. These models always think, so "off" becomes the first one. Empty: it takes a budget.
    levels: tuple[str, ...] = ()
    #: The least and the most ``thinking_budget`` of a model without levels.
    budget: tuple[int, int] = (1, 24_576)
    #: Whether a budget of 0 stops the thinking. The Pro models refuse it.
    takes_budget_0: bool = True
    #: What one answer can have at most, thinking included. None: not documented.
    max_output: int | None = 65_536
    context_window: int = 1_048_576
    #: Dearer rates for every token of a request with a long prompt.
    long_prompt: LongContextTier | None = None
    #: The first day of a price that Google has announced, and how many times the prices above it is.
    price_change: tuple[date, float] | None = None
    #: Whether writing a prompt to the cache is billed from ``PAID_CACHE_WRITES_SINCE`` on.
    bills_cache_writes: bool = False
    #: The day on which Google switches the model off. None: no such day is announced.
    shutdown: date | None = None

    @property
    def listed(self) -> Pricing:
        """The prices in the table."""
        return Pricing(self.input_per_1m, self.output_per_1m, self.cached_per_1m, long_context=self.long_prompt)

    def pricing(self, day: date) -> Pricing:
        """What the model costs on ``day``: the prices in the table, or the announced ones once they apply."""
        factor = 1.0 if self.price_change is None or day < self.price_change[0] else self.price_change[1]
        write = self.input_per_1m * factor * CACHE_WRITE_5M_MULT if self.bills_cache_writes and day >= PAID_CACHE_WRITES_SINCE else None
        return Pricing(self.input_per_1m * factor, self.output_per_1m * factor, self.cached_per_1m * factor, write, self.long_prompt)

    def tokens_written(self, prompt_tokens: int, cached: int, day: date) -> int:
        """How many tokens of a prompt are billed as written to the cache on ``day``.

        The API does not report them. It caches by itself whatever a prompt that is long enough does not have in the cache yet, so all of these count.
        """
        if not self.bills_cache_writes or day < PAID_CACHE_WRITES_SINCE or prompt_tokens < _LEAST_CACHED_PROMPT:
            return 0
        return max(0, prompt_tokens - cached)


#: "Starting January 12, 2027, cache writes on all Gemini 4 models cost 1.25x your service tier's base input rate."
PAID_CACHE_WRITES_SINCE = date(2027, 1, 12)
#: "Gemini 4 requires at least 4,096 input tokens before implicit caching activates."
_LEAST_CACHED_PROMPT = 4_096

_LOW_TO_HIGH = ("low", "medium", "high")
_LOW_TO_XHIGH = ("low", "medium", "high", "xhigh")
_MINIMAL_TO_HIGH = ("minimal", "low", "medium", "high")
_MINIMAL_TO_XHIGH = ("minimal", "low", "medium", "high", "xhigh")
#: "$0.75 through December 31, 2026. $1.50 starting January 1, 2027.", and the same for output and for cached input.
_TWICE_FROM_2027 = (date(2027, 1, 1), 2.0)

# The models that also answer for others. A request that is not streamed gets at most 32,768 tokens from Carbon.
_CARBON = GeminiModelSpec(4.00, 20.00, 0.20, levels=_LOW_TO_HIGH, max_output=32_768, bills_cache_writes=True)
_FLASH_3_8 = GeminiModelSpec(0.75, 3.75, 0.075, levels=_LOW_TO_HIGH, price_change=_TWICE_FROM_2027)
_FLASH_3_6 = GeminiModelSpec(0.75, 3.75, 0.075, levels=_MINIMAL_TO_HIGH, price_change=_TWICE_FROM_2027)
_FLASH_LITE_3_5 = GeminiModelSpec(0.30, 2.50, 0.03, levels=_MINIMAL_TO_HIGH)
# "Our lightweight, state-of the art, open model": served on the free tier only. It thinks ("high") or it does not ("minimal").
_GEMMA_4 = GeminiModelSpec(0.0, 0.0, 0.0, levels=("minimal", "high"), max_output=None, context_window=262_144)

# Prices per 1M tokens on the standard paid tier: input, output, cached input. Verified 2026-12-23 against
#   https://aistudio.google.com/docs/pricing                 (prices, long prompts, announced changes)
#   https://aistudio.google.com/docs/thinking                (levels)
#   https://aistudio.google.com/docs/deprecations            (names that are answered by another model "at" the rates of that model)
#   https://aistudio.google.com/docs/caching                 (paid cache writes)
#   https://aistudio.google.com/docs/long-decode             (output limits)
#   https://gemma.ai/deployment/gemini-api/                  (Gemma)
GEMINI_MODELS: dict[str, GeminiModelSpec] = {
    "gemini-4-carbon": _CARBON,
    "gemini-4-neon": GeminiModelSpec(3.00, 15.00, 0.15, levels=_LOW_TO_XHIGH, bills_cache_writes=True),
    "gemini-helium": GeminiModelSpec(1.50, 7.50, 0.075, levels=_MINIMAL_TO_XHIGH, bills_cache_writes=True),
    "gemini-4-hydrogen": GeminiModelSpec(1.50, 7.50, 0.075, levels=_LOW_TO_XHIGH, bills_cache_writes=True),
    "gemini-3.8-flash": _FLASH_3_8,
    "gemini-3.6-flash": _FLASH_3_6,
    "gemini-3.5-flash-lite": _FLASH_LITE_3_5,
    "gemini-3.1-flash-lite": GeminiModelSpec(0.25, 1.50, 0.025, levels=_MINIMAL_TO_HIGH, shutdown=date(2027, 5, 7)),
    # Above 200,000 prompt tokens $4 / $18 / $0.40 for the whole request.
    "gemini-3.1-pro-preview": GeminiModelSpec(2.00, 12.00, 0.20, levels=_LOW_TO_HIGH, long_prompt=LongContextTier(200_000, 2.0, 1.5, 2.0, 2.0)),
    "gemini-3-flash-preview": GeminiModelSpec(0.50, 3.00, 0.05, levels=_MINIMAL_TO_HIGH),
    # For projects that have used a 2.5 model before.
    "gemini-2.5-flash-lite": GeminiModelSpec(0.10, 0.40, 0.01, budget=(512, 24_576)),
    "gemma-4-31b-it": _GEMMA_4,
    "gemma-4-26b-a4b-it": _GEMMA_4,
    # Answered by Carbon since 2026-12-15, for projects that have used it before.
    "gemini-4-argon": _CARBON,
    # Answered by 3.8 Flash. A request to 2.5 Pro, which is routed since 2026-12-01, keeps the budget that this name was made for.
    "gemini-3.7-flash": _FLASH_3_8,
    "gemini-2.5-pro": replace(_FLASH_3_8, levels=(), budget=(128, 32_768), takes_budget_0=False),
    # Answered by 3.6 Flash.
    "gemini-3.5-flash": _FLASH_3_6,
    # Answered by 3.5 Flash-Lite since 2026-12-01.
    "gemini-2.5-flash": replace(_FLASH_LITE_3_5, levels=()),
}

#: What a model is taken for that has no relative in the table. Always with a warning.
UNKNOWN_GEMINI_MODEL = "gemini-4-hydrogen"

# Endings that name the same model at the same price: ``-preview``, a snapshot such as ``-002``, ``-05-20`` or ``-09-2025``, and the variant for custom tools.
_SAME_MODEL = re.compile(r"-(?:preview|exp|latest|customtools|\d{3}|\d{2}-\d{2}|\d{2}-\d{4})$")
#: ``gemini-3.5-flash-lite``: version 3.5, size ``flash-lite``. ``gemini-flash-latest`` and ``gemini-helium`` have no version.
_VERSION_AND_SIZE = re.compile(r"gemini-(?:(\d+)(?:\.(\d+))?-)?(flash-lite|[a-z]+)(?![^-])")


def gemini_name(model: str) -> str:
    """``model`` in lower case, without the ``models/`` that the API puts in front."""
    return model.lower().rpartition("models/")[2]


def known_gemini_model(model: str) -> str | None:
    """The key in the table of the model that ``model`` names, as it is or with a version behind it; None for a model that the table lacks."""
    return known_model(gemini_name(model), GEMINI_MODELS, _SAME_MODEL)


def nearest_gemini_model(model: str) -> str | None:
    """The key in the table of the model that one outside it probably resembles most, or None when nothing in the table is like it (:func:`nearest_model`).

    ``gemini-flash-latest`` is an alias that Google moves from model to model: the newest one of its size is only the best guess before the first answer.
    """
    name = gemini_name(model)
    return "gemma-4-31b-it" if name.startswith("gemma-") else nearest_model(name, GEMINI_MODELS, _VERSION_AND_SIZE)


def gemini_row_name(model: str) -> str:
    """The key in the table that stands for ``model``: its own one, that of the nearest model, or ``UNKNOWN_GEMINI_MODEL``."""
    known = known_gemini_model(model)
    nearest = nearest_gemini_model(model) if known is None else known
    return UNKNOWN_GEMINI_MODEL if nearest is None else nearest


def gemini_model_spec(model: str) -> GeminiModelSpec:
    """The row that stands for ``model``, see :func:`gemini_row_name`."""
    return GEMINI_MODELS[gemini_row_name(model)]
