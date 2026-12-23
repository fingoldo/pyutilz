"""What OpenAI documents for each of its models: prices, limits, and how much a model can be asked to reason.

One row for a model. The provider used to spread the same facts over seven tables, and a model that was added to one of them was easily missing in another.
The rows of models that OpenAI has switched off stay, so that the records of older sessions can still be priced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from pyutilz.llm._model_names import known_model, nearest_model
from pyutilz.llm._pricing import CACHE_WRITE_5M_MULT, LongContextTier


@dataclass(frozen=True)
class OpenAIModelSpec:
    """What OpenAI documents for one model. Prices are in USD per 1M tokens."""

    input_per_1m: float
    output_per_1m: float
    #: The full input price where the page lists no discount (the -pro models): a cached token is never priced below what it is billed at.
    cached_per_1m: float
    context_window: int = 400_000
    max_output: int = 128_000
    #: The ``reasoning_effort`` values that chat/completions takes for the model, in rising order. Empty: it does not reason.
    efforts: tuple[str, ...] = ()
    #: "For GPT-5.6 and later, cache writes cost 1.25x the standard, uncached input-token rate."
    bills_cache_writes: bool = False
    #: Dearer rates for every token of a request with a long prompt. None: the page lists no such rates for the model.
    long_prompt: LongContextTier | None = None
    #: "Chat Completions supports function calling only with ``reasoning_effort`` set to ``none``."
    tools_without_reasoning: bool = False
    #: The day on which OpenAI switches the model off, or did. None: no such day is announced.
    shutdown: date | None = None

    @property
    def cache_write_per_1m(self) -> float | None:
        """The price of writing a prompt to the cache; None where a write costs what any other input costs."""
        return self.input_per_1m * CACHE_WRITE_5M_MULT if self.bills_cache_writes else None


_LOW_TO_HIGH = ("low", "medium", "high")
_LOW_TO_MAX = ("low", "medium", "high", "xhigh", "max")
_MINIMAL_TO_HIGH = ("minimal", "low", "medium", "high")
_NONE_TO_XHIGH = ("none", "low", "medium", "high", "xhigh")
_NONE_TO_MAX = ("none", "low", "medium", "high", "xhigh", "max")
_MEDIUM_TO_XHIGH = ("medium", "high", "xhigh")

#: "Above 272,000 input tokens, Long rates apply to all input and output tokens in that request": twice the input prices and 1.5 times the output price.
_LONG_PROMPT = LongContextTier(272_000, 2.0, 1.5, 2.0, 2.0)
#: The flagships from GPT-5.4 on read more than a million tokens, at the long rates from the threshold on.
_MILLION: dict[str, Any] = {"context_window": 1_050_000, "long_prompt": _LONG_PROMPT}
_SINCE_5_6: dict[str, Any] = {**_MILLION, "bills_cache_writes": True}
_O_SERIES: dict[str, Any] = {"context_window": 200_000, "max_output": 100_000, "efforts": _LOW_TO_HIGH}
_GPT_4_1: dict[str, Any] = {"context_window": 1_047_576, "max_output": 32_768}
_GPT_4O: dict[str, Any] = {"context_window": 128_000, "max_output": 16_384}

# OpenAI switches its models off in groups.
_JULY_2026 = date(2026, 7, 23)
_OCTOBER_2026 = date(2026, 10, 23)
_DECEMBER_2026 = date(2026, 12, 11)
_JANUARY_2027 = date(2027, 1, 14)
_FEBRUARY_2027 = date(2027, 2, 1)
_APRIL_2027 = date(2027, 4, 1)

# Prices per 1M tokens on the standard tier and the global endpoint: input, output, cached input. Verified 2026-12-23 against
#   https://developers.openai.com/api/docs/pricing           (prices, cached input, cache writes, long prompts)
#   https://developers.openai.com/api/docs/models/<model>    (context window, output limit, efforts, endpoints, tools)
#   https://developers.openai.com/api/docs/deprecations      (what is switched off, and when)
OPENAI_MODELS: dict[str, OpenAIModelSpec] = {
    # The API takes ``max`` for 6.3 Astra too, but only on the Responses endpoint: chat/completions answers it with a 400.
    "gpt-6.3-astra": OpenAIModelSpec(8.00, 40.00, 0.40, efforts=("low", "medium", "high", "xhigh"), **_SINCE_5_6),
    "gpt-6.2-astra": OpenAIModelSpec(8.00, 40.00, 0.40, efforts=_LOW_TO_MAX, **_SINCE_5_6),
    "gpt-6.2-sol": OpenAIModelSpec(2.00, 10.00, 0.10, efforts=_LOW_TO_MAX, **_SINCE_5_6),
    "gpt-6.1-sol": OpenAIModelSpec(2.00, 10.00, 0.10, efforts=_LOW_TO_MAX, **_SINCE_5_6),
    "gpt-6.1-terra": OpenAIModelSpec(1.00, 5.00, 0.05, efforts=_NONE_TO_MAX, **_SINCE_5_6),
    "gpt-6-astra": OpenAIModelSpec(10.00, 50.00, 1.00, efforts=_LOW_TO_MAX, **_SINCE_5_6),
    "gpt-6-sol": OpenAIModelSpec(2.00, 10.00, 0.20, efforts=_NONE_TO_MAX, tools_without_reasoning=True, **_SINCE_5_6),
    "gpt-6-luna": OpenAIModelSpec(0.10, 0.50, 0.01, efforts=_NONE_TO_MAX, tools_without_reasoning=True, **_SINCE_5_6),
    # ``gpt-5.6`` is another name of 5.6 Sol.
    "gpt-5.6": OpenAIModelSpec(5.00, 30.00, 0.50, efforts=_NONE_TO_MAX, **_SINCE_5_6),
    "gpt-5.6-sol": OpenAIModelSpec(5.00, 30.00, 0.50, efforts=_NONE_TO_MAX, **_SINCE_5_6),
    "gpt-5.6-terra": OpenAIModelSpec(2.00, 12.00, 0.20, efforts=_NONE_TO_MAX, **_SINCE_5_6),
    "gpt-5.6-luna": OpenAIModelSpec(0.20, 1.20, 0.02, efforts=_NONE_TO_MAX, **_SINCE_5_6),
    "gpt-5.5": OpenAIModelSpec(5.00, 30.00, 0.50, efforts=_NONE_TO_XHIGH, **_MILLION),
    "gpt-5.5-pro": OpenAIModelSpec(30.00, 180.00, 30.00, efforts=_MEDIUM_TO_XHIGH, **_MILLION),
    "gpt-5.4": OpenAIModelSpec(2.50, 15.00, 0.25, efforts=_NONE_TO_XHIGH, **_MILLION),
    "gpt-5.4-pro": OpenAIModelSpec(30.00, 180.00, 30.00, efforts=_MEDIUM_TO_XHIGH, **_MILLION),
    "gpt-5.4-mini": OpenAIModelSpec(0.75, 4.50, 0.075, efforts=_NONE_TO_XHIGH),
    "gpt-5.4-nano": OpenAIModelSpec(0.20, 1.25, 0.02, efforts=_NONE_TO_XHIGH, shutdown=_APRIL_2027),
    "gpt-5.3-codex": OpenAIModelSpec(1.75, 14.00, 0.175, efforts=("low", "medium", "high", "xhigh"), shutdown=_APRIL_2027),
    "gpt-5.2": OpenAIModelSpec(1.75, 14.00, 0.175, efforts=_NONE_TO_XHIGH),
    "gpt-5.2-pro": OpenAIModelSpec(21.00, 168.00, 21.00, efforts=_MEDIUM_TO_XHIGH),
    "gpt-5.1": OpenAIModelSpec(1.25, 10.00, 0.125, efforts=("none", "low", "medium", "high"), shutdown=_APRIL_2027),
    # The model behind ChatGPT, whichever it is at the moment.
    "chat-latest": OpenAIModelSpec(5.00, 30.00, 0.50),
    # Answers with what it finds in the web; each search is billed besides the tokens.
    "gpt-5-search-api": OpenAIModelSpec(1.25, 10.00, 0.125, efforts=_LOW_TO_HIGH),
    "gpt-4.1": OpenAIModelSpec(2.00, 8.00, 0.50, shutdown=_JANUARY_2027, **_GPT_4_1),
    "gpt-4.1-mini": OpenAIModelSpec(0.40, 1.60, 0.10, shutdown=_JANUARY_2027, **_GPT_4_1),
    "gpt-4o": OpenAIModelSpec(2.50, 10.00, 1.25, shutdown=_JANUARY_2027, **_GPT_4O),
    "gpt-4o-mini": OpenAIModelSpec(0.15, 0.60, 0.075, shutdown=_JANUARY_2027, **_GPT_4O),
    # For organisations with special access. Their pages do not list the efforts: these three are taken by every model with a choice of them.
    "gpt-6.2-cyber": OpenAIModelSpec(40.00, 200.00, 2.00, efforts=_LOW_TO_HIGH, **_SINCE_5_6),
    "gpt-6-cyber": OpenAIModelSpec(20.00, 100.00, 2.00, efforts=_LOW_TO_HIGH, **_SINCE_5_6),
    "gpt-6-rosalind": OpenAIModelSpec(10.00, 50.00, 1.00, efforts=_LOW_TO_HIGH, **_SINCE_5_6),
    "gpt-5.6-cyber": OpenAIModelSpec(12.50, 75.00, 1.25, efforts=_LOW_TO_HIGH, bills_cache_writes=True),
    "gpt-5.5-cyber-preview": OpenAIModelSpec(12.50, 75.00, 1.25, efforts=_LOW_TO_HIGH, shutdown=_FEBRUARY_2027),
    "gpt-rosalind-research": OpenAIModelSpec(5.00, 25.00, 0.50, efforts=_LOW_TO_HIGH),
    "gpt-rosalind-discovery": OpenAIModelSpec(5.00, 25.00, 0.50, efforts=_LOW_TO_HIGH),
    # Switched off.
    "gpt-5": OpenAIModelSpec(1.25, 10.00, 0.125, efforts=_MINIMAL_TO_HIGH, shutdown=_DECEMBER_2026),
    "gpt-5-mini": OpenAIModelSpec(0.25, 2.00, 0.025, efforts=_MINIMAL_TO_HIGH, shutdown=_DECEMBER_2026),
    "gpt-5-nano": OpenAIModelSpec(0.05, 0.40, 0.005, efforts=_MINIMAL_TO_HIGH, shutdown=_DECEMBER_2026),
    "gpt-5-pro": OpenAIModelSpec(15.00, 120.00, 15.00, max_output=272_000, efforts=("high",), shutdown=_DECEMBER_2026),
    "gpt-5-chat": OpenAIModelSpec(1.25, 10.00, 0.125, shutdown=_JULY_2026, **_GPT_4O),
    "gpt-5.1-codex": OpenAIModelSpec(1.25, 10.00, 0.125, efforts=_LOW_TO_HIGH, shutdown=_JULY_2026),
    "gpt-5-codex": OpenAIModelSpec(1.25, 10.00, 0.125, efforts=_LOW_TO_HIGH, shutdown=_JULY_2026),
    "gpt-4.1-nano": OpenAIModelSpec(0.10, 0.40, 0.025, shutdown=_OCTOBER_2026, **_GPT_4_1),
    # The first snapshot had prices and an output limit of its own; the later ones are gpt-4o itself.
    "gpt-4o-2024-05-13": OpenAIModelSpec(5.00, 15.00, 5.00, context_window=128_000, max_output=4_096, shutdown=_OCTOBER_2026),
    "o1": OpenAIModelSpec(15.00, 60.00, 7.50, shutdown=_OCTOBER_2026, **_O_SERIES),
    "o1-pro": OpenAIModelSpec(150.00, 600.00, 150.00, shutdown=_OCTOBER_2026, **_O_SERIES),
    "o3": OpenAIModelSpec(2.00, 8.00, 0.50, shutdown=_DECEMBER_2026, **_O_SERIES),
    "o3-pro": OpenAIModelSpec(20.00, 80.00, 20.00, shutdown=_DECEMBER_2026, **_O_SERIES),
    "o3-mini": OpenAIModelSpec(1.10, 4.40, 0.55, shutdown=_OCTOBER_2026, **_O_SERIES),
    "o4-mini": OpenAIModelSpec(1.10, 4.40, 0.275, shutdown=_OCTOBER_2026, **_O_SERIES),
}

#: What a model is priced as that has no relative in the table. Always with a warning.
UNKNOWN_OPENAI_MODEL = "gpt-6.1-terra"

# Endings that name the same model at the same price: a snapshot date, ``-latest``, and the configurations for law and for health care.
_SAME_MODEL = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|latest|law|healthcare)$")
#: ``gpt-6.1-sol``: version 6.1, size ``sol``. A flagship such as ``gpt-5.5`` has no size.
_VERSION_AND_SIZE = re.compile(r"gpt-(\d+)(?:\.(\d+))?(?:-([a-z]+))?(?![^-])")
#: The families that reason: the o-series, and GPT from 5 on.
_REASONING_FAMILY = re.compile(r"o\d|gpt-(?:[5-9]|\d\d)")


def known_openai_model(model: str) -> str | None:
    """The key in the table of the model that ``model`` names, as it is or with a snapshot date behind it; None for a model that the table lacks.

    ``gpt-5.5-2026-04-23`` is gpt-5.5 and is priced without a word, while ``gpt-5.5-x`` only begins like it.
    """
    return known_model(model, OPENAI_MODELS, _SAME_MODEL)


def nearest_openai_model(model: str) -> str | None:
    """The key in the table of the model that one outside it probably resembles most, or None when nothing in the table is like it (:func:`nearest_model`)."""
    return nearest_model(model, OPENAI_MODELS, _VERSION_AND_SIZE)


def openai_model_spec(model: str) -> OpenAIModelSpec | None:
    """The row of ``model``, or that of the nearest model; None when nothing in the table is like it."""
    known = known_openai_model(model)
    name = nearest_openai_model(model) if known is None else known
    return None if name is None else OPENAI_MODELS[name]


def openai_efforts(model: str) -> tuple[str, ...]:
    """The ``reasoning_effort`` values that ``model`` takes, in rising order. Empty: it does not reason."""
    spec = openai_model_spec(model)
    if spec is not None:
        return spec.efforts
    return _LOW_TO_HIGH if _REASONING_FAMILY.match(model) else ()


def is_reasoning_model(model: str) -> bool:
    """Does ``model`` reason before it answers (the o-series and GPT from 5 on, except the chat models)?"""
    return bool(openai_efforts(model))
