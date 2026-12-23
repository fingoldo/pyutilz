"""The model tables of the providers: what a row says, which row answers for a name, and that no provider starts with a model that is gone.

The rows are pinned as they were read on the pages of the vendors on 2026-12-23. A price that changes there has to change in two places here, which is the
point: a number that slips in one of them fails.
"""

from __future__ import annotations

import inspect
import logging
from datetime import date, timedelta

import pytest

from pyutilz.llm import _gemini_models, _model_names, _openai_models, _xai_models
from pyutilz.llm._claude_models import CLAUDE_MODELS
from pyutilz.llm._gemini_models import GEMINI_MODELS, GeminiModelSpec, gemini_row_name, known_gemini_model, nearest_gemini_model
from pyutilz.llm._openai_models import OPENAI_MODELS, OpenAIModelSpec, known_openai_model, nearest_openai_model, openai_efforts
from pyutilz.llm._xai_models import XAI_LONG_PROMPT, XAI_MODELS, XAIModelSpec, known_xai_model, xai_row_name

# model: input, output, cached input, input written to the cache (USD per 1M tokens) | window, output limit, dearer long prompts | efforts | last day
_OPENAI = """
gpt-6.3-astra: 8 40 0.4 10 | 1050000 128000 long | low medium high xhigh | -
gpt-6.2-astra: 8 40 0.4 10 | 1050000 128000 long | low medium high xhigh max | -
gpt-6.2-sol: 2 10 0.1 2.5 | 1050000 128000 long | low medium high xhigh max | -
gpt-6.1-sol: 2 10 0.1 2.5 | 1050000 128000 long | low medium high xhigh max | -
gpt-6.1-terra: 1 5 0.05 1.25 | 1050000 128000 long | none low medium high xhigh max | -
gpt-6-astra: 10 50 1 12.5 | 1050000 128000 long | low medium high xhigh max | -
gpt-6-sol: 2 10 0.2 2.5 | 1050000 128000 long | none low medium high xhigh max | -
gpt-6-luna: 0.1 0.5 0.01 0.125 | 1050000 128000 long | none low medium high xhigh max | -
gpt-5.6: 5 30 0.5 6.25 | 1050000 128000 long | none low medium high xhigh max | -
gpt-5.6-sol: 5 30 0.5 6.25 | 1050000 128000 long | none low medium high xhigh max | -
gpt-5.6-terra: 2 12 0.2 2.5 | 1050000 128000 long | none low medium high xhigh max | -
gpt-5.6-luna: 0.2 1.2 0.02 0.25 | 1050000 128000 long | none low medium high xhigh max | -
gpt-5.5: 5 30 0.5 - | 1050000 128000 long | none low medium high xhigh | -
gpt-5.5-pro: 30 180 30 - | 1050000 128000 long | medium high xhigh | -
gpt-5.4: 2.5 15 0.25 - | 1050000 128000 long | none low medium high xhigh | -
gpt-5.4-pro: 30 180 30 - | 1050000 128000 long | medium high xhigh | -
gpt-5.4-mini: 0.75 4.5 0.075 - | 400000 128000 - | none low medium high xhigh | -
gpt-5.4-nano: 0.2 1.25 0.02 - | 400000 128000 - | none low medium high xhigh | 2027-04-01
gpt-5.3-codex: 1.75 14 0.175 - | 400000 128000 - | low medium high xhigh | 2027-04-01
gpt-5.2: 1.75 14 0.175 - | 400000 128000 - | none low medium high xhigh | -
gpt-5.2-pro: 21 168 21 - | 400000 128000 - | medium high xhigh | -
gpt-5.1: 1.25 10 0.125 - | 400000 128000 - | none low medium high | 2027-04-01
chat-latest: 5 30 0.5 - | 400000 128000 - | - | -
gpt-5-search-api: 1.25 10 0.125 - | 400000 128000 - | low medium high | -
gpt-4.1: 2 8 0.5 - | 1047576 32768 - | - | 2027-01-14
gpt-4.1-mini: 0.4 1.6 0.1 - | 1047576 32768 - | - | 2027-01-14
gpt-4o: 2.5 10 1.25 - | 128000 16384 - | - | 2027-01-14
gpt-4o-mini: 0.15 0.6 0.075 - | 128000 16384 - | - | 2027-01-14
gpt-6.2-cyber: 40 200 2 50 | 1050000 128000 long | low medium high | -
gpt-6-cyber: 20 100 2 25 | 1050000 128000 long | low medium high | -
gpt-6-rosalind: 10 50 1 12.5 | 1050000 128000 long | low medium high | -
gpt-5.6-cyber: 12.5 75 1.25 15.625 | 400000 128000 - | low medium high | -
gpt-5.5-cyber-preview: 12.5 75 1.25 - | 400000 128000 - | low medium high | 2027-02-01
gpt-rosalind-research: 5 25 0.5 - | 400000 128000 - | low medium high | -
gpt-rosalind-discovery: 5 25 0.5 - | 400000 128000 - | low medium high | -
gpt-5: 1.25 10 0.125 - | 400000 128000 - | minimal low medium high | 2026-12-11
gpt-5-mini: 0.25 2 0.025 - | 400000 128000 - | minimal low medium high | 2026-12-11
gpt-5-nano: 0.05 0.4 0.005 - | 400000 128000 - | minimal low medium high | 2026-12-11
gpt-5-pro: 15 120 15 - | 400000 272000 - | high | 2026-12-11
gpt-5-chat: 1.25 10 0.125 - | 128000 16384 - | - | 2026-07-23
gpt-5.1-codex: 1.25 10 0.125 - | 400000 128000 - | low medium high | 2026-07-23
gpt-5-codex: 1.25 10 0.125 - | 400000 128000 - | low medium high | 2026-07-23
gpt-4.1-nano: 0.1 0.4 0.025 - | 1047576 32768 - | - | 2026-10-23
gpt-4o-2024-05-13: 5 15 5 - | 128000 4096 - | - | 2026-10-23
o1: 15 60 7.5 - | 200000 100000 - | low medium high | 2026-10-23
o1-pro: 150 600 150 - | 200000 100000 - | low medium high | 2026-10-23
o3: 2 8 0.5 - | 200000 100000 - | low medium high | 2026-12-11
o3-pro: 20 80 20 - | 200000 100000 - | low medium high | 2026-12-11
o3-mini: 1.1 4.4 0.55 - | 200000 100000 - | low medium high | 2026-10-23
o4-mini: 1.1 4.4 0.275 - | 200000 100000 - | low medium high | 2026-10-23
"""

# model: input, output, cached input | window, output limit, dearer long prompts | levels, or the least and the most budget | announced prices | last day
_GEMINI = """
gemini-4-carbon: 4 20 0.2 | 1048576 32768 - | low medium high | paid cache writes | -
gemini-4-neon: 3 15 0.15 | 1048576 65536 - | low medium high xhigh | paid cache writes | -
gemini-helium: 1.5 7.5 0.075 | 1048576 65536 - | minimal low medium high xhigh | paid cache writes | -
gemini-4-hydrogen: 1.5 7.5 0.075 | 1048576 65536 - | low medium high xhigh | paid cache writes | -
gemini-3.8-flash: 0.75 3.75 0.075 | 1048576 65536 - | low medium high | 2 times from 2027-01-01 | -
gemini-3.6-flash: 0.75 3.75 0.075 | 1048576 65536 - | minimal low medium high | 2 times from 2027-01-01 | -
gemini-3.5-flash-lite: 0.3 2.5 0.03 | 1048576 65536 - | minimal low medium high | - | -
gemini-3.1-flash-lite: 0.25 1.5 0.025 | 1048576 65536 - | minimal low medium high | - | 2027-05-07
gemini-3.1-pro-preview: 2 12 0.2 | 1048576 65536 long | low medium high | - | -
gemini-3-flash-preview: 0.5 3 0.05 | 1048576 65536 - | minimal low medium high | - | -
gemini-2.5-flash-lite: 0.1 0.4 0.01 | 1048576 65536 - | 0 or 512 to 24576 | - | -
gemma-4-31b-it: 0 0 0 | 262144 - - | minimal high | - | -
gemma-4-26b-a4b-it: 0 0 0 | 262144 - - | minimal high | - | -
gemini-4-argon: 4 20 0.2 | 1048576 32768 - | low medium high | paid cache writes | -
gemini-3.7-flash: 0.75 3.75 0.075 | 1048576 65536 - | low medium high | 2 times from 2027-01-01 | -
gemini-2.5-pro: 0.75 3.75 0.075 | 1048576 65536 - | 128 to 32768 | 2 times from 2027-01-01 | -
gemini-3.5-flash: 0.75 3.75 0.075 | 1048576 65536 - | minimal low medium high | 2 times from 2027-01-01 | -
gemini-2.5-flash: 0.3 2.5 0.03 | 1048576 65536 - | 0 or 1 to 24576 | - | -
"""

# model: input, output, cached input | window | efforts, and whether it reasons unasked | last day
_XAI = """
grok-4.7: 2 6 0.5 | 500000 | low medium high xhigh, reasons | -
grok-4.6: 2 6 0.5 | 500000 | low medium high xhigh, reasons | -
grok-4.5: 2 6 0.3 | 500000 | low medium high xhigh, reasons | -
grok-build-latest: 2 6 0.3 | 500000 | low medium high xhigh, reasons | -
grok-4.3: 1.25 2.5 0.2 | 1000000 | none low medium high xhigh, reasons | -
grok-4.20: 1.25 2.5 0.2 | 1000000 | -, reasons | -
grok-4-1-fast: 1.25 2.5 0.2 | 1000000 | none low medium high xhigh, reasons | -
grok-4-fast: 1.25 2.5 0.2 | 1000000 | none low medium high xhigh, reasons | -
grok-4: 1.25 2.5 0.2 | 1000000 | none low medium high xhigh, reasons | -
grok-3: 1.25 2.5 0.2 | 1000000 | none low medium high xhigh | -
grok-build-0.1: 1 2 0.2 | 256000 | - | 2026-11-19
grok-code-fast-1: 1 2 0.2 | 256000 | - | 2026-11-19
grok-3-mini: 0.3 0.5 0.07 | 131072 | - | -
"""


def _numbers(*values: float | None) -> str:
    """Prices or limits in a row, a dash for one that is not known."""
    return " ".join("-" if value is None else f"{value:.10g}" for value in values)


def _openai_row(spec: OpenAIModelSpec) -> str:
    """One row of OpenAI's table as text."""
    prices = _numbers(spec.input_per_1m, spec.output_per_1m, spec.cached_per_1m, spec.cache_write_per_1m)
    limits = f"{_numbers(spec.context_window, spec.max_output)} {'-' if spec.long_prompt is None else 'long'}"
    return f"{prices} | {limits} | {' '.join(spec.efforts) or '-'} | {spec.shutdown or '-'}"


def _gemini_row(spec: GeminiModelSpec) -> str:
    """One row of Google's table as text."""
    limits = f"{_numbers(spec.context_window, spec.max_output)} {'-' if spec.long_prompt is None else 'long'}"
    budget = f"{'0 or ' if spec.takes_budget_0 else ''}{spec.budget[0]} to {spec.budget[1]}"
    change = "paid cache writes" if spec.bills_cache_writes else "-"
    if spec.price_change is not None:
        change = f"{spec.price_change[1]:g} times from {spec.price_change[0]}"
    prices = _numbers(spec.input_per_1m, spec.output_per_1m, spec.cached_per_1m)
    return f"{prices} | {limits} | {' '.join(spec.levels) or budget} | {change} | {spec.shutdown or '-'}"


def _xai_row(spec: XAIModelSpec) -> str:
    """One row of xAI's table as text."""
    prices = _numbers(spec.input_per_1m, spec.output_per_1m, spec.cached_per_1m)
    return f"{prices} | {spec.context_window} | {' '.join(spec.efforts) or '-'}{', reasons' if spec.reasons else ''} | {spec.shutdown or '-'}"


def _pinned(text: str) -> dict[str, str]:
    """The rows of a pinned table by model."""
    return dict(line.split(": ", 1) for line in text.strip().splitlines())


class TestTheRowsArePinned:
    """Every row says what the page of the vendor said on the day in the comment above the table."""

    def test_openai(self):
        assert {name: _openai_row(spec) for name, spec in OPENAI_MODELS.items()} == _pinned(_OPENAI)

    def test_gemini(self):
        assert {name: _gemini_row(spec) for name, spec in GEMINI_MODELS.items()} == _pinned(_GEMINI)

    def test_xai(self):
        assert {name: _xai_row(spec) for name, spec in XAI_MODELS.items()} == _pinned(_XAI)

    def test_the_dearer_rates_for_long_prompts(self):
        """Input, output, cached input, cache writes; and whether the threshold itself is long already."""
        openai = {spec.long_prompt for spec in OPENAI_MODELS.values() if spec.long_prompt is not None}
        gemini = {spec.long_prompt for spec in GEMINI_MODELS.values() if spec.long_prompt is not None}
        assert {tuple(tier) for tier in openai} == {(272_000, 2.0, 1.5, 2.0, 2.0, False)}
        assert {tuple(tier) for tier in gemini} == {(200_000, 2.0, 1.5, 2.0, 2.0, False)}
        assert tuple(XAI_LONG_PROMPT) == (200_000, 2.0, 2.0, 2.0, 2.0, True)

    def test_only_two_models_take_tools_only_while_they_do_not_reason(self):
        assert [name for name, spec in OPENAI_MODELS.items() if spec.tools_without_reasoning] == ["gpt-6-sol", "gpt-6-luna"]

    @pytest.mark.parametrize("table", [OPENAI_MODELS, GEMINI_MODELS, XAI_MODELS], ids=["openai", "gemini", "xai"])
    def test_the_levels_of_a_row_rise(self, table):
        from pyutilz.llm._thinking import EFFORT_ORDER

        for name, spec in table.items():
            levels = spec.levels if isinstance(spec, GeminiModelSpec) else spec.efforts
            places = [EFFORT_ORDER.index(level) for level in levels]
            assert places == sorted(set(places)), name


class TestWhichRowAnswersForAName:
    """A snapshot date does not make another model; anything else behind a known name does, and is only taken for the nearest one."""

    @pytest.mark.parametrize(
        "name, row",
        [
            ("gpt-6-luna", "gpt-6-luna"),
            ("gpt-5-2026-01-15", "gpt-5"),
            ("gpt-5-20260115", "gpt-5"),
            ("gpt-5-latest", "gpt-5"),
            ("gpt-5-chat-latest", "gpt-5-chat"),
            ("gpt-4o-2024-08-06", "gpt-4o"),
            ("gpt-4o-2024-05-13", "gpt-4o-2024-05-13"),
            ("gpt-6.2-sol-law-2026-11-02", "gpt-6.2-sol"),
            ("gpt-5-latestx", None),
            ("gpt-5-2026-01-15x", None),
            ("gpt-5-typo", None),
            ("gpt-5-mini-x", None),
            ("", None),
        ],
    )
    def test_known_openai_models(self, name, row):
        assert known_openai_model(name) == row

    @pytest.mark.parametrize(
        "name, row",
        [
            ("gpt-5.5-typo", "gpt-5.5"),
            ("gpt-6.1-sol-preview", "gpt-6.1-sol"),
            # Another size is another price: the longest name that it continues would be the flagship.
            ("gpt-5.5-mini", "gpt-5.4-mini"),
            ("gpt-7-luna", "gpt-6-luna"),
            ("gpt-7-astra", "gpt-6.3-astra"),
            ("gpt-7", "gpt-5.6"),
            ("o5", None),
            ("o3-deep-research", "o3"),
            ("zzz-unknown", None),
        ],
    )
    def test_the_nearest_openai_model(self, name, row):
        assert nearest_openai_model(name) == row

    @pytest.mark.parametrize("name, efforts", [("o5", ("low", "medium", "high")), ("gpt-9-unheard", ("low", "medium", "high")), ("davinci-002", ()), ("gpt-3.5-turbo", ())])
    def test_a_family_that_reasons_takes_the_three_common_efforts(self, name, efforts):
        assert openai_efforts(name) == efforts

    @pytest.mark.parametrize(
        "name, row",
        [
            ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
            ("models/gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
            ("Gemini-3.5-Flash-Lite", "gemini-3.5-flash-lite"),
            ("gemini-3.1-flash-lite-preview", "gemini-3.1-flash-lite"),
            ("gemini-2.5-pro-002", "gemini-2.5-pro"),
            ("gemini-2.5-flash-preview-05-20", "gemini-2.5-flash"),
            ("gemini-2.5-flash-lite-preview-09-2025", "gemini-2.5-flash-lite"),
            ("gemini-3.1-pro-preview-customtools", "gemini-3.1-pro-preview"),
            ("gemma-4-31b-it", "gemma-4-31b-it"),
            ("gemini-2.5-proish", None),
            ("gemini-flash-latest", None),
            ("gemini-2.0-flash", None),
        ],
    )
    def test_known_gemini_models(self, name, row):
        assert known_gemini_model(name) == row

    @pytest.mark.parametrize(
        "name, nearest, row",
        [
            ("gemini-flash-latest", "gemini-3.8-flash", "gemini-3.8-flash"),
            ("gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
            ("gemini-5-flash", "gemini-3.8-flash", "gemini-3.8-flash"),
            ("gemini-4-neon-002-tuned", "gemini-4-neon", "gemini-4-neon"),
            ("gemma-5-9b-it", "gemma-4-31b-it", "gemma-4-31b-it"),
            ("gemini-4-krypton", None, "gemini-4-hydrogen"),
            ("some-future-model", None, "gemini-4-hydrogen"),
        ],
    )
    def test_the_nearest_gemini_model(self, name, nearest, row):
        assert (nearest_gemini_model(name), gemini_row_name(name)) == (nearest, row)

    # The other names that xAI gives on the page of each model, and the dated releases.
    @pytest.mark.parametrize(
        "name, row",
        [
            ("grok-4.7-latest", "grok-4.7"),
            ("grok-4.6-latest", "grok-4.6"),
            ("grok-4.5-latest", "grok-4.5"),
            ("grok-build-latest", "grok-build-latest"),
            ("grok-4.3-latest", "grok-4.3"),
            ("grok-4.20-0309-reasoning", "grok-4.20"),
            ("grok-4.20-reasoning-latest", "grok-4.20"),
            ("grok-4.20-non-reasoning", "grok-4.20"),
            ("grok-4.20-multi-agent-0309", "grok-4.20"),
            ("grok-4.20-beta-0309-reasoning", "grok-4.20"),
            ("grok-4-1-fast-non-reasoning", "grok-4-1-fast"),
            ("grok-4-fast-reasoning-latest", "grok-4-fast"),
            ("grok-4-0709", "grok-4"),
            ("grok-4-latest", "grok-4"),
            ("grok-3", "grok-3"),
            ("grok-3-mini-beta", "grok-3-mini"),
            ("grok-code-fast", None),
            ("grok-5", None),
        ],
    )
    def test_known_xai_models(self, name, row):
        assert known_xai_model(name) == row

    @pytest.mark.parametrize(
        "name, row", [("grok-5", "grok-4.7"), ("grok-4.7-turbo", "grok-4.7"), ("grok-4-heavy", "grok-4"), ("grok-3-mini-fast", "grok-3-mini"), ("other", "grok-4.7")]
    )
    def test_the_row_for_an_unknown_grok(self, name, row):
        """The newest model stands for an unknown one. The cheapest one stood there, at a tenth of what a new flagship costs."""
        assert xai_row_name(name) == row

    @pytest.mark.parametrize(
        "unknown, table",
        [
            (_openai_models.UNKNOWN_OPENAI_MODEL, OPENAI_MODELS),
            (_gemini_models.UNKNOWN_GEMINI_MODEL, GEMINI_MODELS),
            (_xai_models.UNKNOWN_XAI_MODEL, XAI_MODELS),
        ],
        ids=["openai", "gemini", "xai"],
    )
    def test_an_unknown_model_counts_as_one_that_is_served(self, unknown, table):
        assert table[unknown].shutdown is None


def _default_model(provider: type) -> str:
    """The model that a provider uses when its caller names none."""
    default: str = inspect.signature(provider.__init__).parameters["model"].default
    return default


class TestTheDefaultModels:
    """The default model of a provider is one that its table knows and that the vendor goes on serving. Two of them had been gone for weeks."""

    def test_openai_gemini_and_xai(self):
        from pyutilz.llm.gemini_provider import GeminiProvider
        from pyutilz.llm.openai_provider import OpenAIProvider
        from pyutilz.llm.xai_provider import XAIProvider

        in_two_months = _model_names.today() + timedelta(days=60)
        for provider, table in ((OpenAIProvider, OPENAI_MODELS), (GeminiProvider, GEMINI_MODELS), (XAIProvider, XAI_MODELS)):
            model = _default_model(provider)
            assert model in table, f"{provider.__name__}: {model} has no row"
            last_day = table[model].shutdown
            assert last_day is None or last_day > in_two_months, f"{provider.__name__}: {model} is switched off on {last_day}"

    def test_anthropic_and_deepseek(self):
        from pyutilz.llm.anthropic_provider import AnthropicProvider
        from pyutilz.llm.deepseek_provider import _PRICING, DeepSeekProvider

        assert _default_model(AnthropicProvider) in CLAUDE_MODELS
        assert _default_model(DeepSeekProvider) in _PRICING

    def test_openrouter_names_a_model_of_openai(self):
        from pyutilz.llm.openrouter_provider import OpenRouterProvider

        vendor, _, model = _default_model(OpenRouterProvider).partition("/")
        assert vendor == "openai"
        assert OPENAI_MODELS[model].shutdown is None


class TestAShutdownIsAnnounced:
    """Whoever names a model that its vendor switches off reads so in the log, once, while there is still time."""

    DAY = date(2027, 1, 14)

    @pytest.mark.parametrize(
        "today, text",
        [
            (date(2026, 12, 23), "OpenAI switches 'gpt-4o' off on 2027-01-14. Name another model before that day."),
            (date(2027, 1, 14), "OpenAI switched 'gpt-4o' off on 2027-01-14. Name another model."),
            (date(2027, 6, 1), "OpenAI switched 'gpt-4o' off on 2027-01-14. Name another model."),
        ],
    )
    def test_once_before_and_after_the_day(self, monkeypatch, caplog, today, text):
        monkeypatch.setattr(_model_names, "today", lambda: today)
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm._model_names"):
            _model_names.announce_shutdown("OpenAI", "gpt-4o", self.DAY)
            _model_names.announce_shutdown("OpenAI", "gpt-4o", self.DAY)
        assert [record.getMessage() for record in caplog.records] == [text]

    def test_nothing_is_said_about_a_model_that_goes_on(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="pyutilz.llm._model_names"):
            _model_names.announce_shutdown("OpenAI", "gpt-6-luna", None)
        assert caplog.records == []

    @pytest.mark.parametrize(
        "model, named",
        [
            ("OpenAI gpt-4o-2024-08-06", "2027-01-14"),
            ("OpenAI gpt-6-luna", None),
            ("OpenAI gpt-4o-audio-preview", None),
            ("Gemini gemini-3.1-flash-lite-preview", "2027-05-07"),
            ("Gemini gemini-3.5-flash-lite", None),
            ("xAI grok-code-fast-1", "2026-11-19"),
            ("xAI grok-4.3", None),
        ],
    )
    def test_the_providers_do_so_when_they_are_made(self, monkeypatch, caplog, model, named):
        """A snapshot goes with its model. About a name that only resembles one in the table nothing is known."""
        from pyutilz.llm.openai_provider import OpenAIProvider
        from pyutilz.llm.xai_provider import XAIProvider

        vendor, _, name = model.partition(" ")
        with caplog.at_level(logging.WARNING, logger="pyutilz.llm._model_names"):
            if vendor == "Gemini":
                pytest.importorskip("google.genai")
                from pyutilz.llm.gemini_provider import GeminiProvider

                GeminiProvider(api_key="k", model=name)  # pragma: allowlist secret
            else:
                {"OpenAI": OpenAIProvider, "xAI": XAIProvider}[vendor](api_key="k", model=name)  # pragma: allowlist secret
        said = [record.getMessage() for record in caplog.records]
        assert len(said) == (0 if named is None else 1)
        assert named is None or (repr(name) in said[0] and named in said[0])


class TestTheDayOfAnAnnouncement:
    """The vendors name days, and none of them is the day of the machine that asks."""

    def test_the_day_is_the_one_in_utc(self, monkeypatch):
        from datetime import datetime, timezone

        class _Clock(datetime):
            """Half past midnight in UTC on New Year's Day, which is still the old year in the west."""

            @classmethod
            def now(cls, tz=None):
                moment = datetime(2027, 1, 1, 0, 30, tzinfo=timezone.utc)
                return moment if tz is not None else datetime(2026, 12, 31, 19, 30)

        monkeypatch.setattr(_model_names, "datetime", _Clock)
        assert _model_names.today() == date(2027, 1, 1)
