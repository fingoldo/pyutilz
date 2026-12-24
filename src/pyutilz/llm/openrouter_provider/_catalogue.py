"""OpenRouter's model catalogue, and what it says about prices and limits.

The process-wide copy of ``/api/v1/models`` lives on the package facade (``_MODELS_CATALOGUE`` and the names beside it), together with the ``httpx`` that is
asked for it, so callers and tests can patch them through ``openrouter_provider.<name>``. This module resolves them LATE, via ``_pkg().<name>`` at call time.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Any, Mapping

from pyutilz.core.env_number import finite_float
from pyutilz.llm._descriptors import _running_loop
from pyutilz.llm._fetch_turns import fetch_turn, note_failure
from pyutilz.llm._pricing import LongContextTier, Pricing, listed_price, listed_price_per_1m

logger = logging.getLogger(__name__)


def _pkg() -> Any:  # Any, not ModuleType: the facade's mutable caches are module globals that no module type declares
    """Return the package facade (owns the mutable caches + patch targets).

    Resolved via ``sys.modules`` rather than a top-level import so the
    static import graph stays acyclic (the facade imports this submodule);
    the facade is always fully in ``sys.modules`` by the time any of these
    functions run.
    """
    return sys.modules["pyutilz.llm.openrouter_provider"]


def _catalogue_is_fresh() -> bool:
    """Whether there is a catalogue younger than ``_MODELS_CATALOGUE_TTL_SECONDS``.

    ``_MODELS_CATALOGUE_FETCHED_AT`` is +inf until the first fetch, so a catalogue that was put there directly (a test, or a caller with a copy of its own)
    counts as fresh for good.
    """
    pkg = _pkg()
    if pkg._MODELS_CATALOGUE is None:
        return False
    return bool((time.monotonic() - pkg._MODELS_CATALOGUE_FETCHED_AT) < pkg._MODELS_CATALOGUE_TTL_SECONDS)


def _fetch_models_catalogue(timeout: float = 10.0, *, refresh: bool = False) -> dict[str, dict[str, Any]]:
    """The public catalogue as a dict from model id to its entry, empty while none could be read.

    OpenRouter is asked again when the present catalogue is older than ``_MODELS_CATALOGUE_TTL_SECONDS``, or at once with ``refresh``. Whatever comes of that,
    the present one stays in use until there is a new one: prices and limits of an hour ago are better than none. After a request that failed there is a pause
    that grows with every further failure, see ``_fetch_turns``. On an event loop no request is made at all, see :func:`_ensure_catalogue_warm_async`.
    """
    pkg = _pkg()
    # Read once: another thread may drop the catalogue between the check and a second read.
    present: dict[str, dict[str, Any]] | None = pkg._MODELS_CATALOGUE
    if present is not None and not refresh and _catalogue_is_fresh():
        return present
    if _running_loop() is not None:  # a request from here would stop everything that goes on in the loop
        return _present_catalogue_on_loop(present, refresh)
    with fetch_turn(pkg._MODELS_URL, wait=refresh or present is None, force=refresh) as mine:
        if mine and (refresh or not _catalogue_is_fresh()):
            _renew_catalogue(timeout)
    present = pkg._MODELS_CATALOGUE
    return {} if present is None else present


def _present_catalogue_on_loop(present: dict[str, dict[str, Any]] | None, refresh: bool) -> dict[str, dict[str, Any]]:
    """What there is of the catalogue, with a line in the log about the request that was not made."""
    if refresh:
        logger.warning(
            "The OpenRouter catalogue is not renewed: the request would stop the event loop. Do it in a thread. The present one has %d models.", len(present or {})
        )
    elif present is None:
        logger.debug("OpenRouter catalogue not yet cached and cannot be fetched from the event loop; returning empty")
    else:
        logger.debug("Serving a stale OpenRouter catalogue rather than blocking the event loop on a refetch")
    return {} if present is None else present


def _renew_catalogue(timeout: float) -> None:
    """Fetch the catalogue and put it in place of the present one. An answer without a single model is a failure like any other."""
    pkg = _pkg()
    try:
        if pkg.httpx is None:
            raise ImportError("httpx is not installed, it comes with the optional extra 'llm'")
        resp = pkg.httpx.get(pkg._MODELS_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        entries = payload.get("data") or payload.get("models") or []  # audit-exempt: default_via_or -- an empty list and a missing one are the same failure
        catalogue = {e["id"]: e for e in entries if isinstance(e, dict) and "id" in e}
        if not catalogue:
            raise ValueError("the answer lists no model")
    except Exception as exc:
        logger.warning(
            "The OpenRouter catalogue could not be fetched (%s: %s). %s The next attempt is made in %.0f s at the earliest.",
            type(exc).__name__,
            exc,
            "Prices and limits are unknown, and cost estimates are 0." if pkg._MODELS_CATALOGUE is None else "The one from before stays in use.",
            note_failure(pkg._MODELS_URL),
        )
        return
    pkg._MODELS_CATALOGUE = catalogue
    pkg._MODELS_CATALOGUE_FETCHED_AT = time.monotonic()


async def _ensure_catalogue_warm_async(timeout: float = 10.0) -> None:
    """Async-safe pre-warm of the catalogue cache, via ``asyncio.to_thread`` so the blocking
    ``httpx.get()`` in ``_fetch_models_catalogue`` runs off the event-loop thread.

    ``context_window``/``max_output_tokens`` are plain (necessarily sync) properties that call
    ``_fetch_models_catalogue()`` on a cache miss: calling that directly from an async property has NO
    await point, so it would block the WHOLE event loop (every other in-flight coroutine) for up to
    ``timeout`` seconds. Callers on the async path should await this BEFORE the sync property is read,
    so the property call that follows is a cheap cache-hit.
    """
    if _catalogue_is_fresh():
        return
    # asyncio.to_thread was added in Python 3.9; this package still supports 3.8, so run_in_executor
    # (available since 3.4) is the equivalent off-loop dispatch on the older interpreter.
    if sys.version_info >= (3, 9):
        await asyncio.to_thread(_fetch_models_catalogue, timeout)
    else:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _fetch_models_catalogue, timeout)


# ── prices ──────────────────────────────────────────────────────────────

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")  # strftime("%A") follows the locale


def _overrides(pricing: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The entries of ``pricing.overrides``: prices for long prompts, or for certain hours."""
    entries = pricing.get("overrides")
    return [e for e in entries if isinstance(e, Mapping)] if isinstance(entries, list) else []


def _override_holds(entry: Mapping[str, Any], prompt_tokens: int, now: datetime) -> bool:
    """Whether every condition of an entry of ``pricing.overrides`` is met by a request of ``prompt_tokens`` at ``now`` (UTC)."""
    if "min_prompt_tokens" in entry:
        threshold = finite_float(entry["min_prompt_tokens"])
        if threshold is None or prompt_tokens <= threshold:
            return False
    days = entry.get("utc_days")
    if isinstance(days, list) and days and _WEEKDAYS[now.weekday()] not in days:
        return False
    start, end = finite_float(entry.get("utc_start")), finite_float(entry.get("utc_end"))
    if start is None or end is None:
        return "utc_start" not in entry and "utc_end" not in entry
    clock = now.hour * 100 + now.minute  # the listing writes 10:30 as 1030
    return start <= clock < end if start < end else clock >= start or clock < end


def _prices_of_request(pricing: Mapping[str, Any], prompt_tokens: int, now: datetime) -> Mapping[str, Any]:
    """``pricing`` as it is for one request, by the rules of OpenRouter's API reference for ``overrides``.

    The entries for hours of the day come first, in their order, then the one for the longest prompt that this request exceeds. A price that an entry does not
    name stays what it was.
    """
    entries = [e for e in _overrides(pricing) if _override_holds(e, prompt_tokens, now)]
    if not entries:
        return pricing
    long_prompt = [e for e in entries if "min_prompt_tokens" in e]
    ordered = [e for e in entries if "min_prompt_tokens" not in e]
    ordered.extend(sorted(long_prompt, key=lambda e: float(e["min_prompt_tokens"]))[-1:])
    merged = dict(pricing)
    for entry in ordered:
        merged.update(entry)
    return merged


def _usual_prices(model: str) -> Mapping[str, Any]:
    """The ``pricing`` block of ``model`` in the catalogue, empty when there is none."""
    entry = _fetch_models_catalogue().get(model)
    pricing = entry.get("pricing") if entry else None
    return pricing if isinstance(pricing, Mapping) else {}


def _as_pricing(prices: Mapping[str, Any]) -> Pricing | None:
    """A ``pricing`` block in USD per million tokens, None when the price of the input or that of the output is not known."""
    prompt, completion = listed_price_per_1m(prices.get("prompt")), listed_price_per_1m(prices.get("completion"))
    if prompt is None or completion is None:
        return None
    return Pricing(prompt, completion, listed_price_per_1m(prices.get("input_cache_read")), listed_price_per_1m(prices.get("input_cache_write")))


def usual_pricing(model: str) -> Pricing | None:
    """The prices of ``model`` for a short prompt at an ordinary hour; None when the catalogue has none."""
    return _as_pricing(_usual_prices(model))


def request_pricing(model: str, prompt_tokens: int, now: datetime | None = None) -> Pricing | None:
    """The prices of ``model`` for one request with a prompt of ``prompt_tokens`` at ``now`` (by default this moment); None when the catalogue has none.

    Some models cost more for a long prompt, or at certain hours.
    """
    return _as_pricing(_prices_of_request(_usual_prices(model), prompt_tokens, datetime.now(timezone.utc) if now is None else now))


def long_prompt_tier(pricing: Mapping[str, Any]) -> LongContextTier | None:
    """The first price step for long prompts in a listing, as multiples of its usual prices; None when it has none."""
    at_any_hour = [e for e in _overrides(pricing) if not {"utc_days", "utc_start", "utc_end"} & set(e)]
    steps = [e for e in at_any_hour if finite_float(e.get("min_prompt_tokens")) is not None]
    if not steps:
        return None
    step = min(steps, key=lambda e: float(e["min_prompt_tokens"]))

    def times(key: str) -> float:
        """How many times its usual price ``key`` costs above the step."""
        usual, above = listed_price(pricing.get(key)), listed_price(step.get(key))
        return above / usual if usual and above is not None else 1.0

    return LongContextTier(int(step["min_prompt_tokens"]), times("prompt"), times("completion"), times("input_cache_read"), times("input_cache_write"))


_UNPRICED_MODELS_WARNED: set = set()


def _per_token_cost_pair_or_none(model: str) -> tuple[float, float] | None:
    """``(input, output)`` USD per million tokens for ``model``, or None when the catalogue does not name both.

    ``None`` and ``(0.0, 0.0)`` are DIFFERENT answers: a model whose price is unknown is not free. It is unknown after an outage at the start, for a model that
    is not listed, and for a router such as ``openrouter/auto``, which costs what the model costs that it picks. Callers that must have a number use
    :func:`_per_token_cost_pair`, which warns.
    """
    pricing = usual_pricing(model)
    return None if pricing is None else (pricing.input, pricing.output)


def _cache_read_cost_per_1m_or_none(model: str) -> float | None:
    """USD per million prompt tokens read from the cache, or None when the catalogue does not say: the caller then takes the input rate, which is too much."""
    return listed_price_per_1m(_usual_prices(model).get("input_cache_read"))


def _cache_write_cost_per_1m_or_none(model: str) -> float | None:
    """USD per million prompt tokens written to the cache, or None when the catalogue does not say: the caller then takes the input rate.

    Anthropic entries list ``input_cache_write`` (for five minutes) and ``input_cache_write_1h``. The usage block does not say which of them a write had, and
    this package asks for the five-minute cache only.
    """
    return listed_price_per_1m(_usual_prices(model).get("input_cache_write"))


def _per_token_cost_pair(model: str) -> tuple[float, float]:
    """``(input, output)`` USD per million tokens for ``model``, or ``(0.0, 0.0)`` with a one-time warning when the catalogue has no price for it."""
    pair = _per_token_cost_pair_or_none(model)
    if pair is not None:
        return pair
    if model not in _UNPRICED_MODELS_WARNED:
        _UNPRICED_MODELS_WARNED.add(model)
        logger.warning(
            "OpenRouter names no price for %r: the catalogue could not be read, does not list it, or its price depends on the route. "
            "Cost estimates for it are 0. Reconcile with actual_cost_usd.",
            model,
        )
    return (0.0, 0.0)


# ── limits ──────────────────────────────────────────────────────────────


def _catalogue_is_loaded() -> bool:
    """Has a catalogue fetch ever SUCCEEDED in this process?

    Separates "the catalogue answered and this model lists no cap" from "nobody has managed to read
    the catalogue yet", which look identical at every call site and are opposite facts: the first is
    knowledge, the second is ignorance. A caller that treats ignorance as a small number silently
    truncates long generations - see ``max_output_tokens``.
    """
    return bool(_pkg()._MODELS_CATALOGUE)


def _limit(raw: Any) -> int | None:
    """A limit of a listing as a whole number, None when it is missing, zero or no number."""
    number = finite_float(raw)
    return int(number) if number else None


def _resolve_model_limits(model: str) -> tuple[int | None, int | None]:
    """Return (context_length, max_completion_tokens) for ``model``.

    Prefers ``top_provider.context_length`` over the model-level
    ``context_length`` — the top-level field is the model's THEORETICAL
    max, but OR routes through one specific upstream which may cap shorter
    (e.g. a 1M-context model served by a provider that only exposes 200K).
    The upstream cap is what actually triggers ``HTTP 400: prompt too long``.

    Returns ``(None, None)`` for unknown models — callers fall back to
    the class-level defaults.
    """
    entry = _fetch_models_catalogue().get(model)
    if not entry:
        return (None, None)
    top = entry.get("top_provider") or {}
    return (_limit(top.get("context_length") or entry.get("context_length")), _limit(top.get("max_completion_tokens")))
