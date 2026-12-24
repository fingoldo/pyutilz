"""Per-endpoint OpenRouter prices, the rate a call is actually billed at for the provider that served it.

The model-level ``pricing`` on ``/api/v1/models`` is one listing's price, not the price every route charges: for
``deepseek/deepseek-v4.1-flash`` it equals the OpenInference fp4 endpoint's rate ($0.011 output per million) while
the typical endpoints charge about $1.20 output. Cost estimates that read only the model-level figure therefore
understate a call routed to any other provider. This module reads ``/api/v1/models/{id}/endpoints`` so a caller can
price the endpoint it pinned, or see the whole spread.

These are the usual prices of an endpoint. What some of them charge for a long prompt, or at certain hours, is not part of them.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.llm._fetch_turns import fetch_turn, note_failure
from pyutilz.llm._pricing import listed_price_per_1m

logger = logging.getLogger(__name__)

_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
_TTL_SECONDS = 3600.0
#: How many models are kept. The one that was fetched first goes when another one comes.
_CACHE_MAX_SIZE = 1024
_CACHE: dict[str, tuple[float, list[EndpointPrice]]] = {}
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class EndpointPrice:
    """One provider's price for one model, USD per million tokens."""

    provider_name: str
    tag: str
    input_per_1m: float
    output_per_1m: float
    cache_read_per_1m: float | None
    quantization: str | None = None


def _label(raw: Any) -> str | None:
    """The quantization label as the provider lists it (``fp8``, ``unknown`` ...), or None when the field is absent."""
    text = str(raw).strip() if raw is not None else ""
    return text or None


def parse_endpoint_prices(payload: dict[str, Any]) -> list[EndpointPrice]:
    """Every priced endpoint in an ``/models/{id}/endpoints`` response, in the order OpenRouter lists them.

    An endpoint whose input or output price is missing or no price is skipped rather than priced at zero: a zero
    would make the cheapest route look free.
    """
    data = payload.get("data") or {}
    prices: list[EndpointPrice] = []
    for ep in data.get("endpoints") or []:
        pricing = ep.get("pricing") or {}
        in_per_1m = listed_price_per_1m(pricing.get("prompt"))
        out_per_1m = listed_price_per_1m(pricing.get("completion"))
        if in_per_1m is None or out_per_1m is None:
            continue
        prices.append(
            EndpointPrice(
                provider_name=str(ep.get("provider_name") or ""),
                tag=str(ep.get("tag") or ""),
                input_per_1m=in_per_1m,
                output_per_1m=out_per_1m,
                cache_read_per_1m=listed_price_per_1m(pricing.get("input_cache_read")),
                quantization=_label(ep.get("quantization")),
            )
        )
    return prices


def _is_fresh(model: str) -> bool:
    """Whether the endpoints of ``model`` were fetched less than an hour ago."""
    cached = _CACHE.get(model)
    return cached is not None and time.monotonic() - cached[0] < _TTL_SECONDS


def _renew(model: str, address: str, timeout: float) -> None:
    """Fetch the endpoints of ``model`` and put them in place of the present ones."""
    try:
        if httpx is None:
            raise ImportError("httpx is not installed, it comes with the optional extra 'llm'")
        resp = httpx.get(address, timeout=timeout)
        resp.raise_for_status()
        prices = parse_endpoint_prices(resp.json())
    except Exception as exc:
        logger.warning(
            "The endpoint prices of %s could not be fetched (%s: %s). %s The next attempt is made in %.0f s at the earliest.",
            model, type(exc).__name__, exc, "The ones from before stay in use." if model in _CACHE else "None are known.", note_failure(address),
        )  # fmt: skip
        return
    with _CACHE_LOCK:
        _CACHE.pop(model, None)  # to the end, as the newest
        _CACHE[model] = (time.monotonic(), prices)
        while len(_CACHE) > _CACHE_MAX_SIZE:
            _CACHE.pop(next(iter(_CACHE)))


def endpoint_prices(model: str, *, timeout: float = 10.0) -> list[EndpointPrice]:
    """Every priced endpoint for ``model``, in a list of the caller's own. Empty when OpenRouter has never answered for it.

    An answer is kept for an hour. When it cannot be renewed then it stays in use. After a request that failed there is a pause, which grows with every further
    failure: the provider asks before every call, and during an outage each of them would wait for the timeout. Threads that want the same model at once share
    one request.
    """
    if not _is_fresh(model):
        address = _ENDPOINTS_URL.format(model=model)
        with fetch_turn(address, wait=model not in _CACHE) as mine:
            if mine and not _is_fresh(model):
                _renew(model, address, timeout)
    cached = _CACHE.get(model)
    return [] if cached is None else list(cached[1])


def clear_endpoint_cache() -> None:
    """Forget the endpoints of every model."""
    with _CACHE_LOCK:
        _CACHE.clear()


def endpoint_price(model: str, tag: str, *, timeout: float = 10.0) -> EndpointPrice | None:
    """The price of the endpoint with this ``tag`` (e.g. ``"open-inference/fp4"``), or None when it is not listed."""
    for price in endpoint_prices(model, timeout=timeout):
        if price.tag == tag:
            return price
    return None


def endpoints_for_provider(model: str, provider_name: str, *, timeout: float = 10.0) -> list[EndpointPrice]:
    """Every priced endpoint of ``model`` served by ``provider_name`` (case-insensitive). One provider can list several
    (DeepInfra: fp8, fp8/flex, fp8/priority), so this is a list."""
    wanted = provider_name.strip().lower()
    return [price for price in endpoint_prices(model, timeout=timeout) if price.provider_name.strip().lower() == wanted]


def warm_endpoint_cache(model: str, *, timeout: float = 10.0) -> int:
    """Fetch ``model``'s endpoint list now so ``claimed_quantization`` can answer later without a network call. Returns the count."""
    return len(endpoint_prices(model, timeout=timeout))


def claimed_quantization(model: str, *, tag: str = "", provider_name: str = "") -> str | None:
    """The weight format the provider CLAIMS for the endpoint(s) a call was served by, read from the cache only.

    ``tag`` is a pinned endpoint tag (``deepinfra/fp8``) or a provider slug (``deepinfra``, which matches every tag under
    it); without one, ``provider_name`` (the generation record's name for the upstream) is used. Several matching endpoints
    with different labels return the distinct labels joined by a comma, in order, so an ambiguous answer reads as ambiguous.

    Returns None when nothing is known: the cache is cold (this never makes a request, because a hot path must not block on
    the network), no endpoint matches, or the field was absent. ``"unknown"`` is a real answer: the provider did not say.
    """
    cached = _CACHE.get(model)
    if cached is None:
        return None
    if tag:
        slug = tag.split("/")[0]
        matches = [p for p in cached[1] if p.tag == tag or (tag == slug and p.tag.split("/")[0] == slug)]
    elif provider_name:
        wanted = provider_name.strip().lower()
        matches = [p for p in cached[1] if p.provider_name.strip().lower() == wanted]
    else:
        return None
    labels = sorted({p.quantization for p in matches if p.quantization})
    return ",".join(labels) if labels else None
