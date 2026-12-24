"""OpenRouter live-health enrichment + public model-catalogue listing.

Carved from ``openrouter_provider`` (the parent monolith exceeded the
1000-LOC module rule). Holds the per-model ``/endpoints`` health cache,
the concurrent health-enrichment fan-out, and the public
``list_openrouter_models`` / ``clear_openrouter_caches`` helpers.
Re-exported unchanged from ``pyutilz.llm.openrouter_provider``.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Callable, Mapping

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.llm.config import clean_api_key
from pyutilz.core.env_number import finite_float
from pyutilz.llm._fetch_turns import forget_failures
from pyutilz.llm._pricing import listed_price, listed_price_per_1m
from pyutilz.llm._tls import tls_context
from pyutilz.llm.openrouter_provider._catalogue import _fetch_models_catalogue, _pkg
from pyutilz.llm.openrouter_provider._endpoint_prices import clear_endpoint_cache

logger = logging.getLogger(__name__)


# The process-wide health cache + its cap/lock + the endpoints URL template
# live on the package facade (``openrouter_provider._HEALTH_CACHE`` etc.) so
# callers/tests that mutate/patch them through the facade namespace hit the
# SAME objects this module reads. Resolved LATE via ``_pkg().<name>`` below.


def clear_openrouter_caches(*, models: bool = True, health: bool = True) -> None:
    """Forget what OpenRouter said, so that the next call asks again.

    To renew the catalogue without a time in which there is none, call ``list_openrouter_models(refresh=True)``: it keeps the present one until the new one is
    there. For the health there is no other way besides waiting out the TTL.

    Args:
        models: the catalogue, the prices of Claude models that were taken from it, and the endpoint prices of every model.
        health: the health of every model.
    """
    if models:
        _pkg()._MODELS_CATALOGUE = None
        clear_endpoint_cache()
        forget_failures()
    if health:
        with _pkg()._HEALTH_CACHE_LOCK:
            _pkg()._HEALTH_CACHE.clear()


def _resolve_or_api_key(explicit: str | None) -> str | None:
    """Resolve an OR API key for free helper endpoints — explicit > env > settings.

    Returns ``None`` if nothing is configured. Helpers should treat ``None``
    as "skip the optional auth-required step" rather than raise. A key that no
    HTTP header can hold is a ``ValueError``, see ``clean_api_key``.
    """
    for given in (explicit, os.environ.get("OPENROUTER_API_KEY")):
        key = "" if given is None else clean_api_key("OpenRouter", given)
        if key:
            return key
    stored = None
    try:
        stored = _pkg().get_llm_settings().openrouter_api_key
    except Exception as e:  # nosec B110 - best-effort optional-settings lookup; absence of settings must fall through to the "no key configured" None return, not raise
        logger.debug("Could not load OR API key from settings: %s", e)
    key = clean_api_key("OpenRouter", stored.get_secret_value()) if stored else ""
    return key if key else None


def _sweep_health_cache_locked(now: float) -> None:
    """Evict cached entries when ``_HEALTH_CACHE`` grows past the cap.

    Caller MUST hold ``_HEALTH_CACHE_LOCK``. Two-pass strategy:
      1. Drop entries older than 24h regardless of TTL (definitely stale).
      2. If still over cap, drop oldest entries until 128 below cap so
         we don't sweep on every subsequent miss.

    Sized for the long-lived-process case: an audit script probing 10k
    distinct models over hours would otherwise grow ``_HEALTH_CACHE``
    unboundedly. The dict survives the catalogue cache because models
    can rotate in/out of OR's listing while the same id stays valid.
    """
    cache = _pkg()._HEALTH_CACHE
    max_size = _pkg()._HEALTH_CACHE_MAX_SIZE
    if len(cache) <= max_size:
        return
    cutoff_long = now - 86400.0
    for k in [k for k, (ts, _) in cache.items() if ts < cutoff_long]:
        del cache[k]
    if len(cache) <= max_size:
        return
    sorted_keys = sorted(cache, key=lambda k: cache[k][0])
    drop_count = len(cache) - max_size + 128
    for k in sorted_keys[:drop_count]:
        del cache[k]


def _fetch_endpoints_for_model(
    model_id: str,
    api_key: str | None = None,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """``GET /api/v1/models/{model}/endpoints`` — per-upstream stats.

    Returns the raw endpoints list (one entry per upstream provider OR
    routes through). Auth required (Bearer token), but the call itself
    doesn't bill against credits.

    Pass ``client=`` (a ``httpx.Client`` with auth header preconfigured)
    when fanning out from a thread pool — the shared connection pool
    avoids 300 fresh TLS handshakes that would dominate CPU otherwise.
    Without ``client``, falls back to a one-shot ``httpx.get()`` (used
    by tests and standalone callers).
    """
    url = _pkg()._ENDPOINTS_URL_TEMPLATE.format(model=model_id)
    if client is not None:
        resp = client.get(url, timeout=timeout)
    else:
        if not api_key:
            raise ValueError("_fetch_endpoints_for_model: pass either api_key= or a " "preconfigured client= with auth headers.")
        resp = httpx.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data") or {}
    return data.get("endpoints") or []


def _normalize_uptime(value: Any) -> float | None:
    """An uptime of OpenRouter as a fraction from 0 to 1, None when there is none.

    The API gives a percentage (99.806), and null for a time with too little traffic to tell. A small number is a small percentage too: 0.8 is a route that is
    as good as dead, not one with 80 %. A value outside of 0 to 100 is no percentage. It is logged and counts as none, because a division would hide that the
    API has changed.
    """
    uptime = finite_float(value)
    if uptime is None:
        if value is not None:
            logger.debug("OpenRouter gives an uptime that is no number: %r", value)
        return None
    if uptime < 0.0 or uptime > 100.0:
        logger.warning(
            "OpenRouter uptime out of expected [0, 100] range: %r; treating as None.",
            value,
        )
        return None
    return uptime / 100.0


def _summarize_endpoints(endpoints: list[dict[str, Any]]) -> dict[str, Any]:
    """Normalize the per-endpoint payload + compute best-of aggregates.

    Endpoint fields renamed to a stable shape so downstream code doesn't
    chase OR's snake_case-with-suffix conventions: ``uptime_last_30m`` →
    ``uptime_30m``, ``latency_last_30m.p50`` → ``latency_p50_ms``, etc.

    Uptimes become fractions from 0 to 1, the shape of ``min_uptime``, see ``_normalize_uptime``.

    Best-of aggregates pick the most favourable value across all upstreams
    for the model — useful as a single sortable metric per row:
        ``best_uptime_30m``       — max uptime any backend hit in last 30m
        ``best_latency_p50_ms``   — fastest backend's median latency
        ``best_throughput_p50_tps`` — fastest backend's median throughput
    """
    if not endpoints:
        return {
            "endpoints": [],
            "best_uptime_30m": None,
            "best_latency_p50_ms": None,
            "best_throughput_p50_tps": None,
        }

    norm: list[dict[str, Any]] = []
    for e in endpoints:
        latency = e.get("latency_last_30m") or {}
        throughput = e.get("throughput_last_30m") or {}
        norm.append({
            "provider_name": e.get("provider_name"),
            "name": e.get("name"),
            "status": e.get("status"),
            "uptime_5m": _normalize_uptime(e.get("uptime_last_5m")),
            "uptime_30m": _normalize_uptime(e.get("uptime_last_30m")),
            "uptime_1d": _normalize_uptime(e.get("uptime_last_1d")),
            "latency_p50_ms": latency.get("p50"),
            # `or`, not a None-check: a genuinely-0ms p95 would otherwise fall through to p90.
            "latency_p95_ms": latency.get("p95") if latency.get("p95") is not None else latency.get("p90"),
            "throughput_p50_tps": throughput.get("p50"),
            "context_length": e.get("context_length"),
            "max_completion_tokens": e.get("max_completion_tokens"),
            "max_prompt_tokens": e.get("max_prompt_tokens"),
            "pricing": e.get("pricing"),
            "supported_parameters": e.get("supported_parameters"),
            "quantization": e.get("quantization"),
            "supports_implicit_caching": e.get("supports_implicit_caching"),
        })

    def _best(field: str, op: Any) -> Any:
        """Apply `op` (e.g. min/max) over the numeric values of `field` across normalized endpoints, or None if none numeric."""
        vals = [n[field] for n in norm if isinstance(n[field], (int, float))]
        return op(vals) if vals else None

    return {
        "endpoints": norm,
        "best_uptime_30m": _best("uptime_30m", max),
        "best_latency_p50_ms": _best("latency_p50_ms", min),
        "best_throughput_p50_tps": _best("throughput_p50_tps", max),
    }


def _known_uptime(health: Mapping[str, Any]) -> float | None:
    """The best uptime of a model over the last 30 minutes, else over the last day, else over the last 5 minutes; None when none was measured.

    OpenRouter measures it only while there is enough traffic, so a model that few people use often has no value for the last 30 minutes.
    """
    best = health.get("best_uptime_30m")
    if best is not None:
        return float(best)
    for window in ("uptime_1d", "uptime_5m"):
        measured = [e[window] for e in health.get("endpoints") or () if e.get(window) is not None]
        if measured:
            return float(max(measured))
    return None


def reaches_uptime(health: Mapping[str, Any], min_uptime: float) -> bool | None:
    """Whether the best route of a model has an uptime of ``min_uptime`` or more; None when nobody can say, because no uptime was measured."""
    if health.get("endpoints") == []:
        return False  # nobody serves the model
    if min_uptime <= 0:
        return True
    uptime = _known_uptime(health)
    return None if uptime is None else uptime >= min_uptime


def _split_cached_rows(rows: list[dict[str, Any]], health_ttl_seconds: float, now: float) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Split ``rows`` into (cached health by id, rows still needing a fetch) under the TTL."""
    cached_health: dict[str, dict[str, Any]] = {}
    to_fetch: list[dict[str, Any]] = []
    if health_ttl_seconds > 0:
        with _pkg()._HEALTH_CACHE_LOCK:
            for r in rows:
                mid = r.get("id", "")
                entry = _pkg()._HEALTH_CACHE.get(mid)
                if entry is not None and (now - entry[0]) < health_ttl_seconds:
                    cached_health[mid] = entry[1]
                else:
                    to_fetch.append(r)
    else:
        to_fetch = list(rows)
    return cached_health, to_fetch


def _fetch_fresh_health(to_fetch: list[dict[str, Any]], api_key: str, max_workers: int, timeout: float) -> dict[str, dict[str, Any]]:
    """Fetch /endpoints for each row over one shared pool and summarise it; failed models are left out."""
    fresh_health: dict[str, dict[str, Any]] = {}
    # max_keepalive_connections >= max_workers so threads don't fight
    # over a too-small pool and force fresh handshakes.
    limits = httpx.Limits(
        max_keepalive_connections=max_workers,
        max_connections=max_workers,
    )
    client_headers = {"Authorization": f"Bearer {api_key}"}
    # Regression fix (2026-07-21 audit round 2, MEDIUM): failures used to log one WARNING
    # per model with no aggregation -- a single shared root cause (e.g. an expired/revoked
    # API key) fails EVERY one of potentially 200+ concurrent /endpoints calls, producing
    # 200+ near-identical WARNING lines that bury the actual signal. Per-model detail moves
    # to DEBUG; one aggregated WARNING is emitted after the fan-out completes.
    failures: list[tuple[str, BaseException]] = []
    with httpx.Client(
        timeout=timeout, headers=client_headers, limits=limits, verify=tls_context(),
    ) as client:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs: dict[Future[list[dict[str, Any]]], dict[str, Any]] = {}
            try:
                for r in to_fetch:
                    futs[ex.submit(_fetch_endpoints_for_model, r.get("id", ""), None, timeout, client)] = r
                for fut in as_completed(futs):
                    row = futs[fut]
                    mid = row.get("id", "")
                    try:
                        fresh_health[mid] = _summarize_endpoints(fut.result())
                    except Exception as exc:
                        logger.debug(
                            "Health check failed for %s (%s); excluding from results.",
                            mid, exc,
                        )
                        failures.append((mid, exc))
            finally:
                # The pool waits at its end for everything it was given. After Ctrl+C that is only the few requests under way, not the hundreds behind them.
                for fut in futs:
                    fut.cancel()

    if failures:
        example_mid, example_exc = failures[0]
        logger.warning(
            "Health check failed for %d/%d models, e.g. %s: %s",
            len(failures), len(to_fetch), example_mid, example_exc,
        )
    return fresh_health


def _write_health_cache(fresh_health: dict[str, dict[str, Any]]) -> None:
    """Store freshly fetched health in the TTL cache, keeping any newer entry a parallel call wrote."""
    # Re-take monotonic at write time. The original `now` was taken
    # before the (potentially multi-second) HTTP fan-out, so writing
    # with `now` would age every fresh entry by however long the
    # fetch took. Plus a parallel call could have written a newer
    # entry in the meantime — preserve the newer one.
    write_time = time.monotonic()
    with _pkg()._HEALTH_CACHE_LOCK:
        for mid, h in fresh_health.items():
            existing = _pkg()._HEALTH_CACHE.get(mid)
            if existing is not None and existing[0] >= write_time:
                continue
            _pkg()._HEALTH_CACHE[mid] = (write_time, h)
        _sweep_health_cache_locked(write_time)


def _enrich_with_health(
    rows: list[dict[str, Any]],
    api_key: str,
    min_uptime: float,
    max_workers: int,
    timeout: float,
    health_ttl_seconds: float,
) -> list[dict[str, Any]]:
    """Concurrently fetch /endpoints for each row, attach ``health``, and drop the rows
    that do not reach ``min_uptime`` (see ``reaches_uptime``) or whose fetch failed.

    Three perf optimisations vs. the naive "spawn 300 httpx.get calls":

    1. **TTL cache** keyed by model id (``health_ttl_seconds=0`` to bypass).
       Subsequent calls within the TTL skip HTTP entirely.
    2. **Shared ``httpx.Client``** with a connection pool — one TLS
       handshake per host instead of one per call. Was ~95% of the CPU
       cost on a cold run with 300 models.
    3. **Bounded concurrency** (default 8). The previous default of 16
       was triggering ``408 Request Timeout`` from OR's edge — fewer
       parallel requests = no retries, no wasted TLS.

    Uses ``ThreadPoolExecutor`` (rather than async) so the public function
    stays sync — callers don't need to switch to ``await``.
    """
    out: list[dict[str, Any]] = []
    if not rows:
        return out

    # ── Stage 2a: cache lookup ──────────────────────────────────────
    now = time.monotonic()
    cached_health, to_fetch = _split_cached_rows(rows, health_ttl_seconds, now)

    if cached_health:
        logger.debug(
            "OpenRouter health cache: %d hit, %d to fetch",
            len(cached_health), len(to_fetch),
        )

    # ── Stage 2b: parallel fetch with a shared connection pool ──────
    fresh_health: dict[str, dict[str, Any]] = {}
    if to_fetch:
        fresh_health = _fetch_fresh_health(to_fetch, api_key, max_workers, timeout)
        if health_ttl_seconds > 0 and fresh_health:
            _write_health_cache(fresh_health)

    # ── Stage 2c: combine + filter by min_uptime ────────────────────
    unmeasured: list[str] = []
    for r in rows:
        mid = r.get("id", "")
        health = cached_health.get(mid) or fresh_health.get(mid)
        if health is None:
            continue
        verdict = reaches_uptime(health, min_uptime)
        if verdict is None:
            unmeasured.append(mid)
        if not verdict:
            continue
        # Don't mutate the cached catalogue entry — copy first.
        enriched = dict(r)
        enriched["health"] = health
        out.append(enriched)
    if unmeasured:
        logger.info(
            "OpenRouter has measured no uptime for %d of %d models, e.g. %s. They are left out; min_uptime=0 keeps them.",
            len(unmeasured), len(rows), unmeasured[0],
        )  # fmt: skip
    return out


def _price_per_1m(r: Mapping[str, Any], pricing_key: str) -> float:
    """The price ``pricing_key`` of row ``r`` in USD per million tokens, or infinity when the listing names none: an unknown price is under no limit."""
    price = listed_price_per_1m((r.get("pricing") or {}).get(pricing_key))
    return math.inf if price is None else price


#: What ``sort_by`` and ``group_sort_by`` can name, and how a row's value is read: None where it is not known.
_METRICS: dict[str, Callable[[Mapping[str, Any]], float | str | None]] = {
    "input_price": lambda r: listed_price((r.get("pricing") or {}).get("prompt")),
    "output_price": lambda r: listed_price((r.get("pricing") or {}).get("completion")),
    "context": lambda r: finite_float(r.get("context_length")),
    "name": lambda r: str(r.get("id", "")),
    # From the health of the model, so not known without it.
    "uptime": lambda r: _known_uptime(r.get("health") or {}),
    "latency": lambda r: finite_float((r.get("health") or {}).get("best_latency_p50_ms")),
    "throughput": lambda r: finite_float((r.get("health") or {}).get("best_throughput_p50_tps")),
}
#: The metrics of which more is better: ``sort_by`` puts the highest value first.
_HIGHEST_FIRST = frozenset({"context", "uptime", "throughput"})


def _check_metric(option: str, name: str) -> None:
    """Raise ValueError when ``name``, the value of ``option``, is no metric. A typo would otherwise give a list in some other order."""
    if name not in _METRICS:
        raise ValueError(f"list_openrouter_models: {option}={name!r} is no metric, the ones to choose from are {', '.join(_METRICS)}")


def _ranked(rows: list[dict[str, Any]], metric: str, *, highest_first: bool) -> list[dict[str, Any]]:
    """``rows`` in the order of ``metric``. Those for which it is not known come after the others in both directions, by their ids."""
    known: list[tuple[Any, dict[str, Any]]] = []
    unknown: list[dict[str, Any]] = []
    for r in rows:
        value = _METRICS[metric](r)
        if value is None:
            unknown.append(r)
        else:
            known.append((value, r))
    known.sort(key=lambda pair: pair[0], reverse=highest_first)
    unknown.sort(key=lambda r: str(r.get("id", "")))
    return [r for _, r in known] + unknown


def _top_rows_per_provider(rows: list[dict[str, Any]], group_by_provider: int, group_sort_by: str, group_sort_desc: bool) -> list[dict[str, Any]]:
    """Keep at most ``group_by_provider`` rows per provider, ranked by ``group_sort_by``; a pure filter."""
    # Groups by the `id` substring before its first "/" (e.g. "openai" for "openai/gpt-5-mini").
    # Ranks each provider's rows independently by `group_sort_by`/`group_sort_desc`, keeps at most
    # `group_by_provider` of them, then flattens - a pure FILTER step, so the final `sort_by` block
    # still controls the returned list's overall order.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r.get("id", "")).split("/", 1)[0], []).append(r)
    survivors: list[dict[str, Any]] = []
    for provider_rows in grouped.values():
        survivors.extend(_ranked(provider_rows, group_sort_by, highest_first=group_sort_desc)[:group_by_provider])
    return survivors


def list_openrouter_models(
    refresh: bool = False,
    *,
    sort_by: str | None = None,
    name_contains: str | None = None,
    max_input_per_1m: float | None = None,
    max_output_per_1m: float | None = None,
    return_only_healthy: bool = True,
    min_uptime: float = 0.95,
    api_key: str | None = None,
    max_workers: int = 8,
    timeout: float = 30.0,
    health_ttl_seconds: float = 300.0,
    group_by_provider: int | None = None,
    group_sort_by: str = "output_price",
    group_sort_desc: bool = True,
) -> list[dict[str, Any]]:
    """Return OpenRouter's model catalogue with pricing, limits and (optionally) live health.

    Two-stage pipeline:

    **Stage 1 — offline catalogue filter (always)**: pulls /api/v1/models
    (no auth, free), applies ``name_contains`` / ``max_input_per_1m``.

    **Stage 2 — live health enrichment (when ``return_only_healthy=True``)**:
    fetches /api/v1/models/{id}/endpoints in parallel for every row that
    passed Stage 1, drops rows whose best upstream has an uptime below
    ``min_uptime``, and attaches a ``health`` dict to each survivor:

        row["health"] = {
            "endpoints": [
                {"provider_name", "status", "uptime_5m"/"30m"/"1d",
                 "latency_p50_ms", "latency_p95_ms", "throughput_p50_tps",
                 "context_length", "max_completion_tokens",
                 "pricing", "supported_parameters", "quantization",
                 "supports_implicit_caching"},
                ...
            ],
            "best_uptime_30m": 0.998,
            "best_latency_p50_ms": 234,
            "best_throughput_p50_tps": 89.5,
        }

    Stage 2 needs an OR API key (resolved from ``api_key`` arg, then
    ``OPENROUTER_API_KEY`` env, then ``LLMSettings``). The endpoints
    endpoint requires Bearer auth but does NOT bill against credits —
    "free" in the only sense that matters. With NO key configured, the
    function logs a warning and degrades gracefully to Stage-1-only
    output (matches old behaviour for backward compat).

    Args:
        refresh: Fetch the catalogue from /models even when the present one is
            fresh. If that fails the present one stays in use. In a running
            event loop it is not fetched (a warning says so): do it in a thread.
        sort_by: ``"input_price"`` / ``"output_price"`` / ``"context"`` /
            ``"name"`` (Stage-1 metrics, always available); or
            ``"uptime"`` / ``"latency"`` / ``"throughput"`` (Stage-2,
            from the ``health`` that ``return_only_healthy=True`` attaches).
            Context, uptime and throughput start with the highest value.
            Models for which the metric is not known come last, by name.
        name_contains: Substring filter on ``id`` (case-insensitive).
        max_input_per_1m: Filter to models with input price <= this USD/1M.
            A model without a known price, such as the router
            ``openrouter/auto``, does not pass.
        max_output_per_1m: Filter to models with output price <= this USD/1M.
            Set both ``max_input_per_1m`` and ``max_output_per_1m`` to drop
            expensive models BEFORE Stage 2 fires its per-model HTTP calls
            -- the most effective way to trim health-check work.
        return_only_healthy: When True, run Stage 2 health enrichment +
            filter. Default ``True`` because routing through a degraded
            upstream is the most common silent failure mode of meta-providers.
            Set ``False`` to skip the per-model HTTP call entirely.
        min_uptime: Minimum uptime (0.0-1.0) for a row to survive Stage 2:
            the ``best_uptime_30m``, and for a model with too little traffic
            to have one the best uptime of the last day, else of the last 5
            minutes. A model without any of them is dropped, unless this is 0.
            Default 0.95.
        api_key: Override env-resolved key for the /endpoints calls.
        max_workers: ThreadPoolExecutor size for Stage 2 concurrent fetch.
            Default 8. Above 16 we observed 408 timeouts from OR's edge.
        timeout: Per-request HTTP timeout in seconds for Stage 2.
        health_ttl_seconds: TTL for the in-process health cache. Default 300
            (5 min) -- short enough that "model went down" detection lags
            by no more than 5 min, long enough that repeated calls in a
            tight loop reuse cache. Pass 0 to bypass cache entirely.
        group_by_provider: Cap the result to this many rows per provider
            (the ``id`` substring before its first ``"/"``, e.g. ``"openai"``
            for ``"openai/gpt-5-mini"``), ranked within each provider by
            ``group_sort_by``/``group_sort_desc`` before truncating. ``0`` or
            ``None`` (default) disables grouping entirely -- every row that
            survived the earlier filters is returned, exactly like before
            this parameter existed. Applied as a FILTER before the final
            ``sort_by`` ordering, so the returned list's overall order still
            follows ``sort_by`` (or catalogue order, if ``sort_by`` is unset)
            -- only WHICH rows survive per provider changes.
        group_sort_by: Which metric ranks rows within one provider's group
            before truncating to ``group_by_provider`` -- same field names as
            ``sort_by`` (``"input_price"``/``"output_price"``/``"context"``/
            ``"name"``/``"uptime"``/``"latency"``/``"throughput"``). Default
            ``"output_price"``. Ignored when ``group_by_provider`` is falsy.
        group_sort_desc: Direction for ``group_sort_by`` -- ``True`` (default)
            keeps the HIGHEST-ranked value per provider (e.g. the priciest
            model that still cleared ``max_output_per_1m``); ``False`` keeps
            the lowest (e.g. the cheapest per provider). Ignored when
            ``group_by_provider`` is falsy.

    Returns:
        List of dicts, which are the caller's own to change. Empty while no
        catalogue could be fetched.

    Raises:
        ValueError: ``sort_by`` or ``group_sort_by`` names no metric.

    Example:
        >>> # cheapest healthy Claude variant under $1/1M input
        >>> rows = list_openrouter_models(  # doctest: +SKIP
        ...     name_contains="claude",
        ...     max_input_per_1m=1.0,
        ...     sort_by="uptime",
        ... )
        >>> top = rows[0]  # doctest: +SKIP
        >>> print(top["id"], top["health"]["best_uptime_30m"],  # doctest: +SKIP
        ...       top["health"]["best_latency_p50_ms"], "ms p50")

        >>> # priciest-but-still-under-$1/1M-output model per provider
        >>> rows = list_openrouter_models(  # doctest: +SKIP
        ...     max_output_per_1m=1.0,
        ...     return_only_healthy=False,
        ...     group_by_provider=1,
        ...     group_sort_by="output_price",
        ...     group_sort_desc=True,
        ...     sort_by="output_price",
        ... )
    """
    if sort_by:
        _check_metric("sort_by", sort_by)
    per_provider = 0 if group_by_provider is None else group_by_provider
    if per_provider:
        _check_metric("group_sort_by", group_sort_by)
    rows = list(_fetch_models_catalogue(refresh=refresh).values())

    if name_contains:
        needle = name_contains.lower()
        rows = [r for r in rows if needle in str(r.get("id", "")).lower()]

    if max_input_per_1m is not None:
        rows = [r for r in rows if _price_per_1m(r, "prompt") <= max_input_per_1m]

    if max_output_per_1m is not None:
        rows = [r for r in rows if _price_per_1m(r, "completion") <= max_output_per_1m]

    if return_only_healthy and rows:
        key = _pkg()._resolve_or_api_key(api_key)
        if not key:
            logger.warning(
                "list_openrouter_models(return_only_healthy=True) needs an "
                "OpenRouter API key (env OPENROUTER_API_KEY or api_key=); "
                "skipping health filter -- returning Stage-1 results."
            )
        else:
            rows = _enrich_with_health(
                rows, key, min_uptime, max_workers, timeout, health_ttl_seconds,
            )

    if per_provider:
        rows = _top_rows_per_provider(rows, per_provider, group_sort_by, group_sort_desc)

    if sort_by:
        rows = _ranked(rows, sort_by, highest_first=sort_by in _HIGHEST_FIRST)
    # The rows belong to the caches that every price and limit is read from, down to the last nested dict.
    return copy.deepcopy(rows)
