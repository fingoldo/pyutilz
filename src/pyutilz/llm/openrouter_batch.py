"""OpenRouter Batch API client: asynchronous, discounted (~50%) bulk chat completions.

OpenRouter's Batch API (https://openrouter.ai/docs/batch-quickstart) is a real async job API,
not a slow synchronous tier:

* ``POST /api/v1/batches`` with ``{endpoint, model, [provider], [completion_window], requests}``
  answers ``202`` and ``status: "validating"``; ``requests`` is an inline array of
  ``{custom_id, body}`` (``body`` is an ordinary chat-completions request without ``model``).
* ``GET /api/v1/batches/{id}`` is polled until a terminal status (``completed``, ``failed``,
  ``expired``, ``cancelled``); the finished batch carries ``results`` inline, each holding
  exactly one of ``response`` (``{status_code, body}``) or ``error``.
* Only ``completion_window="24h"`` is accepted. Of the routing preferences ``provider.only`` and
  ``provider.allow_fallbacks`` are, ``order`` and ``sort`` are not. Streaming is rejected.

A submitted batch is paid work, so the job id is written to ``state_path`` (atomically) the
moment the submit returns, before anything else can fail; ``run()`` resumes an existing job from
that file instead of submitting a second, duplicate paid batch.

Three more ways a second paid batch could be submitted, or another job's answers be taken for ours, are closed:

* **A resumed job is checked against the requests.** The state file stores :func:`request_hash`, a sha256 over the
  whole submit payload (model, routing, every body); ``run()`` refuses (:class:`BatchStateMismatchError`) to wait on a
  job submitted for other bodies, whose answers would otherwise be read as answers to these.
* **A submit is idempotent across a client-side failure.** Before the POST a ``submitting`` marker with the request
  hash is written; a POST that timed out or died on the wire may still have created the batch. A later ``run()`` that
  finds the marker lists the batches of that time and adopts the one created for this model and request count inside the
  submit's window. When none matches it looks again until the window is over, because a batch can be listed later than it
  is accepted, and then submits; when several do, or the listing cannot be read, it refuses rather than pay twice. A POST
  the server answered with a 4xx, or that never left this machine, created nothing, and its marker is removed.
* **An adopted batch is looked at once more when it has ended.** The listing does not say which requests a batch holds, so
  that of another job with the same model and size, sent at the same time, can be taken for ours. Its results then name
  other requests: it is given back, and the job goes on by itself. That needs request ids which mean something; ids that
  only count (0, 1, 2) are the same in every job.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.core import jsonlib
from pyutilz.core.atomic_write import replace_content
from pyutilz.core.env_number import finite_float
from pyutilz.llm import _reasoning
from pyutilz.llm._client_errors import is_unsendable, raise_provider_error, section
from pyutilz.llm._openai_compat_http import (
    _INTERRUPTED_FINISH_REASONS,
    content_text,
    error_message,
    error_object,
    first_choice,
    parse_retry_after,
    reason_excerpt,
    status_is_transient,
    read_count,
)
from pyutilz.llm._tls import need_httpx, tls_context
from pyutilz.llm.config import resolve_api_key
from pyutilz.llm.exceptions import LLMProviderError
from pyutilz.text.secrets_scrub import log_excerpt

logger = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
TERMINAL_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})
CHAT_ENDPOINT = "/v1/chat/completions"


class OpenRouterBatchError(LLMProviderError, RuntimeError):
    """A batch-level failure: rejected submit, terminal non-completed status, or deadline hit.

    Rooted at ``LLMProviderError`` so ``except LLMProviderError`` catches it like every other provider failure; the
    ``RuntimeError`` base keeps existing ``except RuntimeError`` callers working. When the server refused a request,
    ``details`` has the ``status_code`` and the pause it asked for, ``retry_after_s`` (None when it named none).
    """


class BatchStateMismatchError(OpenRouterBatchError):
    """The persisted job was submitted for other requests (model, routing or bodies) than the ones now passed."""


#: Seconds before the ``submitting`` marker's time a listed batch may have been created and still be this submit's
#: (clock skew between us and the server), and after it (the POST's own timeout plus server-side queueing).
SUBMIT_MATCH_BEFORE_S = 120.0
SUBMIT_MATCH_AFTER_S = 900.0

#: Seconds between two looks at the listing while the batch of an interrupted submit may still show up in it.
_LISTING_POLL_S = 60.0
#: For so many seconds a completed batch may be without its results. They are written after its status, and until then ``results`` is null.
_RESULTS_GRACE_S = 900.0


@dataclass(frozen=True)
class BatchRequest:
    """One request of a batch. ``body`` is a chat-completions body (messages, max_tokens, ...)."""

    custom_id: str
    body: Mapping[str, Any]


@dataclass
class BatchResult:
    """Per-request outcome, keyed back to the caller by ``custom_id``."""

    custom_id: str
    text: str | None = None
    reasoning: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    status_code: int | None = None
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        """True when the answer was cut off by ``max_tokens`` (``finish_reason == "length"``); ``text`` is then partial."""
        return self.finish_reason == "length"

    @property
    def ok(self) -> bool:
        """True when the request produced a COMPLETE text and no error; a truncated answer is not ok (see ``truncated``), and neither is a blank one."""
        return self.error is None and self.text is not None and self.text.strip() != "" and not self.truncated


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as JSON through a temporary file and a rename, so a crash never leaves a half-written file.

    On disk before it returns (``fsync``): without the id in this file a batch that is paid for cannot be found again.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_content(path, jsonlib.dumps_bytes(payload, indent=True, sort_keys=True), fsync=True)


def load_job_state(state_path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Return the persisted job state (``{"batch_id", "model", "custom_ids", ...}``) or None."""
    p = Path(state_path)
    if not p.exists():
        return None
    data = jsonlib.loads(p.read_bytes())
    return data if isinstance(data, dict) else None


def build_submit_payload(
    model: str,
    requests: Sequence[BatchRequest],
    *,
    endpoint: str = CHAT_ENDPOINT,
    provider_only: Sequence[str] | None = None,
    completion_window: str = "24h",
) -> dict[str, Any]:
    """Build the submit body. Key order matters: the docs require ``requests`` to come last. ``provider_only`` may be the name of one provider."""
    if not requests:
        raise ValueError("a batch needs at least one request")
    ids = [r.custom_id for r in requests]
    dupes = sorted({i for i in ids if ids.count(i) > 1}) if len(set(ids)) != len(ids) else []
    if dupes:
        raise ValueError(f"custom_id values must be unique within a batch; duplicated: {dupes[:5]}")
    payload: dict[str, Any] = {"endpoint": endpoint, "model": model}
    if provider_only:
        payload["provider"] = {"only": [provider_only] if isinstance(provider_only, str) else list(provider_only)}
    payload["completion_window"] = completion_window
    reqs = []
    for r in requests:
        body = dict(r.body)
        if body.get("stream"):
            raise ValueError(f"request {r.custom_id!r}: streaming is not supported by the Batch API")
        body.pop("model", None)  # the batch-level model is the only one honoured
        reqs.append({"custom_id": r.custom_id, "body": body})
    payload["requests"] = reqs
    return payload


def request_hash(
    model: str,
    requests: Sequence[BatchRequest],
    *,
    endpoint: str = CHAT_ENDPOINT,
    provider_only: Sequence[str] | None = None,
) -> str:
    """sha256 over the canonical submit payload: equal exactly when the same model, routing and bodies would be sent.

    >>> len(request_hash("m", [BatchRequest("a", {"messages": []})]))
    64
    """
    payload = build_submit_payload(model, requests, endpoint=endpoint, provider_only=provider_only)
    return hashlib.sha256(jsonlib.dumps_bytes(payload, sort_keys=True)).hexdigest()


# ── what the listing says ───────────────────────────────────────────────


def _created_at(batch: Mapping[str, Any]) -> float | None:
    """A listed batch's creation time as epoch seconds (a number or an ISO-8601 string), None when absent or unreadable. A string without an offset is UTC."""
    raw = batch.get("created_at")
    seconds = finite_float(raw)
    if seconds is not None or not isinstance(raw, str):
        return seconds
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        logger.debug("_created_at: timestamp is not ISO-8601: %s: %s", type(exc).__name__, exc)
        return None
    return (moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment).timestamp()


def _request_total(batch: Mapping[str, Any]) -> int | None:
    """How many requests a listed batch holds, when the listing says. Every batch has at least one, so a 0 says nothing."""
    total = finite_float(section(batch, "request_counts").get("total"))
    return None if total is None or total < 1 else int(total)


def _listed(page: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The batches of one page of the listing. A page without a list is an error: taken for an empty one, it would say that our batch was never created."""
    items = page.get("data", page.get("batches"))
    if not isinstance(items, list):
        raise OpenRouterBatchError(f"list batches: no list in the answer: {log_excerpt(jsonlib.dumps(page), 100)}")
    return [b for b in items if isinstance(b, dict)]


def _without_variant(model: Any) -> str:
    """``vendor/model`` of ``vendor/model:batch``: a permanent name has no variant."""
    return str(model).partition(":")[0]


def _in_doubt(model: str, count: int, why: str) -> OpenRouterBatchError:
    """The error for an interrupted submit of which nobody can say whether it created a batch: ``why`` tells the reason."""
    return OpenRouterBatchError(
        f"a submit of {count} request(s) for {model} was interrupted and {why}; "
        "it may have been created: check the dashboard, then delete the state file to submit again"
    )


# ── the answers ─────────────────────────────────────────────────────────


def _text_of(content: Any) -> str | None:
    """Message content as plain text: a string as is, a list of content parts joined by their text."""
    if content is None or isinstance(content, str):
        return content
    return content_text(content) if isinstance(content, list) else str(content)


def _why_unusable(res: BatchResult, message: Mapping[str, Any], error: dict[str, Any] | None) -> str | None:
    """Why the answer in ``res`` is no complete one, None when nothing speaks against it. A cut at ``max_tokens`` is no error, see ``truncated``."""
    if error is not None:
        return f"error beside the answer: {error_message(error)[:500]}"
    if not (res.text or "").strip():
        # OpenAI models decline in a field of their own and leave the content empty.
        refusal = message.get("refusal")
        return f"refused: {refusal}" if refusal else f"empty content (finish_reason={res.finish_reason})"
    if res.finish_reason in _INTERRUPTED_FINISH_REASONS or res.finish_reason == "content_filter":
        return f"the answer broke off (finish_reason={res.finish_reason})"
    return None


def _read_result(res: BatchResult, item: Mapping[str, Any]) -> str | None:
    """Fill ``res`` with what the ``results[]`` entry ``item`` says. The return value is the error of the request, None when its answer is complete."""
    error, response = item.get("error"), item.get("response")
    if error:
        return error if isinstance(error, str) else jsonlib.dumps(error, sort_keys=True)
    if not isinstance(response, dict):
        return "result has neither response nor error"
    status = finite_float(response.get("status_code"))
    res.status_code = None if status is None else int(status)
    body = response.get("body") or {}
    if not isinstance(body, dict):
        return f"unparseable response body: {str(body)[:200]}"
    if res.status_code is not None and not 200 <= res.status_code < 300:
        return f"HTTP {res.status_code}: {jsonlib.dumps(body.get('error', body), sort_keys=True)[:500]}"
    usage = section(body, "usage")
    res.prompt_tokens, res.completion_tokens = read_count(usage.get("prompt_tokens")), read_count(usage.get("completion_tokens"))
    res.cost_usd = finite_float(usage.get("cost"))  # one that cannot be read stays unknown: the answer beside it is paid for all the same
    choice = first_choice(body.get("choices"))
    if choice is None:
        return f"no choices in response body: {jsonlib.dumps(body.get('error', body), sort_keys=True)[:300]}"
    message = section(choice, "message")
    res.text = _text_of(message.get("content"))
    # `reasoning`, `reasoning_content` or `reasoning_details`, whichever the route used (a single field read lost the rest).
    res.reasoning = _reasoning.from_message(message)
    res.finish_reason = choice.get("finish_reason")
    # An upstream that fails after it has begun is reported beside the part of the answer that exists, in the choice or beside the choices.
    return _why_unusable(res, message, error_object(choice) or error_object(body))  # audit-exempt: default_via_or -- a boolean or a fallback for an empty value, both intended


def parse_result_item(item: Mapping[str, Any]) -> BatchResult:
    """Map one ``results[]`` entry to a ``BatchResult``; any error lands in ``.error``, never raises."""
    res = BatchResult(custom_id=str(item.get("custom_id")), raw=dict(item))
    try:
        res.error = _read_result(res, item)
    except Exception as exc:  # one odd entry must not take the answers to all the other requests with it
        logger.warning("the result of request %s cannot be read (%s: %s); it counts as failed, and the entry is in raw", res.custom_id, type(exc).__name__, exc)
        res.error = f"unreadable result: {type(exc).__name__}: {exc}"
    return res


def _result_items(batch: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The entries of a batch's ``results``. What is no entry is left out with a warning; its request then counts as missing."""
    results = batch.get("results")
    if results is None:
        return []
    items = [item for item in results if isinstance(item, dict)] if isinstance(results, list) else []
    if not isinstance(results, list) or len(items) < len(results):
        logger.warning("batch %s: part of its results is no result object and is left out: %s", batch.get("id"), log_excerpt(jsonlib.dumps(results), 200))
    return items


def parse_results(batch: Mapping[str, Any], expected_ids: Sequence[str] | None = None) -> dict[str, BatchResult]:
    """Map a finished batch's ``results`` by custom_id. Expected ids missing from the batch get an error result."""
    out: dict[str, BatchResult] = {}
    for item in _result_items(batch):
        r = parse_result_item(item)
        out[r.custom_id] = r
    for cid in expected_ids or ():
        if cid not in out:
            out[cid] = BatchResult(custom_id=cid, error=f"missing from batch results (batch status={batch.get('status')})")
    return out


# ── waiting ─────────────────────────────────────────────────────────────


def _said(exc: Exception, name: str) -> Any:
    """What came with the answer behind ``exc``: its ``status_code``, or the pause ``retry_after_s``. None when there was no answer, or no such thing in it."""
    return exc.details.get(name) if isinstance(exc, OpenRouterBatchError) else None


def _never_sent(exc: Exception) -> bool:
    """Whether the request of ``exc`` did not leave this machine, so that it cannot have created anything."""
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)) or is_unsendable(exc)


def _is_final(exc: Exception, before: Sequence[Exception]) -> bool:
    """Whether no later poll can succeed after ``exc``. ``before`` holds the errors of the polls that failed right before this one.

    A first 404 can come from a server that does not know a new batch yet. A 402, which passes for a single call when somebody adds credits, stays here:
    the batch has ended and costs more than the balance (https://openrouter.ai/docs/guides/features/batch-api/errors).
    """
    status = _said(exc, "status_code")
    if status is None:
        return is_unsendable(exc)
    if status == 404:
        return bool(before) and _said(before[-1], "status_code") == 404
    return status == 402 or not status_is_transient(status)


def _is_finished(batch: Mapping[str, Any]) -> bool:
    """Whether a batch has ended and has nothing more to give.

    A completed one whose ``results`` are null has more to come, unless they were written to a place that the caller named.
    """
    if batch.get("status") != "completed":
        return batch.get("status") in TERMINAL_STATUSES
    return batch.get("results", ()) is not None or bool(batch.get("output"))


class OpenRouterBatchClient:
    """Submit / poll / collect OpenRouter batches. ``transport`` lets tests inject ``httpx.MockTransport``."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = BASE_URL,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        need_httpx(httpx, type(self).__name__)
        stored = None
        if api_key is None:
            from pyutilz.llm.config import get_llm_settings

            stored = get_llm_settings().openrouter_api_key
        key = resolve_api_key("OpenRouter", "OPENROUTER_API_KEY", api_key, stored)
        self._client = httpx.Client(base_url=base_url, transport=transport, timeout=timeout, headers={"Authorization": f"Bearer {key}"}, verify=tls_context())
        self._sleep = sleep
        self._clock = clock

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> OpenRouterBatchClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _json(self, resp: httpx.Response, what: str) -> dict[str, Any]:
        """The response body as a dict; an HTTP error or a body that is no JSON object raises ``OpenRouterBatchError`` naming ``what``."""
        if not resp.is_success:
            details = {"status_code": resp.status_code, "retry_after_s": parse_retry_after(resp)}
            raise OpenRouterBatchError(f"{what}: HTTP {resp.status_code}: {reason_excerpt(resp)}", details=details)
        try:
            data = resp.json()
        except ValueError as exc:  # the page of a proxy or of a maintenance, served with status 200
            raise OpenRouterBatchError(f"{what}: the answer is no JSON: {log_excerpt(resp.text, 100)}") from exc
        if not isinstance(data, dict):
            raise OpenRouterBatchError(f"{what}: non-object response")
        return data

    def _get(self, path: str, what: str, **params: Any) -> dict[str, Any]:
        """The JSON object at ``path``. A connection that fails raises the error of httpx, as an ``LLMProviderError`` too."""
        try:
            resp = self._client.get(path, params=params or None)
        except httpx.HTTPError as exc:
            raise_provider_error(exc)
        return self._json(resp, what)

    def submit(
        self,
        model: str,
        requests: Sequence[BatchRequest],
        *,
        state_path: str | os.PathLike[str] | None = None,
        provider_only: Sequence[str] | None = None,
        endpoint: str = CHAT_ENDPOINT,
        extra_state: Mapping[str, Any] | None = None,
    ) -> str:
        """Submit and return the batch id; with ``state_path`` the id is persisted before returning.

        With ``state_path`` a ``submitting`` marker (the request hash, no id) is written BEFORE the POST, so a POST that
        fails on our side without an answer leaves the evidence that a paid batch may exist (module docstring). A 4xx
        answer created nothing and removes it, and so does a connection that was never made. ``extra_state`` is stored in
        the state file as well (a caller's own identity of the job, which the caller checks on resume).
        """
        payload = build_submit_payload(model, requests, endpoint=endpoint, provider_only=provider_only)
        digest = request_hash(model, requests, endpoint=endpoint, provider_only=provider_only)
        base = {**(extra_state or {}), "model": model, "custom_ids": [r.custom_id for r in requests], "request_hash": digest}
        path = Path(state_path) if state_path is not None else None
        request = self._client.build_request("POST", "/batches", json=payload)  # before the marker: a body that is no JSON raises here
        if path is not None:
            _atomic_write_json(path, {**base, "status": "submitting", "submitting_at": time.time()})
        try:
            resp = self._client.send(request)
        except httpx.HTTPError as exc:  # no answer: the batch may exist, so the marker stays for recover_submit
            if path is not None and _never_sent(exc):
                path.unlink(missing_ok=True)
            raise OpenRouterBatchError(f"submit of {len(requests)} request(s) for {model} got no answer ({exc}); a rerun resolves it") from exc
        if path is not None and 300 <= resp.status_code < 500:
            path.unlink(missing_ok=True)  # refused outright: nothing was created, so nothing can be paid twice
        data = self._json(resp, "submit")
        batch_id = data.get("id")
        if not batch_id:
            raise OpenRouterBatchError(f"submit: no batch id in response: {str(data)[:300]}")
        if path is not None:
            _atomic_write_json(path, {**base, "batch_id": batch_id, "status": "submitted", "submitted_at": time.time()})
        logger.info("OpenRouter batch %s submitted: %d requests, model=%s", batch_id, len(requests), model)
        return str(batch_id)

    def _listing(self, **params: Any) -> dict[str, Any]:
        """One page of ``GET /batches``."""
        return self._get("/batches", "list batches", **params)

    def list_batches(self, limit: int = 100) -> list[dict[str, Any]]:
        """The most recent batch jobs that this key can see (``GET /batches``), in the server's order: at most ``limit``, of which OpenRouter takes 1 to 100."""
        return _listed(self._listing(limit=int(limit)))

    def _created_between(self, first: float, last: float) -> list[dict[str, Any]]:
        """Every listed batch created from ``first`` to ``last``, and those whose time cannot be read. Each page names the start of the next one."""
        # OpenRouter leaves the two bounds themselves out, and a creation time is in whole seconds.
        params: dict[str, Any] = {"limit": 100, "created_after": max(0, math.floor(first) - 1), "created_before": max(0, math.ceil(last)) + 1}
        found: list[dict[str, Any]] = []
        followed: set[str] = set()
        while True:
            page = self._listing(**params)
            for batch in _listed(page):
                created = _created_at(batch)
                if created is None or first <= created <= last:
                    found.append(batch)
            if not page.get("has_more"):
                return found
            last_id = page.get("last_id")
            if not isinstance(last_id, str) or last_id in followed:
                raise OpenRouterBatchError(f"list batches: there are more of them, but the answer does not say from where (last_id={last_id!r})")
            followed.add(last_id)
            params["after"] = last_id

    def _names_of(self, model: str) -> set[str]:
        """The names of ``model`` at OpenRouter, without a variant: the one that a request gives, and the permanent one."""
        known = section(self._get(f"/model/{model}", f"look up {model}"), "data")
        names = {_without_variant(name) for name in (known.get("id"), known.get("canonical_slug")) if name}
        if not names:
            raise OpenRouterBatchError(f"look up {model}: the answer has no name")
        return names

    def _of_model(self, model: str, batches: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Those of ``batches`` that run ``model``.

        A batch is listed under the permanent name of its model, ``anthropic/claude-haiku-5.5-20261007`` for one that was submitted for
        ``anthropic/claude-haiku-5.5``. The two can be quite different, so OpenRouter is asked for them as soon as a name is not the one that was submitted.
        """
        nameless = [b.get("id") for b in batches if not b.get("model")]
        if nameless:
            raise OpenRouterBatchError(f"list batches: no model is named for {nameless}")
        names = {_without_variant(model)}
        if any(_without_variant(b["model"]) not in names for b in batches):
            names |= self._names_of(model)
        return [b for b in batches if _without_variant(b["model"]) in names]

    def _batches_of_submit(self, model: str, count: int, since: float, foreign: Sequence[str]) -> list[dict[str, Any]]:
        """The listed batches that a submit of ``count`` requests at ``since`` can have created. ``foreign`` are known to belong to other jobs."""
        try:
            listed = self._created_between(since - SUBMIT_MATCH_BEFORE_S, since + SUBMIT_MATCH_AFTER_S)
            return self._of_model(model, [b for b in listed if _request_total(b) in (None, count) and b.get("id") not in foreign])
        except (httpx.HTTPError, OpenRouterBatchError) as exc:
            raise _in_doubt(model, count, f"the batch list cannot be read ({exc})") from exc

    def _found_in_time(self, model: str, count: int, since: float, foreign: Sequence[str]) -> list[dict[str, Any]]:
        """The batches of :meth:`_batches_of_submit`. While there are none, and the window of the submit is open, the listing is read again once a minute."""
        left = min(since + SUBMIT_MATCH_AFTER_S - time.time(), SUBMIT_MATCH_AFTER_S)
        found = self._batches_of_submit(model, count, since, foreign)
        if not found and left > 0:
            logger.warning("no batch of the interrupted submit for %s is listed yet; the list is read again for up to %.0f s before a new submit", model, left)
        while not found and left > 0:
            self._sleep(min(left, _LISTING_POLL_S))
            left -= _LISTING_POLL_S
            try:
                found = self._batches_of_submit(model, count, since, foreign)
            except OpenRouterBatchError as exc:
                if left <= 0:
                    raise
                logger.debug("a look for the batch of the interrupted submit failed, there will be another one: %s", exc)
        return found

    def recover_submit(self, model: str, requests: Sequence[BatchRequest], state: Mapping[str, Any]) -> str | None:
        """The id of the batch an interrupted submit (a ``submitting`` marker) created, or None when it created none.

        Adopted: the one listed batch of ``model`` created inside the submit's window, with this request count when the
        listing gives one. (The submit carries no ``metadata``: the batch docs list only ``endpoint``, ``model``,
        ``requests``, ``provider`` and ``completion_window``, verified 2026-09-26, so a listed hash can never be ours.)
        While the window is open None would be too early an answer, because an accepted batch takes a moment to be listed:
        the listing is then read once a minute until the window closes, up to ``SUBMIT_MATCH_AFTER_S`` seconds.

        Several matches, a listing that cannot be read, a batch in it without a readable time, and a marker without one
        raise: submitting again could pay for the same requests twice.
        """
        count, since = len(requests), finite_float(state.get("submitting_at"))
        if since is None:
            raise _in_doubt(model, count, "its marker does not say when")
        matches = self._found_in_time(model, count, since, state.get("foreign_batch_ids") or [])
        if len(matches) > 1:
            ids = [str(b.get("id")) for b in matches]
            raise OpenRouterBatchError(f"an interrupted submit for {model} matches {len(matches)} listed batches {ids}; resolve it by hand")
        if not matches:
            logger.info("an interrupted submit for %s created no batch; submitting it now", model)
            return None
        batch_id = matches[0].get("id")
        if not batch_id or _created_at(matches[0]) is None:
            raise _in_doubt(model, count, f"batch {batch_id} in the list has no readable id or creation time")
        logger.warning("an interrupted submit had created batch %s; adopting it instead of submitting again", batch_id)
        return str(batch_id)

    def get(self, batch_id: str) -> dict[str, Any]:
        """The current state of one batch job, results included once it has finished."""
        return self._get(f"/batches/{batch_id}", f"get {batch_id}")

    def _poll(self, batch_id: str, failures: list[Exception]) -> dict[str, Any] | None:
        """The batch as it is now, or None when this poll got no answer that tells. ``failures`` keeps the errors since the last good poll.

        What no later poll can change is raised, see :func:`_is_final`.
        """
        try:
            batch = self.get(batch_id)
            if not isinstance(batch.get("status"), str):
                raise OpenRouterBatchError(f"get {batch_id}: the answer is no batch: {log_excerpt(jsonlib.dumps(batch), 200)}")
        except (httpx.HTTPError, OpenRouterBatchError) as exc:
            if _is_final(exc, failures):
                raise
            # One warning per outage: the first failed poll warns, the rest of the same run of failures go to debug.
            failures.append(exc)
            log = logger.warning if len(failures) == 1 else logger.debug
            log("poll of batch %s failed (%d in a row), will retry: %s", batch_id, len(failures), exc)
            return None
        failures.clear()
        return batch

    def wait(
        self,
        batch_id: str,
        *,
        deadline_s: float = 26 * 3600.0,
        initial_interval_s: float = 10.0,
        max_interval_s: float = 300.0,
        backoff: float = 1.5,
        on_poll: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll with jittered exponential backoff until a terminal status or the wall-clock deadline.

        Transient HTTP/network errors while polling are logged and retried: the job lives server-side
        and a lost poll must never abandon it. Raises ``OpenRouterBatchError`` on deadline (the job is
        NOT cancelled; the persisted id lets a later run pick it up), and at once for an answer that no
        later poll can change: a wrong key, a batch that does not exist or whose results are deleted, a
        balance that does not cover it.

        Most providers end a batch after 24 hours at the latest, which the default deadline covers.
        Google AI Studio takes up to 48 and Google Vertex up to 96: a job for them needs a longer one.
        """
        start = self._clock()
        interval = initial_interval_s
        failures: list[Exception] = []
        completed_at: float | None = None
        while True:
            batch = self._poll(batch_id, failures)
            if batch is not None and on_poll is not None:
                on_poll(batch)
            if batch is not None and _is_finished(batch):
                return batch
            elapsed = self._clock() - start
            if batch is not None and batch["status"] == "completed":  # its results are being written, which is a matter of moments
                if completed_at is None:
                    completed_at, interval = elapsed, initial_interval_s
                late = elapsed - completed_at
                if late >= _RESULTS_GRACE_S:
                    raise OpenRouterBatchError(f"batch {batch_id} is completed, but has no results {late:.0f}s later; another run can collect them")
            if elapsed >= deadline_s:
                why = f"; the last poll failed: {failures[-1]}" if failures else ""
                raise OpenRouterBatchError(f"batch {batch_id} not finished after {elapsed:.0f}s (deadline {deadline_s:.0f}s){why}")
            pause = interval * random.uniform(0.9, 1.1)
            asked = _said(failures[-1], "retry_after_s") if failures else None
            if asked is not None:
                pause = max(pause, min(asked, max_interval_s))
            self._sleep(min(pause, max(0.0, deadline_s - elapsed)))
            interval = min(interval * backoff, max_interval_s)

    def _persisted_batch(
        self, model: str, requests: Sequence[BatchRequest], state_path: str | os.PathLike[str], provider_only: Sequence[str] | None
    ) -> str | None:
        """The batch of the job persisted at ``state_path``, or None when there is none to resume and the requests are to be submitted."""
        state = load_job_state(state_path)
        if not state or not (state.get("batch_id") or state.get("status") == "submitting"):
            return None
        stored_hash = state.get("request_hash")
        if (
            state.get("model") != model
            or list(state.get("custom_ids") or []) != [r.custom_id for r in requests]
            or (stored_hash is not None and stored_hash != request_hash(model, requests, provider_only=provider_only))
        ):
            raise BatchStateMismatchError(
                f"state file {state_path} holds batch {state.get('batch_id')} for a different model/request set; "
                "collect or delete it before submitting a new batch"
            )
        if state.get("batch_id"):
            logger.info("resuming OpenRouter batch %s from %s", state["batch_id"], state_path)
            return str(state["batch_id"])
        batch_id = self.recover_submit(model, requests, state)
        if batch_id is not None:
            _atomic_write_json(Path(state_path), {**state, "batch_id": batch_id, "status": "submitted", "submitted_at": time.time(), "adopted": True})
        return batch_id

    def _given_back(self, batch: Mapping[str, Any], requests: Sequence[BatchRequest], state_path: str | os.PathLike[str]) -> bool:
        """Whether an adopted ``batch`` answers requests of another job. The state file is then the marker of the interrupted submit again, with its id."""
        state = load_job_state(state_path)
        if not state or not state.get("adopted"):
            return False
        ours = {r.custom_id for r in requests}
        others = [item.get("custom_id") for item in _result_items(batch) if str(item.get("custom_id")) not in ours]
        if not others:
            return False
        batch_id = state["batch_id"]
        logger.warning("batch %s, adopted for an interrupted submit, answers requests of another job (%s, ...); going on without it", batch_id, others[0])
        marker = {name: value for name, value in state.items() if name not in ("batch_id", "submitted_at", "adopted")}
        _atomic_write_json(Path(state_path), {**marker, "status": "submitting", "foreign_batch_ids": [*(state.get("foreign_batch_ids") or []), batch_id]})
        return True

    def run(
        self,
        model: str,
        requests: Sequence[BatchRequest],
        *,
        state_path: str | os.PathLike[str],
        provider_only: Sequence[str] | None = None,
        deadline_s: float = 26 * 3600.0,
        initial_interval_s: float = 10.0,
        max_interval_s: float = 300.0,
        on_poll: Callable[[Mapping[str, Any]], None] | None = None,
        extra_state: Mapping[str, Any] | None = None,
    ) -> dict[str, BatchResult]:
        """Submit (or resume the job persisted at ``state_path``), wait, and map results by custom_id.

        A persisted job is resumed only for the same model, request ids and request hash (module docstring),
        otherwise :class:`BatchStateMismatchError`; a ``submitting`` marker is resolved by :meth:`recover_submit`.
        A terminal status other than ``completed`` still returns whatever results exist, with the
        missing ids carrying an error. The state file is kept; the caller deletes it once it has
        stored the results. ``deadline_s`` counts for each batch that is waited for, see :meth:`wait`.
        """
        while True:
            batch_id = self._persisted_batch(model, requests, state_path, provider_only)
            if batch_id is None:
                batch_id = self.submit(model, requests, state_path=state_path, provider_only=provider_only, extra_state=extra_state)
            final = self.wait(batch_id, deadline_s=deadline_s, initial_interval_s=initial_interval_s, max_interval_s=max_interval_s, on_poll=on_poll)
            if not self._given_back(final, requests, state_path):
                break
        if final.get("status") != "completed":
            logger.warning("batch %s ended with status=%s error=%s", batch_id, final.get("status"), final.get("error"))
        return parse_results(final, [r.custom_id for r in requests])
