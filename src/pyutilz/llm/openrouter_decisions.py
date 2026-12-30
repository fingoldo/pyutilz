"""OpenRouter decisions client for System One models such as TypeSafe's Jev.

Jev does not generate text. It takes a free-form ``state`` and a map of typed questions and returns one typed
answer per question with probabilities attached. It is served on its own endpoint, not chat completions:

* ``POST https://openrouter.ai/api/v1/decisions`` with ``{model, state, questions}``. It began as ``/api/alpha/decisions``, and the
  documentation asks to move on from there: the body and the answers are the same (https://openrouter.ai/docs/guides/features/decisions).
* ``questions`` maps an id to a judgment or to a value question. Judgments: ``noul`` (yes/no, ``criteria: {"true", "false"}``),
  ``choice`` (``criteria: {label: description}``), ``score`` (``criteria: [low, ..., high]``), ``box`` (where in a picture, Jev only) and
  ``multi_choice`` (every option that applies, Ant Digital only). Value questions: ``extract_*`` and ``multi_extract_*``, see ``ExtractQuestion``,
  ``EstimateQuestion`` and ``ForecastQuestion``.
* Files: ``image_part`` and its siblings make an item of ``state``, which judgments read; ``assets`` holds files by a key that the state or a question
  names, and is the only way for value questions. What a model is documented not to take raises ``ValueError`` before anything is sent, see ``_decision_media``.
* No model takes everything. A type that the model cannot serve is an HTTP 400, whose ``accepted_question_types`` say what it takes;
  ``list_models`` names the models.
* ``usage`` carries ``input_tokens`` / ``output_tokens`` / ``cost``, not chat's ``prompt_tokens``.

Answer shapes, taken from a live call on 2026-09-25 against ``typesafe/jev-1.13`` (snapshot
``typesafe/jev-1.13-20260917``). Where they differ from the published docs, the live shape wins:

* ``choice``: ``{"type": "choice", "choice": label, "probabilities": {label: p}, "confidence": c}``, as documented.
* ``noul``: ``{"type": "noul", "noul": 0.58}``. The value is the probability of ``true``, not a boolean, and the
  answer has no ``probabilities``. Since then the documentation shows a ``confidence`` beside it, which is read when it comes.
* ``score``: ``{"type": "score", "score": 0.85, "legend": {"0": level, ...}, "probabilities": {"0": p, ...},
  "confidence": c}``. ``score`` is the probability-weighted mean level index (a float), not a 0-based index.

Not every provider returns ``probabilities``. One that declines a question answers it with ``{"type": "refusal"}``; ``DecisionResult.refused`` names it.

To read a number that is printed in a picture, ask a ``ChoiceQuestion`` over the possible numbers, or an ``ExtractQuestion`` for one cell at a time: lists of
cells came back with items repeated or left out (measured on tables of medical articles, 2026-12-30).

``DecisionResult.missing`` names every question without a usable answer: one that the model left out or declined, and one whose
answer does not fit it, a label that was never offered for instance. Callers treat it as an abstain.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from tenacity.wait import wait_base

httpx: Any
try:
    import httpx  # type: ignore[no-redef]
except ImportError:  # optional extra 'llm': absent in a core-only install
    httpx = None

from pyutilz.core.env_number import finite_float
from pyutilz.llm._decision_answers import (
    BoxAnswer,
    DecisionAnswer,
    EstimateAnswer,
    ExtractedAnswer,
    _float_map,
    _opt_float,
    parse_box,
    parse_extracted,
    parse_multi_choice,
)
from pyutilz.llm._decision_media import (
    MediaPart,
    audio_part,
    check_media,
    file_part,
    holds_media,
    image_part,
    media_limits,
    strings_in,
    video_part,
    wire_assets,
    wire_media,
)
from pyutilz.llm._decision_models import MODEL_QUERIES, DecisionModel, merge_models
from pyutilz.llm._decision_questions import (
    JUDGMENTS,
    MAX_CHOICE_OPTIONS,
    MAX_SCORE_LEVELS,
    VALUE_QUESTIONS,
    BoxQuestion,
    ChoiceQuestion,
    EstimateQuestion,
    ExtractQuestion,
    ForecastQuestion,
    MultiChoiceQuestion,
    NoulQuestion,
    Question,
    ScoreQuestion,
)
from pyutilz.llm.config import resolve_api_key
from pyutilz.llm.exceptions import LLMProviderError
from pyutilz.llm._client_errors import is_transport_error, may_have_been_served, raise_provider_error
from pyutilz.llm._descriptors import PerLoopHTTPClient, close_clients
from pyutilz.llm._retry import log_retry
from pyutilz.llm._retry import retry_wait as _shared_retry_wait
from pyutilz.llm._openai_compat_http import error_message, error_object, error_status, parse_retry_after, reason_excerpt, status_is_transient, read_count
from pyutilz.llm._tls import need_httpx, tls_context
from pyutilz.text.secrets_scrub import log_excerpt

logger = logging.getLogger(__name__)

__all__ = [
    "BASE_URL",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT_S",
    "MAX_CHOICE_OPTIONS",
    "MAX_RETRY_AFTER_S",
    "MAX_SCORE_LEVELS",
    "RETRYABLE_STATUSES",
    "BoxAnswer",
    "BoxQuestion",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionModel",
    "DecisionResult",
    "EstimateAnswer",
    "EstimateQuestion",
    "ExtractQuestion",
    "ExtractedAnswer",
    "ForecastQuestion",
    "MediaPart",
    "MultiChoiceQuestion",
    "NoulQuestion",
    "OpenRouterDecisionsClient",
    "OpenRouterDecisionsError",
    "Question",
    "ScoreQuestion",
    "State",
    "audio_part",
    "build_payload",
    "file_part",
    "image_part",
    "parse_answer",
    "parse_response",
    "video_part",
]

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "typesafe/jev-1.13"
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_MAX_ATTEMPTS = 5
#: The statuses after which the request is sent again: those of all clients of this package, but for two. An empty account (402) is reported at once,
#: because a decision is wanted within seconds, and here a conflict (409) means an ``Idempotency-Key`` that was used before, which stays so.
RETRYABLE_STATUSES = frozenset(status for status in range(400, 600) if status_is_transient(status) and status not in (402, 409))
#: The longest pause that a ``Retry-After`` can ask for: a call with a timeout of seconds must not hold its worker for hours.
MAX_RETRY_AFTER_S = 120.0


class OpenRouterDecisionsError(LLMProviderError, RuntimeError):
    """A failed decisions call: an HTTP error with OpenRouter's ``{"error": {"code", "message"}}`` envelope, or a bad body.

    Rooted at ``LLMProviderError`` (with ``RuntimeError`` kept for existing callers) so the domain root catches it.

    Keeps the HTTP status, the envelope's ``code``, the raw body and the server's ``Retry-After`` next to the message.

    Args:
        message: human-readable error message.
        status_code: HTTP status code of the failed response, if any.
        code: ``code`` value from the OpenRouter error envelope, if any.
        raw: raw response body, if any.
        retry_after_s: ``Retry-After`` value from the server, in seconds, if any.
    """

    def __init__(self, message: str, *, status_code: Optional[int] = None, code: Any = None, raw: Any = None, retry_after_s: Optional[float] = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.raw = raw
        self.retry_after_s = retry_after_s

    @property
    def retryable(self) -> bool:
        """True for what may pass: timeouts, rate limits and upstream failures, and an answer that cannot be read."""
        return self.status_code in RETRYABLE_STATUSES or self.unreadable

    @property
    def accepted_question_types(self) -> List[str]:
        """The question types that the model does take, when the call failed because it cannot serve one that was asked; empty for every other error."""
        error = self.raw.get("error") if isinstance(self.raw, Mapping) else None
        metadata = error.get("metadata") if isinstance(error, Mapping) else None
        accepted = metadata.get("accepted_question_types") if isinstance(metadata, Mapping) else None
        return [str(t) for t in accepted] if isinstance(accepted, list) else []

    @property
    def unreadable(self) -> bool:
        """True when the server reported a success, but the body is no JSON object: the page of a proxy, or an answer that was cut off."""
        return self.status_code is not None and 200 <= self.status_code < 300


# String forward references: a runtime alias is evaluated even under `from __future__ import annotations`, and
# collections.abc classes are not subscriptable on Python 3.8 (collection error on every 3.8 CI leg).
State = Union[str, MediaPart, "Mapping[str, Any]", "Sequence[Union[str, MediaPart, Mapping[str, Any]]]"]


@dataclass(frozen=True)
class DecisionResult:
    """A parsed decisions response. ``missing`` lists asked ids with no usable answer (treat as abstain), ``refused`` those of them that the provider declined.

    ``truncated`` says whether the model read only the beginning of the state, and ``state_text`` is the text that spans point into, when it was asked for;
    both come with value questions only.
    """

    answers: Dict[str, DecisionAnswer]  # audit-exempt: unread_declared_field -- part of the result, read by the caller
    missing: List[str]
    model: str
    generation_id: str
    provider: str
    input_tokens: int
    output_tokens: int  # audit-exempt: unread_declared_field -- part of the result, read by the caller
    cost_usd: Optional[float]
    latency_s: float  # audit-exempt: unread_declared_field -- part of the result, read by the caller
    raw: Dict[str, Any] = field(default_factory=dict)
    refused: List[str] = field(default_factory=list)  # audit-exempt: unread_declared_field -- part of the result, read by the caller
    truncated: Optional[bool] = None
    state_text: Optional[str] = None  # audit-exempt: unread_declared_field -- part of the result, read by the caller

    @property
    def cost_reported(self) -> bool:
        """True when the response carried ``usage.cost``; a reported 0.0 is a real zero bill, None is unknown."""
        return self.cost_usd is not None


def build_payload(
    model: str,
    state: Optional[State],
    questions: Mapping[str, Question],
    *,
    allow_moving_alias: bool = False,
    assets: Optional[Mapping[str, MediaPart]] = None,
    reference_date: Union[str, date, None] = None,
    provider: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the request body, raising ``ValueError``/``TypeError`` on any limit violation before a call is spent.

    Args:
        model: model id.
        state: what is judged or read. It may be empty or None when there are ``assets`` and every question extracts a value: the files are then what is read.
        questions: the questions by id. Letters, digits, ``_`` and ``-``, 64 of them at most, make an id that every model takes.
        allow_moving_alias: allows a model such as ``~typesafe/jev-latest``, which is another model from time to time.
        assets: files by key. Each key has to stand in the state or a question. On most models that is an item of the ``state`` list which is the key and
            nothing else; Jev and Microsoft-Decision find it inside a longer text too.
        reference_date: the day from which dates without a year are read.
        provider: OpenRouter's routing preferences, and settings of a provider under ``options``.
    """
    _check_model_id(model, allow_moving_alias)
    if not questions:
        raise ValueError("at least one question is required")
    parts: List[Tuple[MediaPart, int]] = []
    values = [isinstance(q, VALUE_QUESTIONS) for q in questions.values()]
    read_as_files = bool(assets) and all(values) and (state is None or (isinstance(state, str) and not state.strip()))
    payload: Dict[str, Any] = {"model": model}
    if not read_as_files:
        payload["state"] = _wire_state(state, parts)
    payload["questions"] = _wire_questions(questions)
    _check_places_of_media(model, holds_media(payload.get("state")), bool(assets), questions, parts)
    if assets:
        wire_questions = [{k: v for k, v in q.items() if k != "type"} for q in payload["questions"].values()]
        texts = [*strings_in(payload.get("state")), *strings_in(wire_questions)]
        payload["assets"] = wire_assets(assets, texts, judgments_only=not any(values), unnamed_ok=read_as_files)
    check_media(model, [part for part, _ in parts] + list((assets or {}).values()))
    if reference_date is not None:
        payload["reference_date"] = _iso_day(reference_date)
    if provider is not None:
        payload["provider"] = dict(provider)
    return payload


def _check_model_id(model: str, allow_moving_alias: bool) -> None:
    """Refuse an empty id, and an alias that is another model from time to time unless the caller wants one."""
    if not model:
        raise ValueError("model is required")
    if model.startswith("~") and not allow_moving_alias:
        raise ValueError(f"{model!r} is a moving alias; pin a version such as {DEFAULT_MODEL!r} or pass allow_moving_alias=True")


def _check_places_of_media(model: str, in_state: bool, has_assets: bool, questions: Mapping[str, Question], parts: Sequence[Tuple[MediaPart, int]]) -> None:
    """Refuse media where the questions or the model do not read them."""
    if in_state and any(isinstance(q, VALUE_QUESTIONS) for q in questions.values()):
        raise ValueError("questions that extract a value do not read media in the state; pass the files as assets")
    if not in_state and not has_assets and any(isinstance(q, BoxQuestion) for q in questions.values()):
        raise ValueError("a box question needs a picture in the state or among the assets")
    if any(depth > 1 and (part.kind != "image" or not media_limits(model).nested) for part, depth in parts):
        raise ValueError(f"{model} reads media only as an item of the state list, not inside an object")


def _iso_day(day: Union[str, date]) -> str:
    """A day as ``YYYY-MM-DD``; ``ValueError`` for a text that is none."""
    return (date.fromisoformat(day) if isinstance(day, str) else day).strftime("%Y-%m-%d")


def _is_bytes(value: object) -> bool:
    """Bytes are a sequence too, of numbers, and no state."""
    return isinstance(value, (bytes, bytearray))


def _wire_state(state: Optional[State], parts: List[Tuple[MediaPart, int]]) -> Any:
    """Validate ``state`` and return the JSON-ready form sent on the wire. The media parts in it are added to ``parts`` with their depth."""
    if state is None or isinstance(state, str):
        if state is None or not state.strip():
            raise ValueError("state must not be empty")
        return state
    if isinstance(state, (Mapping, MediaPart)):
        return wire_media(state, parts)
    if isinstance(state, Sequence) and not _is_bytes(state):
        if all(isinstance(s, (str, MediaPart, Mapping)) for s in state):
            return wire_media(list(state), parts)
        raise TypeError("the items of a state list must be strings, media parts or mappings")
    raise TypeError("state must be a string, a mapping or a sequence of strings")


def _wire_questions(questions: Mapping[str, Question]) -> Dict[str, Any]:
    """Validate each question id and type and return the ``{qid: payload}`` map sent on the wire."""
    wire_q: Dict[str, Any] = {}
    for qid, q in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"question ids must be non-empty strings, got {qid!r}")
        if not isinstance(q, (*JUDGMENTS, *VALUE_QUESTIONS)):
            raise TypeError(f"question {qid!r}: unsupported type {type(q).__name__}")
        try:
            wire_q[qid] = q.to_payload()
        except (ValueError, TypeError) as exc:
            raise type(exc)(f"question {qid!r}: {exc}") from exc
    return wire_q


def _parse_noul(item: Mapping[str, Any]) -> Optional[DecisionAnswer]:
    """A yes-or-no answer with the probability of yes."""
    p = _opt_float(item.get("noul"))
    if isinstance(item.get("noul"), bool):  # the docs' boolean form, in case the live shape changes back
        p = 1.0 if item["noul"] else 0.0
    if p is None:
        return None
    conf = _opt_float(item.get("confidence"))
    return DecisionAnswer(type="noul", value=p >= 0.5, probabilities={"true": p, "false": 1.0 - p}, confidence=conf, p_true=p, raw=dict(item))


def _parse_choice(item: Mapping[str, Any]) -> Optional[DecisionAnswer]:
    """One option out of several."""
    choice = item.get("choice")
    if not isinstance(choice, str) or not choice:
        return None
    return DecisionAnswer(type="choice", value=choice, probabilities=_float_map(item.get("probabilities")), confidence=_opt_float(item.get("confidence")), raw=dict(item))


def _parse_score(item: Mapping[str, Any]) -> Optional[DecisionAnswer]:
    """A level of a scale: the most probable one, or the expected score rounded where no probabilities came."""
    probs = _float_map(item.get("probabilities"))
    legend = {str(k): str(v) for k, v in item["legend"].items()} if isinstance(item.get("legend"), Mapping) else {}
    expected = _opt_float(item.get("score"))
    if probs:
        best = max(probs.items(), key=lambda kv: kv[1])[0]
        try:
            idx = int(best)
        except ValueError as exc:
            logger.warning("parse_answer: answer index is not an integer, answer is None: %s: %s", type(exc).__name__, exc)
            return None
    elif expected is not None:
        idx = round(expected)
    else:
        return None
    conf = _opt_float(item.get("confidence"))
    return DecisionAnswer(type="score", value=idx, probabilities=probs, confidence=conf, expected_score=expected, legend=legend, raw=dict(item))


_PARSERS: Dict[str, Callable[[Mapping[str, Any]], Optional[DecisionAnswer]]] = {
    "noul": _parse_noul,
    "box": parse_box,
    "multi_choice": parse_multi_choice,
    "choice": _parse_choice,
    "score": _parse_score,
}


def parse_answer(qtype: str, item: Mapping[str, Any]) -> Optional[DecisionAnswer]:
    """Map one ``answers[id]`` object to a ``DecisionAnswer``; None when it does not carry a usable answer."""
    atype = str(item.get("type") or qtype)
    if atype.startswith(("extract_", "multi_extract_")):
        return parse_extracted(atype, item)
    parser = _PARSERS.get(atype)
    if parser is None:
        logger.warning("decisions: unknown answer type %r", atype)
        return None
    return parser(item)


def _answer_to(qid: str, question: Question, item: Any) -> Optional[DecisionAnswer]:
    """The answer to ``question`` in ``item``, None when there is none that can be used. A warning says why, unless there is simply none.

    What does not fit the question is no answer to it: the caller would look up a label that it never offered, or a level that does not exist.
    """
    if not isinstance(item, Mapping):
        return None
    if item.get("type") == "refusal":
        logger.warning("decisions: the provider declined question %r", qid)
        return None
    asked = question.to_payload()
    answer = parse_answer(asked["type"], item)
    if answer is None:
        return None
    if answer.type != asked["type"]:
        why = f"it is of type {answer.type}, and the question of type {asked['type']}"
    elif answer.type == "choice" and answer.value not in asked["criteria"]:
        why = f"no such option: {log_excerpt(str(answer.value), 100)!r}"
    elif answer.type == "multi_choice" and not set(answer.value) <= set(asked["criteria"]):
        why = f"no such option among {log_excerpt(str(answer.value), 100)!r}"
    elif answer.type == "score" and not 0 <= int(answer.value) < len(asked["criteria"]):
        why = f"no such level: {answer.value} of {len(asked['criteria'])}"
    else:
        return answer
    logger.warning("decisions: the answer to %r does not fit the question and counts as missing: %s", qid, why)
    return None


def parse_response(body: Mapping[str, Any], questions: Mapping[str, Question], *, latency_s: float = 0.0) -> DecisionResult:
    """Map a 200 body to a ``DecisionResult``; an ``error`` key in the body raises ``OpenRouterDecisionsError``."""
    if body.get("error"):
        raise _error_from_body(body, None)
    answers_raw = body.get("answers")
    answers_raw = answers_raw if isinstance(answers_raw, Mapping) else {}
    answers: Dict[str, DecisionAnswer] = {}
    missing: List[str] = []
    refused: List[str] = []
    for qid, question in questions.items():
        answer = _answer_to(qid, question, answers_raw.get(qid))
        if answer is not None:
            answers[qid] = answer
            continue
        missing.append(qid)
        item = answers_raw.get(qid)
        if isinstance(item, Mapping) and item.get("type") == "refusal":
            refused.append(qid)
    truncated, state_text = body.get("truncated"), body.get("state_text")
    if truncated is True:
        logger.warning("decisions %s: the model read only the beginning of the state", body.get("id"))
    usage = body.get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
    return DecisionResult(
        answers=answers,
        missing=missing,
        model=str(body.get("model") or ""),
        generation_id=str(body.get("id") or ""),
        provider=str(body.get("provider") or ""),
        input_tokens=read_count(usage.get("input_tokens")),
        output_tokens=read_count(usage.get("output_tokens")),
        cost_usd=finite_float(usage.get("cost")),
        latency_s=latency_s,
        raw=dict(body),
        refused=refused,
        truncated=truncated if isinstance(truncated, bool) else None,
        state_text=state_text if isinstance(state_text, str) else None,
    )


def _error_from_body(body: Any, status_code: Optional[int]) -> OpenRouterDecisionsError:
    """Build an error from OpenRouter's ``{"error": {"code", "message"}}`` envelope or TypeSafe's ``{"detail": ...}``."""
    error = error_object(dict(body)) if isinstance(body, Mapping) else None
    code = None if error is None else error.get("code")
    if error is not None:
        message = error_message(error)
    elif isinstance(body, Mapping):
        message = "" if body.get("detail") is None else str(body["detail"])
    else:
        message = "" if body is None else str(body)
    # An error in a body with status 200 stands for a status by its code, which can be a word: "rate_limit_exceeded" passes, "invalid_request" does not.
    status = status_code if status_code is not None or error is None else error_status(error) or None
    return OpenRouterDecisionsError(f"decisions: HTTP {status} code={code}: {message[:500]}", status_code=status, code=code, raw=body)


def _check_response(resp: httpx.Response) -> Dict[str, Any]:
    """The response body as a dict; an HTTP error or a non-object body raises ``OpenRouterDecisionsError``."""
    try:
        data: Any = resp.json()
    except ValueError:
        data = resp.text[:500]
    if not resp.is_success:
        # A redirect is refused too: whoever follows one sends the key and the state to an address that nobody has chosen.
        err = _error_from_body(data if resp.is_error else reason_excerpt(resp), resp.status_code)
        err.retry_after_s = parse_retry_after(resp)
        raise err
    if not isinstance(data, dict):
        raise OpenRouterDecisionsError(f"decisions: non-object response: {str(data)[:300]}", status_code=resp.status_code, raw=data)
    return data


def _result_of(resp: httpx.Response, questions: Mapping[str, Question], t0: float) -> DecisionResult:
    """Check and parse one HTTP response; latency runs from ``t0`` (a ``perf_counter`` reading) to now."""
    return parse_response(_check_response(resp), questions, latency_s=time.perf_counter() - t0)


def _wait_honoring_retry_after(base: Any) -> Any:
    """``base``'s delay, lengthened to the server's ``Retry-After`` when the failed attempt carried a longer one, up to ``MAX_RETRY_AFTER_S``."""

    def _wait(retry_state: Any) -> float:
        """The base backoff, raised to the server's Retry-After when it asked for longer."""
        delay = float(base(retry_state))
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None and outcome.failed else None
        hint = finite_float(getattr(exc, "retry_after_s", None))
        return delay if hint is None else max(delay, min(hint, MAX_RETRY_AFTER_S))

    return _wait


def _is_retryable(exc: BaseException) -> bool:
    """Retry rate limits, transient upstream statuses and transport errors (timeouts, resets); nothing else."""
    return exc.retryable if isinstance(exc, OpenRouterDecisionsError) else is_transport_error(exc)


def _resolve_api_key(api_key: Optional[str]) -> str:
    """The explicit key, or ``openrouter_api_key`` from pyutilz LLM settings; raises when neither exists."""
    stored = None
    if api_key is None:
        from pyutilz.llm.config import get_llm_settings

        stored = get_llm_settings().openrouter_api_key
    return resolve_api_key("OpenRouter", "OPENROUTER_API_KEY", api_key, stored)


class OpenRouterDecisionsClient:
    """Sync and async client for ``/api/v1/decisions``. Tests inject ``transport`` / ``async_transport``.

    ``total_cost_usd`` sums reported ``usage.cost``; ``unreported_cost_calls`` counts successful calls whose
    response carried no cost, so a missing bill never reads as a free one. ``possibly_billed_attempts`` counts
    the attempts whose answer got lost after the request had left (a read timeout, a connection that broke off, a call
    that was cancelled, a body that cannot be read): they may be on the bill, and ``total_cost_usd`` cannot
    know. One that the server answers with an error is not billed.

    An error of httpx that ends a call is an ``LLMProviderError`` as well, and still an instance of its own class.

    Resolves the key and prepares the HTTP clients; ``retry_wait`` defaults to the shared LLM backoff.

    Args:
        api_key: OpenRouter API key; falls back to ``openrouter_api_key`` from the pyutilz LLM settings.
        base_url: base URL of the OpenRouter API.
        transport: sync httpx transport, injected by tests.
        async_transport: async httpx transport, injected by tests.
        timeout: request timeout in seconds.
        max_attempts: maximum number of attempts per call, including the first; must be at least 1.
        retry_wait: tenacity wait strategy between retries; defaults to the shared LLM backoff.
    """

    _aclient = PerLoopHTTPClient(build="_new_async_client")

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: str = BASE_URL,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_wait: Optional[wait_base] = None,
    ) -> None:
        need_httpx(httpx, type(self).__name__)
        key = _resolve_api_key(api_key)
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        # Without limits: httpx stops at 100 connections by itself, and a call that waits for a free one runs into its timeout.
        shared = dict(base_url=base_url, timeout=timeout, headers={"Authorization": f"Bearer {key}"}, verify=tls_context(), limits=httpx.Limits())
        self._client = httpx.Client(transport=transport, **shared)
        self._aclient_kwargs: Dict[str, Any] = {**shared, "transport": async_transport}
        from tenacity import retry_if_exception, stop_after_attempt

        self._retry_kwargs: Dict[str, Any] = dict(
            wait=_wait_honoring_retry_after(retry_wait if retry_wait is not None else _shared_retry_wait()),
            stop=stop_after_attempt(max_attempts),
            retry=retry_if_exception(_is_retryable),
            before_sleep=log_retry,
            reraise=True,
        )
        self.total_cost_usd = 0.0
        self.unreported_cost_calls = 0
        self.possibly_billed_attempts = 0
        self.calls = 0

    def _new_async_client(self) -> httpx.AsyncClient:
        """An async HTTP client; each event loop gets one on its first ``adecide``, so a sync-only caller never holds one."""
        return httpx.AsyncClient(**self._aclient_kwargs)

    def close(self) -> None:
        """Close the sync HTTP client; the async client of an event loop that still runs needs ``aclose``, and a warning says so."""
        self._client.close()
        if any(not client.is_closed for client in type(self)._aclient.clients(self).values()):
            logger.warning("OpenRouterDecisionsClient.close() cannot close the async client; await aclose() instead")

    async def aclose(self) -> None:
        """Close the sync HTTP client and the async one of every event loop."""
        self._client.close()
        await close_clients(self)

    def __enter__(self) -> OpenRouterDecisionsClient:
        """Return self for ``with`` use."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the sync client."""
        self.close()

    async def __aenter__(self) -> OpenRouterDecisionsClient:
        """Return self for ``async with`` use."""
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close both clients."""
        await self.aclose()

    def _account(self, result: DecisionResult) -> DecisionResult:
        """Add the call's cost to the running totals and return the result unchanged."""
        self.calls += 1
        if result.cost_usd is None:
            self.unreported_cost_calls += 1
        else:
            self.total_cost_usd += result.cost_usd
        if result.missing:
            logger.info("decisions %s: no answer for %s", result.generation_id, result.missing)
        return result

    @contextlib.contextmanager
    def _one_attempt(self) -> Iterator[None]:
        """Counts the attempt in it as possibly billed when its answer gets lost."""
        try:
            yield
        except BaseException as exc:  # a cancelled task too: the server does not hear of that
            if exc.unreadable if isinstance(exc, OpenRouterDecisionsError) else may_have_been_served(exc):
                self.possibly_billed_attempts += 1
            raise

    def decide(
        self,
        state: Optional[State],
        questions: Mapping[str, Question],
        *,
        model: str = DEFAULT_MODEL,
        allow_moving_alias: bool = False,
        assets: Optional[Mapping[str, MediaPart]] = None,
        reference_date: Union[str, date, None] = None,
        provider: Optional[Mapping[str, Any]] = None,
    ) -> DecisionResult:
        """Ask ``questions`` about ``state``; limits are checked before any HTTP call, transient failures retried. ``build_payload`` explains the rest."""
        payload = build_payload(model, state, questions, allow_moving_alias=allow_moving_alias, assets=assets, reference_date=reference_date, provider=provider)
        from tenacity import Retrying

        try:
            for attempt in Retrying(**self._retry_kwargs):
                with attempt, self._one_attempt():
                    t0 = time.perf_counter()
                    result = _result_of(self._client.post("/decisions", json=payload), questions, t0)  # audit-exempt: missing_network_timeout -- the client is built with a timeout
        except Exception as exc:
            raise_provider_error(exc)
        return self._account(result)

    async def adecide(
        self,
        state: Optional[State],
        questions: Mapping[str, Question],
        *,
        model: str = DEFAULT_MODEL,
        allow_moving_alias: bool = False,
        assets: Optional[Mapping[str, MediaPart]] = None,
        reference_date: Union[str, date, None] = None,
        provider: Optional[Mapping[str, Any]] = None,
    ) -> DecisionResult:
        """Async ``decide``."""
        payload = build_payload(model, state, questions, allow_moving_alias=allow_moving_alias, assets=assets, reference_date=reference_date, provider=provider)
        from tenacity import AsyncRetrying

        try:
            async for attempt in AsyncRetrying(**self._retry_kwargs):
                with attempt, self._one_attempt():
                    t0 = time.perf_counter()
                    result = _result_of(await self._aclient.post("/decisions", json=payload), questions, t0)
        except Exception as exc:
            raise_provider_error(exc)
        return self._account(result)

    def list_models(self, *, reads: Optional[str] = None, judges: Optional[bool] = None, extracts: Optional[bool] = None) -> List[DecisionModel]:
        """The models that the API lists now, with their inputs and prices.

        Args:
            reads: only models with this input: ``text``, ``image``, ``file``, ``audio`` or ``video``.
            judges: True for the models that answer noul, choice and the like, False for the others.
            extracts: True for the models that answer ``extract_*``, False for the others.
        """
        from tenacity import Retrying

        bodies: List[Dict[str, Any]] = []
        try:
            for query in MODEL_QUERIES:
                for attempt in Retrying(**self._retry_kwargs):
                    with attempt:
                        bodies.append(_check_response(self._client.get("/models", params=query)))  # audit-exempt: missing_network_timeout -- the client is built with a timeout
        except Exception as exc:
            raise_provider_error(exc)
        return merge_models(bodies, reads=reads, judges=judges, extracts=extracts)

    async def alist_models(self, *, reads: Optional[str] = None, judges: Optional[bool] = None, extracts: Optional[bool] = None) -> List[DecisionModel]:
        """Async ``list_models``."""
        from tenacity import AsyncRetrying

        bodies: List[Dict[str, Any]] = []
        try:
            for query in MODEL_QUERIES:
                async for attempt in AsyncRetrying(**self._retry_kwargs):
                    with attempt:
                        bodies.append(_check_response(await self._aclient.get("/models", params=query)))
        except Exception as exc:
            raise_provider_error(exc)
        return merge_models(bodies, reads=reads, judges=judges, extracts=extracts)
