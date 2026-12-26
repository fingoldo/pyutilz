"""The Message Batches of ``AnthropicProvider``: half the price of single calls, with the answers within a day.

A batch goes on at Anthropic whatever happens here, and what it answers is paid for. So nothing that goes wrong while it is awaited may lose it: a question for
its state that fails is asked again, its id is in the log and in every error, and :meth:`MessageBatchesMixin.collect_message_batch` gets the answers by that id.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import logging
import time
from collections.abc import Awaitable, Iterable
from typing import TYPE_CHECKING, Any

from pyutilz.llm._anthropic_answer import answer_text, may_pass, message_texts, never_goes_out, plain, tokens_used
from pyutilz.llm._anthropic_request import learn_from_refusal, version_headers
from pyutilz.llm._claude_models import ClaudeModelSpec, look_up_unlisted, resolve_claude_model
from pyutilz.llm._client_errors import raise_with_text, section, status_of
from pyutilz.llm._openai_compat_http import unparseable_reply
from pyutilz.llm._retry import lazy_retry, requested_pause, retry_if
from pyutilz.llm.exceptions import LLMProviderError

logger = logging.getLogger("pyutilz.llm.anthropic_provider")

#: How long a batch is awaited when the caller names no time. The API ends it after 24 hours at the latest, whatever has become of its requests by then.
_LONGEST_WAIT_SECONDS = 26 * 3600.0
#: One for all requests, and one for those that the model refused for their ``temperature`` or thinking mode.
_MOST_BATCHES = 2
#: What a batch costs, as a part of the price of the same requests one by one (https://platform.claude.com/docs/en/build-with-claude/batch-processing).
_PRICE_OF_A_BATCH = 0.5
#: The least seconds after a question that failed: the first pause of the shared policy, when the API asks for none and the caller for a shorter one.
_PAUSE_AFTER_A_FAILURE = 5.0
#: What to say of a reply that has a status of 200 and is not what the API documents.
_NO_BATCH = "the reply is not that of the Message Batches API"
#: Errors of an HTTP client before it has sent anything. The next attempt may get through.
_NEVER_SENT = frozenset({"ConnectError", "ConnectTimeout", "PoolTimeout", "ProxyError"})


def _none_was_made(exc: BaseException) -> bool:
    """Whether the request for a batch failed before the API took it. Otherwise a batch may exist, and the same requests in a second one are paid for twice."""
    status = status_of(exc)
    if status is not None:
        return 300 <= status < 500 or status in (503, 529)
    if never_goes_out(exc):
        return True
    return type(exc.__cause__).__name__ in _NEVER_SENT


def _can_be_made_again(exc: BaseException) -> bool:
    """Whether the request for a batch may be sent once more."""
    return _none_was_made(exc) and may_pass(exc)


async def _read_batch(request: Awaitable[Any]) -> Any:
    """The batch that the API describes in its reply to ``request``.

    Args:
        request: The call that is to be awaited.

    Returns:
        The batch.

    Raises:
        LLMUnparseableResponseError: what came with a status of 200 is no batch, but the page of a proxy or half a reply. The SDK gives a text back as it is.
    """
    try:
        batch = await request
    except json.JSONDecodeError as exc:
        raise unparseable_reply(_NO_BATCH, exc.doc) from exc
    if not isinstance(getattr(batch, "id", None), str):
        raise unparseable_reply(_NO_BATCH, str(plain(batch)))
    return batch


def _refusal(result: dict[str, Any]) -> dict[str, Any]:
    """The error with which the API has refused one request of a batch; empty for a result of another kind."""
    return section(section(result, "error"), "error")


def _to_be_sent_again(fields: dict[str, dict[str, Any]], results: list[dict[str, Any]]) -> set[str]:
    """The ids of the requests that the model refused for their ``temperature`` or thinking mode. ``learn_from_refusal`` has the next ones built right."""
    refusals = {str(line.get("custom_id")): _refusal(section(line, "result")) for line in results}
    # A batch gives the type of the error alone. That of a malformed request is the one for the status 400.
    return {
        custom_id
        for custom_id, error in refusals.items()
        if custom_id in fields and error.get("type") == "invalid_request_error" and learn_from_refusal(fields[custom_id], 400, str(error.get("message")))
    }


def _unwritable(fields: dict[str, dict[str, Any]]) -> dict[str, str]:
    """The requests that cannot be written as JSON, and why: a NaN, half an emoji, or an object that JSON has no form for."""
    reasons: dict[str, str] = {}
    for custom_id, params in fields.items():
        try:
            json.dumps(params, ensure_ascii=False, allow_nan=False).encode()
        except (TypeError, ValueError) as exc:  # noqa: PERF203 -- the point is to look at each request by itself
            reasons[custom_id] = str(exc)
    return reasons


def _leave_out(reasons: dict[str, str], answers: dict[str, dict[str, Any]]) -> None:
    """Make an answer out of the reason for which a request cannot be sent. The log has it now, because the answers of the others may come a day later."""
    if reasons:
        logger.warning("generate_message_batch: %d request(s) cannot be sent, %r for one: %s", len(reasons), *next(iter(reasons.items())))
    answers.update({custom_id: {"id": custom_id, "error": f"not sent: {reason}"} for custom_id, reason in reasons.items()})


def _where_the_answers_are(ended: list[str]) -> str:
    """How to get the answers of batches that have ended, for an error about a later one."""
    return "".join(f" {batch_id} has ended, and collect_message_batch({batch_id!r}) gets its answers." for batch_id in ended)


class MessageBatchesMixin:
    """Makes message batches and collects their answers; see the module docstring."""

    #: What each batch has cost, by its id. Its results can be read again and again, but they are paid for once.
    _batch_costs: dict[str, float]

    if TYPE_CHECKING:  # supplied by AnthropicProvider
        model: str
        client: Any

        @property
        def _long_timeout(self) -> Any:
            """The timeouts of a request whose reply may take minutes to begin (typing stub)."""
            ...

        @property
        def _spec(self) -> ClaudeModelSpec:
            """The row of the model (typing stub)."""
            ...

        def _request_fields(self, prompt: str) -> dict[str, Any]:
            """The request for one set of ``generate``'s arguments (typing stub)."""
            ...

        def _message_cost_usd(self, used: dict[str, Any], spec: ClaudeModelSpec | None = None) -> tuple[float, float]:
            """What one message costs in a single call (typing stub)."""
            ...

    @property
    def total_batch_cost_usd(self) -> float:
        """What the batches have cost whose answers were read, already at half the price. The totals of the single calls do not contain their tokens.

        It can be set like those, to begin a new count.
        """
        return sum(self._batch_costs.values())

    @total_batch_cost_usd.setter
    def total_batch_cost_usd(self, value: float) -> None:
        """Begin a new count at ``value``."""
        self._batch_costs = {"": float(value)} if value else {}

    async def generate_message_batch(
        self,
        requests: Iterable[dict[str, Any]],
        poll_interval: float = 30.0,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run ``requests`` through the Message Batches API: half the price of synchronous calls, asynchronous.

        Each request dict takes the ``generate`` arguments (``prompt`` required; ``system``, ``temperature``, ``max_tokens``, ``thinking``, ``json_schema``,
        ``images``) plus an optional ``id``, and is sent as ``generate`` would send it. Other keys are left out with a warning. A request that the model
        refuses for its ``temperature`` or thinking mode goes into a second batch without it.

        Spend is added to ``total_batch_cost_usd``. A batch that does not end well for this call goes on nevertheless: ``collect_message_batch`` takes the id.
        It is in the error; a call that is cancelled has none, so there a WARNING in the log has it.

        Args:
            requests: the requests; their ids have to differ as texts, and the API takes letters, digits, ``_`` and ``-`` in them, 64 at most.
            poll_interval: seconds between two questions for the state of the batch.
            timeout: seconds after which nothing more is begun; by default as long as a batch can take, which is a day. A request that is on its way by then is
                not broken off: that may take ten minutes more for the making of the batch, and two for a question or for the results.

        Returns:
            one dict per request, in request order: ``{"id", "result"}`` or ``{"id", "error"}``. Where the model has answered it also has ``usage`` and
            ``finish_reason``, and with an ``error`` the ``partial_text``. The ``id`` is the one of the request, or a number as text where it has none.

        Raises:
            ValueError: two requests have the same id.
            TimeoutError: the batch has not ended after ``timeout`` seconds; also an ``LLMProviderError``.
            LLMProviderError: the API refused the batch or a question for it, and is still refusing after ``timeout`` seconds where that can pass. It is also
                of the class that the SDK raised. ``details["batch_ids"]`` has the ids of the batches that were made.
        """
        questions, ids = self._batch_questions(list(requests))
        until = None if timeout is None else time.monotonic() + timeout
        await look_up_unlisted(self.model)
        answers: dict[str, dict[str, Any]] = {}
        made: list[str] = []
        waiting = questions
        while waiting and len(made) < _MOST_BATCHES:
            fields = self._batch_fields(waiting, answers)
            batch_id = await self._made_batch(fields, answers, made, until)
            if batch_id is None:
                break
            made.append(batch_id)
            results = await self._batch_results(made, poll_interval, until)
            answers.update(self._batch_entries(batch_id, results))
            again = _to_be_sent_again(fields, results)
            waiting = {custom_id: question for custom_id, question in waiting.items() if custom_id in again}
            if waiting and until is not None and time.monotonic() >= until:
                logger.warning("There is no time left to send %d refused request(s) of %s again", len(waiting), batch_id)
                break
        nothing = {"error": "no result returned for this request"}
        return [{"id": own_id, **{name: value for name, value in answers.get(custom_id, nothing).items() if name != "id"}} for custom_id, own_id in ids.items()]

    async def collect_message_batch(self, batch_id: str, poll_interval: float = 30.0, timeout: float | None = None) -> list[dict[str, Any]]:
        """The answers of a batch that exists already, made by this process or by another one. The API keeps them for 29 days.

        Waits for the end of the batch as ``generate_message_batch`` does. The requests are not at hand here, so none is sent again. The cost is that of the
        model that has answered, whatever the model of this provider is.

        Args:
            batch_id: the id of the batch, ``msgbatch_...``.
            poll_interval: seconds between two questions for its state.
            timeout: seconds after which nothing more is asked; by default as long as a batch can take, which is a day.

        Returns:
            the dicts that ``generate_message_batch`` returns, in the order in which the API gives them. Every ``id`` is a text, as it was sent.

        Raises:
            ValueError: the id is empty.
            TimeoutError: the batch has not ended after ``timeout`` seconds; also an ``LLMProviderError``.
            LLMProviderError: the API refused a question for the batch.
        """
        if not batch_id:
            raise ValueError("collect_message_batch: the id of the batch is empty")
        until = None if timeout is None else time.monotonic() + timeout
        results = await self._batch_results([batch_id], poll_interval, until)
        await look_up_unlisted(self.model)
        return list(self._batch_entries(batch_id, results).values())

    def _batch_questions(self, requests: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        """The arguments of ``_request_fields`` for each request by the id that the API gets, and for each of those the id that the caller gets back.

        The API takes texts alone. A request without an id gets its number in the list, or a higher one when another request has that as its id.
        """
        known = {"id", *inspect.signature(self._request_fields).parameters}
        unknown = sorted({str(key) for request in requests for key in request} - known)
        if unknown:
            logger.warning("generate_message_batch: request key(s) %s are not used by Anthropic and are ignored", unknown)
        given = [str(request["id"]) for request in requests if request.get("id") is not None]
        if len(set(given)) != len(given):
            raise ValueError("generate_message_batch: request ids must be unique")
        spare = (str(number) for number in itertools.count(len(requests)) if str(number) not in given)
        questions: dict[str, dict[str, Any]] = {}
        ids: dict[str, Any] = {}
        for number, request in enumerate(requests):
            own_id = request.get("id")
            if own_id is None:
                own_id = next(spare) if str(number) in given else str(number)
            ids[str(own_id)] = own_id
            questions[str(own_id)] = {key: value for key, value in request.items() if key in known and key != "id"}
        return questions, ids

    def _batch_fields(self, questions: dict[str, dict[str, Any]], answers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """The requests of the next batch. One that cannot be made, for lack of a prompt or for an image that is none, leaves its error in ``answers``."""
        fields: dict[str, dict[str, Any]] = {}
        reasons: dict[str, str] = {}
        for custom_id, question in questions.items():
            if "prompt" not in question:
                reasons[custom_id] = "the request has no 'prompt'"
                continue
            try:
                fields[custom_id] = self._request_fields(**question)
            except Exception as exc:  # one request that cannot be made must not keep the others from going out
                reasons[custom_id] = str(exc)
        _leave_out(reasons, answers)
        return fields

    async def _made_batch(
        self, fields: dict[str, dict[str, Any]], answers: dict[str, dict[str, Any]], earlier: list[str], until: float | None
    ) -> str | None:  # fmt: skip
        """The id of a new batch of the requests ``fields``, or None when no batch was made and the caller gets what is in ``answers``.

        A request that cannot be written as JSON is taken out of ``fields``, and its error is in ``answers``. That is looked at only after a failure: the SDK
        writes the body anyway, and for a batch of the largest size it takes seconds.
        """
        while fields:
            try:
                return await self._make_batch(fields, until=until)
            except asyncio.CancelledError:
                logger.warning("The request for a message batch was cancelled. The API may have taken it: client.messages.batches.list() shows whether there is one")
                raise
            except Exception as exc:
                reasons = _unwritable(fields) if isinstance(exc, (TypeError, ValueError)) or status_of(exc) == 400 else {}
                if not reasons:
                    self._raise_without_batch(exc, earlier)
                    return None
            _leave_out(reasons, answers)
            for custom_id in reasons:
                del fields[custom_id]
        return None

    @staticmethod
    def _raise_without_batch(exc: Exception, earlier: list[str]) -> None:
        """Raise the error for a batch that could not be made. It is only logged when the batch was to repeat a few requests of an ``earlier`` one: the caller
        gets the answers of that, with the refusals as errors."""
        text = str(exc)
        if not _none_was_made(exc):
            text = (
                f"The request for a message batch failed ({type(exc).__name__}: {exc}), but the API may have taken it. "
                "client.messages.batches.list() shows whether there is a new batch, and collect_message_batch() gets its answers."
            )
        elif earlier:
            logger.warning("The requests that were refused in %s could not be sent again (%s: %s)", earlier[-1], type(exc).__name__, exc)
            return
        raise_with_text(exc, text + _where_the_answers_are(earlier), {"batch_ids": [*earlier]})

    @lazy_retry(retry_if(_can_be_made_again))
    async def _make_batch(self, fields: dict[str, dict[str, Any]], *, until: float | None) -> str:  # unused-ok: lazy_retry reads until from the call
        """Ask for the batch, again only when the API has not taken it, and not after ``until``, which ``lazy_retry`` looks at."""
        requests: list[Any] = [{"custom_id": custom_id, "params": params} for custom_id, params in fields.items()]
        making = self.client.messages.batches.create(requests=requests, extra_headers=version_headers(*fields.values()), timeout=self._long_timeout)
        batch = await _read_batch(making)
        logger.info("Message batch %s with %d request(s) for %s was made", batch.id, len(requests), self.model)
        return str(batch.id)

    async def _batch_results(self, made: list[str], poll_interval: float, until: float | None) -> list[dict[str, Any]]:
        """The results of the last batch in ``made``, one dict per request, as soon as it has ended. ``until`` is the end of the caller's patience."""
        try:
            await self._wait_for_the_end(made, poll_interval, until)
            return await self._results(made, until)
        except asyncio.CancelledError:
            # The caller gets no error with the id in it, and the record from the making of the batch is no warning, so many programs do not show it.
            logger.warning("Nobody waits for the message batch %s any more. It goes on and is paid for; collect_message_batch(%r) gets its answers", made[-1], made[-1])
            raise

    async def _wait_for_the_end(self, made: list[str], poll_interval: float, until: float | None) -> None:
        """Return when the last batch in ``made`` has ended and its results can be read; raise what keeps them from the caller."""
        batch_id, earlier, details = made[-1], _where_the_answers_are(made[:-1]), {"batch_ids": [*made]}
        still_there = f" It goes on, and collect_message_batch({batch_id!r}) gets its answers."
        try:
            batch, failure = await self._last_state(batch_id, poll_interval, until)
        except Exception as exc:
            text = f"Asking for the message batch {batch_id} failed ({type(exc).__name__}: {exc})."
            raise_with_text(exc, text + ("" if status_of(exc) == 404 else still_there) + earlier, details)
        if failure is not None:
            late: Exception = TimeoutError()
            late.__cause__ = failure
            text = f"No question for the message batch {batch_id} was answered in time, the last one for {type(failure).__name__}: {failure}."
            raise_with_text(late, text + still_there + earlier, details)
        if batch is None:
            raise_with_text(TimeoutError(), f"The message batch {batch_id} has not ended in time." + still_there + earlier, details)
        if getattr(batch, "results_url", "") is None:
            raise LLMProviderError(f"The message batch {batch_id} has ended, but its results are gone: the API keeps them for 29 days.{earlier}", details=details)

    async def _last_state(self, batch_id: str, poll_interval: float, until: float | None) -> tuple[Any, Exception | None]:
        """Ask for the state of the batch until it has ended, and return it as it is then; None in its place when it has not ended by ``until``.

        A question that fails says nothing about the batch, so it counts as "not yet". Only a refusal that would come again ends the wait. The failure of the
        last question is returned beside the None when not a single one was answered, because then nobody knows whether the batch has ended.
        """
        deadline = time.monotonic() + _LONGEST_WAIT_SECONDS if until is None else until
        failures, answered = 0, False
        while True:
            pause, failure = poll_interval, None
            try:
                batch = await _read_batch(self.client.messages.batches.retrieve(batch_id))
                if getattr(batch, "processing_status", None) == "ended":
                    return batch, None
                failures, answered = 0, True
            except Exception as exc:
                if not may_pass(exc):
                    raise
                failures, failure = failures + 1, exc
                requested = requested_pause(exc)
                pause = max(poll_interval, _PAUSE_AFTER_A_FAILURE if requested is None else requested)
                log = logger.warning if failures == 1 else logger.debug
                log("A question for the message batch %s failed (%s: %s); the next one follows in %.0fs", batch_id, type(exc).__name__, exc, pause)
            left = deadline - time.monotonic()
            if left <= 0:
                return None, None if answered else failure
            await asyncio.sleep(min(pause, left))

    async def _results(self, made: list[str], until: float | None) -> list[dict[str, Any]]:
        """The results of the last batch in ``made``, which has ended."""
        batch_id = made[-1]
        try:
            return await self._read_results(batch_id, until=until)
        except Exception as exc:
            text = f"The message batch {batch_id} has ended, but reading its results failed ({type(exc).__name__}: {exc})."
            again = f" collect_message_batch({batch_id!r}) reads them again."
            raise_with_text(exc, text + again + _where_the_answers_are(made[:-1]), {"batch_ids": [*made]})

    @lazy_retry(retry_if(may_pass))
    async def _read_results(self, batch_id: str, *, until: float | None) -> list[dict[str, Any]]:  # unused-ok: lazy_retry reads until from the call
        """All results of a batch that has ended. When the connection breaks in the middle, they are read once more from the start, but not after ``until``,
        which ``lazy_retry`` looks at."""
        try:
            lines = await self.client.messages.batches.results(batch_id)
            read = [plain(line) async for line in lines]
        except json.JSONDecodeError as exc:
            raise unparseable_reply(_NO_BATCH, exc.doc) from exc
        except AttributeError as exc:
            # The SDK asks for the state of the batch first, and takes whatever comes for one.
            raise unparseable_reply(_NO_BATCH, str(exc)) from exc
        return [line for line in read if isinstance(line, dict)]

    def _batch_entries(self, batch_id: str, results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """What the caller gets for each result, by the id of the request. The cost of the batch goes into the session."""
        entries: dict[str, dict[str, Any]] = {}
        cost = 0.0
        for line in results:
            custom_id, result = str(line.get("custom_id")), section(line, "result")
            if result.get("type") == "succeeded":
                message = section(result, "message")
                model, spec = self._who_answered(message)
                used = tokens_used(message)
                cost += _PRICE_OF_A_BATCH * self._message_cost_usd(used, spec)[0]
                entries[custom_id] = {"id": custom_id, **_batch_answer(message, used, model)}
            else:
                refusal = _refusal(result)
                why = f": {refusal.get('type')}: {refusal.get('message')}" if refusal else ""
                entries[custom_id] = {"id": custom_id, "error": f"{result.get('type')}{why}"}
        self._batch_costs[batch_id] = cost
        return entries

    def _who_answered(self, message: dict[str, Any]) -> tuple[str, ClaudeModelSpec]:
        """The model that wrote ``message``, and its row. The batch may be one that another process has made, for another model than that of this provider."""
        found, own = resolve_claude_model(str(message.get("model"))), resolve_claude_model(self.model)
        # A name that the table lacks, such as one that a gateway has given, tells less than the model that this provider was made for.
        return (self.model, self._spec) if found is None or (own is not None and own[0] == found[0]) else found


def _batch_answer(message: dict[str, Any], used: dict[str, Any], model: str) -> dict[str, Any]:
    """The answer of ``model`` in ``message``, or the error that ``generate`` would raise for it. What it cost is there in both cases."""
    about = {"usage": {name: count for name, count in used.items() if name != "reasoning_estimated"}, "finish_reason": message.get("stop_reason")}
    try:
        return {"result": answer_text(message, model), **about}
    except LLMProviderError as exc:
        return {"error": str(exc), "partial_text": "".join(message_texts(message)), **about}
