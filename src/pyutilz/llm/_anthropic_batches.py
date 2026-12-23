"""The Message Batches of ``AnthropicProvider``: half the price of single calls, with the answers within a day.

A batch goes on at Anthropic whatever happens here, and what it answers is paid for. So nothing that goes wrong while it is awaited may lose it: a question for
its state that fails is asked again, its id is in the log and in every error, and :meth:`MessageBatchesMixin.collect_message_batch` gets the answers by that id.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import TYPE_CHECKING, Any

from pyutilz.llm._anthropic_answer import answer_text, may_pass, message_texts, plain, tokens_used
from pyutilz.llm._anthropic_request import learn_from_refusal, version_headers
from pyutilz.llm._client_errors import raise_provider_error, status_of
from pyutilz.llm._retry import lazy_retry, requested_pause, retry_if
from pyutilz.llm.exceptions import LLMProviderError

logger = logging.getLogger("pyutilz.llm.anthropic_provider")

#: How long a batch is awaited when the caller names no time. The API ends it after 24 hours at the latest, whatever has become of its requests by then.
_LONGEST_WAIT_SECONDS = 26 * 3600.0
#: One for all requests, and one for those that the model refused for their ``temperature`` or thinking mode.
_MOST_BATCHES = 2
#: What a batch costs, as a part of the price of the same requests one by one (https://platform.claude.com/docs/en/build-with-claude/batch-processing).
_PRICE_OF_A_BATCH = 0.5
#: Errors of an HTTP client before it has sent anything.
_NEVER_SENT = frozenset({"ConnectError", "ConnectTimeout", "PoolTimeout", "ProxyError"})


def _none_was_made(exc: BaseException) -> bool:
    """Whether the request for a batch failed before the API took it. Otherwise a batch may exist, and the same requests in a second one are paid for twice."""
    status = status_of(exc)
    if status is None:
        return type(exc.__cause__).__name__ in _NEVER_SENT
    return 400 <= status < 500 or status in (503, 529)


def _can_be_made_again(exc: BaseException) -> bool:
    """Whether the request for a batch may be sent once more."""
    return _none_was_made(exc) and may_pass(exc)


def _refusal(result: dict[str, Any]) -> dict[str, Any]:
    """The error with which the API has refused one request of a batch; empty for a result of another kind."""
    error = (result.get("error") or {}).get("error")
    return error if isinstance(error, dict) else {}


def _to_be_sent_again(fields: dict[str, dict[str, Any]], results: list[dict[str, Any]]) -> set[str]:
    """The ids of the requests that the model refused for their ``temperature`` or thinking mode. ``learn_from_refusal`` has the next ones built right."""
    refusals = {line["custom_id"]: _refusal(line["result"]) for line in results}
    # A batch gives the type of the error alone. That of a malformed request is the one for the status 400.
    return {
        custom_id
        for custom_id, error in refusals.items()
        if error.get("type") == "invalid_request_error" and learn_from_refusal(fields[custom_id], 400, str(error.get("message")))
    }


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

        def _request_fields(self, prompt: str) -> dict[str, Any]:
            """The request for one set of ``generate``'s arguments (typing stub)."""
            ...

        def _message_cost_usd(self, used: dict[str, Any]) -> tuple[float, float]:
            """What one message costs in a single call (typing stub)."""
            ...

    @property
    def total_batch_cost_usd(self) -> float:
        """What the batches have cost whose answers were read, already at half the price. The totals of the single calls do not contain their tokens."""
        return sum(self._batch_costs.values())

    async def generate_message_batch(
        self,
        requests: list[dict[str, Any]],
        poll_interval: float = 30.0,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run ``requests`` through the Message Batches API: half the price of synchronous calls, asynchronous.

        Each request dict takes the ``generate`` arguments (``prompt`` required; ``system``, ``temperature``, ``max_tokens``, ``thinking``, ``json_schema``,
        ``images``) plus an optional ``id``, and is sent as ``generate`` would send it. Other keys are left out with a warning. A request that the model
        refuses for its ``temperature`` or thinking mode goes into a second batch without it.

        Spend is added to ``total_batch_cost_usd``. A batch that does not end well for this call goes on nevertheless: ``collect_message_batch`` takes the id,
        which is in the log and in the error.

        Args:
            requests: the requests; their ids have to differ, and the API takes letters, digits, ``_`` and ``-`` in them, 64 at most.
            poll_interval: seconds between two questions for the state of the batch.
            timeout: seconds to wait at most; by default as long as a batch can take, which is a day.

        Returns:
            one dict per request, in request order: ``{"id", "result"}`` or ``{"id", "error"}``. Where the model has answered it also has ``usage`` and
            ``finish_reason``, and with an ``error`` the ``partial_text``.

        Raises:
            ValueError: two requests have the same id.
            TimeoutError: the batch has not ended after ``timeout`` seconds; also an ``LLMProviderError``.
            LLMProviderError: the API refused the batch or a question for it. ``details["batch_ids"]`` has the ids of the batches that were made.
        """
        questions = self._batch_questions(requests)
        until = None if timeout is None else time.monotonic() + timeout
        answers: dict[str, dict[str, Any]] = {}
        made: list[str] = []
        waiting = questions
        while waiting and len(made) < _MOST_BATCHES:
            fields = self._batch_fields(waiting, answers)
            if not fields:
                break
            made.append(await self._made_batch(fields, made))
            results = await self._batch_results(made, poll_interval, until)
            answers.update(self._batch_entries(made[-1], results))
            again = _to_be_sent_again(fields, results)
            waiting = {custom_id: question for custom_id, question in waiting.items() if custom_id in again}
        return [answers.get(custom_id, {"id": custom_id, "error": "no result returned for this request"}) for custom_id in questions]

    async def collect_message_batch(self, batch_id: str, poll_interval: float = 30.0, timeout: float | None = None) -> list[dict[str, Any]]:
        """The answers of a batch that exists already, made by this process or by another one. The API keeps them for 29 days.

        Waits for the end of the batch as ``generate_message_batch`` does. The requests are not at hand here, so none is sent again.

        Args:
            batch_id: the id of the batch, ``msgbatch_...``.
            poll_interval: seconds between two questions for its state.
            timeout: seconds to wait at most; by default as long as a batch can take, which is a day.

        Returns:
            the dicts that ``generate_message_batch`` returns, in the order in which the API gives them.

        Raises:
            TimeoutError: the batch has not ended after ``timeout`` seconds; also an ``LLMProviderError``.
            LLMProviderError: the API refused a question for the batch.
        """
        until = None if timeout is None else time.monotonic() + timeout
        return list(self._batch_entries(batch_id, await self._batch_results([batch_id], poll_interval, until)).values())

    def _batch_questions(self, requests: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """The arguments of ``_request_fields`` for each request, by its id."""
        known = {"id", *inspect.signature(self._request_fields).parameters}
        unknown = sorted({str(key) for request in requests for key in request} - known)
        if unknown:
            logger.warning("generate_message_batch: request key(s) %s are not used by Anthropic and are ignored", unknown)
        ids = [str(request.get("id", number)) for number, request in enumerate(requests)]
        if len(set(ids)) != len(ids):
            raise ValueError("generate_message_batch: request ids must be unique")
        return {custom_id: {key: value for key, value in request.items() if key in known and key != "id"} for custom_id, request in zip(ids, requests)}

    def _batch_fields(self, questions: dict[str, dict[str, Any]], answers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """The requests of the next batch. One that cannot be made, for lack of a prompt or for an image that is none, leaves its error in ``answers``."""
        fields: dict[str, dict[str, Any]] = {}
        reasons: dict[str, str] = {}
        for custom_id, question in questions.items():
            try:
                fields[custom_id] = self._request_fields(**question)
            except Exception as exc:  # noqa: PERF203 -- one request that cannot be made must not keep the others from going out
                reasons[custom_id] = str(exc)
        if reasons:
            # Said now, because the answers may come a day later.
            logger.warning("generate_message_batch: %d request(s) cannot be sent, %r for one: %s", len(reasons), *next(iter(reasons.items())))
        answers.update({custom_id: {"id": custom_id, "error": f"not sent: {reason}"} for custom_id, reason in reasons.items()})
        return fields

    async def _made_batch(self, fields: dict[str, dict[str, Any]], earlier: list[str]) -> str:
        """The id of a new batch of the requests ``fields``."""
        try:
            return await self._make_batch(fields)
        except LLMProviderError as exc:
            exc.details["batch_ids"] = [*earlier]
            if _none_was_made(exc):
                raise
            raise LLMProviderError(
                f"The request for a message batch failed ({type(exc).__name__}: {exc}), but the API may have taken it. "
                "client.messages.batches.list() shows whether there is a new batch, and collect_message_batch() gets its answers.",
                details=exc.details,
            ) from exc

    @lazy_retry(retry_if(_can_be_made_again))
    async def _make_batch(self, fields: dict[str, dict[str, Any]]) -> str:
        """Ask for the batch, again only when the API has not taken it."""
        requests: list[Any] = [{"custom_id": custom_id, "params": params} for custom_id, params in fields.items()]
        batch = await self.client.messages.batches.create(requests=requests, extra_headers=version_headers(*fields.values()), timeout=self._long_timeout)
        logger.info("Message batch %s with %d request(s) for %s was made", batch.id, len(requests), self.model)
        return str(batch.id)

    async def _batch_results(self, made: list[str], poll_interval: float, until: float | None) -> list[dict[str, Any]]:
        """The results of the last batch in ``made``, one dict per request, as soon as it has ended. ``until`` is the end of the caller's patience."""
        batch_id = made[-1]
        details: dict[str, Any] = {"batch_ids": [*made]}
        still_there = f"It goes on, and collect_message_batch({batch_id!r}) gets its answers."
        try:
            ended = await self._ends_in_time(batch_id, poll_interval, until)
            results = await self._read_results(batch_id) if ended else []
        except Exception as exc:
            details["status_code"] = status_of(exc)
            raise LLMProviderError(f"Asking for the message batch {batch_id} failed ({type(exc).__name__}: {exc}). {still_there}", details=details) from exc
        if not ended:
            late = TimeoutError(f"The message batch {batch_id} has not ended in time. {still_there}")
            late.__dict__["details"] = details
            raise_provider_error(late)
        return results

    async def _ends_in_time(self, batch_id: str, poll_interval: float, until: float | None) -> bool:
        """Ask for the state of the batch until it has ended; False when it has not by ``until``.

        A question that fails says nothing about the batch, so it counts as "not yet". Only a refusal that would come again ends the wait.
        """
        deadline = time.monotonic() + _LONGEST_WAIT_SECONDS if until is None else until
        failures = 0
        while True:
            pause = poll_interval
            try:
                batch = await self.client.messages.batches.retrieve(batch_id)
                if batch.processing_status == "ended":
                    return True
                failures = 0
            except Exception as exc:
                if not may_pass(exc):
                    raise
                failures += 1
                requested = requested_pause(exc)
                pause = poll_interval if requested is None else max(poll_interval, requested)
                log = logger.warning if failures == 1 else logger.debug
                log("A question for the message batch %s failed (%s: %s); the next one follows in %.0fs", batch_id, type(exc).__name__, exc, pause)
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            await asyncio.sleep(min(pause, left))

    @lazy_retry(retry_if(may_pass))
    async def _read_results(self, batch_id: str) -> list[dict[str, Any]]:
        """All results of a batch that has ended. When the connection breaks in the middle, they are read once more from the start."""
        lines = await self.client.messages.batches.results(batch_id)
        return [plain(line) async for line in lines]

    def _batch_entries(self, batch_id: str, results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """What the caller gets for each result, by the id of the request. The cost of the batch goes into the session."""
        entries: dict[str, dict[str, Any]] = {}
        cost = 0.0
        for line in results:
            custom_id, result = line["custom_id"], line["result"]
            if result.get("type") == "succeeded":
                used = tokens_used(result["message"])
                cost += _PRICE_OF_A_BATCH * self._message_cost_usd(used)[0]
                entries[custom_id] = {"id": custom_id, **self._batch_answer(result["message"], used)}
            else:
                refusal = _refusal(result)
                why = f": {refusal.get('type')}: {refusal.get('message')}" if refusal else ""
                entries[custom_id] = {"id": custom_id, "error": f"{result.get('type')}{why}"}
        self._batch_costs[batch_id] = cost
        return entries

    def _batch_answer(self, message: dict[str, Any], used: dict[str, Any]) -> dict[str, Any]:
        """The answer in ``message``, or the error that ``generate`` would raise for it. What it cost is there in both cases."""
        about = {"usage": {name: count for name, count in used.items() if name != "reasoning_estimated"}, "finish_reason": message.get("stop_reason")}
        try:
            return {"result": answer_text(message, self.model), **about}
        except LLMProviderError as exc:
            return {"error": str(exc), "partial_text": "".join(message_texts(message)), **about}
