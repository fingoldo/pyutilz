"""A server on the loopback address that speaks as much of the Messages API as ``AnthropicProvider`` uses.

The requests go through the SDK that is installed. A mock in the place of its client takes every argument and gives back what the test put there, so it cannot
notice a release of the SDK that takes other arguments, or gives back other objects.
"""

from __future__ import annotations

import sys
from typing import Any, Callable

import pytest

from pyutilz.core import jsonlib
from pyutilz.llm.exceptions import LLMProviderError
from tests.llm_server_support import Answer, Asked, Reply, ScriptedServer, without_proxies

KEY = "test-key"  # pragma: allowlist secret
USAGE = {"input_tokens": 10, "output_tokens": 5}


def message(*content: Any, stop_reason: str | None = "end_turn", usage: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """A message as the API writes it. A text stands for a block of text. The server puts the model in that was asked, unless one is given."""
    blocks = [{"type": "text", "text": block} if isinstance(block, str) else block for block in content]
    head = {"id": "msg_1", "type": "message", "role": "assistant"}
    return {**head, "content": blocks, "stop_reason": stop_reason, "stop_sequence": None, "usage": USAGE if usage is None else usage, **fields}


def thinking(text: str = "") -> dict[str, Any]:
    """A block of thinking. Its text is empty unless the request asks for a summary."""
    return {"type": "thinking", "thinking": text, "signature": "c2ln"}


def says(*content: Any, headers: dict[str, str] | None = None, **fields: Any) -> Answer:
    """An answer with the parts of :func:`message`, streamed when the request asks for that."""

    def reply(body: dict[str, Any]) -> Reply:
        whole = {"model": body.get("model"), **message(*content, **fields)}
        if body.get("stream"):
            return Reply(200, [_event(event) for event in stream_of(whole)], "text/event-stream", headers or {})
        return Reply(200, [jsonlib.dumps_bytes(whole)], headers=headers or {})

    return reply


def writes(status: int, body: Any) -> Answer:
    """A reply that is JSON, and nothing that the API would write: a gateway in front of it has forms of its own."""
    return lambda _body: Reply(status, [jsonlib.dumps_bytes(body)])


def streams(*events: dict[str, Any], held: bool = False, content_type: str = "text/event-stream") -> Answer:
    """A stream of just these events. ``held``: the connection stays open after the last one."""
    return lambda _body: Reply(200, [_event(event) for event in events], content_type, held=held)


def fails(status: int, kind: str, text: str = "no", *, code: str | None = None, headers: dict[str, str] | None = None) -> Answer:
    """A reply with an error of the type ``kind``, and with an ``error_code`` where the API gives one."""
    return lambda _body: Reply(status, [jsonlib.dumps_bytes(_error(kind, text, code))], headers=headers or {})


def breaks_off(*content: Any, events: int = 4, error: str | None = None, whole: bool = False) -> Answer:
    """The first ``events`` of a streamed message. Then an event with an ``error`` of that type, a lost connection, or with ``whole`` the regular end."""

    def reply(body: dict[str, Any]) -> Reply:
        assert body.get("stream"), "only a stream can break off after its beginning"
        begun = [_event(event) for event in stream_of({"model": body.get("model"), **message(*content)})[:events]]
        if error is not None:
            begun.append(_event(_error(error, "in the middle", None)))
        return Reply(200, begun, "text/event-stream", whole=whole or error is not None)

    return reply


def after(seconds: float, answer: Answer) -> Answer:
    """``answer``, but nothing at all for ``seconds``."""
    return lambda body: answer(body)._replace(delay=seconds)


def stream_of(whole: dict[str, Any]) -> list[dict[str, Any]]:
    """The events in which the API sends ``whole``. The usage comes in two halves: that of the prompt at the start, that of the answer with the stop reason."""
    usage = whole["usage"]
    later = {key: value for key, value in usage.items() if key.startswith("output_tokens")}
    start = {**whole, "content": [], "stop_reason": None, "usage": {**{key: value for key, value in usage.items() if key not in later}, "output_tokens": 1}}
    ending = {key: whole[key] for key in ("stop_reason", "stop_sequence", "stop_details") if key in whole}
    start.pop("stop_details", None)
    events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(whole["content"]):
        events += _block_events(index, block)
    return [*events, {"type": "message_delta", "delta": ending, "usage": later}, {"type": "message_stop"}]


def _block_events(index: int, block: dict[str, Any]) -> list[dict[str, Any]]:
    """The events of one block: it opens empty, and its text arrives in two pieces."""
    kind = block["type"]
    text = block[kind]
    half = len(text) // 2
    empty = {**block, kind: "", **({"signature": ""} if "signature" in block else {})}
    deltas = [{"type": f"{kind}_delta", kind: piece} for piece in (text[:half], text[half:]) if piece]
    if "signature" in block:
        deltas.append({"type": "signature_delta", "signature": block["signature"]})
    opened = [{"type": "content_block_start", "index": index, "content_block": empty}, {"type": "ping"}]
    return [*opened, *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas), {"type": "content_block_stop", "index": index}]


def batch_state(url: str, number: int, status: str, **fields: Any) -> Reply:
    """What the API at ``url`` says about the batch ``number``."""
    times = {"created_at": "2026-12-01T00:00:00Z", "expires_at": "2026-12-02T00:00:00Z", "ended_at": None, "archived_at": None, "cancel_initiated_at": None}
    counts = dict.fromkeys(("processing", "succeeded", "errored", "canceled", "expired"), 0)
    results = f"{url}/v1/messages/batches/msgbatch_{number}/results" if status == "ended" else None
    head = {"id": f"msgbatch_{number}", "type": "message_batch", "processing_status": status, "request_counts": counts, "results_url": results}
    return Reply(200, [jsonlib.dumps_bytes({**head, **times, **fields})])


def _event(event: dict[str, Any]) -> bytes:
    return b"event: %s\ndata: %s\n\n" % (event["type"].encode(), jsonlib.dumps_bytes(event))


def _error(kind: str, text: str, code: str | None) -> dict[str, Any]:
    details = {} if code is None else {"details": {"error_code": code}}
    return {"type": "error", "error": {"type": kind, "message": text, **details}, "request_id": "req_1"}


def cannot_send(provider: Any, name: str) -> list[Any]:
    """Let every request of ``provider`` end with the error ``name`` of the HTTP client that its SDK has: httpx, or httpx2 from 1.0 on.

    The list gets each request that was tried. It works for one ``run``, since every event loop has a client of its own.
    """
    tried: list[Any] = []
    client = provider.client._client
    package = next(cls.__module__.partition(".")[0] for cls in type(client).__mro__ if cls.__name__ == "AsyncClient")

    async def send(request: Any, **_options: Any) -> Any:
        tried.append(request)
        raise getattr(sys.modules[package], name)("no", request=request)

    client.send = send
    return tried


async def told(provider: Any, prompt: str = "q", **arguments: Any) -> tuple[Any, dict[str, Any]]:
    """The answer, or the error in its place, and what the provider says about the call. That belongs to the task of the call, so it has to be read here."""
    try:
        outcome: Any = await provider.generate(prompt, **arguments)
    except LLMProviderError as exc:
        outcome = exc
    return outcome, provider._capture_percall_metadata()


class MessagesServer(ScriptedServer):
    """Answers every request for a message with the next of ``replies``, whether the answer is to be streamed or not.

    A batch is finished at the ``polls``-th question for it, and ``outcome`` makes the result of each of its requests out of the parameters. An answer in
    ``instead`` replaces the regular one of the next request whose path ends with the key.
    """

    def __init__(self, *replies: Answer) -> None:
        super().__init__(*(replies or [says("ok")]))
        self.instead: dict[str, list[Answer]] = {}
        self.batches: list[list[dict[str, Any]]] = []
        self.polls = 1
        self.outcome: Callable[[dict[str, Any]], dict[str, Any]] = lambda _params: {"type": "succeeded", "message": message("ok")}

    @property
    def bodies(self) -> list[dict[str, Any]]:
        """The bodies of all requests for a message."""
        return [asked.body for asked in self.asked if asked.path == "/v1/messages"]

    def provider(self, monkeypatch: pytest.MonkeyPatch, model: str = "claude-sonnet-5", **init: Any) -> Any:
        """An ``AnthropicProvider`` that talks to this server."""
        pytest.importorskip("anthropic")
        from pyutilz.llm.anthropic_provider import AnthropicProvider

        without_proxies(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", self.url)
        return AnthropicProvider(api_key=KEY, model=model, **init)

    def answer(self, asked: Asked) -> Reply:
        """The reply to one request."""
        path = asked.path.partition("?")[0]
        for ending, answers in self.instead.items():
            if path.endswith(ending) and answers:
                return answers.pop(0)(asked.body)
        if path == "/v1/messages":
            return self.next_reply(asked.body)
        if path == "/v1/messages/count_tokens":
            return Reply(200, [jsonlib.dumps_bytes({"input_tokens": 42})])
        return self._batch_reply(path, asked.body)

    def as_usual(self, path: str) -> Answer:
        """The regular answer to a request for ``path``, for the list in ``instead``."""
        return lambda body: self._batch_reply(path, body)

    def in_state(self, status: str, **fields: Any) -> Answer:
        """What the API says about the first batch, with ``fields`` in the place of the regular ones, for the list in ``instead``."""
        return lambda _body: self._batch_state(1, status, **fields)

    def _batch_reply(self, path: str, body: dict[str, Any]) -> Reply:
        """The reply to a request for a batch: a new one, its state, or its results in the reverse of the order in which they were asked for."""
        parts = path.split("/")[4:]
        if not parts:
            self.batches.append(body["requests"])
            return self._batch_state(len(self.batches), "in_progress")
        number = int(parts[0].rpartition("_")[2])
        if len(parts) > 1:
            lines = [jsonlib.dumps_bytes({"custom_id": one["custom_id"], "result": self._result(one["params"])}) for one in self.batches[number - 1]]
            return Reply(200, [line + b"\n" for line in reversed(lines)], "application/x-jsonl")
        asked_for = sum(asked.path == path for asked in self.asked)
        return self._batch_state(number, "ended" if asked_for >= self.polls else "in_progress")

    def _result(self, params: dict[str, Any]) -> dict[str, Any]:
        """The ``outcome`` of one request of a batch. A message in it names the model that was asked, unless it names another one."""
        result = self.outcome(params)
        return {**result, "message": {"model": params["model"], **result["message"]}} if "message" in result else result

    def _batch_state(self, number: int, status: str, **fields: Any) -> Reply:
        """What the API says about the batch ``number``."""
        return batch_state(self.url, number, status, **fields)
