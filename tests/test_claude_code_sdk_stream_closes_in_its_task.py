"""A cut answer leaves the SDK's message stream early; the caller's next await must not pay for it.

``claude_code_sdk.query`` wraps ``InternalClient.process_query``, which holds an anyio task group. Closing the wrapper left the inner generator to the event loop, which closed
it from another task, and the task group then cancelled the task that had made the call. Driven with a stubbed transport, no live call.
"""

from __future__ import annotations

import asyncio
import gc

import pytest

import pyutilz.llm.claude_code_provider as ccp

anyio = pytest.importorskip("anyio")
_cc_client = pytest.importorskip("claude_code_sdk._internal.client")


def test_leaving_the_stream_early_closes_it_at_once_and_cancels_nobody(monkeypatch):
    closed_by: "list[object]" = []

    async def process_query(self, *, prompt, options, transport=None):
        group = anyio.create_task_group()  # entered and left by hand, as `Query.start` and `Query.close` of the SDK do
        await group.__aenter__()
        group.start_soon(anyio.sleep, 30)
        try:
            yield "first"
            yield "second"
        finally:
            closed_by.append(asyncio.current_task())
            group.cancel_scope.cancel()
            await group.__aexit__(None, None, None)

    monkeypatch.setattr(_cc_client.InternalClient, "process_query", process_query)

    async def ask_twice():
        for _ in range(2):
            stream = ccp.cc_query(prompt="p", options=None)
            async for _message in stream:
                break  # what an error raised inside the reading loop does
            await stream.aclose()
            gc.collect()
            for _turn in range(20):  # turns of the loop, enough for it to close a generator left to it: one of these awaits raised CancelledError
                await asyncio.sleep(0)
        return asyncio.current_task()

    assert asyncio.run(ask_twice()) is closed_by[0] is closed_by[1]
