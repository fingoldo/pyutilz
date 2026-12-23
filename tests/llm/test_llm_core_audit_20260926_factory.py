"""What the factory closes when the program ends."""

from __future__ import annotations

import asyncio
import weakref
from typing import Any

import pytest

pytest.importorskip("httpx")

from tests.openai_compat_support import _make_provider


class TestShutdownClose:
    @pytest.fixture
    def provider(self, monkeypatch) -> Any:
        """The only one that the factory knows."""
        from pyutilz.llm import factory

        provider = _make_provider()
        monkeypatch.setattr(factory, "_provider_cache", {("x",): provider})
        monkeypatch.setattr(factory, "_uncached_providers", weakref.WeakSet())
        return provider

    def test_unused_provider_closes_its_own_client_on_the_shutdown_loop(self, provider):
        from pyutilz.llm import factory

        original = provider._client
        factory._close_cached_providers()
        assert original.is_closed  # that one, not a second one made for the shutdown loop

    def test_the_client_of_a_loop_that_nobody_closed_is_closed(self, provider):
        from pyutilz.llm import factory

        async def grab() -> Any:
            return provider._client

        assert asyncio.run(grab()).is_closed, "the end of a loop closes its client"
        loop = asyncio.new_event_loop()
        try:
            left_open = loop.run_until_complete(grab())
            assert not left_open.is_closed
            factory._close_cached_providers()
            assert left_open.is_closed
        finally:
            loop.close()
