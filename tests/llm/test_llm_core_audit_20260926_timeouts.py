from __future__ import annotations
from typing import Any
import pytest


class TestReasoningBudgetInTimeout:
    class _T:
        model_name = "m"
        max_output_tokens = 1000

        def _get_timeout(self, model: str) -> float:
            return 240.0

    @pytest.fixture
    def t(self) -> Any:
        from pyutilz.llm._timeouts import DerivedTimeoutMixin

        cls = type("T", (self._T, DerivedTimeoutMixin), {})
        return cls()

    def test_separate_reasoning_budget_raises_the_timeout(self, t):
        assert t._timeout_for({"max_tokens": 500}) == 240.0
        assert t._timeout_for({"max_tokens": 500, "reasoning": {"max_tokens": 12_000}}) == pytest.approx(12_500 / 30)
        assert t._timeout_for({"max_tokens": 500, "thinking": {"type": "enabled", "budget_tokens": 15_000}}) == pytest.approx(15_500 / 30)

    def test_reasoning_budget_without_max_tokens(self, t):
        assert t._timeout_for({"reasoning": {"max_tokens": 30_000}}) == pytest.approx(1000.0)

    def test_reasoning_is_still_capped(self, t):
        assert t._timeout_for({"max_tokens": 500, "reasoning": {"max_tokens": 10_000_000}}) == t._max_derived_timeout_s

    @pytest.mark.parametrize("block", [{"effort": "low"}, {"max_tokens": 0}, {"max_tokens": True}, "high", None])
    def test_non_budget_reasoning_is_ignored(self, t, block):
        assert t._timeout_for({"max_tokens": 500, "reasoning": block}) == 240.0


class TestARequestThatLetsTheModelThink:
    """Nothing arrives while a model thinks. A request that was cut after four minutes was paid for, and sent again up to three times."""

    class _T(TestReasoningBudgetInTimeout._T):
        """A provider whose model is fast by its name."""

    @staticmethod
    def _of(provider: type, **own: Any) -> Any:
        from pyutilz.llm._timeouts import DerivedTimeoutMixin

        return type("T", (provider, DerivedTimeoutMixin), own)()

    @pytest.mark.parametrize(
        ("body", "seconds"),
        [
            ({"reasoning_effort": "medium"}, 1200.0),
            ({"reasoning_effort": "max"}, 1200.0),
            ({"reasoning": {"effort": "high"}}, 1200.0),
            ({"reasoning": {"enabled": True}}, 1200.0),
            ({"thinking": {"type": "enabled"}}, 1200.0),
            ({"thinking": {"type": "adaptive"}}, 1200.0),
            # A short answer is asked for besides, which says nothing about the thinking before it.
            ({"reasoning_effort": "high", "max_tokens": 100}, 1200.0),
            # These answer soon.
            ({"reasoning_effort": "none"}, 240.0),
            ({"reasoning_effort": "minimal"}, 240.0),
            ({"reasoning_effort": "low"}, 240.0),
            ({"reasoning": {"effort": "low"}}, 240.0),
            ({"reasoning": {"enabled": False}}, 240.0),
            ({"thinking": {"type": "disabled"}}, 240.0),
            # A number of tokens has a time of its own.
            ({"thinking": {"type": "enabled", "budget_tokens": 1_500}}, 240.0),
            ({"reasoning": {"max_tokens": 60_000}}, 2000.0),
            # Nothing is said, and nothing is known about the model.
            ({}, 240.0),
        ],
    )
    def test_waits_for_twenty_minutes(self, body, seconds):
        assert self._of(self._T)._timeout_for(body) == pytest.approx(seconds)

    @pytest.mark.parametrize(("body", "seconds"), [({}, 1200.0), ({"max_tokens": 100}, 1200.0), ({"reasoning_effort": "low"}, 240.0)])
    def test_so_does_one_to_a_model_that_thinks_unasked(self, body, seconds):
        assert self._of(self._T, _thinks_unasked=lambda _self: True)._timeout_for(body) == seconds

    def test_a_model_that_is_slow_by_name_keeps_its_longer_time(self):
        assert self._of(self._T, _get_timeout=lambda _self, _model: 3600.0)._timeout_for({"reasoning_effort": "high"}) == 3600.0


class TestTheTimeoutsOnTheWire:
    """The answer may take long, the connection may not: a server that cannot be reached held a call as long as an answer may take."""

    @staticmethod
    def _server(*replies: Any) -> Any:
        from tests.llm_server_support import Server

        class KeepsTimeouts(Server):
            """Keeps the timeouts of every request."""

            timeouts: list = []

            def __call__(self, request: Any) -> Any:
                self.timeouts = [*self.timeouts, request.extensions["timeout"]]
                return super().__call__(request)

        return KeepsTimeouts(*replies)

    @pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
    @pytest.mark.parametrize(
        ("name", "thinking", "seconds"),
        [
            ("OpenAI", None, 1200.0),
            ("OpenAI", "high", 1200.0),
            ("OpenAI", False, 240.0),
            # xAI asks for an hour for every model that reasons.
            ("xAI", "high", 3600.0),
            # DeepSeek sends signs of life while the model thinks, so a silence means that nobody is there.
            ("DeepSeek", "high", None),
            ("OpenRouter", "high", 1200.0),
            ("OpenRouter", False, 240.0),
            ("OpenRouter", None, 240.0),
        ],
    )
    def test_each_provider(self, monkeypatch, name, thinking, seconds, stream):
        from tests.llm_server_support import VirtualTime, answer, ask, delta, make_provider, run, streamed

        VirtualTime(monkeypatch)
        server = self._server(streamed(delta(content="ok"), delta("stop")) if stream else answer({"content": "ok"}))
        provider = server.serve(make_provider(monkeypatch, name))
        assert run(ask(provider, stream, thinking=thinking)) == "ok"
        (timeout,) = server.timeouts
        assert timeout["connect"] == 10.0
        assert timeout["read"] == (provider._get_timeout(provider.model_name) if seconds is None else seconds)

    def test_a_live_search_of_xai(self, monkeypatch):
        from tests.llm_server_support import VirtualTime, ask, make_provider, reply, run

        VirtualTime(monkeypatch)
        found = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}
        server = self._server(reply(body={"id": "r", "status": "completed", "model": "grok-4.3", "output": [found]}))
        assert run(ask(server.serve(make_provider(monkeypatch, "xAI", live_search=True)), False)) == "ok"
        assert server.paths[-1].endswith("/responses")
        assert (server.timeouts[-1]["connect"], server.timeouts[-1]["read"]) == (10.0, 3600.0)
