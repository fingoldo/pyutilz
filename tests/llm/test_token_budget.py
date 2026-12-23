"""The room for the answer is worked out before a request is sent, by counting the prompt. No text in a prompt may stop the call there."""

from __future__ import annotations

from typing import Any

import pytest

from pyutilz.llm import token_counter
from tests.llm_server_support import COMPATIBLE_PROVIDERS, Server, VirtualTime, answer, ask, make_provider, run
from tests.token_encoding_support import count_bytes

KEY = "test-key"  # pragma: allowlist secret

#: What fills the prompts, again and again.
PROMPTS = {
    "special tokens": "What do <|endoftext|> and <|fim_prefix|> stand for? ",
    "a run that breaks tiktoken": "=",
    "spaces": " ",
}


@pytest.fixture(autouse=True)
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The texts that were counted; a token is one byte."""
    VirtualTime(monkeypatch)
    count_bytes(monkeypatch)
    texts: list[str] = []
    count = token_counter.count_tokens

    def keep(text: str, *args: Any, **kwargs: Any) -> int:
        texts.append(text)
        return count(text, *args, **kwargs)

    monkeypatch.setattr(token_counter, "count_tokens", keep)
    return texts


def _longer_than_the_window(provider: Any, piece: str) -> str:
    """A shorter prompt may be let through for its length alone. One of a million characters is what tiktoken fails on, whatever the window is."""
    return piece * (max(provider.context_window, 1_000_000) // len(piece) + 1)


@pytest.mark.parametrize("piece", list(PROMPTS.values()), ids=list(PROMPTS))
@pytest.mark.parametrize("vendor", COMPATIBLE_PROVIDERS)
def test_the_request_is_sent_with_the_prompt_as_it_is(monkeypatch, counted, vendor, piece):
    server = Server(answer({"content": "ok"}))
    provider = server.serve(make_provider(monkeypatch, vendor))
    prompt = _longer_than_the_window(provider, piece)
    assert run(ask(provider, False, prompt, max_tokens=100)) == "ok"
    assert len(server.bodies) == 1
    assert server.bodies[0]["messages"][-1]["content"] == prompt
    assert prompt in counted


@pytest.mark.parametrize("piece", list(PROMPTS.values()), ids=list(PROMPTS))
@pytest.mark.parametrize("module", ["anthropic", "gemini"])
def test_the_budget_of_the_other_providers_takes_any_text_too(counted, module, piece):
    if module == "anthropic":
        from pyutilz.llm.anthropic_provider import AnthropicProvider

        provider: Any = AnthropicProvider(api_key=KEY)
    else:
        pytest.importorskip("google.genai")
        from pyutilz.llm.gemini_provider import GeminiProvider

        provider = GeminiProvider(api_key=KEY)
    prompt = _longer_than_the_window(provider, piece)
    # A prompt that fills the window by itself leaves the budget alone: the refusal of the server tells more than a tiny budget.
    assert provider.fit_max_tokens_to_context(100, prompt, prompt) == 100
    assert counted == [prompt, prompt]


class TestAPromptThatFitsByItsLength:
    """Its bytes are an upper limit for its tokens, and to compare them costs nothing. Counting stops the event loop for a part of a second."""

    @pytest.fixture
    def provider(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        """A window of 100,000 tokens, of which the reserve for a wrong count takes 0.3 for each token of the prompt."""
        return make_provider(monkeypatch, "OpenRouter")

    def test_it_is_not_counted(self, counted, provider):
        assert provider.fit_max_tokens_to_context(8_000, "x" * 60_000, "y" * 10_000) == 8_000
        assert counted == []

    @pytest.mark.parametrize(("wanted", "counts"), [(9_000, 0), (9_001, 1)])
    def test_the_limit_is_the_one_of_the_count(self, provider, counted, wanted, counts):
        """70,000 tokens and their reserve of 21,000 leave 9,000 of the window."""
        assert provider.fit_max_tokens_to_context(wanted, "x" * 70_000) == 9_000
        assert len(counted) == counts

    def test_a_character_may_have_several_bytes(self, provider, counted):
        """A token for each byte of an emoji: 25,000 of them are 100,000 tokens at the worst."""
        provider.fit_max_tokens_to_context(8_000, "\N{GRINNING FACE}" * 25_000)
        assert len(counted) == 1
