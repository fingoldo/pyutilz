"""The room for the answer is worked out before a request is sent, by counting the prompt. No text in a prompt may stop the call there."""

from __future__ import annotations

import pytest

from tests.llm_server_support import COMPATIBLE_PROVIDERS, Server, VirtualTime, answer, ask, make_provider, run
from tests.token_encoding_support import count_bytes

KEY = "test-key"  # pragma: allowlist secret

PROMPTS = {
    "special tokens": "What do <|endoftext|> and <|fim_prefix|> stand for?",
    "a run that breaks tiktoken": "What is this: " + "=" * 1_000_000,
    "a million spaces": "Table:" + " " * 1_000_000 + "end",
}


@pytest.fixture(autouse=True)
def _clock_and_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    VirtualTime(monkeypatch)
    count_bytes(monkeypatch)


@pytest.mark.parametrize("prompt", list(PROMPTS.values()), ids=list(PROMPTS))
@pytest.mark.parametrize("vendor", COMPATIBLE_PROVIDERS)
def test_the_request_is_sent_with_the_prompt_as_it_is(monkeypatch, vendor, prompt):
    server = Server(answer({"content": "ok"}))
    assert run(ask(server.serve(make_provider(monkeypatch, vendor)), False, prompt, max_tokens=100)) == "ok"
    assert len(server.bodies) == 1
    assert server.bodies[0]["messages"][-1]["content"] == prompt


@pytest.mark.parametrize("prompt", list(PROMPTS.values()), ids=list(PROMPTS))
@pytest.mark.parametrize("module", ["anthropic", "gemini"])
def test_the_budget_of_the_other_providers_takes_any_text_too(module, prompt):
    if module == "anthropic":
        from pyutilz.llm.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider(api_key=KEY)
    else:
        pytest.importorskip("google.genai")
        from pyutilz.llm.gemini_provider import GeminiProvider

        provider = GeminiProvider(api_key=KEY)
    # A prompt that fills the window by itself leaves the budget alone: the refusal of the server tells more than a tiny budget.
    assert provider.fit_max_tokens_to_context(100, prompt, prompt) == 100
