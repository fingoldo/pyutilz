"""An encoder of tiktoken that needs no download: the published ones are fetched over the network on their first use."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
from typing import Any

import pytest

from pyutilz.llm import openai_tokens, token_counter

#: The text pattern of cl100k_base, whose alternatives make a long run of one kind of character expensive.
_CL100K_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

#: The texts that cl100k_base keeps for itself, and refuses in an ordinary text unless it is told otherwise.
SPECIAL_TOKENS = ("<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|endofprompt|>")


def byte_encoding() -> Any:
    """A real ``tiktoken.Encoding`` that makes a token of every byte, with the text pattern and the special tokens of cl100k_base."""
    tiktoken = pytest.importorskip("tiktoken")
    ranks = {bytes([value]): value for value in range(256)}
    return tiktoken.Encoding(
        name="bytes", pat_str=_CL100K_PATTERN, mergeable_ranks=ranks, special_tokens={token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)}
    )


def count_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``count_tokens`` and the helpers of ``openai_tokens`` use :func:`byte_encoding` for every model, for the rest of the test."""
    encoding = byte_encoding()
    stand_in = SimpleNamespace(get_encoding=lambda _name: encoding, encoding_for_model=lambda _model: encoding)
    monkeypatch.setattr(token_counter, "tiktoken", stand_in)
    monkeypatch.setattr(openai_tokens, "tiktoken", stand_in)
    monkeypatch.setattr(token_counter, "_encoding_cache", OrderedDict())
