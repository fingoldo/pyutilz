from __future__ import annotations
from typing import Any
import pytest
from pyutilz.llm._thinking import gemini_thinking_config


class TestProv22GeminiThinkingLevel:
    @pytest.mark.parametrize(
        ("thinking", "model", "expected"),
        [
            ("high", "gemini-3-flash-preview", {"thinking_level": "high"}),
            (False, "gemini-3-flash-preview", {"thinking_level": "minimal"}),
            (False, "gemini-3.1-pro-preview", {"thinking_level": "low"}),
            ("minimal", "gemini-3.1-pro-preview", {"thinking_level": "low"}),
            ("max", "gemini-3.8-flash", {"thinking_level": "high"}),
            (True, "gemini-3.5-flash", {"thinking_level": "medium"}),
            ("low", "gemini-2.5-flash", {"thinking_budget": 2048}),
            (False, "gemini-2.5-flash", {"thinking_budget": 0}),
            (False, "gemini-2.5-pro", None),
            (None, "gemini-3-flash-preview", None),
        ],
    )
    def test_config(self, thinking: Any, model: str, expected: Any) -> None:
        assert gemini_thinking_config(thinking, model) == expected
