"""The router runs the Rust lossless pass on tool output of any size."""

from __future__ import annotations

import pytest

from headroom.providers import OpenAIProvider
from headroom.tokenizer import Tokenizer
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

# A short coloured build with a redrawn progress line: far below every lossy
# size floor, and no error text (error output is protected separately).
COLOURED = (
    "\x1b[1m\x1b[32m   Compiling\x1b[0m tokenizer_lite v0.3.0\n"
    "  10% fetching index\r  55% fetching index\r 100% fetching index\n"
    "\x1b[1m\x1b[32m    Finished\x1b[0m dev profile in 0.41s\n"
)
VISIBLE = (
    "   Compiling tokenizer_lite v0.3.0\n 100% fetching index\n    Finished dev profile in 0.41s\n"
)


@pytest.fixture
def tokenizer():
    provider = OpenAIProvider()
    return Tokenizer(provider.get_token_counter("gpt-4o"), "gpt-4o")


def _apply(content: str, tokenizer) -> tuple[str, list[str]]:
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "pytest"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
        },
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    return result.messages[1]["content"][0]["content"], result.transforms_applied


def test_small_terminal_output_keeps_only_what_a_terminal_shows(tokenizer):
    out, transforms = _apply(COLOURED, tokenizer)
    assert out == VISIBLE
    assert any("lossless_terminal_text" in t for t in transforms), transforms
    assert "<<ccr:" not in out


def test_kill_switch_leaves_it_alone(tokenizer, monkeypatch):
    monkeypatch.setenv("HEADROOM_LOSSLESS_COMPACTION", "0")
    out, _ = _apply(COLOURED, tokenizer)
    assert out == COLOURED
