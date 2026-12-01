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


def _apply(
    content: str, tokenizer, command: str = "pytest", **result: object
) -> tuple[str, list[str]]:
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": command}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content, **result}],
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


def test_lossless_only_mode_keeps_redrawn_progress_bytes() -> None:
    # HEADROOM_LOSSLESS is byte-exact: terminal normalisation (which drops
    # text a later \r redraw overwrote) must not run there.
    from headroom.transforms.content_router import CompressionStrategy

    block = "  10% fetching index\r 100% fetching index\n" * 3 + "done\n"
    router = ContentRouter(ContentRouterConfig(lossless=True))
    out, _, chain, reversible = router._apply_strategy_to_content(
        block, CompressionStrategy.LOG, ""
    )
    assert "10% fetching index" in out
    assert all("terminal_text" not in c for c in chain)


def test_openai_tool_message_small_result_is_folded(tokenizer) -> None:
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "cargo build"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": COLOURED},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == VISIBLE


def test_short_search_hit_keeps_a_literal_carriage_return(tokenizer) -> None:
    # The \r is file data quoted by grep, not a terminal redraw.
    hit = "build.log:1:build failed\rretrying fetch from registry and waiting\n"
    out, _ = _apply(hit, tokenizer, command="grep -Hn --label=build.log 'build failed'")
    assert out == hit


# Short failing output that a fold would shrink (colour, strong error text).
FAILURE = (
    "\x1b[31mERROR\x1b[0m: build failed\n"
    "Traceback (most recent call last):\n"
    '  File "x.py", line 1, in <module>\n'
    "RuntimeError: boom\n"
)


def _apply_openai(content: str, tokenizer) -> str:
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "pytest"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    return result.messages[2]["content"]


def test_short_error_output_stays_verbatim_in_both_tool_result_shapes(tokenizer) -> None:
    assert _apply(FAILURE, tokenizer)[0] == FAILURE
    assert _apply_openai(FAILURE, tokenizer) == FAILURE


def test_is_error_flag_keeps_a_short_result_verbatim(tokenizer) -> None:
    failed = "\x1b[1m\x1b[31mcommand not found: tokenizer_lite\x1b[0m\n"
    assert _apply(failed, tokenizer)[0] != failed  # foldable without the flag
    assert _apply(failed, tokenizer, is_error=True)[0] == failed


def test_short_fold_keeps_a_nested_cache_breakpoint(tokenizer) -> None:
    # The newest tool_result is released for compression; its sub-block's
    # cache_control must ride on the rewritten block.
    messages = [
        {"role": "user", "content": "build it"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "bash",
                    "input": {"command": "cargo build"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [
                        {"type": "text", "text": COLOURED, "cache_control": {"type": "ephemeral"}}
                    ],
                }
            ],
        },
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True, prefix_replay_guaranteed=True
    )
    assert result.messages[2]["content"][0]["content"] == [
        {"type": "text", "text": VISIBLE, "cache_control": {"type": "ephemeral"}}
    ]


def test_legacy_function_read_is_not_folded_under_read_protection(tokenizer, monkeypatch) -> None:
    # A legacy role:function result has no call id to tie it to its command,
    # so with read protection on it may be a file read and stays byte-exact.
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    messages = [
        {"role": "user", "content": "show the file"},
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "bash", "arguments": '{"command": "cat build.log"}'},
        },
        {"role": "function", "name": "bash", "content": COLOURED},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == COLOURED


def test_small_shell_output_in_top_level_text_blocks_is_folded(tokenizer) -> None:
    messages = [
        {"role": "user", "content": "build it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "cargo build"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": COLOURED}]},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == [{"type": "text", "text": VISIBLE}]
    assert "router:shell_small_result:lossless_terminal_text" in result.transforms_applied


def test_short_error_output_in_top_level_text_blocks_stays_verbatim(tokenizer) -> None:
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "pytest"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": FAILURE}]},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == [{"type": "text", "text": FAILURE}]
