"""Tool-call arguments streamed through LiteLLMBackend reach the client exactly once.

LiteLLM fakes the stream for a model missing from its cost map (gpt-6.1-terra
under litellm 1.101's packaged map), and its synthetic events put the finished
arguments on the tool call's opening chunk and then replay them as deltas. Claude
Code served that way through a cross-family dispatch got ``{...}{...}`` for every
tool input.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from tests._dotenv import importorskip_no_env_leak

importorskip_no_env_leak("litellm")

from headroom.backends.litellm import LiteLLMBackend  # noqa: E402

ARGS = '{"command":"ls -la /tmp","description":"List files in /tmp"}'


def _tool_chunk(arguments: str, *, opening: bool = False, index: int = 0):
    call = SimpleNamespace(
        index=index,
        id=f"call_{index + 1}" if opening else None,
        function=SimpleNamespace(name="Bash" if opening else None, arguments=arguments),
    )
    delta = SimpleNamespace(
        reasoning_content=None, thinking_blocks=None, content=None, tool_calls=[call]
    )
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=None, delta=delta)])


def _finish_chunk():
    delta = SimpleNamespace(
        reasoning_content=None, thinking_blocks=None, content=None, tool_calls=None
    )
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", delta=delta)])


async def _stream(chunks):
    for chunk in chunks:
        yield chunk


async def _events(chunks) -> list[dict]:
    with patch("headroom.backends.litellm.acompletion", new_callable=AsyncMock) as acomp:
        acomp.return_value = _stream(chunks)
        backend = LiteLLMBackend(provider="openai")
        body = {"model": "gpt-6.1-terra", "messages": [{"role": "user", "content": "ls"}]}
        return [ev.data async for ev in backend.stream_message(body, {})]


async def _tool_input(chunks) -> str:
    events = await _events(chunks)
    return "".join(
        e["delta"]["partial_json"]
        for e in events
        if e.get("type") == "content_block_delta" and e["delta"]["type"] == "input_json_delta"
    )


def _pieces(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


@pytest.mark.asyncio
async def test_fake_stream_replay_of_finished_arguments_is_sent_once() -> None:
    # litellm's MockResponsesAPIStreamingIterator shape: full arguments on the
    # opening chunk, then the same arguments again in 5-character deltas.
    chunks = [_tool_chunk(ARGS, opening=True)]
    chunks += [_tool_chunk(p) for p in _pieces(ARGS, 5)]
    chunks.append(_finish_chunk())

    joined = await _tool_input(chunks)

    assert joined == ARGS
    assert json.loads(joined)["command"] == "ls -la /tmp"


@pytest.mark.asyncio
async def test_incremental_arguments_pass_through_unchanged() -> None:
    chunks = [_tool_chunk("", opening=True)]
    chunks += [_tool_chunk(p) for p in _pieces(ARGS, 3)]
    chunks.append(_finish_chunk())

    assert await _tool_input(chunks) == ARGS


@pytest.mark.asyncio
async def test_interleaved_tool_calls_each_get_complete_json_inside_their_block() -> None:
    # Index 0 opens with partial JSON, index 1 opens, then the rest of index 0.
    chunks = [
        _tool_chunk('{"command":"ls', opening=True, index=0),
        _tool_chunk('{"command":"pwd"}', opening=True, index=1),
        _tool_chunk(' -la"}', index=0),
        _finish_chunk(),
    ]
    events = await _events(chunks)

    open_blocks: dict[int, str] = {}
    closed: dict[int, str] = {}
    for e in events:
        if e.get("type") == "content_block_start" and e["content_block"]["type"] == "tool_use":
            open_blocks[e["index"]] = e["content_block"]["id"]
            closed.setdefault(e["index"], "")
        elif e.get("type") == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            assert e["index"] in open_blocks, "delta arrived after its block closed"
            closed[e["index"]] += e["delta"]["partial_json"]
        elif e.get("type") == "content_block_stop":
            open_blocks.pop(e["index"], None)

    inputs = [json.loads(arguments) for _, arguments in sorted(closed.items())]
    assert inputs == [{"command": "ls -la"}, {"command": "pwd"}]
