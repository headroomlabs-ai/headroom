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


def _tool_chunk(arguments: str, *, opening: bool = False):
    call = SimpleNamespace(
        index=0,
        id="call_1" if opening else None,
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


async def _tool_input(chunks) -> str:
    with patch("headroom.backends.litellm.acompletion", new_callable=AsyncMock) as acomp:
        acomp.return_value = _stream(chunks)
        backend = LiteLLMBackend(provider="openai")
        body = {"model": "gpt-6.1-terra", "messages": [{"role": "user", "content": "ls"}]}
        events = [ev.data async for ev in backend.stream_message(body, {})]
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
