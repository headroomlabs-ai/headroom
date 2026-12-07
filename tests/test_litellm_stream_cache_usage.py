"""Streaming LiteLLM responses must surface OpenAI prompt-cache usage.

LiteLLM reports OpenAI prompt caching only under the nested
``prompt_tokens_details`` (``cached_tokens`` for reads, ``cache_write_tokens``
for writes); the top-level ``cache_read_input_tokens`` stays ``None``. The
streaming path read only the top-level field, so every cached OpenAI turn
served through ``stream_message`` (e.g. Claude Code on gpt-6.1-terra) reported
the full prompt as uncached ``input_tokens`` and no cache fields at all.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

litellm_backend = pytest.importorskip("headroom.backends.litellm")
LiteLLMBackend = litellm_backend.LiteLLMBackend


class _FakeAsyncStream:
    def __init__(self, chunks):
        self._it = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


def _text_chunk(text: str, finish_reason: str | None = None):
    delta = SimpleNamespace(
        content=text, reasoning_content=None, thinking_blocks=None, tool_calls=None
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


def _openai_usage_chunk(prompt: int, completion: int, cached: int, written: int):
    # Shape LiteLLM 1.111 yields for an OpenAI streaming usage chunk.
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=cached, cache_write_tokens=written, cache_creation_tokens=written
        ),
    )
    return SimpleNamespace(choices=[], usage=usage)


async def _final_usage(chunks) -> dict:
    with (
        patch("headroom.backends.litellm.acompletion", new_callable=AsyncMock) as mock_acomp,
        patch("headroom.backends.litellm._fetch_bedrock_inference_profiles", return_value={}),
    ):
        mock_acomp.return_value = _FakeAsyncStream(chunks)
        backend = LiteLLMBackend(provider="openai")
        body = {"model": "gpt-6.1-terra", "messages": [{"role": "user", "content": "hi"}]}
        events = [ev.data async for ev in backend.stream_message(body, {})]
    (delta,) = [e for e in events if e.get("type") == "message_delta"]
    return delta["usage"]


@pytest.mark.asyncio
async def test_stream_surfaces_openai_cached_tokens() -> None:
    usage = await _final_usage(
        [_text_chunk("OK", "stop"), _openai_usage_chunk(7842, 5, cached=7836, written=0)]
    )
    assert usage == {
        "input_tokens": 6,
        "output_tokens": 5,
        "cache_read_input_tokens": 7836,
        "cache_creation_input_tokens": 0,
    }


@pytest.mark.asyncio
async def test_stream_surfaces_openai_cache_writes() -> None:
    usage = await _final_usage(
        [_text_chunk("OK", "stop"), _openai_usage_chunk(7842, 5, cached=0, written=7836)]
    )
    assert usage["input_tokens"] == 6
    assert usage["cache_read_input_tokens"] == 0
    assert usage["cache_creation_input_tokens"] == 7836


@pytest.mark.asyncio
async def test_stream_without_usage_chunk_falls_back_to_delta_count() -> None:
    usage = await _final_usage([_text_chunk("a"), _text_chunk("b", "stop")])
    assert usage == {"output_tokens": 2}
