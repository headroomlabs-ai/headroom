"""Streaming LiteLLM usage must map cache tokens like the non-streaming path.

OpenAI-dialect providers (OpenAI, Azure) report a cached prefix only in
``usage.prompt_tokens_details.cached_tokens``. ``_anthropic_usage_from_litellm``
(non-streaming) reads that field; the streaming loop used to read only the
top-level ``cache_read_input_tokens`` / ``cache_creation_input_tokens``, so a
cached streamed turn was reported as plain input with no cache fields.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from tests._dotenv import importorskip_no_env_leak

importorskip_no_env_leak("litellm")

from headroom.backends.litellm import LiteLLMBackend  # noqa: E402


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


def _chunks(usage):
    delta = SimpleNamespace(
        reasoning_content=None, thinking_blocks=None, content="hi", tool_calls=None
    )
    return [
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", delta=delta)], usage=usage)
    ]


async def _final_usage(usage) -> dict:
    with (
        patch("headroom.backends.litellm.acompletion", new_callable=AsyncMock) as mock_acomp,
        patch("headroom.backends.litellm._fetch_bedrock_inference_profiles", return_value={}),
    ):
        mock_acomp.return_value = _FakeAsyncStream(_chunks(usage))
        backend = LiteLLMBackend(provider="openai")
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
        events = [e async for e in backend.stream_message(body, {})]
    return next(e.data["usage"] for e in events if e.event_type == "message_delta")


@pytest.mark.asyncio
async def test_stream_maps_openai_dialect_cached_tokens() -> None:
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=5,
        prompt_tokens_details=SimpleNamespace(cached_tokens=800),
    )
    final = await _final_usage(usage)
    assert final["input_tokens"] == 200
    assert final["cache_read_input_tokens"] == 800
    assert final["output_tokens"] == 5


@pytest.mark.asyncio
async def test_stream_maps_details_cache_creation_tokens() -> None:
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=5,
        prompt_tokens_details=SimpleNamespace(cached_tokens=600, cache_creation_tokens=300),
    )
    final = await _final_usage(usage)
    assert final["input_tokens"] == 100
    assert final["cache_read_input_tokens"] == 600
    assert final["cache_creation_input_tokens"] == 300


@pytest.mark.asyncio
async def test_stream_top_level_cache_fields_unchanged() -> None:
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=5,
        cache_read_input_tokens=800,
        cache_creation_input_tokens=0,
    )
    final = await _final_usage(usage)
    assert final["input_tokens"] == 200
    assert final["cache_read_input_tokens"] == 800


@pytest.mark.asyncio
async def test_stream_without_cache_reports_full_input() -> None:
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=5)
    final = await _final_usage(usage)
    assert final["input_tokens"] == 1000
    assert "cache_read_input_tokens" not in final
