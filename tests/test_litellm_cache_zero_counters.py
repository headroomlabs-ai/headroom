"""LiteLLM's explicit zero cache counters reach the follow-up gate as a cold cache.

A response whose Usage carries ``cache_read_input_tokens=0`` and
``cache_creation_input_tokens=0`` read and wrote nothing: the next turn is
known cold. A Usage without both attributes says nothing about the cache, so
the next turn is not. Both the JSON translator and the stream builder are
driven with LiteLLM's own Usage type, then the Anthropic handler, whose
pipeline records the ``cache_cold`` the gate is given.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from tests._dotenv import importorskip_no_env_leak

importorskip_no_env_leak("litellm")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from litellm.types.utils import ModelResponse, Usage  # noqa: E402

from headroom.backends.litellm import LiteLLMBackend  # noqa: E402
from headroom.proxy.handlers.anthropic import _cache_usage_reported  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

CACHE_FIELDS = ("cache_read_input_tokens", "cache_creation_input_tokens")

# What LiteLLM reports, and the cache fields the Anthropic-shape usage must carry.
CASES = {
    "zero": (
        {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    ),
    "absent": ({}, {}),
    # The JSON translator fills the unreported write counter with 0 beside a
    # positive read, as before; the stream leaves it out, as before.
    "read": (
        {"cache_read_input_tokens": 80},
        {"cache_read_input_tokens": 80, "cache_creation_input_tokens": 0},
    ),
    "write": (
        {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 90},
        {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 90},
    ),
    # A lone 0 has no write signal: no cold claim without both counters.
    "lone_zero": ({"cache_read_input_tokens": 0}, {}),
}


def _usage(cache: dict[str, int]) -> Usage:
    return Usage(prompt_tokens=100, completion_tokens=5, total_tokens=105, **cache)


def _model_response(cache: dict[str, int]) -> ModelResponse:
    return ModelResponse(
        choices=[
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
        ],
        usage=_usage(cache),
    )


def _text_chunk(text: str, finish: str | None = None) -> SimpleNamespace:
    delta = SimpleNamespace(
        reasoning_content=None, thinking_blocks=None, content=text, tool_calls=None
    )
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, delta=delta)])


async def _stream(cache: dict[str, int]):
    yield _text_chunk("ok")
    yield _text_chunk("", finish="stop")
    # The usage-only chunk LiteLLM sends last when stream_options include usage.
    yield SimpleNamespace(choices=[], usage=_usage(cache))


def _cache_part(usage: dict[str, Any]) -> dict[str, Any]:
    return {k: usage[k] for k in CACHE_FIELDS if k in usage}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.asyncio
async def test_json_translation_keeps_reported_counters(case):
    reported, expected = CASES[case]
    with patch("headroom.backends.litellm.acompletion", new_callable=AsyncMock) as acomp:
        acomp.return_value = _model_response(reported)
        body = {
            "model": "claude-opus-5-5",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        }
        response = await LiteLLMBackend(provider="openai").send_message(body, {})
    usage = response.body["usage"]
    assert _cache_part(usage) == expected
    assert _cache_usage_reported(usage) is bool(expected)
    assert usage["input_tokens"] == 100 - sum(expected.values())


@pytest.mark.parametrize("case", CASES)
@pytest.mark.asyncio
async def test_stream_message_delta_keeps_reported_counters(case):
    reported, expected = CASES[case]
    with patch("headroom.backends.litellm.acompletion", new_callable=AsyncMock) as acomp:
        acomp.return_value = _stream(reported)
        events = [
            ev.data
            async for ev in LiteLLMBackend(provider="openai").stream_message(
                {
                    "model": "claude-opus-5-5",
                    "max_tokens": 8,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                {},
            )
        ]
    (delta,) = [e for e in events if e.get("type") == "message_delta"]
    usage = delta["usage"]
    if case == "read":
        expected = {"cache_read_input_tokens": 80}
    assert _cache_part(usage) == expected
    assert _cache_usage_reported(usage) is (set(expected) == set(CACHE_FIELDS))
    assert usage["input_tokens"] == 100 - sum(expected.values())


def _cold_seen(cache: dict[str, int], *, stream: bool) -> list[Any]:
    """Two turns through the proxy and a real LiteLLMBackend; the ``cache_cold`` each saw.

    The first response carries ``cache``; the second request extends it.
    """
    config = ProxyConfig(
        optimize=True,
        mode="token",
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    seen: list[Any] = []
    first = [{"role": "user", "content": [{"type": "text", "text": "hello " * 2000}]}]
    second = first + [
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": [{"type": "text", "text": "more"}]},
    ]
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy

        def fake_apply(**kwargs):
            seen.append(kwargs.get("cache_cold"))
            return SimpleNamespace(
                messages=kwargs["messages"],
                transforms_applied=[],
                timing={},
                tokens_before=10,
                tokens_after=10,
                waste_signals=None,
            )

        proxy.anthropic_pipeline.apply = fake_apply
        proxy.anthropic_backend = LiteLLMBackend(provider="openai")
        replies = iter([cache, {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 900}])

        async def fake_acompletion(**kwargs):
            reply = next(replies)
            return _stream(reply) if stream else _model_response(reply)

        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        with patch("headroom.backends.litellm.acompletion", side_effect=fake_acompletion):
            for messages in (first, second):
                body = {"model": "claude-opus-5-5", "max_tokens": 64, "messages": messages}
                if stream:
                    body["stream"] = True
                response = client.post("/v1/messages", headers=headers, json=body)
                assert response.status_code == 200
                response.read()
    return seen


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize(
    ("case", "follow_up_cold"),
    [("zero", True), ("absent", False), ("read", False), ("write", False), ("lone_zero", False)],
)
def test_follow_up_gate_prices_a_reported_zero_turn_cold(case, follow_up_cold, stream):
    reported, _ = CASES[case]
    seen = _cold_seen(reported, stream=stream)
    assert len(seen) == 2
    assert seen[1] is follow_up_cold


@pytest.mark.parametrize(
    ("usage", "reported"),
    [
        ({"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}, True),
        ({"cache_read_input_tokens": 0}, False),
        ({"cache_creation_input_tokens": 0}, False),
        ({}, False),
    ],
)
def test_a_cold_claim_needs_both_counters(usage, reported):
    """A lone counter, from any upstream, is not a report of the cache."""
    assert _cache_usage_reported(usage) is reported
