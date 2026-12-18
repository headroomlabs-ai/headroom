"""An extension can see what a Responses WebSocket turn sent upstream."""

from __future__ import annotations

import json
import sys
from unittest.mock import patch

import pytest

from tests.test_openai_codex_ws_lifecycle import (
    _DummyOpenAIHandler,
    _FakeUpstream,
    _FakeWebSocket,
    _make_fake_websockets_module,
)


def _turn(text: str) -> str:
    return json.dumps({"type": "response.create", "response": {"input": text}})


async def _serve(handler: _DummyOpenAIHandler, frames: list[str]) -> _FakeUpstream:
    upstream = _FakeUpstream(
        [
            json.dumps({"type": "response.created", "response": {"id": "r_1"}}),
            json.dumps({"type": "response.completed", "response": {"id": "r_1"}}),
        ],
        hold_after_events=True,
    )
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        await handler.handle_openai_responses_ws(_FakeWebSocket(frames=frames))
    return upstream


@pytest.mark.asyncio
async def test_observers_get_every_frame_as_it_was_sent_upstream():
    seen: list[tuple[str, dict[str, str], str]] = []
    handler = _DummyOpenAIHandler()
    handler.ws_upstream_observers = [
        lambda url, headers, payload: seen.append((url, headers, payload))
    ]

    upstream = await _serve(handler, [_turn("first"), _turn("second")])

    assert [payload for _url, _headers, payload in seen] == upstream.sent
    assert len(seen) == 2
    url, headers, _payload = seen[0]
    assert url.startswith(("ws://", "wss://")) and url.endswith("/responses")
    assert isinstance(headers, dict)


@pytest.mark.asyncio
async def test_a_failing_observer_does_not_break_the_turn_or_the_other_observers():
    seen: list[str] = []

    def broken(url: str, headers: dict[str, str], payload: str) -> None:
        raise RuntimeError("extension bug")

    handler = _DummyOpenAIHandler()
    handler.ws_upstream_observers = [broken, lambda url, headers, payload: seen.append(payload)]

    upstream = await _serve(handler, [_turn("first")])

    assert upstream.sent == seen and len(seen) == 1
