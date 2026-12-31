"""Gemini generateContent books a conversation's removed tokens once.

The client re-sends the raw ``contents`` every turn and the proxy compresses
the same old part again, so each request's diff is the conversation's running
total. Booking it per turn re-counted the first removal on every later
request (#5069).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from headroom.proxy.conversation_savings import reset_conversation_savings


@pytest.fixture(autouse=True)
def _clean_ledger() -> Any:
    reset_conversation_savings()
    yield
    reset_conversation_savings()


def test_gemini_replayed_history_is_fresh_input_once() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    model = "gemini-2.5-flash"
    big = "tool output line that compresses away " * 400

    def apply(**kwargs: Any) -> SimpleNamespace:
        compressed = [
            {**m, "content": "compressed"} if m.get("content") == big else m
            for m in kwargs["messages"]
        ]
        return SimpleNamespace(
            messages=compressed,
            transforms_applied=["test_strip"],
            timing={},
            tokens_before=3000,
            tokens_after=200,
            waste_signals=None,
        )

    payload = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2},
    }
    upstream = MagicMock(status_code=200, headers={"content-type": "application/json"})
    upstream.content = json.dumps(payload).encode()
    upstream.text = json.dumps(payload)
    upstream.json.return_value = payload

    contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": big}]}]
    app = create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            mode="token",
        )
    )
    booked: list[int] = []
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy.openai_pipeline.apply = MagicMock(side_effect=apply)
        proxy._retry_request = AsyncMock(return_value=upstream)
        for follow_up in ("first", "second", "third"):
            r = client.post(
                f"/v1beta/models/{model}:generateContent",
                json={"contents": contents},
                headers={"x-goog-api-key": "test-key"},
            )
            assert r.status_code == 200, r.text
            booked.append(
                (proxy.metrics.tokens_saved_total, proxy.metrics.new_input_saved_tokens_total)
            )
            contents = [
                *contents,
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": follow_up}]},
            ]

    totals, fresh = zip(*booked, strict=True)
    assert totals[0] > 1000, "the first turn's removal must be booked"
    # Every request is that much smaller, so tokens count on every turn ...
    assert totals[2] == 3 * totals[0], booked
    # ... but only the first is compression of new input; the rest is replay.
    assert fresh[2] == fresh[0] == totals[0], booked
