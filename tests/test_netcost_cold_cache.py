"""The Anthropic handler tells the net-cost gate when a cache is known cold.

A fresh lineage reports a zero idle gap, which the gate would otherwise read
as a fully warm cache and price every compression as a cache bust. The
handler passes ``cache_cold`` from the tracker: True until a response cached
a prefix for the conversation, False on the warm follow-up.
"""

from __future__ import annotations

import contextvars
from types import SimpleNamespace
from typing import Any

import pytest

from headroom.cache.prefix_tracker import PrefixCacheTracker, SessionTrackerStore

pytest.importorskip("fastapi")

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402


class TestHasCachedPrefix:
    def test_fresh_tracker_has_no_cached_prefix(self):
        assert PrefixCacheTracker("anthropic").has_cached_prefix() is False

    def test_turn_that_cached_nothing_stays_cold(self):
        store = SessionTrackerStore()
        history = [{"role": "user", "content": "x" * 4000}]
        ctx = contextvars.Context()
        tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=0,
            messages=history,
        )
        assert tracker.has_cached_prefix() is False

    def test_follow_up_after_a_cache_write_is_warm(self):
        store = SessionTrackerStore()
        history = [{"role": "user", "content": "x" * 4000}]
        ctx = contextvars.Context()
        tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=3200,
            messages=history,
        )
        grown = history + [
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "more"},
        ]
        follow = contextvars.Context()
        resumed = follow.run(store.resolve_tracker, "sid", "anthropic", messages=grown)
        assert resumed is tracker
        assert follow.run(resumed.has_cached_prefix) is True


def _response(msg_id: str, *, cache_write: int, cache_read: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 3,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
            },
        },
    )


def test_fresh_request_is_cold_and_warm_follow_up_is_not():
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
    responses = iter(
        [
            _response("msg_fresh", cache_write=5000, cache_read=0),
            _response("msg_warm", cache_write=0, cache_read=5000),
        ]
    )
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

        async def fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            return next(responses)

        proxy._retry_request = fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        system = [{"type": "text", "text": "You are terse. " * 200}]
        first = [{"role": "user", "content": "hello " * 2000}]
        body = {"model": "claude-opus-5-5", "max_tokens": 64, "system": system}
        assert (
            client.post(
                "/v1/messages", headers=headers, json={**body, "messages": first}
            ).status_code
            == 200
        )
        follow_up = first + [
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": "more"},
        ]
        assert (
            client.post(
                "/v1/messages", headers=headers, json={**body, "messages": follow_up}
            ).status_code
            == 200
        )

    assert seen == [True, False]
