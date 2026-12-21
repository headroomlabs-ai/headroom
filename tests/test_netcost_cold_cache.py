"""The Anthropic handler tells the net-cost gate when a cache is known cold.

Known cold means this lineage's last response reported its prompt-cache
usage and cached nothing. With no such record (a fresh tracker after a proxy
restart or on another instance, or a gateway that drops the cache fields) the
gate keeps its warm assumption, so a warm provider cache is never priced as
cold.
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


def _turn(store: SessionTrackerStore, history: list, *, write: int, reported: bool):
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
    ctx.run(
        tracker.update_from_response,
        cache_read_tokens=0,
        cache_write_tokens=write,
        messages=history,
        cache_usage_reported=reported,
    )
    return tracker


def _known_cold(store: SessionTrackerStore, history: list) -> bool:
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
    return ctx.run(tracker.cache_known_cold)


HISTORY = [{"role": "user", "content": "x" * 4000}]
GROWN = HISTORY + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]


class TestCacheKnownCold:
    def test_fresh_tracker_is_not_known_cold(self):
        assert PrefixCacheTracker("anthropic").cache_known_cold() is False

    def test_after_a_restart_the_lineage_is_not_known_cold(self):
        """A new store has no record; the provider cache may still be warm."""
        assert _known_cold(SessionTrackerStore(), GROWN) is False

    def test_turn_that_reported_zero_cache_usage_is_known_cold(self):
        store = SessionTrackerStore()
        _turn(store, HISTORY, write=0, reported=True)
        assert _known_cold(store, GROWN) is True

    def test_turn_without_cache_fields_is_not_known_cold(self):
        store = SessionTrackerStore()
        _turn(store, HISTORY, write=0, reported=False)
        assert _known_cold(store, GROWN) is False

    def test_follow_up_after_a_cache_write_is_not_cold(self):
        store = SessionTrackerStore()
        _turn(store, HISTORY, write=3200, reported=True)
        assert _known_cold(store, GROWN) is False


def _response(msg_id: str, usage: dict[str, int]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 10, "output_tokens": 3, **usage},
        },
    )


@pytest.mark.parametrize(
    ("first_usage", "expected"),
    [
        # Reported and nothing cached: the follow-up is known cold.
        ({"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}, [False, True, False]),
        # A gateway that drops the cache fields: never known cold.
        ({}, [False, False, False]),
    ],
)
def test_cold_only_after_an_observed_zero_cache_turn(first_usage, expected):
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
            _response("msg_1", first_usage),
            _response("msg_2", {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 5000}),
            _response("msg_3", {"cache_read_input_tokens": 5000, "cache_creation_input_tokens": 0}),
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
        body = {"model": "claude-opus-5-5", "max_tokens": 64, "system": system}
        history: list[dict[str, Any]] = [{"role": "user", "content": "hello " * 2000}]
        for turn in range(3):
            response = client.post(
                "/v1/messages", headers=headers, json={**body, "messages": history}
            )
            assert response.status_code == 200
            history = history + [
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                {"role": "user", "content": f"more {turn}"},
            ]

    assert seen == expected


def _sse(*events: dict[str, Any]) -> bytearray:
    import json

    return bytearray(
        b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)
    )


def _stream_usage(*events: dict[str, Any]) -> dict[str, Any] | None:
    from headroom.proxy.handlers.streaming import StreamingMixin

    class _Parser(StreamingMixin):
        def __init__(self) -> None:
            pass

    return _Parser()._parse_sse_usage_from_buffer({"sse_buffer": _sse(*events)}, "anthropic")


def _start(**usage: int) -> dict[str, Any]:
    return {"type": "message_start", "message": {"usage": {"input_tokens": 0, **usage}}}


def _delta(**usage: int) -> dict[str, Any]:
    return {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 5, **usage}}


class TestStreamedCacheUsage:
    """Upstreams such as Fireworks send the cache counts only in message_delta."""

    def test_cache_counts_only_in_message_delta_are_reported(self):
        usage = _stream_usage(
            _start(),
            _delta(input_tokens=1200, cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )
        assert usage is not None and usage.get("cache_usage_reported")
        tracker = PrefixCacheTracker("anthropic")
        tracker.update_from_response(
            cache_read_tokens=usage["cache_read_input_tokens"],
            cache_write_tokens=usage["cache_creation_input_tokens"],
            messages=[{"role": "user", "content": "hi"}],
            cache_usage_reported=bool(usage.get("cache_usage_reported")),
        )
        assert tracker.cache_known_cold() is True

    def test_zeros_in_message_delta_keep_a_message_start_hit(self):
        usage = _stream_usage(
            _start(cache_read_input_tokens=9000, cache_creation_input_tokens=0),
            _delta(cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )
        assert usage is not None and usage["cache_read_input_tokens"] == 9000

    def test_no_cache_counts_anywhere_are_not_reported(self):
        usage = _stream_usage(_start(), _delta(input_tokens=1200))
        assert usage is not None and not usage.get("cache_usage_reported")
