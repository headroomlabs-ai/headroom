"""The Anthropic handler tells the net-cost gate when a cache is cold.

Known cold means this lineage's last response reported its prompt-cache
usage and cached nothing. A lineage with no record (a new conversation,
or one whose tracker was lost after a restart, on another instance, or by
eviction) is compressed as a proxy holding the record compressed it: priced cold
when a Claude request carries no message breakpoint, since Claude then
caches no message; otherwise each earlier user message is named to the
router with the request it was new in, so it is treated as it was then.
"""

from __future__ import annotations

import contextvars
import json
from types import SimpleNamespace
from typing import Any

import pytest

from headroom.cache.prefix_tracker import (
    PrefixCacheTracker,
    SessionTrackerStore,
    messages_can_hit_prompt_cache,
)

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


def _has_record(store: SessionTrackerStore, history: list) -> bool:
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
    return ctx.run(tracker.cache_has_record)


HISTORY = [{"role": "user", "content": "x" * 4000}]
GROWN = HISTORY + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]


class TestCacheKnownCold:
    def test_fresh_tracker_is_not_known_cold(self):
        assert PrefixCacheTracker("anthropic").cache_known_cold() is False

    def test_after_a_restart_the_lineage_is_not_known_cold(self):
        """A new store has no record of the turn; known-cold reports only observed zeros."""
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


@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
@pytest.mark.parametrize(
    ("cache_tokens", "reported", "cold"),
    [
        (1000, True, False),
        (1000, False, False),  # One counter present, and it is not zero.
        (0, True, True),
        (0, False, False),  # Counters missing, or a lone zero: unknown.
    ],
)
@pytest.mark.parametrize("before", ["warm", "cold", "unknown", "no-record"])
def test_a_response_with_no_recorded_snapshot_updates_the_cold_mark(
    tmp_path, before, cache_tokens, reported, cold, restart
):
    """Turn 2's snapshot is skipped; its cache counters alone decide the mark."""
    store = SessionTrackerStore()
    if before != "no-record":
        _turn(store, HISTORY, write=3200 if before == "warm" else 0, reported=before != "unknown")
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=GROWN)
    resumed = tracker.get_last_forwarded_messages()
    ctx.run(tracker.note_unrecorded_cache_use, cache_tokens, cache_usage_reported=reported)
    if restart:
        store = _reloaded(store, tmp_path)
    after = GROWN + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=after)
    assert ctx.run(tracker.cache_known_cold) is cold
    # The skipped turn's messages are not kept, and only a cold turn drops the counts.
    assert ctx.run(tracker.get_last_forwarded_messages) == resumed
    assert tracker._cached_token_count == (3200 if before == "warm" and not cold else 0)


@pytest.mark.parametrize("before", ["warm", "cold"])
@pytest.mark.parametrize("reported", [True, False])
def test_a_turn_with_no_snapshot_leaves_the_turn_it_resumed_alone(before, reported):
    """A sibling off turn 1 is priced by turn 1, not by turn 2's response."""
    store = SessionTrackerStore()
    _turn(store, HISTORY, write=3200 if before == "warm" else 0, reported=True)
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=GROWN)
    ctx.run(tracker.note_unrecorded_cache_use, 0, cache_usage_reported=reported)
    side = HISTORY + GROWN[1:2] + [{"role": "user", "content": "side"}]
    assert _known_cold(store, side) is (before == "cold")


@pytest.mark.parametrize(("reported", "idle"), [(False, 0), (True, 600)])
def test_a_skipped_snapshot_without_cache_counters_counts_as_use(reported, idle):
    """As on a recorded turn: missing counters restart the idle gap, explicit zeros do not."""
    store = SessionTrackerStore()
    tracker = _turn(store, HISTORY, write=3200, reported=True)
    ctx = contextvars.Context()
    ctx.run(store.resolve_tracker, "sid", "anthropic", messages=GROWN)
    tracker._last_cache_activity -= 600
    ctx.run(tracker.note_unrecorded_cache_use, 0, cache_usage_reported=reported)
    _known_cold(store, GROWN + _AFTER)
    assert tracker._idle_seconds_at_fetch == pytest.approx(idle, abs=60)


def test_a_skipped_snapshot_keeps_its_cache_key_after_a_sibling_answers():
    """The follow-up resumes the skipped turn, so its miss is compared with that turn's key."""
    from headroom.cache.miss_forensics import RequestKeyFingerprint

    def key(speed: str):
        return RequestKeyFingerprint.from_request({"model": "m", "messages": [], "speed": speed})

    store = SessionTrackerStore()
    tracker = _turn(store, HISTORY, write=3200, reported=True)
    skipped = contextvars.Context()
    skipped.run(store.resolve_tracker, "sid", "anthropic", messages=GROWN)
    skipped.run(tracker.note_unrecorded_key, key("fast"))
    skipped.run(tracker.note_unrecorded_cache_use, 3200, cache_usage_reported=True)

    side = GROWN[:-1] + [{"role": "user", "content": "side question"}]
    sibling = contextvars.Context()
    sibling.run(store.resolve_tracker, "sid", "anthropic", messages=side)
    sibling.run(tracker.update_from_response, 3200, 0, side, key_fingerprint=key("standard"))

    after = contextvars.Context()
    after.run(store.resolve_tracker, "sid", "anthropic", messages=GROWN + _AFTER)
    assert after.run(tracker._request_key_fingerprint) == key("fast")


def test_a_warm_side_query_off_an_earlier_turn_keeps_the_cold_mark():
    """A side query resumes turn 1 and so shares the main turn's number; its warm
    response must not clear the cold mark the main turn's 0/0 response left."""
    store = SessionTrackerStore()

    def send(history: list, read: int, write: int):
        ctx = contextvars.Context()
        tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=read,
            cache_write_tokens=write,
            messages=history,
            cache_usage_reported=True,
        )
        return tracker

    first = HISTORY
    main = first + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]
    side = first + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Name this session."},
    ]
    send(first, 3000, 0)
    tracker = send(main, 0, 0)
    assert send(side, 2000, 500) is tracker
    grown = main + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
    assert _known_cold(store, grown) is True
    side_next = side + [
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "ok"},
    ]
    assert _known_cold(store, side_next) is False


def _send(store: SessionTrackerStore, history: list, read: int, write: int) -> None:
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
    ctx.run(
        tracker.update_from_response,
        cache_read_tokens=read,
        cache_write_tokens=write,
        messages=history,
        cache_usage_reported=True,
    )


def _reloaded(store: SessionTrackerStore, tmp_path) -> SessionTrackerStore:
    path = str(tmp_path / "prefix-state.json")
    assert store.save_state(path) == 1
    restored = SessionTrackerStore()
    assert restored.load_state(path) == 1
    return restored


_REPLY = {"role": "assistant", "content": "ok"}
_AFTER = [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]


@pytest.mark.parametrize("main_cold", [True, False], ids=["cold-main", "warm-main"])
@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
def test_turn_one_resumed_twice_keeps_each_resume_s_own_mark(tmp_path, main_cold, restart):
    """Turn 1 is resumed twice, one after the other, one cold (0/0) and one warm.

    Both responses are turn 2 of the lineage. Each state keeps its own mark,
    in memory and after save_state/load_state (``cold_keys`` names the cold
    states by the turn id the store issued), so the follow-up to each is
    priced by its own response.
    """
    store = SessionTrackerStore()
    main = HISTORY + [_REPLY, {"role": "user", "content": "more"}]
    side = HISTORY + [_REPLY, {"role": "user", "content": "Name this session."}]
    _send(store, HISTORY, 3000, 0)
    _send(store, main, *((0, 0) if main_cold else (2000, 500)))
    _send(store, side, *((2000, 500) if main_cold else (0, 0)))
    if restart:
        store = _reloaded(store, tmp_path)
    # A probe is itself a request on the lineage, so each store gets one;
    # test_the_side_query_keeps_its_own_mark asks about the other resume.
    assert _known_cold(store, main + _AFTER) is main_cold


@pytest.mark.parametrize("main_cold", [True, False], ids=["cold-main", "warm-main"])
@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
def test_the_side_query_keeps_its_own_mark(tmp_path, main_cold, restart):
    """The same two resumes; the follow-up to the side query is priced by its response."""
    store = SessionTrackerStore()
    main = HISTORY + [_REPLY, {"role": "user", "content": "more"}]
    side = HISTORY + [_REPLY, {"role": "user", "content": "Name this session."}]
    _send(store, HISTORY, 3000, 0)
    _send(store, main, *((0, 0) if main_cold else (2000, 500)))
    _send(store, side, *((2000, 500) if main_cold else (0, 0)))
    if restart:
        store = _reloaded(store, tmp_path)
    assert _known_cold(store, side + _AFTER) is not main_cold


@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
def test_a_warm_side_query_after_a_cold_main_turn_keeps_its_mark(tmp_path, restart):
    """A side query off turn 1 after a cold main turn: the main turn keeps its mark.

    Two or more forks off one turn push the main turn out of the three-entry
    lineage history, as before this mark was kept per state.
    """
    store = SessionTrackerStore()
    main = HISTORY + [_REPLY, {"role": "user", "content": "more"}]
    _send(store, HISTORY, 3000, 0)
    _send(store, main, 0, 0)
    _send(store, HISTORY + [_REPLY, {"role": "user", "content": "side"}], 2000, 500)
    if restart:
        store = _reloaded(store, tmp_path)
    assert _known_cold(store, main + _AFTER) is True


def test_a_progress_summary_while_the_main_turn_is_in_flight_keeps_its_mark():
    """A summary off turn 1 answers warm before the main turn's 0/0 response arrives."""
    store = SessionTrackerStore()
    main = HISTORY + [_REPLY, {"role": "user", "content": "more"}]
    _send(store, HISTORY, 3000, 0)
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=main)
    _send(store, HISTORY + [_REPLY, {"role": "user", "content": "summary"}], 2000, 500)
    ctx.run(
        tracker.update_from_response,
        cache_read_tokens=0,
        cache_write_tokens=0,
        messages=main,
        cache_usage_reported=True,
    )
    assert _known_cold(store, main + _AFTER) is True


@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
def test_a_fork_while_the_next_main_turn_is_in_flight_keeps_its_mark(tmp_path, restart):
    """A side query answered off turn 2 before turn 3 is sent, then a fork off
    turn 2 while turn 3 is in flight: turn 3's 0/0 response keeps its mark."""
    store = SessionTrackerStore()
    turn2 = HISTORY + [_REPLY, {"role": "user", "content": "more"}]
    _send(store, HISTORY, 3000, 0)
    _send(store, turn2, 2000, 500)
    _send(store, turn2 + [_REPLY, {"role": "user", "content": "Name this session."}], 2000, 500)
    turn3 = turn2 + [_REPLY, {"role": "user", "content": "next"}]
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=turn3)
    _send(store, turn2 + [_REPLY, {"role": "user", "content": "side 2"}], 2000, 500)
    ctx.run(
        tracker.update_from_response,
        cache_read_tokens=0,
        cache_write_tokens=0,
        messages=turn3,
        cache_usage_reported=True,
    )
    assert max(len(t._turn_states) for t in store._trackers.values()) <= 3
    if restart:
        store = _reloaded(store, tmp_path)
    assert _known_cold(store, turn3 + _AFTER) is True


class TestCacheHasRecord:
    def test_fresh_tracker_has_no_record(self):
        assert PrefixCacheTracker("anthropic").cache_has_record() is False

    def test_after_a_restart_the_lineage_has_no_record(self):
        assert _has_record(SessionTrackerStore(), GROWN) is False

    @pytest.mark.parametrize(("write", "reported"), [(0, True), (0, False), (3200, True)])
    def test_any_recorded_response_is_a_record(self, write, reported):
        store = SessionTrackerStore()
        _turn(store, HISTORY, write=write, reported=reported)
        assert _has_record(store, GROWN) is True

    def test_restored_state_keeps_known_cold(self, tmp_path):
        """A restored 0/0 lineage is still known cold after a graceful restart."""
        store = SessionTrackerStore()
        _turn(store, HISTORY, write=0, reported=True)
        path = str(tmp_path / "prefix-state.json")
        assert store.save_state(path) == 1
        restored = SessionTrackerStore()
        assert restored.load_state(path) == 1
        assert _known_cold(restored, GROWN) is True

    def test_state_written_without_cold_marks_still_loads(self, tmp_path):
        """A file from before the cold marks were saved loads, with no turn known cold."""
        import json

        store = SessionTrackerStore()
        _turn(store, HISTORY, write=0, reported=True)
        path = tmp_path / "prefix-state.json"
        assert store.save_state(str(path)) == 1
        data = json.loads(path.read_text())
        for entry in data["trackers"]:
            del entry["meta"]["cold_keys"]
            del entry["meta"]["cold_state"]
        path.write_text(json.dumps(data))
        restored = SessionTrackerStore()
        assert restored.load_state(str(path)) == 1
        assert _has_record(restored, GROWN) is True
        assert _known_cold(restored, GROWN) is False

    def test_restored_state_keeps_the_record(self, tmp_path):
        """HEADROOM_PREFIX_STATE_FILE carries the record across a graceful restart."""
        store = SessionTrackerStore()
        _turn(store, HISTORY, write=3200, reported=True)
        path = str(tmp_path / "prefix-state.json")
        assert store.save_state(path) == 1
        restored = SessionTrackerStore()
        assert restored.load_state(path) == 1
        assert _has_record(restored, GROWN) is True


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


COLD = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
WRITE = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 5000}
READ = {"cache_read_input_tokens": 5000, "cache_creation_input_tokens": 0}
SYSTEM = [{"type": "text", "text": "You are terse. " * 200}]
MARKER = {"type": "ephemeral"}


def _history(turns: int, *, blocks: bool = True) -> list[dict[str, Any]]:
    """A conversation after ``turns`` replies; ``blocks`` sends them as list content."""
    history: list[dict[str, Any]] = [{"role": "user", "content": "hello " * 2000}]
    for turn in range(turns):
        reply: Any = [{"type": "text", "text": "ok"}] if blocks else "ok"
        history = history + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"more {turn}"},
        ]
    return history


def _pipeline_kwargs_seen(
    requests: list[dict[str, Any]],
    usages: list[dict[str, int]],
    *,
    mode: str = "token",
    **overrides: Any,
) -> list[dict[str, Any]]:
    """POST each request to one new proxy; the kwargs its pipeline saw."""
    config = ProxyConfig(
        optimize=True,
        mode=mode,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
        **overrides,
    )
    seen: list[dict[str, Any]] = []
    responses = iter([_response(f"msg_{i}", usage) for i, usage in enumerate(usages)])
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy

        def fake_apply(**kwargs):
            seen.append(kwargs)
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
        for request in requests:
            body = {"model": "claude-opus-5-5", "max_tokens": 64, "system": SYSTEM, **request}
            response = client.post("/v1/messages", headers=headers, json=body)
            assert response.status_code == 200
    return seen


def _cache_cold_seen(requests: list[dict[str, Any]], usages: list[dict[str, int]]) -> list[Any]:
    """POST each request to one new proxy; the ``cache_cold`` its pipeline saw."""
    return [kwargs.get("cache_cold") for kwargs in _pipeline_kwargs_seen(requests, usages)]


THREE_TURNS = [{"messages": _history(turn)} for turn in range(3)]


@pytest.mark.parametrize(
    ("first_usage", "expected"),
    [
        # Reported and nothing cached: the follow-up is known cold too.
        (COLD, [True, True, False]),
        # A gateway that drops the cache fields: only the first request is cold.
        ({}, [True, False, False]),
    ],
)
def test_cache_cold_on_first_request_and_after_a_zero_cache_turn(first_usage, expected):
    assert _cache_cold_seen(THREE_TURNS, [first_usage, WRITE, READ]) == expected


@pytest.mark.parametrize(("usage", "cold"), [(WRITE, False), (COLD, True)])
def test_cache_use_on_a_turn_with_no_snapshot_clears_the_cold_mark(monkeypatch, usage, cold):
    """Injected memory that cannot be stripped skips the snapshot, not the cache use."""
    from headroom.proxy.handlers import anthropic as handler

    real, calls = handler.strip_injected_memory_for_snapshot, []

    def second_is_ambiguous(messages, injected):
        calls.append(1)
        return None if len(calls) == 2 else real(messages, injected)

    monkeypatch.setattr(handler, "strip_injected_memory_for_snapshot", second_is_ambiguous)
    assert _cache_cold_seen(THREE_TURNS, [COLD, usage, READ]) == [True, True, cold]
    assert len(calls) == 3


def test_a_zero_cache_side_query_after_a_turn_with_no_snapshot_is_not_resumed(monkeypatch):
    """T1 writes, T2 reads but has no snapshot, a side query caches nothing: T3 is warm."""
    from headroom.proxy.handlers import anthropic as handler

    real, calls = handler.strip_injected_memory_for_snapshot, []

    def second_is_ambiguous(messages, injected):
        calls.append(1)
        return None if len(calls) == 2 else real(messages, injected)

    monkeypatch.setattr(handler, "strip_injected_memory_for_snapshot", second_is_ambiguous)
    side = {"messages": _history(1)[:-1] + [{"role": "user", "content": "side question"}]}
    requests = [*THREE_TURNS[:2], side, THREE_TURNS[2]]
    assert _cache_cold_seen(requests, [WRITE, READ, COLD, READ])[-1] is False
    assert len(calls) == 4


@pytest.mark.parametrize(
    ("usage", "last_usage", "cold"),
    [
        (WRITE, {}, False),
        (COLD, {}, True),
        # Zeros in the closing event do not undo the write message_start reported.
        (WRITE, COLD, False),
    ],
)
def test_bedrock_streamed_cache_use_with_no_snapshot_clears_the_cold_mark(
    monkeypatch, usage, last_usage, cold
):
    """The same through a streaming backend (``_stream_response_bedrock``)."""
    from unittest.mock import MagicMock

    from headroom.backends.base import StreamEvent
    from headroom.proxy.handlers import streaming as handler

    real, calls, seen = handler.strip_injected_memory_for_snapshot, [], []

    def second_is_ambiguous(messages, injected):
        calls.append(1)
        return None if len(calls) == 2 else real(messages, injected)

    monkeypatch.setattr(handler, "strip_injected_memory_for_snapshot", second_is_ambiguous)
    usages = iter([(COLD, {}), (usage, last_usage), (READ, {})])

    async def stream_message(body, headers):  # noqa: ANN001
        message = {"id": "m", "type": "message", "role": "assistant", "content": []}
        first, last = next(usages)
        message["usage"] = {"input_tokens": 10, **first}
        delta = {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3, **last}}
        for event in (
            {"type": "message_start", "message": message},
            {"type": "message_delta", **delta},
            {"type": "message_stop"},
        ):
            yield StreamEvent(event_type=event["type"], data=event)

    backend = MagicMock(stream_message=stream_message)
    backend.name = "bedrock"
    backend.map_model_id.side_effect = lambda model: model
    monkeypatch.setattr("headroom.proxy.server.AnyLLMBackend", lambda *a, **k: backend)
    config = ProxyConfig(
        optimize=True,
        mode="token",
        backend="anyllm",
        anyllm_provider="anthropic",
        cache_enabled=False,
        rate_limit_enabled=False,
        ccr_inject_tool=False,
        image_optimize=False,
    )
    with TestClient(create_app(config)) as client:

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

        client.app.state.proxy.anthropic_pipeline.apply = fake_apply
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        for request in THREE_TURNS:
            body = {"model": "claude-opus-5-5", "max_tokens": 64, "stream": True, **request}
            assert client.post("/v1/messages", headers=headers, json=body).status_code == 200
    assert seen == [True, True, cold]
    assert len(calls) == 3


@pytest.mark.parametrize(("write", "cold"), [(5000, False), (0, True)])
def test_streamed_cache_use_with_no_snapshot_clears_the_cold_mark(write, cold):
    import asyncio
    import time

    from headroom.proxy.memory_scope import InjectedMemory

    store = SessionTrackerStore()
    _turn(store, HISTORY, write=0, reported=True)
    ctx = contextvars.Context()
    tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=GROWN)
    proxy = create_app(ProxyConfig(cache_enabled=False, log_requests=False)).state.proxy
    finalize = proxy._finalize_stream_response(
        body={"model": "claude-opus-5-5", "messages": GROWN},
        provider="anthropic",
        model="claude-opus-5-5",
        request_id="r",
        original_tokens=10,
        optimized_tokens=10,
        tokens_saved=0,
        transforms_applied=[],
        optimization_latency=0.0,
        stream_state={
            "input_tokens": 10,
            "output_tokens": 3,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": write,
            "cache_creation_ephemeral_5m_input_tokens": 0,
            "cache_creation_ephemeral_1h_input_tokens": 0,
            "cache_usage_reported": True,
            "total_bytes": 0,
            "ttfb_ms": 1.0,
            "sse_buffer": bytearray(),
        },
        start_time=time.time(),
        prefix_tracker=tracker,
        original_messages=GROWN,
        # The recorded location does not carry the memory: no snapshot.
        injected_memory_text=InjectedMemory(text="m", anchor_text="gone", message_index=0),
    )
    ctx.run(asyncio.run, finalize)
    after = GROWN + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    assert _known_cold(store, after) is cold


@pytest.mark.parametrize("mode", ["token", "cache"])
@pytest.mark.parametrize(
    ("shape", "cold"),
    [
        # Strings only, no marker: the provider caches no message.
        ("unmarked", True),
        # Block content: the proxy marks the last block-style message itself.
        ("mixed", False),
        # A top-level cache_control (automatic caching).
        ("top-level-marker", False),
    ],
)
def test_restart_is_cold_only_without_a_message_breakpoint(monkeypatch, mode, shape, cold):
    """A restart without HEADROOM_PREFIX_STATE_FILE leaves no record of the lineage.

    Priced cold, the resumed request may only compress more than the proxy
    that held the record did; otherwise it keeps that proxy's bytes, which
    the provider cached.
    """
    import json

    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.delenv("HEADROOM_PREFIX_STATE_FILE", raising=False)
    last = len(OBSERVATIONS) - 1
    upstream = _CachingUpstream()
    served = _forward_through(upstream, [_shaped(t, shape) for t in range(last + 1)], mode)
    upstream.cached = served[-2]["messages"]
    (resumed,) = _forward_through(upstream, [_shaped(last, shape)], mode)
    if cold:
        assert len(json.dumps(resumed["messages"])) <= len(json.dumps(served[-1]["messages"]))
    else:
        kept = _common_prefix(resumed["messages"], served[-1]["messages"])
        assert kept >= len(served[-1]["messages"]) - 1


def test_cache_mode_prices_a_fresh_unmarked_request_cold():
    """Cache mode's cold start passes the same signal as token mode, without an idle gap."""
    seen = _pipeline_kwargs_seen([{"messages": _history(0)}], [WRITE], mode="cache")
    assert [kw.get("cache_cold") for kw in seen] == [True]
    assert "idle_seconds" not in seen[0]


@pytest.mark.parametrize(("backend", "cold"), [(False, False), (True, True)])
def test_a_top_level_marker_is_a_breakpoint_only_where_it_is_forwarded(monkeypatch, backend, cold):
    """A translating backend drops a top-level ``cache_control``, so it caches nothing there."""
    from unittest.mock import AsyncMock, MagicMock

    from headroom.backends.base import BackendResponse

    overrides = {}
    if backend:
        reply = BackendResponse(body=_response("m", COLD).json())
        translating = MagicMock(send_message=AsyncMock(return_value=reply))
        translating.name = "bedrock"
        translating.map_model_id.side_effect = lambda model: model
        monkeypatch.setattr("headroom.proxy.server.AnyLLMBackend", lambda *a, **k: translating)
        overrides = {"backend": "anyllm", "anyllm_provider": "anthropic"}
    request = {"messages": _history(0), "cache_control": MARKER}
    (seen,) = _pipeline_kwargs_seen([request], [WRITE], **overrides)
    assert seen["cache_cold"] is cold


def _marked_last(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``history`` as a client that marks only its newest message sends it."""
    last = history[-1]
    block = {"type": "text", "text": last["content"], "cache_control": MARKER}
    return history[:-1] + [{"role": last["role"], "content": [block]}]


class TestMessagesCanHitPromptCache:
    """Anthropic caches only at a breakpoint; the proxy marks list content itself."""

    def test_string_messages_without_markers_cannot_hit(self):
        assert messages_can_hit_prompt_cache(GROWN) is False

    def test_top_level_marker_can_hit(self):
        assert messages_can_hit_prompt_cache(GROWN, top_level_marker=True) is True

    def test_block_marker_can_hit(self):
        marked = [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {}}]}]
        assert messages_can_hit_prompt_cache(GROWN + marked) is True

    def test_message_level_marker_can_hit(self):
        marked = [{"role": "user", "content": "x", "cache_control": {"type": "ephemeral"}}]
        assert messages_can_hit_prompt_cache(GROWN + marked) is True

    def test_list_content_can_hit_because_the_proxy_marks_it(self):
        blocks = [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]}]
        assert messages_can_hit_prompt_cache(HISTORY + blocks) is True

    def test_no_messages_cannot_hit(self):
        assert messages_can_hit_prompt_cache(None) is False
        assert messages_can_hit_prompt_cache([]) is False


TOOL = {"name": "lookup", "description": "Look a row up.", "input_schema": {"type": "object"}}


@pytest.mark.parametrize(
    ("request_extra", "expected"),
    [
        ({}, True),
        # tools, system, then messages: these entries end before every message.
        ({"system": [{**SYSTEM[0], "cache_control": MARKER}]}, True),
        ({"tools": [{**TOOL, "cache_control": MARKER}]}, True),
        # Automatic caching marks the last cacheable block, a message.
        ({"cache_control": MARKER}, False),
        ({"messages": _marked_last(_history(2, blocks=False))}, False),
    ],
    ids=["unmarked", "system-marker-only", "tools-marker-only", "top-level", "message-marker"],
)
def test_fresh_request_is_cold_unless_a_message_breakpoint(request_extra, expected):
    request = {"messages": _history(2, blocks=False), **request_extra}
    assert _cache_cold_seen([request], [COLD]) == [expected]


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_a_model_that_may_cache_on_its_own_is_not_priced_cold(monkeypatch, mode):
    """Only a Claude model caches nothing without a breakpoint.

    A model that caches a prefix on its own cached the unmarked strings the
    proxy holding the record forwarded; a restarted proxy keeps those bytes.
    """
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.delenv("HEADROOM_PREFIX_STATE_FILE", raising=False)
    last = len(OBSERVATIONS) - 1
    requests = [_shaped(t, "unmarked") for t in range(last + 1)]
    upstream = _CachingUpstream(automatic=True)
    served = _forward_through(upstream, requests, mode, model="glm-4.6")
    upstream.cached = served[-2]["messages"]
    (resumed,) = _forward_through(upstream, [requests[-1]], mode, model="glm-4.6")
    kept = _common_prefix(resumed["messages"], served[-1]["messages"])
    assert kept >= len(served[-1]["messages"]) - 1


class TestCachesOnlyAtBreakpoints:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [("claude-opus-5-5", True), ("glm-4.6", False), ("gpt-5.1", False), (None, False)],
    )
    def test_claude_models_only(self, model, expected):
        from headroom.cache_economics import caches_only_at_breakpoints

        assert caches_only_at_breakpoints(model) is expected

    def test_an_alias_counts_as_its_target(self, monkeypatch):
        from headroom.cache_economics import caches_only_at_breakpoints

        monkeypatch.setenv("HEADROOM_MODEL_ALIAS_MAP", json.dumps({"corp-big": "claude-opus-5-5"}))
        assert caches_only_at_breakpoints("corp-big") is True


class TestLiveEnds:
    """Earlier user messages, each with the last index of the request it was new in."""

    def test_each_reply_ends_a_request(self):
        from headroom.proxy.handlers.anthropic import _live_ends

        messages = _marked_last(_history(3, blocks=False))
        # Slot 6 is new in this request: nothing earlier to reproduce.
        assert _live_ends(messages) == {0: 0, 2: 2, 4: 4}

    def test_messages_sent_together_share_their_request(self):
        from headroom.proxy.handlers.anthropic import _live_ends

        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "observation one"},
            {"role": "user", "content": "observation two"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "last"},
        ]
        assert _live_ends(messages) == {0: 0, 2: 3, 3: 3, 5: 5}

    def test_any_content_shape_is_mapped(self):
        from headroom.proxy.handlers.anthropic import _live_ends

        tool_use = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": [tool_use]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a"}],
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "more"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": MARKER}]},
        ]
        assert _live_ends(messages) == {0: 0, 2: 2, 4: 4}

    @pytest.mark.parametrize(
        "messages",
        [
            [],
            # A first request: no earlier user message.
            [{"role": "user", "content": "hello"}],
            # A first request of two user messages: no reply yet.
            [{"role": "user", "content": "x" * 400}, {"role": "user", "content": "q"}],
            # An assistant prefill last.
            _history(2, blocks=False) + [{"role": "assistant", "content": "Sure"}],
        ],
        ids=["empty", "first-request", "first-two-users", "prefill"],
    )
    def test_other_requests_map_nothing(self, messages):
        from headroom.proxy.handlers.anthropic import _live_ends

        assert _live_ends(messages) == {}

    def test_a_non_dict_message_maps_as_no_role(self):
        from headroom.proxy.handlers.anthropic import _live_ends

        messages = [
            {"role": "user", "content": "task"},
            "junk",
            {"role": "user", "content": "more"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "last"},
        ]
        assert _live_ends(messages) == {0: 2, 2: 2}
        assert _live_ends(["junk"]) == {}

    def test_handler_passes_them_only_without_a_record(self, monkeypatch):
        """The first request has no record; the second resumes the first's."""
        monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
        first = _marked_last(_history(2, blocks=False))
        second = _marked_last(_history(3, blocks=False))
        seen = _pipeline_kwargs_seen([{"messages": first}, {"messages": second}], [WRITE, READ])
        assert [kw.get("live_ends") for kw in seen] == [{0: 0, 2: 2}, {}]
        assert [kw.get("cache_cold") for kw in seen] == [False, False]

    def test_handler_passes_none_with_the_policy_off(self, monkeypatch):
        """Only the net-cost gate reads them."""
        monkeypatch.delenv("HEADROOM_NET_COST_POLICY", raising=False)
        (seen,) = _pipeline_kwargs_seen(
            [{"messages": _marked_last(_history(2, blocks=False))}], [READ]
        )
        assert seen.get("live_ends") == {}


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

    @pytest.mark.parametrize(
        ("start", "delta", "reported"),
        [
            # A lone read counter has no write signal: unknown, not cold.
            ({"cache_read_input_tokens": 0}, {}, False),
            ({}, {"cache_read_input_tokens": 0}, False),
            ({"cache_creation_input_tokens": 0}, {}, False),
            # Nulls are not counts.
            ({"cache_read_input_tokens": None, "cache_creation_input_tokens": None}, {}, False),
            ({"cache_read_input_tokens": 0, "cache_creation_input_tokens": None}, {}, False),
            # Both counters, in one event or split across the two.
            ({"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}, {}, True),
            ({"cache_read_input_tokens": 0}, {"cache_creation_input_tokens": 0}, True),
        ],
    )
    def test_cold_needs_both_counters_reported_as_ints(self, start, delta, reported):
        usage = _stream_usage(_start(**start), _delta(**delta))
        assert usage is not None and bool(usage.get("cache_usage_reported")) is reported

    def test_counters_split_across_reads_of_the_stream_are_both_seen(self):
        from headroom.proxy.handlers.streaming import StreamingMixin

        class _Parser(StreamingMixin):
            def __init__(self) -> None:
                pass

        parser = _Parser()
        state: dict[str, Any] = {"sse_buffer": _sse(_start(cache_read_input_tokens=0))}
        first = parser._parse_sse_usage_from_buffer(state, "anthropic")
        assert first is not None and not first.get("cache_usage_reported")
        state["sse_buffer"].extend(_sse(_delta(cache_creation_input_tokens=0)))
        second = parser._parse_sse_usage_from_buffer(state, "anthropic")
        assert second is not None and second.get("cache_usage_reported")


@pytest.mark.parametrize(
    ("usage", "reported"),
    [
        ({"cache_read_input_tokens": 0}, False),
        ({"cache_creation_input_tokens": 0}, False),
        ({"cache_read_input_tokens": None, "cache_creation_input_tokens": None}, False),
        ({"cache_read_input_tokens": 0, "cache_creation_input_tokens": None}, False),
        ({"cache_read_input_tokens": False, "cache_creation_input_tokens": False}, False),
        (COLD, True),
        (None, False),
    ],
)
def test_json_usage_claims_cold_only_with_both_counters(usage, reported):
    from headroom.proxy.handlers.anthropic import _cache_usage_reported

    assert _cache_usage_reported(usage) is reported


@pytest.mark.parametrize(
    ("first_usage", "expected"),
    [
        ({"cache_read_input_tokens": 0}, [True, False, False]),
        (
            {"cache_read_input_tokens": None, "cache_creation_input_tokens": None},
            [True, False, False],
        ),
        (COLD, [True, True, False]),
    ],
)
def test_a_lone_or_null_counter_in_a_json_response_is_not_cold(first_usage, expected):
    assert _cache_cold_seen(THREE_TURNS, [first_usage, WRITE, READ]) == expected


def _records(rows: int, tag: str) -> str:
    import json

    return json.dumps(
        [
            {"id": i, "service": f"svc-{i % 7}", "status": "ok", "msg": f"{tag} handled /items/{i}"}
            for i in range(rows)
        ],
        indent=2,
    )


OBSERVATIONS = [
    "Here are the records:\n" + _records(300, "alpha"),
    "And the next batch:\n" + _records(200, "beta"),
    "Which services had errors? Also these:\n" + _records(250, "gamma"),
    "Summarize by service.",
    "Now list the ids for svc-2.",
]


def _shaped(turn: int, shape: str) -> dict[str, Any]:
    """The request a client of ``shape`` sends at ``turn``."""
    messages: list[dict[str, Any]] = []
    for t in range(turn + 1):
        if shape == "mixed" and t == 1:
            # The reply to turn 0 ran a tool; its output is a tool_result block.
            tool_use = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"cmd": "ls"}}
            result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": OBSERVATIONS[t]}
            messages[-1] = {"role": "assistant", "content": [tool_use]}
            messages.append({"role": "user", "content": [result]})
        else:
            messages.append({"role": "user", "content": OBSERVATIONS[t]})
        if shape == "two-observations" and t == 1:
            messages.append({"role": "user", "content": "And: " + _records(150, "delta")})
        if t < turn:
            reply = (
                f"Next I will run:\n```sh\ncmd --step {t}\n```"
                if shape == "fenced"
                else f"noted {t}"
            )
            messages.append({"role": "assistant", "content": reply})
    body: dict[str, Any] = {"messages": messages}
    if shape == "top-level-marker":
        body["cache_control"] = {"type": "ephemeral"}
    elif shape != "unmarked":
        last = messages[-1]
        content = last["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        messages[-1] = {
            "role": "user",
            "content": blocks[:-1] + [{**blocks[-1], "cache_control": MARKER}],
        }
    return body


def _has_breakpoint(body: dict[str, Any]) -> bool:
    import json

    return "cache_control" in json.dumps(body.get("messages")) or "cache_control" in body


def _plain(message: dict[str, Any]) -> dict[str, Any]:
    """A message as the provider's cache sees it: blocks, without markers."""
    content = message.get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    blocks = [{k: v for k, v in block.items() if k != "cache_control"} for block in content]
    return {"role": message.get("role"), "content": blocks}


def _common_prefix(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
    n = 0
    while n < min(len(a), len(b)) and _plain(a[n]) == _plain(b[n]):
        n += 1
    return n


class _CachingUpstream:
    """Records forwarded bodies and reports a prompt cache keyed on the message prefix.

    ``automatic`` caches every request, as a model that caches a prefix on its
    own does; otherwise only a request with a message breakpoint is cached.
    """

    def __init__(self, *, automatic: bool = False) -> None:
        self.forwarded: list[dict[str, Any]] = []
        self.cached: list[dict[str, Any]] = []
        self.automatic = automatic

    def respond(self, body: dict[str, Any]) -> httpx.Response:
        import copy
        import json

        self.forwarded.append(copy.deepcopy(body))
        messages = body.get("messages", [])
        usage = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        if self.automatic or _has_breakpoint(body):
            hit = _common_prefix(messages, self.cached)
            read = len(json.dumps(messages[:hit])) // 4
            usage = {
                "cache_read_input_tokens": read,
                "cache_creation_input_tokens": len(json.dumps(messages)) // 4 - read,
            }
            self.cached = copy.deepcopy(messages)
        return _response(f"msg_{len(self.forwarded)}", usage)


# Where a client sends its requests: path, model (None: Vertex, model in the
# path), extra ProxyConfig fields, and whether a LiteLLM backend forwards them.
SURFACES: dict[str, dict[str, Any]] = {
    "anthropic": {"path": "/v1/messages", "model": "claude-opus-5-5"},
    "vertex": {
        "path": "/v1/projects/p/locations/us-east5/publishers/anthropic/models/"
        "claude-opus-5-5:rawPredict",
        "model": None,
    },
    "openrouter": {
        "path": "/v1/messages",
        "model": "anthropic/claude-opus-4.5",
        "config": {"anthropic_api_url": "https://openrouter.ai/api"},
    },
    "litellm": {"path": "/v1/messages", "model": "claude-opus-5-5", "backend": True},
}


def _forward_through(
    upstream: _CachingUpstream,
    requests: list[dict[str, Any]],
    mode: str,
    *,
    surface: str = "anthropic",
    model: str | None = None,
    before: dict[int, dict[str, Any]] | None = None,
    responses: list[httpx.Response] | None = None,
) -> list[dict[str, Any]]:
    """POST each request through one new proxy with the real pipeline.

    ``before[i]`` is another conversation's request sent just before request
    ``i``; ``responses``, when given, collects each response to ``requests``.
    """
    import copy
    from types import SimpleNamespace

    surf = SURFACES[surface]
    config = ProxyConfig(
        optimize=True,
        mode=mode,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
        compress_user_messages=True,
        **surf.get("config", {}),
    )
    start = len(upstream.forwarded)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy

        async def fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            import json

            return upstream.respond(body if isinstance(body, dict) else json.loads(body))

        proxy._retry_request = fake_retry
        if surf.get("backend"):

            class _Backend:
                name = "litellm-anthropic"

                async def send_message(self, body, headers):  # noqa: ANN001
                    response = upstream.respond(copy.deepcopy(body))
                    return SimpleNamespace(
                        status_code=200, body=response.json(), error=None, headers={}
                    )

            proxy.anthropic_backend = _Backend()
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        for i, request in enumerate(requests):
            if before and i in before:
                other = {"model": "claude-opus-5-5", "max_tokens": 64, **before[i]}
                cached = upstream.cached
                assert client.post("/v1/messages", headers=headers, json=other).status_code == 200
                upstream.forwarded.pop()
                upstream.cached = cached
            body = {"max_tokens": 64, "system": SYSTEM, **request}
            if model or surf["model"]:
                body["model"] = model or surf["model"]
            else:
                body["anthropic_version"] = "vertex-2023-10-16"
            response = client.post(surf["path"], headers=headers, json=body)
            assert response.status_code == 200
            if responses is not None:
                responses.append(response)
    return upstream.forwarded[start:]


@pytest.mark.parametrize("mode", ["token", "cache"])
@pytest.mark.parametrize(
    "shape", ["marked-last", "top-level-marker", "mixed", "two-observations", "fenced"]
)
def test_a_proxy_without_the_record_forwards_the_same_bytes(monkeypatch, mode, shape):
    """Two proxies, one that served the whole conversation and one that sees only its last turn.

    The second has no record (a restart without HEADROOM_PREFIX_STATE_FILE,
    another instance). Every message before the newest must go out as the
    first forwarded it, so the provider's cached prefix still matches. The
    first proxy forwards each turn while it is new and then replays those
    bytes, since the provider confirmed them.
    """
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.delenv("HEADROOM_PREFIX_STATE_FILE", raising=False)
    last = len(OBSERVATIONS) - 1
    upstream = _CachingUpstream()
    served = _forward_through(upstream, [_shaped(t, shape) for t in range(last + 1)], mode)
    upstream.cached = served[-2]["messages"]
    (resumed,) = _forward_through(upstream, [_shaped(last, shape)], mode)
    kept = _common_prefix(resumed["messages"], served[-1]["messages"])
    assert kept >= len(served[-1]["messages"]) - 1


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_without_a_breakpoint_a_resumed_request_is_no_larger(monkeypatch, mode):
    """Unmarked strings cache nothing, so the cold-priced resume may only compress more."""
    import json

    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    last = len(OBSERVATIONS) - 1
    upstream = _CachingUpstream()
    served = _forward_through(upstream, [_shaped(t, "unmarked") for t in range(last + 1)], mode)
    (resumed,) = _forward_through(upstream, [_shaped(last, "unmarked")], mode)
    assert len(json.dumps(resumed["messages"])) <= len(json.dumps(served[-1]["messages"]))


def _served_and_resumed(
    monkeypatch, mode: str, shape: str, **forward: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One proxy serves every turn; a new one, with no record, sees only the last."""
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.delenv("HEADROOM_PREFIX_STATE_FILE", raising=False)
    last = len(OBSERVATIONS) - 1
    requests = [_shaped(t, shape) for t in range(last + 1)]
    upstream = _CachingUpstream()
    served = _forward_through(upstream, requests, mode, **forward)
    upstream.cached = served[-2]["messages"]
    (resumed,) = _forward_through(upstream, [requests[-1]], mode, **forward)
    return served, resumed


@pytest.mark.parametrize("mode", ["token", "cache"])
@pytest.mark.parametrize("surface", ["vertex", "openrouter", "litellm"])
def test_other_surfaces_without_the_record_forward_the_same_bytes(monkeypatch, mode, surface):
    """Vertex's rawPredict path, a gateway model id and a LiteLLM backend price alike."""
    served, resumed = _served_and_resumed(monkeypatch, mode, "marked-last", surface=surface)
    kept = _common_prefix(resumed["messages"], served[-1]["messages"])
    assert kept >= len(served[-1]["messages"]) - 1


@pytest.mark.parametrize("mode", ["token", "cache"])
@pytest.mark.parametrize("shape", ["marked-last", "mixed"])
def test_state_none_resume_forwards_what_the_record_would(monkeypatch, mode, shape):
    """HEADROOM_STATE=none keeps no snapshot: every turn is compressed as if new.

    So a proxy that served the whole conversation holds no more record than a
    new one, and both must forward the last turn alike.
    """
    import json

    monkeypatch.setenv("HEADROOM_STATE", "none")
    served, resumed = _served_and_resumed(monkeypatch, mode, shape)
    if mode == "token":
        assert json.dumps([_plain(m) for m in resumed["messages"]]) == json.dumps(
            [_plain(m) for m in served[-1]["messages"]]
        )
    else:
        kept = _common_prefix(resumed["messages"], served[-1]["messages"])
        assert kept >= len(served[-1]["messages"]) - 1


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_state_none_token_mode_takes_no_arrival_view(monkeypatch, mode):
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.setenv("HEADROOM_STATE", "none")
    request = {"messages": _marked_last(_history(2, blocks=False))}
    (seen,) = _pipeline_kwargs_seen([request], [READ], mode=mode)
    assert bool(seen.get("live_ends")) is (mode == "cache")


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_replay_mode_is_unchanged(monkeypatch, mode):
    """HEADROOM_PREFIX_MODE=replay recomputes the frozen prefix with no record anyway."""
    import json

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    served, resumed = _served_and_resumed(monkeypatch, mode, "marked-last")
    assert json.dumps([_plain(m) for m in resumed["messages"]]) == json.dumps(
        [_plain(m) for m in served[-1]["messages"]]
    )


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_an_evicted_tracker_forwards_the_same_bytes(monkeypatch, mode):
    """Another conversation evicts this one's tracker before its last turn."""
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "1")
    monkeypatch.delenv("HEADROOM_PREFIX_STATE_FILE", raising=False)
    last = len(OBSERVATIONS) - 1
    requests = [_shaped(t, "marked-last") for t in range(last + 1)]
    reference = _forward_through(_CachingUpstream(), requests, mode)
    other = {
        "system": [{"type": "text", "text": "Other system. " * 200}],
        "messages": [{"role": "user", "content": "unrelated " * 300 + "zz"}],
    }
    evicted = _forward_through(_CachingUpstream(), requests, mode, before={last: other})
    kept = _common_prefix(evicted[-1]["messages"], reference[-1]["messages"])
    assert kept >= len(reference[-1]["messages"]) - 1


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_a_second_worker_forwards_the_same_bytes(monkeypatch, tmp_path, mode):
    """Multiple workers ignore HEADROOM_PREFIX_STATE_FILE, so a worker has no record."""
    served, resumed = _served_and_resumed(monkeypatch, mode, "marked-last")
    monkeypatch.setenv("HEADROOM_PREFIX_STATE_FILE", str(tmp_path / "prefix-state.json"))
    monkeypatch.setenv("HEADROOM_PROXY_CONFIG_JSON", "{}")
    upstream = _CachingUpstream()
    upstream.cached = served[-2]["messages"]
    (worker,) = _forward_through(upstream, [_shaped(len(OBSERVATIONS) - 1, "marked-last")], mode)
    kept = _common_prefix(worker["messages"], served[-1]["messages"])
    assert kept >= len(served[-1]["messages"]) - 1
    assert worker["messages"] == resumed["messages"]


# The tracker fields c47e3d7e saves in a state file. Its reader takes them by name
# and ignores any other.
BASE_META_KEYS = {
    "key",
    "session",
    "affinity",
    "provider",
    "last_activity",
    "last_cache_activity",
    "last_turn_ttl",
    "cache_ttl",
    "state",
    "turns",
    "history",
    "maturation",
}


def test_a_state_file_this_writes_loads_in_a_reader_that_predates_cold_marks(tmp_path):
    """Only the cold marks are added and the file version is unchanged, so that reader loads it.

    (The reverse, a file without them, is
    TestCacheHasRecord.test_state_written_without_cold_marks_still_loads.)
    """
    import json

    store = SessionTrackerStore()
    _turn(store, HISTORY, write=0, reported=True)
    path = tmp_path / "prefix-state.json"
    assert store.save_state(str(path)) == 1
    data = json.loads(path.read_text())
    assert data["version"] == 1
    (entry,) = data["trackers"]
    assert set(entry["meta"]) - BASE_META_KEYS == {"cold_keys", "cold_state"}
    # The states keep the six fields that reader unpacks.
    assert len(entry["meta"]["state"]) == 6
    assert all(len(s) == 6 for _, s in entry["meta"]["turns"])
    assert BASE_META_KEYS <= set(entry["meta"])


def test_transforms_header_stays_bounded_on_a_long_conversation(monkeypatch):
    """3,000 messages after the first, no record: a per-message tag must not grow the header.

    Clients cap a header line (aiohttp at 8,190 bytes); the tags repeat per
    message, so the header counts each one instead.
    """
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    monkeypatch.delenv("HEADROOM_PREFIX_STATE_FILE", raising=False)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "task " * 50}]
    for i in range(1500):
        if i % 2:
            tool_use = {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"n": i}}
            result = {"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok. " * 40}
            messages += [
                {"role": "assistant", "content": [tool_use]},
                {"role": "user", "content": [result]},
            ]
        else:
            messages += [
                {"role": "assistant", "content": f"noted {i}"},
                {"role": "user", "content": f"observation {i}: " + "status ok. " * 20},
            ]
    messages[-1] = {
        "role": "user",
        "content": [{"type": "text", "text": "next", "cache_control": MARKER}],
    }
    assert len(messages) == 3001
    responses: list[httpx.Response] = []
    _forward_through(_CachingUpstream(), [{"messages": messages}], "token", responses=responses)
    (response,) = responses
    assert len(response.headers.get("x-headroom-transforms", "")) < 1024
