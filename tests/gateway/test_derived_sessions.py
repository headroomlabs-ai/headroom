"""Derived sessions on ``/v1/compress`` gateway turns (GW-201, GW-202).

A gateway turn that sends no ``config.session_id`` runs in session mode when it
carries Claude Code's session header or declares ``session_affinity: true``.
These tests protect what that must never
cost: replay is byte-exact turn over turn, conversations behind one gateway
token never share state, a forced id collision resets instead of blending, and
a timed-out turn records nothing.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from tests.gateway.conftest import compress
from tests.gateway.fake_provider import strip_cache_control
from tests.gateway.replicas import share_one_redis
from tests.gateway.samples import SYSTEM_PROMPT, anthropic_tool_history, anthropic_tools

CLAUDE = "claude-sonnet-4-5"
CC = {"type": "ephemeral"}


def _turn_one(opening: str = "Get items") -> list[dict[str, Any]]:
    history = anthropic_tool_history()
    history[0]["content"] = opening
    history[-1]["content"][-1]["cache_control"] = CC
    return history


def _turn_two(opening: str = "Get items") -> list[dict[str, Any]]:
    history = anthropic_tool_history()
    history[0]["content"] = opening
    sort = {"role": "user", "content": [{"type": "text", "text": "Sort.", "cache_control": CC}]}
    return [*history, {"role": "assistant", "content": "Listed."}, sort]


def _diverging_turn(opening: str = "Get items") -> list[dict[str, Any]]:
    """Same opening message, then another conversation entirely."""
    rows = [{"id": i, "note": f"other-{i:03d}-" + "y" * 200} for i in range(200)]
    use = {"type": "tool_use", "id": "toolu_9", "name": "list_notes", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "toolu_9", "content": json.dumps(rows)}
    return [
        {"role": "user", "content": opening},
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [{**result, "cache_control": CC}]},
    ]


AFFINITY = {"can_relay_response": True, "session_affinity": True}


def _send(
    client: Any,
    messages: list[dict[str, Any]],
    header: str | None = "cc-1",
    gateway: dict[str, Any] | None = None,
    system: Any = SYSTEM_PROMPT,
) -> Any:
    body = {
        "model": CLAUDE,
        "system": system,
        "tools": anthropic_tools(),
        "max_tokens": 64,
        "messages": messages,
        "gateway": gateway or {"can_relay_response": True},
    }
    headers = {} if header is None else {"x-claude-code-session-id": header}
    return compress(client, body, headers=headers)


def _ok(resp: Any) -> dict[str, Any]:
    assert resp.status_code == 200, resp.text
    return resp.json()


def _tail(data: dict[str, Any]) -> str:
    return data["body"]["messages"][2]["content"][-1]["content"]


@pytest.mark.parametrize(
    ("header", "gateway"), [("cc-1", None), (None, AFFINITY)], ids=["cc-header", "affinity"]
)
def test_next_turn_replays_the_compressed_tail_byte_for_byte(headroom_client, header, gateway):
    first = _ok(_send(headroom_client, _turn_one(), header, gateway))
    second = _ok(_send(headroom_client, _turn_two(), header, gateway))
    assert first["session"]["id"] == second["session"]["id"]
    assert len(_tail(first)) < len(_turn_one()[2]["content"][0]["content"])  # compressed
    sent_before = strip_cache_control(first["body"]["messages"])
    assert strip_cache_control(second["body"]["messages"][:3]) == sent_before


def test_claude_codes_attribution_block_does_not_split_the_session(headroom_client) -> None:
    """Claude Code's leading ``x-anthropic-billing-header`` block changes
    between turns of one conversation (a cron-started turn adds
    ``cc_workload=cron;``); the session must not change with it."""

    def system(fields: str) -> list[dict[str, Any]]:
        attribution = {"type": "text", "text": f"x-anthropic-billing-header: {fields}"}
        return [attribution, {"type": "text", "text": SYSTEM_PROMPT}]

    first = _ok(_send(headroom_client, _turn_one(), system=system("cc_version=2.1;")))
    cron = system("cc_version=2.1; cc_workload=cron;")
    second = _ok(_send(headroom_client, _turn_two(), system=cron))
    assert first["session"]["id"] == second["session"]["id"]


def test_conversations_sharing_one_gateway_token_get_separate_sessions(headroom_client) -> None:
    # Same token, same prompt and tools: the header or the opening message
    # (two subagents of one Claude Code session) tells them apart.
    ids = {
        _ok(_send(headroom_client, _turn_one(opening), header=header))["session"]["id"]
        for header, opening in (("cc-1", "Get items"), ("cc-2", "Get items"), ("cc-1", "Audit"))
    }
    assert len(ids) == 3


def test_principals_sending_one_header_never_share_a_session(headroom_client) -> None:
    from headroom.proxy.identity import set_identity_resolver

    def _session_for(principal: str) -> str:
        set_identity_resolver(lambda request, *, default: principal)
        return _ok(_send(headroom_client, _turn_one(), header="cc-shared"))["session"]["id"]

    try:
        tenant_a, tenant_b, tenant_a_again = (_session_for(p) for p in ("a", "b", "a"))
    finally:
        set_identity_resolver(None)
    assert tenant_a == tenant_a_again != tenant_b
    assert "cc-shared" not in tenant_a


def _diverging_turn_two(opening: str = "Get items") -> list[dict[str, Any]]:
    sort = {"role": "user", "content": [{"type": "text", "text": "Sort.", "cache_control": CC}]}
    return [*_diverging_turn(opening), {"role": "assistant", "content": "Noted."}, sort]


def _interleave_colliding_conversations(clients: list[Any]) -> list[dict[str, Any]]:
    """A1, B1, A2, B2 with one header and one opening message: the derived ids
    collide. Turns alternate over ``clients``."""
    turns = (_turn_one(), _diverging_turn(), _turn_two(), _diverging_turn_two())
    return [_ok(_send(clients[i % len(clients)], m)) for i, m in enumerate(turns)]


def _assert_forked_without_thrash(a1, b1, a2, b2) -> None:
    assert a1["session"]["id"] == a2["session"]["id"] != b1["session"]["id"]
    assert b1["session"]["id"] == b2["session"]["id"]
    # Each conversation's next turn replays its own last turn: frozen past the
    # tool result, bytes identical. A reset would freeze nothing cached.
    for first, second in ((a1, a2), (b1, b2)):
        assert second["session"]["frozen_message_count"] > 3
        sent_before = strip_cache_control(first["body"]["messages"])
        assert strip_cache_control(second["body"]["messages"][:3]) == sent_before


def test_colliding_conversations_fork_instead_of_thrashing(make_headroom_client) -> None:
    client = make_headroom_client()
    a1, b1, a2, b2 = _interleave_colliding_conversations([client])
    _assert_forked_without_thrash(a1, b1, a2, b2)
    # Nothing from one conversation reaches the other.
    cold = make_headroom_client()
    assert b1["body"]["messages"] == _ok(_send(cold, _diverging_turn()))["body"]["messages"]


def test_colliding_conversations_fork_the_same_way_on_every_replica(
    monkeypatch, make_headroom_client
) -> None:
    from headroom.cache.compression_store import reset_compression_store

    pytest.importorskip("fakeredis")
    share_one_redis(monkeypatch)
    try:
        replicas = [make_headroom_client(), make_headroom_client()]
        # A1 and B2 on one replica, B1 and A2 on the other.
        hops = [replicas[0], replicas[1], replicas[1], replicas[0]]
        a1, b1, a2, b2 = _interleave_colliding_conversations(hops)
    finally:
        reset_compression_store()
    _assert_forked_without_thrash(a1, b1, a2, b2)


def test_colliding_conversations_fork_under_owner_scoped_http_ccr(monkeypatch, tmp_path) -> None:
    """With HTTP CCR, trackers are stored under the authenticated owner's key:
    the fork lookup must read that key, or every turn looks like a fresh
    session and the two conversations thrash (A,A,A,A, not A,B,A,B)."""
    from fastapi.testclient import TestClient

    from tests.test_ccr_http import ALICE, app, gateway

    gateway.__wrapped__(monkeypatch, tmp_path)  # the HTTP CCR environment
    with TestClient(
        app(), client=("127.0.0.1", 5000), base_url="http://127.0.0.1", headers=ALICE
    ) as client:
        _assert_forked_without_thrash(*_interleave_colliding_conversations([client]))


def test_a_session_whose_history_expired_forgets_its_cache(make_headroom_client) -> None:
    shared, cold = make_headroom_client(), make_headroom_client()
    first = _ok(_send(shared, _turn_one()))
    key = f"compress\x00{first['session']['id']}"
    proxy = shared.app.state.proxy
    proxy.session_tracker_store._discard_tracker(key)  # the tracker expired; the cache did not
    other = _ok(_send(shared, _diverging_turn()))
    assert other["session"]["id"] == first["session"]["id"]
    cache = proxy._get_compression_cache(key)
    first_raw = _turn_one()[2]["content"][0]["content"]
    assert cache.get_compressed(cache.content_hash(first_raw)) is None
    assert other["body"]["messages"] == _ok(_send(cold, _diverging_turn()))["body"]["messages"]


def test_a_timed_out_turn_answers_503_and_records_nothing(headroom_client, monkeypatch) -> None:
    from headroom.proxy.handlers import openai as openai_mod
    from headroom.transforms.pipeline import TransformPipeline

    finished = threading.Event()
    original = TransformPipeline.apply

    def _slow_apply(self: Any, *args: Any, **kwargs: Any) -> Any:
        time.sleep(0.6)
        try:
            return original(self, *args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(openai_mod, "COMPRESSION_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(TransformPipeline, "apply", _slow_apply)
    resp = _send(headroom_client, _turn_one())
    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["type"] == "compression_timeout"

    assert finished.wait(10)
    time.sleep(0.3)  # let the straggler reach its commit step
    store = headroom_client.app.state.proxy.session_tracker_store
    derived = [t for k, t in store._trackers.items() if k.startswith("compress\x00derived-")]
    assert derived and all(not t.get_last_original_messages() for t in derived)


def test_a_turn_that_times_out_while_publishing_answers_with_what_it_recorded(
    monkeypatch, make_headroom_client
) -> None:
    """The deadline passed during the shared-store publish, after the turn had
    recorded itself as the session's replay prefix. A 503 then would leave a
    prefix the caller never received; the turn is answered with it instead."""
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy.handlers import openai as openai_mod

    pytest.importorskip("fakeredis")
    share_one_redis(monkeypatch)
    monkeypatch.setattr(openai_mod, "COMPRESSION_TIMEOUT_SECONDS", 0.8)
    try:
        replica = make_headroom_client()
        shared = replica.app.state.proxy.shared_compress_sessions
        original = shared.publish

        def _slow_publish(*args: Any, **kwargs: Any) -> Any:
            time.sleep(1.5)
            return original(*args, **kwargs)

        monkeypatch.setattr(shared, "publish", _slow_publish)
        resp = _send(replica, _turn_one())
        store = replica.app.state.proxy.session_tracker_store
        recorded = [
            t.get_last_forwarded_messages()
            for k, t in store._trackers.items()
            if k.startswith("compress\x00derived-")
        ]
    finally:
        reset_compression_store()
    data = _ok(resp)
    assert recorded == [data["body"]["messages"]]


def _turn_three() -> list[dict[str, Any]]:
    top = {"role": "user", "content": [{"type": "text", "text": "Top 3?", "cache_control": CC}]}
    sort = {"role": "user", "content": [{"type": "text", "text": "Sort."}]}
    return [*_turn_two()[:-1], sort, {"role": "assistant", "content": "Sorted."}, top]


def test_after_a_timeout_the_next_turn_neither_resets_nor_loses_replay(
    headroom_client, monkeypatch
) -> None:
    from headroom.cache.compression_cache import CompressionCache
    from headroom.proxy.handlers import openai as openai_mod
    from headroom.transforms.pipeline import TransformPipeline

    resets: list[Any] = []
    monkeypatch.setattr(CompressionCache, "clear", lambda self: resets.append(self))
    finished = threading.Event()
    original = TransformPipeline.apply

    def _slow_apply(self: Any, *args: Any, **kwargs: Any) -> Any:
        time.sleep(0.6)
        try:
            return original(self, *args, **kwargs)
        finally:
            finished.set()

    with monkeypatch.context() as slow:
        slow.setattr(openai_mod, "COMPRESSION_TIMEOUT_SECONDS", 0.2)
        slow.setattr(TransformPipeline, "apply", _slow_apply)
        assert _send(headroom_client, _turn_one()).status_code == 503
        assert finished.wait(10)
        time.sleep(0.3)  # the straggler reaches its commit step and records nothing
    # The gateway forwarded turn one raw; turn two is a cold start (one cache
    # miss upstream), not a reset, and turn three replays turn two.
    second = _ok(_send(headroom_client, _turn_two()))
    third = _ok(_send(headroom_client, _turn_three()))
    assert resets == []
    assert second["session"]["id"] == third["session"]["id"]
    sent_before = strip_cache_control(second["body"]["messages"])
    assert strip_cache_control(third["body"]["messages"][:5]) == sent_before


@pytest.mark.parametrize("header", ["", "x" * 257])
def test_an_unusable_header_stays_stateless(headroom_client, header) -> None:
    assert "session" not in _ok(_send(headroom_client, _turn_one(), header=header))


def test_a_replica_hop_replays_the_same_history_bytes(monkeypatch, make_headroom_client) -> None:
    from headroom.cache.compression_store import reset_compression_store

    pytest.importorskip("fakeredis")
    share_one_redis(monkeypatch)
    try:
        replica_a, replica_b = make_headroom_client(), make_headroom_client()
        first = _ok(_send(replica_a, _turn_one(), None, AFFINITY))
        second = _ok(_send(replica_b, _turn_two(), None, AFFINITY))
    finally:
        reset_compression_store()
    assert first["session"]["id"] == second["session"]["id"]
    assert len(_tail(first)) < len(_turn_one()[2]["content"][0]["content"])
    # Replica B replays the tail from the shared state rather than recompressing it.
    assert second["session"]["frozen_message_count"] > 3
    sent_before = strip_cache_control(first["body"]["messages"])
    assert strip_cache_control(second["body"]["messages"][:3]) == sent_before


def test_a_derived_session_on_two_replicas_takes_the_shared_lock(
    monkeypatch, make_headroom_client
) -> None:
    from headroom.cache.compression_store import reset_compression_store

    pytest.importorskip("fakeredis")
    redis_client = share_one_redis(monkeypatch)
    taken: list[tuple[str, str]] = []
    try:
        replicas = [make_headroom_client(), make_headroom_client()]
        for replica in replicas:
            shared = replica.app.state.proxy.shared_compress_sessions
            original = shared.lock

            def _spy(key: str, *args: Any, _original: Any = original) -> str:
                token = _original(key, *args)
                taken.append((key, token))
                return token

            monkeypatch.setattr(shared, "lock", _spy)
        first = _ok(_send(replicas[0], _turn_one()))
        second = _ok(_send(replicas[1], _turn_two()))
        leftover_locks = list(redis_client.scan_iter("*lock*"))
    finally:
        reset_compression_store()
    session_key = f"compress\x00{first['session']['id']}"
    assert [key for key, _ in taken] == [session_key, session_key]
    assert all(token for _, token in taken)  # Redis granted it both times
    assert leftover_locks == []  # and each turn released it
    assert second["session"]["frozen_message_count"] > 3
    sent_before = strip_cache_control(first["body"]["messages"])
    assert strip_cache_control(second["body"]["messages"][:3]) == sent_before


def test_the_derived_fork_lookup_reads_redis_off_the_event_loop(
    monkeypatch, make_headroom_client
) -> None:
    """The fork lookup fetches the session from the shared store; a slow
    Redis must not stall every request on the event loop."""
    import asyncio

    from headroom.cache.compression_store import reset_compression_store

    pytest.importorskip("fakeredis")
    share_one_redis(monkeypatch)
    on_loop: list[bool] = []
    try:
        replica = make_headroom_client()
        shared = replica.app.state.proxy.shared_compress_sessions
        original = shared.fetch

        def _spy(*args: Any, **kwargs: Any) -> Any:
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
            return original(*args, **kwargs)

        monkeypatch.setattr(shared, "fetch", _spy)
        _ok(_send(replica, _turn_one()))
        _ok(_send(replica, _turn_two()))
    finally:
        reset_compression_store()
    assert on_loop and not any(on_loop), on_loop


@pytest.mark.parametrize("affinity", [False, None], ids=["declared-false", "default"])
def test_without_declared_affinity_the_marked_tail_is_forwarded_raw(headroom_client, affinity):
    # Without a pinned replica or a header, no state is kept: the next turn
    # could not replay a compressed tail, so the client's cached bytes stay.
    gateway = {"can_relay_response": True}
    if affinity is not None:
        gateway["session_affinity"] = affinity
    data = _ok(_send(headroom_client, _turn_one(), None, gateway))
    assert "session" not in data
    assert data["body"]["messages"][2] == _turn_one()[2]


def test_the_tracker_store_evicts_the_idlest_tracker_at_its_cap(monkeypatch) -> None:
    from headroom.cache.prefix_tracker import SessionTrackerStore

    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "2")
    store = SessionTrackerStore()
    for key in ("a", "b"):
        store.get_or_create(key, "anthropic")
    store.get_or_create("a", "anthropic")  # "b" is now the idlest
    store.get_or_create("c", "anthropic")
    assert store.peek("a") is not None and store.peek("c") is not None
    assert store.peek("b") is None


def test_derived_session_turns_book_savings_once_per_conversation(headroom_client, outcome_spy):
    outcomes = outcome_spy(headroom_client)
    for messages in (_turn_one(), _turn_two()):
        _ok(_send(headroom_client, messages, gateway={"can_relay_response": False}))
    keys = {o.conversation_key for o in outcomes}
    assert len(outcomes) == 2 and len(keys) == 1 and None not in keys
    assert [o.conversation_tokens_saved for o in outcomes] == [o.tokens_saved for o in outcomes]


class _ShortenOnce:
    """A PRE_SEND extension that rewrites the opening message on its first turn only."""

    def __init__(self) -> None:
        self.request_ids: list[str] = []

    def on_pipeline_event(self, event: Any) -> Any:
        from headroom.pipeline import PipelineStage

        if event.stage is not PipelineStage.PRE_SEND:
            return None
        self.request_ids.append(event.request_id)
        if len(self.request_ids) > 1:
            return None
        event.messages = [{**event.messages[0], "content": "Get"}, *event.messages[1:]]
        return event


def test_a_session_records_what_extensions_returned(make_headroom_client) -> None:
    extension = _ShortenOnce()
    client = make_headroom_client(
        pipeline_extensions=[extension], discover_pipeline_extensions=False
    )
    first = _ok(_send(client, _turn_one()))
    assert first["body"]["messages"][0]["content"] == "Get"
    # Next turn's replay source is what the caller received, extension included.
    store = client.app.state.proxy.session_tracker_store
    tracker = store._trackers[f"compress\x00{first['session']['id']}"]
    assert tracker.get_last_forwarded_messages() == first["messages"]
    _ok(_send(client, _turn_two()))
    assert all(extension.request_ids) and len(set(extension.request_ids)) == 2
