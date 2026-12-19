"""The in-memory CCR store and gateway pending turns are bounded by bytes,
and stateless mode refuses a store that would keep content off the host."""

from __future__ import annotations

import json

import pytest

from headroom import paths
from headroom.cache import compression_store as cs
from headroom.exceptions import ConfigurationError, StorageError
from headroom.proxy.gateway_turn import PendingTurn, PendingTurnRegistry

KB = 1024


def test_ccr_memory_store_evicts_oldest_by_bytes():
    store = cs.CompressionStore(max_entries=1000, max_bytes=100 * KB)
    hashes = [store.store(f"{i}:" + "o" * 20 * KB, f"c{i}") for i in range(10)]

    assert store._backend.content_bytes() <= 100 * KB
    assert store.exists(hashes[-1])
    assert not store.exists(hashes[0])
    assert store.get_memory_stats().evictions > 0


def test_ccr_memory_byte_count_stays_exact():
    store = cs.CompressionStore(max_entries=1000, max_bytes=0)
    backend = store._backend
    first = store.store("a" * 100, "c")
    store.store("a" * 100, "longer compressed")  # re-store of the same hash
    second = store.store("b" * 50, "d")
    backend.delete(second)
    expected = sum(len(e.original_content) + len(e.compressed_content) for _, e in backend.items())
    assert backend.content_bytes() == expected
    assert store.exists(first)
    store.clear()
    assert backend.content_bytes() == 0


def test_ccr_oversized_entry_does_not_empty_the_store():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10 * KB)
    small = store.store("small", "s")
    big = store.store("x" * 20 * KB, "b")
    assert store.exists(small) and store.exists(big)


def test_ccr_small_oversized_small_keeps_the_small_entries():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10 * KB)
    first = store.store("a" * 3 * KB, "a")
    big = store.store("x" * 20 * KB, "b")
    second = store.store("c" * 3 * KB, "c")
    assert store.exists(first) and store.exists(second)
    assert not store.exists(big)


def test_ccr_oversized_index_forgets_shrunk_and_gone_keys():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10 * KB)
    shrunk = store.store("s" * 20 * KB, "s")
    store.store("s" * 20 * KB, "s", explicit_hash=shrunk)
    store._backend.delete(shrunk)
    store.store("n" * 20 * KB, "n")  # the next oversized store prunes the gone key
    assert shrunk not in store._oversized
    small = store.store("x", "x", explicit_hash="abc123")
    store.store("y" * 20 * KB, "y", explicit_hash=small)
    store.store("y", "y", explicit_hash=small)  # re-stored small again
    assert small not in store._oversized


def test_ccr_larger_restore_of_a_hash_makes_byte_room():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10 * KB)
    older = store.store("o" * 4 * KB, "o")
    grown = store.store("g" * 4 * KB, "g")
    store.store("g" * 4 * KB, "k" * 4 * KB, explicit_hash=grown)  # same hash, longer
    assert store._backend.content_bytes() <= 10 * KB
    assert store.exists(grown) and not store.exists(older)


def _assert_bytes_match_live_entries(store: cs.CompressionStore) -> None:
    backend = store._backend
    live = sum(len(e.original_content) + len(e.compressed_content) for _, e in backend.items())
    assert backend.content_bytes() == live


def test_ccr_byte_eviction_skips_expiry_records_of_evicted_keys(monkeypatch):
    clock = iter([100, 102, 104, 106, 111, 111.5])
    store = cs.CompressionStore(max_entries=1000, max_bytes=100, default_ttl=10)
    for i in range(6):
        now = next(clock)
        monkeypatch.setattr(cs.time, "time", lambda now=now: now)
        store.store(f"{i}" + "o" * 28, "c")  # 30 bytes each
        assert store._backend.content_bytes() <= 100
        _assert_bytes_match_live_entries(store)


def test_ccr_oversized_replacement_keeps_other_entries():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10)
    first = store.store("aaaaaa", "c")
    other = store.store("b", "c")
    store.store("aaaaaa", "ccccc", explicit_hash=first)  # 11 bytes: over the budget alone
    assert store.retrieve(first) is not None and store.retrieve(other) is not None
    _assert_bytes_match_live_entries(store)


def test_ccr_replacement_whose_old_entry_expires_counts_its_full_size(monkeypatch):
    store = cs.CompressionStore(max_entries=1000, max_bytes=10, default_ttl=10)
    monkeypatch.setattr(cs.time, "time", lambda: 100)
    replaced = store.store("aaaaaa", "c")
    monkeypatch.setattr(cs.time, "time", lambda: 102)
    other = store.store("b", "c")
    monkeypatch.setattr(cs.time, "time", lambda: 111)
    store.store("aaaaaa", "ccc", explicit_hash=replaced)  # old entry expired at 110
    assert store._backend.content_bytes() <= 10
    _assert_bytes_match_live_entries(store)
    assert store.exists(replaced) and not store.exists(other)


def test_ccr_keeps_one_entry_larger_than_the_budget():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10)
    small = store.store("s", "s")
    first_big = store.store("a" * 20, "a")
    second_big = store.store("b" * 20, "b")
    assert store.exists(small) and store.exists(second_big)
    assert not store.exists(first_big)
    _assert_bytes_match_live_entries(store)


def _pending(turn_id: str, size: int) -> PendingTurn:
    return PendingTurn(
        turn_id=turn_id,
        session_key=None,
        session_id=None,
        provider="anthropic",
        model="m",
        body={"messages": [{"role": "user", "content": "x" * size}]},
        ctx=None,
        obligations=["relay_usage"],
        outcome_draft=None,
        created_at=0.0,
        deadline=1e12,
    )


def test_pending_turn_byte_budget_never_drops_an_in_flight_turn():
    dropped: list[str] = []
    registry = PendingTurnRegistry(
        ttl_seconds=100,
        max_entries=1000,
        max_bytes=50 * KB,
        on_expire=lambda t: dropped.append(t.turn_id),
    )
    for i in range(2):
        registry.register(_pending(f"busy{i}", 20 * KB))
        registry.get(f"busy{i}").in_flight = True
    registry.register(_pending("new", 20 * KB))
    assert dropped == []
    assert len(registry) == 3


def test_pending_small_oversized_small_keeps_the_small_turns():
    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=100 * KB)
    registry.register(_pending("first", 30 * KB))
    registry.register(_pending("big", 200 * KB))
    registry.register(_pending("second", 10 * KB))
    assert registry.get("first") is not None and registry.get("second") is not None
    assert registry.get("big") is None


def test_pending_turn_charges_the_history_it_keeps_for_retrieval():
    """A turn armed for CCR holds the client's original body too; the byte
    budget must count it, or history-heavy turns slip past the cap."""
    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=100 * KB)
    registry.register(_pending("old", 30 * KB))
    turn = _pending("armed", 10 * KB)
    turn.history = {"messages": [{"role": "user", "content": "h" * 80 * KB}]}
    registry.register(turn)
    assert turn.size_bytes > 80 * KB
    assert registry.get("old") is None and registry.get("armed") is not None


def test_pending_turn_history_sharing_the_body_is_charged_once():
    """An unchanged system prompt the body shares with the history costs once."""
    turn = _pending("armed", 1 * KB)
    system = "s" * 60 * KB
    turn.body["system"] = system
    turn.history = {"system": system, "messages": turn.body["messages"]}
    PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=100 * KB).register(turn)
    assert turn.size_bytes < 70 * KB


def test_pending_keeps_one_turn_larger_than_the_budget():
    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=100 * KB)
    registry.register(_pending("small", 10 * KB))
    registry.register(_pending("big1", 200 * KB))
    registry.register(_pending("big2", 200 * KB))
    assert registry.get("small") is not None and registry.get("big2") is not None
    assert registry.get("big1") is None


def test_pending_over_both_limits_drops_the_oversized_turn_first():
    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=2, max_bytes=100 * KB)
    registry.register(_pending("small", 10 * KB))
    registry.register(_pending("big", 200 * KB))
    registry.register(_pending("new", 10 * KB))
    assert registry.get("small") is not None and registry.get("new") is not None
    assert registry.get("big") is None


def test_pending_turns_evict_oldest_by_bytes():
    dropped: list[str] = []
    registry = PendingTurnRegistry(
        ttl_seconds=100,
        max_entries=1000,
        max_bytes=100 * KB,
        on_expire=lambda t: dropped.append(t.turn_id),
    )
    for i in range(10):
        registry.register(
            PendingTurn(
                turn_id=f"t{i}",
                session_key=None,
                session_id=None,
                provider="anthropic",
                model="m",
                body={"messages": [{"role": "user", "content": "x" * 20 * KB}]},
                ctx=None,
                obligations=["relay_usage"],
                outcome_draft=None,
                created_at=0.0,
                deadline=1e12,
            )
        )
    stats = registry.stats()
    assert stats["bytes"] <= 100 * KB
    assert registry.get("t9") is not None
    assert dropped[0] == "t0"


@pytest.mark.parametrize(
    "env",
    [
        {"HEADROOM_CCR_BACKEND": "redis", "HEADROOM_REDIS_URL": "redis://localhost:1"},
        {"HEADROOM_COMPRESS_SESSION_STORE": "redis://localhost:1"},
    ],
)
def test_stateless_refuses_a_shared_store(monkeypatch, env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    cs.refuse_shared_store_when_stateless(False)  # stateful: allowed
    with pytest.raises(ConfigurationError, match="stateless"):
        cs.refuse_shared_store_when_stateless(True)
    paths.set_process_stateless(True)
    try:
        with pytest.raises(ConfigurationError):
            cs._create_default_ccr_backend()
    finally:
        paths.set_process_stateless(False)


def test_stateless_with_memory_backend_is_allowed(monkeypatch):
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    cs.refuse_shared_store_when_stateless(True)


def test_embedded_app_with_stateless_env_refuses_a_shared_store(monkeypatch):
    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    monkeypatch.setenv("HEADROOM_COMPRESS_SESSION_STORE", "redis://localhost:1")
    with pytest.raises(ConfigurationError, match="HEADROOM_COMPRESS_SESSION_STORE"):
        create_app(ProxyConfig(optimize=False, cache_enabled=False, log_requests=False))


def test_ccr_store_never_evicts_an_entry_its_own_pass_returned():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10)
    with cs.pin_request_entries():
        first = store.store("aaaaaa", "c")
        with pytest.raises(StorageError):
            store.store("bbbbbb", "c")  # room only by evicting ``first``
    assert store.retrieve(first) is not None
    second = store.store("bbbbbb", "c")  # the next pass may evict it
    assert store.retrieve(second) is not None and not store.exists(first)


def test_ccr_every_marker_one_pipeline_pass_emits_resolves_under_a_small_budget():
    import json
    import re

    from headroom.transforms.pipeline import TransformPipeline

    store = cs.CompressionStore(max_entries=1000, max_bytes=12 * KB)
    messages: list[dict] = [{"role": "user", "content": "Show the access logs."}]
    for n in range(4):
        lines = [f"GET /api/{n}/items/{i} 200 {10 + i % 50}ms" for i in range(300)]
        call = {
            "id": f"call_{n}",
            "type": "function",
            "function": {"name": "log", "arguments": "{}"},
        }
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": f"call_{n}", "content": json.dumps(lines)})
    messages.append({"role": "user", "content": "Summarize."})

    with cs.request_compression_store(store):
        result = TransformPipeline().apply(messages, model="gpt-4o", model_limit=128_000)
    text = json.dumps(result.messages)
    hashes = set(re.findall(r"(?:hash=|<<ccr:)([0-9a-f]{12,64})", text))

    assert hashes, "the pass should compress at least one output behind a marker"
    assert all(store.retrieve(h) is not None for h in hashes)


def test_ccr_refused_write_leaves_unrelated_entries_alone():
    store = cs.CompressionStore(max_entries=1000, max_bytes=100)
    unrelated = store.store("u" * 39, "u")  # an earlier response's marker
    with cs.pin_request_entries():
        store.store("x" * 149, "x")  # over the whole budget, pinned
        with pytest.raises(StorageError):
            store.store("n" * 29, "n")  # cannot fit beside it whatever is evicted
        assert cs.store_refused_this_pass()
    assert store.retrieve(unrelated) is not None
    assert not cs.store_refused_this_pass()


def test_router_does_not_cache_a_skip_after_a_refused_write():
    from headroom.transforms.content_router import ContentRouter

    cache = ContentRouter()._cache
    store = cs.CompressionStore(max_entries=1000, max_bytes=10)
    with cs.pin_request_entries():
        store.store("aaaaaa", "c")
        with pytest.raises(StorageError):
            store.store("bbbbbb", "c")
        cache.mark_skip("refused-block")
    cache.mark_skip("plain-block")
    assert cache.is_skipped("plain-block") and not cache.is_skipped("refused-block")


def test_pending_turns_are_not_dropped_when_dropping_them_cannot_make_room():
    dropped: list[str] = []
    registry = PendingTurnRegistry(
        ttl_seconds=100,
        max_entries=1000,
        max_bytes=10 * KB,
        on_expire=lambda t: dropped.append(t.turn_id),
    )
    registry.register(_pending("busy", 8 * KB))
    registry.get("busy").in_flight = True
    registry.register(_pending("waiting", 1 * KB))
    registry.register(_pending("new", 3 * KB))  # 8 KB in flight + 3 KB never fits
    assert dropped == []
    assert registry.get("waiting") is not None

    # More turns park while the hook is still busy: each fits the budget on
    # its own, so the waiting turns alone are held to it, oldest out first.
    for n in range(4):
        registry.register(_pending(f"later-{n}", 3 * KB))
    busy = registry.get("busy")
    assert busy is not None and busy.in_flight
    assert registry.stats()["bytes"] - busy.size_bytes <= 10 * KB
    assert dropped == ["waiting", "new", "later-0"]
    assert [registry.get(f"later-{n}") is not None for n in range(4)] == [False, True, True, True]


def test_pending_turn_recharged_after_a_redrive_counts_against_the_budget():
    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=100 * KB)
    parked = _pending("parked", 10 * KB)
    registry.register(parked)
    registry.recharge(parked, 90 * KB)  # the continuation now holds a retrieved original
    assert registry.stats()["bytes"] == 90 * KB
    registry.register(_pending("new", 20 * KB))
    assert registry.get("parked") is None and registry.stats()["bytes"] <= 100 * KB


def test_ccr_reused_marker_is_pinned_for_the_pass():
    store = cs.CompressionStore(max_entries=1000, max_bytes=10)
    cached = store.store("aaaaaa", "c")  # an earlier pass's entry
    with cs.pin_request_entries():
        assert store.all_live([cached])  # this pass reuses its marker
        with pytest.raises(StorageError):
            store.store("bbbbbb", "c")
    assert store.retrieve(cached) is not None


def test_responses_redrive_charges_only_what_the_continuation_adds():
    from types import SimpleNamespace

    from headroom.proxy.gateway_turn import _held_bytes

    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=10 * KB)
    transcript = {"role": "user", "content": "x" * 6 * KB}
    parked = _pending("parked", 0)
    parked.body = {"input": [transcript]}  # Responses: the transcript is not under messages
    registry.register(parked)
    parked.runner = SimpleNamespace(
        pending_request=[transcript, {"role": "tool", "content": "r" * KB}]
    )
    registry.recharge(parked, _held_bytes(parked))
    assert registry.stats()["bytes"] < 8 * KB
    registry.register(_pending("new", 1 * KB))
    assert registry.get("parked") is not None


def _held_content(registry: PendingTurnRegistry, turn_ids: list[str]) -> int:
    """Request content the registry still holds for ``turn_ids``."""
    held = (registry.get(turn_id) for turn_id in turn_ids)
    return sum(len(json.dumps(t.body)) + len(json.dumps(t.history)) for t in held if t)


def test_a_turn_awaiting_a_claim_keeps_its_claim_but_not_its_request_content():
    """A turn kept for a claim retry keeps what booking needs (its claim and
    usage), not the request body: retained content stays within the byte
    budget, no live turn is evicted for room a retry would keep, and no retry
    is dropped for bytes (its claim may already be in Redis)."""
    registry = PendingTurnRegistry(ttl_seconds=100, max_entries=1000, max_bytes=100 * KB)
    ids = ["awaiting", "big", "a", "b", "c", "d"]
    awaiting = _pending("awaiting", 60 * KB)
    awaiting.history = {"messages": [{"role": "user", "content": "y" * 60 * KB}]}
    awaiting.shared = True
    awaiting.outcome_draft = draft = object()
    awaiting.call_usages = usages = [object()]
    registry.register(awaiting)
    registry.pop("awaiting")
    registry.retry_claim(awaiting, 30)
    registry.register(_pending("a", 30 * KB))
    registry.register(_pending("b", 30 * KB))
    big = _pending("big", 90 * KB)
    registry.register(big)
    registry.pop("big")
    registry.retry_claim(big, 30)
    registry.register(_pending("c", 30 * KB))
    registry.register(_pending("d", 30 * KB))

    assert registry.stats()["bytes"] <= 100 * KB
    assert _held_content(registry, ids) <= 100 * KB
    assert registry.get("c") is not None and registry.get("d") is not None
    retry = registry.get("awaiting")
    assert retry is not None and registry.get("big") is not None
    # Everything the expiry needs to confirm the claim and book the relay.
    assert (retry.turn_id, retry.shared, retry.outcome_draft) == ("awaiting", True, draft)
    assert (retry.created_at, retry.ttl_seconds, retry.call_usages) == (
        awaiting.created_at,
        awaiting.ttl_seconds,
        usages,
    )
