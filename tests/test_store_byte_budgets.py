"""The in-memory CCR store and gateway pending turns are bounded by bytes,
and stateless mode refuses a store that would keep content off the host."""

from __future__ import annotations

import pytest

from headroom import paths
from headroom.cache import compression_store as cs
from headroom.exceptions import ConfigurationError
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
