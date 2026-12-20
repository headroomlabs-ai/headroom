"""Session prefix trackers are bounded by bytes and session count.

Each tracker holds a conversation snapshot; past the budget the least recently
used trackers are dropped, so a burst of sessions cannot grow memory without
bound. A dropped session only starts cold (a cache re-write upstream).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from headroom.cache import compression_store as cs
from headroom.cache.backends import InMemoryBackend
from headroom.cache.prefix_tracker import SessionTrackerStore
from headroom.memory.tracker import MemoryTracker
from headroom.proxy.server import ProxyConfig, create_app

KB = 1024


def _conversation(session: int, size: int) -> list[dict]:
    return [{"role": "user", "content": f"s{session}:" + "x" * size}]


def test_session_trackers_evict_oldest_by_bytes_across_sessions(monkeypatch):
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_MB", "1")
    store = SessionTrackerStore()
    clock = [1000.0]
    monkeypatch.setattr("headroom.cache.prefix_tracker.time.time", lambda: clock[0])

    for session in range(40):
        clock[0] += 1
        tracker = store.get_or_create(f"session-{session}", "anthropic")
        messages = _conversation(session, 50 * KB)
        tracker.record_returned(messages, messages)
    clock[0] += 1
    store.get_or_create("session-39", "anthropic")

    stats = store.memory_stats()
    assert stats.size_bytes <= 1024 * KB
    assert stats.evictions > 0
    # The most recent sessions are the ones kept.
    assert store.peek("session-39") is not None
    assert store.peek("session-38") is not None
    assert store.peek("session-0") is None


def test_completed_turns_are_a_soft_overshoot_trimmed_by_the_next_lookup(monkeypatch):
    """The documented contract: the byte budget is checked at lookup, not when a turn finishes.

    Two finished turns of 300 KiB original plus 300 KiB forwarded messages hold
    about 1.2 MB under a 1 MB budget (docs/content/docs/configuration.mdx); the
    next lookup trims the store back under budget without dropping that tracker.
    """
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_MB", "1")
    store = SessionTrackerStore()
    clock = [1000.0]
    monkeypatch.setattr("headroom.cache.prefix_tracker.time.time", lambda: clock[0])
    for session in ("a", "b"):
        clock[0] += 1
        tracker = store.get_or_create(session, "anthropic")
        original = [{"role": "user", "content": f"{session}o:" + "x" * 300 * KB}]
        forwarded = [{"role": "user", "content": f"{session}f:" + "y" * 300 * KB}]
        tracker.record_returned(original, forwarded)

    assert store.memory_stats().size_bytes > 1024 * KB  # soft: over budget after B finishes

    clock[0] += 1
    store.get_or_create("b", "anthropic")
    assert store.memory_stats().size_bytes <= 1024 * KB
    assert store.peek("b") is not None and store.peek("a") is None


def test_session_trackers_cap_session_count(monkeypatch):
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "5")
    store = SessionTrackerStore()
    for session in range(12):
        store.get_or_create(f"session-{session}", "anthropic")
    assert store.active_sessions == 5
    assert store.peek("session-11") is not None


def test_evicted_session_starts_a_fresh_tracker(monkeypatch):
    """Eviction costs cache stability only: the session simply starts cold."""
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "1")
    store = SessionTrackerStore()
    first = store.get_or_create("a", "anthropic")
    store.get_or_create("b", "anthropic")
    again = store.get_or_create("a", "anthropic")
    assert again is not first
    assert again.get_frozen_message_count() == 0


def test_lineage_eviction_inside_resolve_tracker_keeps_the_index_consistent(monkeypatch):
    """Two conversations under one session id, room for one tracker."""
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "1")
    store = SessionTrackerStore()
    first = [{"role": "user", "content": "first conversation"}]
    second = [{"role": "user", "content": "second conversation"}]
    store.resolve_tracker("shared", "anthropic", first)
    tracker = store.resolve_tracker("shared", "anthropic", second)
    assert store.active_sessions == 1
    assert (
        store.resolve_tracker(
            "shared", "anthropic", [*second, {"role": "assistant", "content": "ok"}]
        )
        is tracker
    )
    lineage_keys = {key for family in store._lineages.values() for key in family}
    assert lineage_keys <= set(store._trackers)


def test_one_oversized_session_does_not_empty_the_store(monkeypatch):
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_MB", "1")
    store = SessionTrackerStore()
    small = store.get_or_create("small", "anthropic")
    small.record_returned(_conversation(0, KB), _conversation(0, KB))
    big = store.get_or_create("big", "anthropic")
    big.record_returned(_conversation(1, 2048 * KB), _conversation(1, 2048 * KB))
    store.get_or_create("big", "anthropic")
    assert store.peek("small") is not None


def test_oversized_installs_do_not_pile_up(monkeypatch):
    """Each oversized relay install keeps itself, not every earlier oversized tracker."""
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_MB", "1")
    clock = [1000.0]
    monkeypatch.setattr("headroom.cache.prefix_tracker.time.time", lambda: clock[0])
    store = SessionTrackerStore()
    for session, key in enumerate(("one", "two", "three")):
        clock[0] += 1
        tracker = PrefixCacheTracker("anthropic")
        tracker.record_returned(_conversation(session, 600 * KB), _conversation(session, 600 * KB))
        store.install(key, tracker)

    assert store.peek("three") is not None
    assert store.peek("one") is None
    assert store.peek("two") is None


def test_installing_a_new_key_enforces_the_budget(monkeypatch):
    """A tracker fetched from the shared store on a usage relay counts too."""
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "2")
    store = SessionTrackerStore()
    for key in ("a", "b", "c"):
        store.install(key, PrefixCacheTracker("anthropic"))
    assert store.active_sessions == 2
    assert store.peek("c") is not None


def test_an_installed_tracker_counts_its_own_messages_at_admission(monkeypatch):
    """A populated tracker fetched on a usage relay is sized before admission."""
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_MB", "1")
    monkeypatch.setenv("HEADROOM_SESSION_TRACKER_MAX_SESSIONS", "2")
    clock = [1000.0]
    monkeypatch.setattr("headroom.cache.prefix_tracker.time.time", lambda: clock[0])
    store = SessionTrackerStore()
    for session, key in enumerate(("alpha", "beta")):
        clock[0] += 1
        tracker = PrefixCacheTracker("anthropic")
        tracker.record_returned(_conversation(session, 300 * KB), _conversation(session, 300 * KB))
        store.install(key, tracker)

    assert store.peek("beta") is not None
    assert store.peek("alpha") is None
    assert store.memory_stats().size_bytes <= 1024 * KB


def test_lineage_snapshots_count_toward_the_budget():
    store = SessionTrackerStore()
    store.resolve_tracker("s", "anthropic", _conversation(0, 50 * KB))
    assert store.memory_stats().size_bytes >= 50 * KB


def test_debug_memory_reports_the_session_tracker(monkeypatch):
    monkeypatch.delenv("HEADROOM_SESSION_TRACKER_MAX_MB", raising=False)
    MemoryTracker.reset()
    cs.reset_compression_store()
    cs.get_compression_store(backend=InMemoryBackend())
    app = create_app(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            image_optimize=False,
        )
    )
    try:
        with TestClient(
            app, base_url="http://127.0.0.1:8787", client=("127.0.0.1", 50000)
        ) as client:
            store = app.state.proxy.session_tracker_store
            tracker = store.get_or_create("debug-session", "anthropic")
            messages = _conversation(0, 10 * KB)
            tracker.record_returned(messages, messages)

            components = client.get("/debug/memory").json()["components"]
    finally:
        MemoryTracker.reset()
        cs.reset_compression_store()
    session = components["session_tracker"]
    assert session["entry_count"] == 1
    assert session["size_bytes"] >= 20 * KB
    assert session["budget_bytes"] == 1024 * 1024 * KB
