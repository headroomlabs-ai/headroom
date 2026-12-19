"""A compress session's CCR originals outlive every transcript that replays them.

The session replays its markers for as long as it is kept, and the renewal that
extends the originals is throttled, so an original created between two renewals
must already be stored long enough to reach the next one.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from headroom.cache.backends import InMemoryBackend
from headroom.cache.compression_store import (
    CompressionStore,
    ccr_ttl_at_least,
    clear_request_compression_store,
    set_request_compression_store,
)
from headroom.proxy.handlers.openai import _renew_session_ccr, _session_ccr_ttl


class _Tracker(SimpleNamespace):
    def retention_seconds(self) -> float:
        return self.retention


@pytest.fixture
def clock(monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


@pytest.fixture
def store():
    store = CompressionStore(backend=InMemoryBackend())
    set_request_compression_store(store)
    try:
        yield store
    finally:
        clear_request_compression_store()


def _turn_creating_a_marker(store, tracker) -> list[dict]:
    with ccr_ttl_at_least(_session_ccr_ttl(tracker)):
        key = store.store("original tool output " * 50, "compressed", ttl=60)
    return [{"role": "tool", "content": f"compressed <<ccr:{key}>>"}]


def test_a_marker_created_between_renewals_survives_until_the_next_one(clock, store):
    tracker = _Tracker(retention=3660.0, ccr_renewed_at=0.0, ccr_renewed_for=0.0)
    start = clock[0]
    _renew_session_ccr(tracker, [])  # t=0: a renewal check runs
    clock[0] = start + 10
    transcript = _turn_creating_a_marker(store, tracker)
    _renew_session_ccr(tracker, transcript)  # throttled
    clock[0] = start + 1700
    _renew_session_ccr(tracker, transcript)  # throttled; the session is refreshed
    clock[0] = start + 4000  # session still alive (last turn at 1700)
    _renew_session_ccr(tracker, transcript)
    key = transcript[0]["content"].split("<<ccr:")[1].rstrip(">")
    assert store.retrieve(key) is not None


def test_a_longer_retention_rechecks_markers_inside_the_throttle(clock, store):
    tracker = _Tracker(retention=600.0, ccr_renewed_at=0.0, ccr_renewed_for=0.0)
    start = clock[0]
    transcript = _turn_creating_a_marker(store, tracker)  # lives 900 s
    _renew_session_ccr(tracker, transcript)
    clock[0] = start + 100
    tracker.retention = 3660.0  # a 1h provider cache was observed
    _renew_session_ccr(tracker, transcript)
    clock[0] = start + 2000  # inside the new throttle, past the old expiry
    key = transcript[0]["content"].split("<<ccr:")[1].rstrip(">")
    assert store.retrieve(key) is not None
