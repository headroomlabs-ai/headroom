"""Tests for per-session savings attribution (x-claude-code-session-id)."""

import asyncio
import json
import os
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from headroom import savings_ledger as L  # noqa: E402
from headroom.fileperms import OWNER_ONLY_SUPPORTED  # noqa: E402
from headroom.proxy.helpers import extract_tags  # noqa: E402
from headroom.proxy.outcome import RequestOutcome, emit_request_outcome  # noqa: E402
from headroom.proxy.savings_attribution import public_tags  # noqa: E402
from headroom.proxy.savings_tracker import (  # noqa: E402
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_INACTIVITY_HOURS,
    SavingsTracker,
)
from headroom.proxy.server import (  # noqa: E402
    ProxyConfig,
    WebSocketProjectPrefixMiddleware,
    create_app,
)
from headroom.proxy.session_policy import (  # noqa: E402
    CLAUDE_CODE_SESSION_HEADER,
    HEADROOM_SESSION_HEADER,
    SESSION_TAG,
    bind_session_tag,
    classify_session,
    get_current_session,
    sanitize_session_id,
    session_from_tags,
    set_current_session,
)

UTC = timezone.utc

# ---------------------------------------------------------------------------
# classify_session / tag binding
# ---------------------------------------------------------------------------


def test_classify_session_prefers_claude_code_header():
    both = {
        CLAUDE_CODE_SESSION_HEADER: "cc-session",
        HEADROOM_SESSION_HEADER: "hr-session",
    }
    assert classify_session(both) == "cc-session"
    assert classify_session({HEADROOM_SESSION_HEADER: "hr-session"}) == "hr-session"
    assert classify_session({"user-agent": "claude-code/1.0"}) is None
    assert classify_session({CLAUDE_CODE_SESSION_HEADER: "   "}) is None
    assert classify_session(object()) is None


def test_classify_session_sanitizes_client_value():
    uuid_like = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
    assert classify_session({CLAUDE_CODE_SESSION_HEADER: f"  {uuid_like}  "}) == uuid_like
    assert len(classify_session({CLAUDE_CODE_SESSION_HEADER: "x" * 300})) == 128


def test_bind_session_tag_sets_internal_key_only_when_present():
    tags: dict[str, object] = {}
    bind_session_tag(tags, {CLAUDE_CODE_SESSION_HEADER: "s1"})
    assert tags == {SESSION_TAG: "s1"}
    assert session_from_tags(tags) == "s1"

    empty: dict[str, object] = {}
    bind_session_tag(empty, {"user-agent": "claude-code"})
    assert empty == {}
    assert session_from_tags(empty) is None
    assert session_from_tags(None) is None


def test_session_tag_never_reaches_public_request_log_tags():
    tags = {SESSION_TAG: "s1", "mode": "cache"}
    assert public_tags(tags) == {"mode": "cache"}


def test_public_tags_filters_extracted_fallback_session_header_and_credentials():
    extracted = extract_tags(
        {
            "x-headroom-session-id": "run-123",
            "x-headroom-project": "alpha",
            "x-headroom-proxy-token": "secret",
        }
    )
    assert extracted == {"session-id": "run-123", "project": "alpha"}
    assert public_tags({**extracted, SESSION_TAG: "run-123", "session_id": "run-456"}) == {
        "project": "alpha"
    }


# ---------------------------------------------------------------------------
# SavingsTracker per-session aggregation
# ---------------------------------------------------------------------------


def test_tracker_accumulates_per_session_and_persists(tmp_path):
    path = tmp_path / "savings.json"
    tracker = SavingsTracker(path=str(path))

    tracker.record_request(model="gpt-4o", input_tokens=1000, tokens_saved=400, session_id="s-a")
    tracker.record_request(model="gpt-4o", input_tokens=500, tokens_saved=100, session_id="s-a")
    tracker.record_request(model="gpt-4o", input_tokens=200, tokens_saved=50, session_id="s-b")
    tracker.record_request(model="gpt-4o", input_tokens=99, tokens_saved=9)  # unattributed

    sessions = tracker.lifetime_response()["sessions"]
    assert list(sessions) == ["s-a", "s-b"]  # sorted by tokens saved desc
    assert sessions["s-a"]["requests"] == 2
    assert sessions["s-a"]["tokens_saved"] == 500
    assert sessions["s-a"]["total_input_tokens"] == 1500
    assert sessions["s-a"]["savings_percent"] == pytest.approx(25.0)
    assert sessions["s-b"]["requests"] == 1
    assert sessions["s-a"]["last_activity_at"] is not None

    # Unattributed traffic still lands in the lifetime totals.
    assert tracker.stats_preview()["lifetime"]["requests"] == 4

    # Survives a restart via the persisted JSON state.
    reloaded = SavingsTracker(path=str(path))
    assert reloaded.lifetime_response()["sessions"]["s-a"]["tokens_saved"] == 500
    assert reloaded.session_response("s-a")["tokens_saved"] == 500


def test_session_entry_shape_matches_project_entry(tmp_path):
    tracker = SavingsTracker(path=str(tmp_path / "savings.json"))
    tracker.record_request(
        model="gpt-4o", input_tokens=100, tokens_saved=10, session_id="s", project="p"
    )
    session_row = tracker.session_response("s")
    assert session_row is not None
    project_row = tracker.lifetime_response()["projects"]["p"]
    assert set(session_row) == set(project_row) | {"savings_percent_basis"}


def test_tracker_evicts_sessions_idle_beyond_inactivity_window(tmp_path, monkeypatch):
    import headroom.proxy.savings_tracker as savings_tracker_module

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0 + timedelta(hours=2)]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    tracker = SavingsTracker(path=str(tmp_path / "savings.json"))
    tracker.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=1,
        session_id="old",
        timestamp=t0 + timedelta(hours=2),
    )
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=2, session_id="idle", timestamp=t0
    )
    assert set(tracker.lifetime_response()["sessions"]) == {"old", "idle"}

    # Advance past the inactivity window so a later record sweeps the idle session.
    clock[0] = t0 + timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS + 1)
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=3, session_id="fresh", timestamp=clock[0]
    )
    sessions = tracker.lifetime_response()["sessions"]
    assert "idle" not in sessions
    assert set(sessions) == {"old", "fresh"}
    # A session already evicted starts a fresh entry when it resumes: the prior figure was discarded by design, and resurrecting it would make the idle bound unenforceable.
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=5, session_id="idle", timestamp=clock[0]
    )
    resumed = tracker.session_response("idle")
    assert resumed is not None
    assert resumed["tokens_saved"] == 5


def test_tracker_evicts_idle_sessions_on_load(tmp_path):
    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    path.write_text(
        json.dumps(
            {
                "schema_version": 6,
                "lifetime": {},
                "display_session": None,
                "history": [],
                "sessions": {
                    "recent": {
                        "requests": 1,
                        "tokens_saved": 5,
                        "last_activity_at": now.isoformat(),
                    },
                    "stale": {
                        "requests": 1,
                        "tokens_saved": 9,
                        "last_activity_at": (
                            now - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS + 2)
                        ).isoformat(),
                    },
                },
            }
        )
    )
    sessions = SavingsTracker(path=str(path)).lifetime_response()["sessions"]
    assert set(sessions) == {"recent"}


def test_tracker_caps_session_cardinality_by_recency(tmp_path, monkeypatch):
    import headroom.proxy.savings_tracker as savings_tracker_module

    base = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(
        savings_tracker_module,
        "_utc_now",
        lambda: base + timedelta(seconds=DEFAULT_MAX_SESSIONS + 5),
    )
    tracker = SavingsTracker(path=str(tmp_path / "savings.json"))
    for i in range(DEFAULT_MAX_SESSIONS + 5):
        tracker.record_request(
            model="gpt-4o",
            input_tokens=10,
            tokens_saved=1,
            session_id=f"s-{i:04d}",
            # Each session records slightly later, so s-0 is least recent.
            timestamp=base + timedelta(seconds=i),
        )
    sessions = tracker.lifetime_response()["sessions"]
    assert len(sessions) == DEFAULT_MAX_SESSIONS
    assert "s-0000" not in sessions
    assert f"s-{DEFAULT_MAX_SESSIONS + 4:04d}" in sessions


def test_tracker_normalizes_persisted_session_state(tmp_path):
    path = tmp_path / "savings.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 6,
                "lifetime": {},
                "display_session": None,
                "history": [],
                "sessions": {
                    "ok": {"requests": "2", "tokens_saved": 10},
                    "": {"requests": 1},
                    "bad-entry": "not-a-dict",
                },
            }
        )
    )
    tracker = SavingsTracker(path=str(path))
    sessions = tracker.lifetime_response()["sessions"]
    assert set(sessions) == {"ok"}
    assert sessions["ok"]["requests"] == 2
    assert sessions["ok"]["tokens_saved"] == 10
    assert sessions["ok"]["compression_savings_usd"] == 0.0


def test_tracker_retains_unstamped_session_when_another_session_records(tmp_path, monkeypatch):
    import headroom.proxy.savings_tracker as savings_tracker_module

    now = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(
        savings_tracker_module,
        "_utc_now",
        lambda: now + timedelta(seconds=DEFAULT_MAX_SESSIONS + 1),
    )
    path = tmp_path / "savings.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 6,
                "lifetime": {},
                "display_session": None,
                "history": [],
                "sessions": {
                    "legacy-unstamped": {"requests": 3, "tokens_saved": 42},
                },
            }
        )
    )
    tracker = SavingsTracker(path=str(path))
    tracker.record_request(
        model="gpt-4o", input_tokens=100, tokens_saved=10, session_id="other", timestamp=now
    )
    sessions = tracker.lifetime_response()["sessions"]
    assert "legacy-unstamped" in sessions
    assert sessions["legacy-unstamped"]["requests"] == 3
    assert sessions["legacy-unstamped"]["tokens_saved"] == 42
    assert sessions["legacy-unstamped"]["last_activity_at"] is None
    assert sessions["other"]["requests"] == 1

    # Unstamped entries remain bounded by the cap and sort oldest for eviction.
    for i in range(DEFAULT_MAX_SESSIONS):
        tracker.record_request(
            model="gpt-4o",
            input_tokens=10,
            tokens_saved=1,
            session_id=f"cap-{i:04d}",
            timestamp=now + timedelta(seconds=i + 1),
        )
    capped = tracker.lifetime_response()["sessions"]
    assert len(capped) == DEFAULT_MAX_SESSIONS
    assert "legacy-unstamped" not in capped


def test_record_request_without_session_matches_legacy_totals(tmp_path):
    path = tmp_path / "savings.json"
    tracker = SavingsTracker(path=str(path))
    tracker.record_request(model="gpt-4o", input_tokens=100, tokens_saved=40)
    tracker.record_request(model="gpt-4o", input_tokens=200, tokens_saved=60)

    assert tracker.lifetime_response()["sessions"] == {}
    assert tracker.stats_preview()["lifetime"]["tokens_saved"] == 100
    persisted = json.loads(path.read_text())
    # Every legacy top-level key survives alongside the new sessions map.
    assert set(persisted) >= {"schema_version", "lifetime", "display_session", "history"}
    assert persisted["sessions"] == {}


# ---------------------------------------------------------------------------
# Ledger schema v3
# ---------------------------------------------------------------------------


def _events_env(monkeypatch, tmp_path):
    path = tmp_path / "savings_events.jsonl"
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(path))
    return path


def test_ledger_records_session_and_bumps_schema(monkeypatch, tmp_path):
    path = _events_env(monkeypatch, tmp_path)
    assert L.record_savings_event(
        tokens_before=1000, tokens_after=400, model=None, client="c", session="s-1"
    )
    event = json.loads(path.read_text().splitlines()[0])
    assert event["v"] == L.SCHEMA_VERSION == 3
    assert event["session"] == "s-1"


def test_ledger_omits_session_when_unavailable(monkeypatch, tmp_path):
    path = _events_env(monkeypatch, tmp_path)
    assert L.record_savings_event(tokens_before=1000, tokens_after=400, model=None, client="c")
    # Usable-but-empty ids are omitted too: absence is the "unattributed" marker, so a blank or whitespace id must not become a bucket.
    assert L.record_savings_event(
        tokens_before=1000, tokens_after=400, model=None, client="c", session="   "
    )
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert all("session" not in event for event in lines)


def test_ledger_aggregates_v2_records_without_session(monkeypatch, tmp_path):
    path = _events_env(monkeypatch, tmp_path)
    legacy = {
        "v": 2,
        "ts": datetime.now(UTC).isoformat(),
        "before": 1000,
        "after": 400,
        "saved": 600,
        "cost_usd": 0.001,
        "model": "unknown",
        "client": "c",
        "source": "proxy",
        "pid": 1,
    }
    path.write_text(json.dumps(legacy) + "\n")
    L.record_savings_event(
        tokens_before=500, tokens_after=100, model=None, client="c", session="s-1"
    )
    report = L.aggregate_savings()
    # Both events aggregate; the v2 line simply has no session to read.
    assert report.lifetime["calls"] == 2
    assert report.lifetime["tokens_saved"] == 600 + 400


# ---------------------------------------------------------------------------
# Outcome funnel -> metrics -> tracker
# ---------------------------------------------------------------------------


def _emit_outcome(proxy, *, session_tag=None):
    outcome = RequestOutcome(
        request_id="req-1",
        provider="openai",
        model="gpt-4o",
        original_tokens=1000,
        optimized_tokens=600,
        output_tokens=20,
        tokens_saved=400,
        attempted_input_tokens=1000,
        tags={SESSION_TAG: session_tag} if session_tag else {},
    )
    asyncio.run(emit_request_outcome(proxy, outcome))


def test_funnel_attributes_savings_from_session_tag(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "savings.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        _emit_outcome(proxy, session_tag="sess-1")
        _emit_outcome(proxy)  # unattributed

        sessions = proxy.metrics.savings_tracker.lifetime_response()["sessions"]
        assert sessions["sess-1"]["tokens_saved"] == 400
        assert sessions["sess-1"]["requests"] == 1

        # The ledger line carries the session id when the metrics path supplied one; the unattributed request's line does not.
        events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert [event.get("session") for event in events] == ["sess-1", None]


def test_metrics_record_request_threads_session_to_tracker(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "savings.json"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        asyncio.run(
            proxy.metrics.record_request(
                provider="openai",
                model="gpt-4o",
                input_tokens=120,
                output_tokens=24,
                tokens_saved=30,
                latency_ms=15.0,
                session_id="sess-2",
            )
        )
        assert proxy.metrics.savings_tracker.session_response("sess-2")["tokens_saved"] == 30


# ---------------------------------------------------------------------------
# GET /stats/sessions/<session_id>
# ---------------------------------------------------------------------------


def _make_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "savings.json"))
    return ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)


def _loopback_client(app):
    # A real loopback peer + a loopback Host header, passing both gates of require_loopback (client IP and the DNS-rebinding Host check).
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))


def test_stats_sessions_endpoint_returns_entry_and_404(tmp_path, monkeypatch):
    with TestClient(create_app(_make_config(tmp_path, monkeypatch))) as client:
        proxy = client.app.state.proxy
        proxy.metrics.savings_tracker.record_request(
            model="gpt-4o", input_tokens=600, tokens_saved=200, session_id="sess-3"
        )

        loopback = _loopback_client(client.app)
        resp = loopback.get("/stats/sessions/sess-3")
        assert resp.status_code == 200, resp.text
        assert resp.json() == proxy.metrics.savings_tracker.session_response("sess-3")
        assert resp.json()["tokens_saved"] == 200
        assert resp.json()["requests"] == 1

        missing = loopback.get("/stats/sessions/never-seen")
        assert missing.status_code == 404
        assert missing.json() == {"error": "session_not_found", "session_id": "never-seen"}


def test_stats_sessions_endpoint_is_loopback_only(tmp_path, monkeypatch):
    # A vanilla TestClient presents client.host="testclient", not a loopback IP, so require_loopback returns 404: invisible, not merely forbidden.
    with TestClient(create_app(_make_config(tmp_path, monkeypatch))) as client:
        proxy = client.app.state.proxy
        proxy.metrics.savings_tracker.record_request(
            model="gpt-4o", input_tokens=600, tokens_saved=200, session_id="sess-4"
        )
        assert client.get("/stats/sessions/sess-4").status_code == 404


def test_stats_lifetime_strips_sessions_for_network_callers(tmp_path, monkeypatch):
    with TestClient(create_app(_make_config(tmp_path, monkeypatch))) as client:
        proxy = client.app.state.proxy
        proxy.metrics.savings_tracker.record_request(
            model="gpt-4o", input_tokens=600, tokens_saved=200, session_id="sess-5"
        )
        # Vanilla TestClient is a non-loopback caller for the metadata gate.
        network = client.get("/stats-lifetime").json()
        assert "sessions" not in network
        assert "projects" not in network
        loopback = _loopback_client(client.app).get("/stats-lifetime").json()
        assert loopback["sessions"]["sess-5"]["tokens_saved"] == 200


# ---------------------------------------------------------------------------
# Transport-neutral middleware binding (non-Anthropic HTTP & WebSocket)
# ---------------------------------------------------------------------------


def test_openai_request_attributes_session_via_shared_middleware(tmp_path, monkeypatch):
    import httpx

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "savings.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=True)

    def _upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125},
            },
        )

    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        proxy = client.app.state.proxy
        proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_upstream))
        resp = client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer sk-test",
                HEADROOM_SESSION_HEADER: "openai-run-1",
            },
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200, resp.text

        row = client.get("/stats/sessions/openai-run-1")
        assert row.status_code == 200, row.text
        assert row.json()["requests"] == 1
        assert row.json()["total_input_tokens"] == 120

        events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert [event.get("session") for event in events] == ["openai-run-1"]

        logged = list(proxy.logger._logs)
        assert len(logged) == 1
        assert SESSION_TAG not in logged[0].tags
        assert "session-id" not in logged[0].tags


def test_openai_streaming_request_attributes_session_via_shared_middleware(tmp_path, monkeypatch):
    import httpx

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "savings.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=True)

    sse = (
        b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gpt-4o",'
        b'"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
        b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","model":"gpt-4o",'
        b'"choices":[],"usage":{"prompt_tokens":140,"completion_tokens":4,"total_tokens":144}}\n\n'
        b"data: [DONE]\n\n"
    )

    def _stream_upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse,
        )

    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        proxy = client.app.state.proxy
        proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_stream_upstream))
        resp = client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer sk-test",
                HEADROOM_SESSION_HEADER: "openai-stream-1",
            },
            json={
                "model": "gpt-4o",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 200, resp.text
        assert "chatcmpl-s1" in resp.text

        row = client.get("/stats/sessions/openai-stream-1")
        assert row.status_code == 200, row.text
        assert row.json()["requests"] == 1
        assert row.json()["total_input_tokens"] == 140

        events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert [event.get("session") for event in events] == ["openai-stream-1"]

        logged = list(proxy.logger._logs)
        assert len(logged) == 1
        assert SESSION_TAG not in logged[0].tags
        assert "session-id" not in logged[0].tags


def test_ws_middleware_binds_session_context():
    observed: list[str | None] = []

    async def _inner(scope, receive, send):
        observed.append(get_current_session())

    middleware = WebSocketProjectPrefixMiddleware(_inner)
    scope = {
        "type": "websocket",
        "path": "/v1/responses",
        "headers": [(b"x-headroom-session-id", b"ws-session-1")],
    }
    set_current_session(None)
    asyncio.run(middleware(scope, None, None))
    assert observed == ["ws-session-1"]
    set_current_session(None)


def test_tracker_includes_tool_deferral_tokens_in_session_totals(tmp_path):
    tracker = SavingsTracker(path=str(tmp_path / "savings.json"))
    tracker.record_request(
        model="gpt-4o",
        input_tokens=600,
        tokens_saved=0,
        tool_search_saved=400,
        estimated_savings_usd={
            "compression": 0.0,
            "tool_schema": 0.004,
            "compression_list": 0.0,
            "tool_schema_list": 0.004,
            "basis": "live",
        },
        session_id="defer-only",
    )
    row = tracker.session_response("defer-only")
    assert row is not None
    assert row["tokens_saved"] == 400
    assert row["savings_percent"] == pytest.approx(40.0)
    assert row["compression_savings_usd"] == pytest.approx(0.004)
    listed = tracker.lifetime_response()["sessions"]["defer-only"]
    assert listed["tokens_saved"] == 400
    assert listed["savings_percent"] == pytest.approx(40.0)
    assert listed["compression_savings_usd"] == pytest.approx(0.004)


def test_session_savings_percent_uses_local_forwarded_tokens_not_billed_input(
    tmp_path, monkeypatch
):
    path = tmp_path / "savings.json"
    tracker = SavingsTracker(path=str(path))
    tracker.record_request(
        model="gpt-4o",
        input_tokens=800,
        local_input_tokens=600,
        tokens_saved=400,
        session_id="local-ruler",
    )
    row = tracker.session_response("local-ruler")
    assert row is not None
    assert row["total_input_tokens"] == 800
    assert row["savings_percent"] == pytest.approx(40.0)
    assert row["savings_percent_basis"] == "local"
    assert tracker.lifetime_response()["sessions"]["local-ruler"] == row

    # End-to-end through emit_request_outcome with differing provider and local counts.
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "outcome.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        outcome = RequestOutcome(
            request_id="req-ruler",
            provider="openai",
            model="gpt-4o",
            original_tokens=1000,
            optimized_tokens=600,
            provider_input_tokens=800,
            session_local_input_tokens=600,
            output_tokens=20,
            tokens_saved=400,
            attempted_input_tokens=1000,
            tags={SESSION_TAG: "outcome-ruler"},
        )
        asyncio.run(emit_request_outcome(proxy, outcome))
        out_row = proxy.metrics.savings_tracker.session_response("outcome-ruler")
        assert out_row is not None
        assert out_row["total_input_tokens"] == 800
        assert out_row["savings_percent"] == pytest.approx(40.0)
        assert out_row["savings_percent_basis"] == "local"

        # Omitting session_local_input_tokens leaves the row on estimated basis.
        estimated = RequestOutcome(
            request_id="req-estimated",
            provider="openai",
            model="gpt-4o",
            original_tokens=1000,
            optimized_tokens=600,
            provider_input_tokens=800,
            output_tokens=20,
            tokens_saved=400,
            attempted_input_tokens=1000,
            tags={SESSION_TAG: "outcome-estimated"},
        )
        asyncio.run(emit_request_outcome(proxy, estimated))
        est_row = proxy.metrics.savings_tracker.session_response("outcome-estimated")
        assert est_row is not None
        assert est_row["total_input_tokens"] == 800
        assert est_row["savings_percent"] == pytest.approx(33.33)
        assert est_row["savings_percent_basis"] == "estimated"


def test_legacy_session_without_local_input_tokens_stays_estimated(tmp_path):
    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    path.write_text(
        json.dumps(
            {
                "schema_version": 6,
                "lifetime": {},
                "display_session": None,
                "history": [],
                "sessions": {
                    "legacy-row": {
                        "requests": 1,
                        "tokens_saved": 400,
                        "total_input_tokens": 800,
                        "last_activity_at": now.isoformat(),
                    }
                },
            }
        )
    )
    tracker = SavingsTracker(path=str(path))
    row = tracker.session_response("legacy-row")
    assert row is not None
    assert row["savings_percent"] == pytest.approx(33.33)
    assert row["savings_percent_basis"] == "estimated"

    tracker.record_request(
        model="gpt-4o",
        input_tokens=800,
        local_input_tokens=600,
        tokens_saved=400,
        session_id="legacy-row",
        timestamp=now + timedelta(seconds=1),
    )
    updated = tracker.session_response("legacy-row")
    assert updated is not None
    assert updated["savings_percent_basis"] == "estimated"
    assert updated["savings_percent"] == pytest.approx(33.33)


def test_multi_worker_session_deltas_merge_across_saves_and_reads(tmp_path):
    path = tmp_path / "savings.json"
    worker_a = SavingsTracker(path=str(path), save_flush_every=10)
    worker_b = SavingsTracker(path=str(path), save_flush_every=10)

    worker_a.record_request(
        model="gpt-4o",
        input_tokens=500,
        local_input_tokens=500,
        tokens_saved=100,
        session_id="sess-shared",
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=20,
        session_id="sess-a",
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=600,
        local_input_tokens=600,
        tokens_saved=200,
        session_id="sess-shared",
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=40,
        session_id="sess-b",
    )
    worker_a.flush()
    worker_b.flush()

    reloaded = SavingsTracker(path=str(path))
    for tracker in (reloaded, worker_a):
        shared = tracker.session_response("sess-shared")
        assert shared is not None
        assert shared["requests"] == 2
        assert shared["tokens_saved"] == 300
        assert tracker.session_response("sess-a") is not None
        assert tracker.session_response("sess-b") is not None

    # Unflushed delta on worker A overlays disk cleanly without double-counting on flush.
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=150,
        local_input_tokens=150,
        tokens_saved=50,
        session_id="sess-shared",
    )
    overlaid = worker_a.session_response("sess-shared")
    assert overlaid is not None
    assert overlaid["requests"] == 3
    assert overlaid["tokens_saved"] == 350
    worker_a.flush()
    final = SavingsTracker(path=str(path)).session_response("sess-shared")
    assert final is not None
    assert final["requests"] == 3
    assert final["tokens_saved"] == 350


def test_stateless_tracker_creates_no_lock_or_savings_file(tmp_path):
    target = tmp_path / "stateless" / "savings.json"
    tracker = SavingsTracker(path=str(target), stateless=True)
    tracker.record_request(model="gpt-4o", input_tokens=200, tokens_saved=50, session_id="s-1")
    tracker.flush()
    assert not target.parent.exists()


def test_stats_sessions_supports_slash_containing_ids_and_query_param(tmp_path, monkeypatch):
    with TestClient(create_app(_make_config(tmp_path, monkeypatch))) as client:
        proxy = client.app.state.proxy
        proxy.metrics.savings_tracker.record_request(
            model="gpt-4o", input_tokens=600, tokens_saved=200, session_id="workspace/run"
        )
        loopback = _loopback_client(client.app)
        for url in (
            "/stats/sessions/workspace/run",
            "/stats/sessions/workspace%2Frun",
            "/stats/sessions?session_id=workspace/run",
        ):
            resp = loopback.get(url)
            assert resp.status_code == 200, (url, resp.text)
            assert resp.json()["tokens_saved"] == 200

        # Non-loopback callers still get 404 on both route forms.
        assert client.get("/stats/sessions/workspace/run").status_code == 404
        assert client.get("/stats/sessions?session_id=workspace/run").status_code == 404


def test_public_stats_do_not_reveal_queried_session_ids(tmp_path, monkeypatch):
    with TestClient(create_app(_make_config(tmp_path, monkeypatch))) as client:
        loopback = _loopback_client(client.app)
        assert loopback.get("/stats/sessions/private-sess-xyz").status_code == 404
        assert loopback.get("/stats/sessions/workspace/private-run").status_code == 404

        stats_resp = client.get("/stats")
        assert stats_resp.status_code == 200
        body = stats_resp.text
        assert "private-sess-xyz" not in body
        assert "private-run" not in body
        by_path = stats_resp.json()["proxy_inbound"]["by_path"]
        assert by_path["/stats/sessions/{session_id}"] == 2


@pytest.mark.skipif(not OWNER_ONLY_SUPPORTED, reason="POSIX mode bits only")
def test_savings_ledger_enforces_owner_only_permissions_and_rejects_symlinks(tmp_path, monkeypatch):
    ledger = tmp_path / "events.jsonl"
    assert L.record_savings_event(
        tokens_before=1000,
        tokens_after=400,
        session="sess-private",
        path=ledger,
    )
    assert stat.S_IMODE(ledger.stat().st_mode) == 0o600

    # Pre-existing world-readable ledger is tightened to 0o600 on next write.
    os.chmod(ledger, 0o644)
    assert stat.S_IMODE(ledger.stat().st_mode) == 0o644
    assert L.record_savings_event(
        tokens_before=800,
        tokens_after=300,
        session="sess-private",
        path=ledger,
    )
    assert stat.S_IMODE(ledger.stat().st_mode) == 0o600

    # Compaction also tightens legacy permissions and refuses symlinks.
    monkeypatch.setattr(L, "_compact_min_size", 0)
    os.chmod(ledger, 0o644)
    L._maybe_compact(ledger)
    assert stat.S_IMODE(ledger.stat().st_mode) == 0o600

    # Symlink target is refused without creating or writing to the destination.
    target = tmp_path / "victim.jsonl"
    target.write_text("", encoding="utf-8")
    symlink = tmp_path / "link.jsonl"
    symlink.symlink_to(target)
    assert not L.record_savings_event(
        tokens_before=500,
        tokens_after=200,
        session="sess-symlink",
        path=symlink,
    )
    L._maybe_compact(symlink)
    assert target.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("flush_between", [False, True])
def test_same_session_id_expires_after_inactivity_window_and_preserves_unstamped(
    tmp_path, flush_between
):
    path = tmp_path / "savings.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 6,
                "lifetime": {},
                "display_session": None,
                "history": [],
                "sessions": {
                    "legacy-unstamped": {
                        "requests": 3,
                        "tokens_saved": 90,
                        "last_activity_at": None,
                    },
                },
            }
        )
    )
    tracker = SavingsTracker(path=str(path))
    now = datetime.now(UTC)
    tracker.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-a",
        timestamp=now - timedelta(hours=25),
    )
    if flush_between:
        tracker.flush()
    tracker.record_request(
        model="gpt-4o",
        input_tokens=160,
        local_input_tokens=160,
        tokens_saved=40,
        session_id="sess-a",
        timestamp=now,
    )

    row = tracker.session_response("sess-a")
    assert row is not None
    assert row["requests"] == 1
    assert row["tokens_saved"] == 40
    unstamped = tracker.session_response("legacy-unstamped")
    assert unstamped is not None
    assert unstamped["requests"] == 3
    assert unstamped["tokens_saved"] == 90

    tracker.flush()
    reloaded = SavingsTracker(path=str(path))
    reloaded_a = reloaded.session_response("sess-a")
    assert reloaded_a is not None
    assert reloaded_a["requests"] == 1
    assert reloaded_a["tokens_saved"] == 40
    reloaded_unstamped = reloaded.session_response("legacy-unstamped")
    assert reloaded_unstamped is not None
    assert reloaded_unstamped["requests"] == 3
    assert reloaded_unstamped["tokens_saved"] == 90

    # Recording onto the unstamped entry itself preserves its counts and stamps it.
    reloaded.record_request(
        model="gpt-4o",
        input_tokens=80,
        local_input_tokens=80,
        tokens_saved=20,
        session_id="legacy-unstamped",
        timestamp=now,
    )
    stamped = reloaded.session_response("legacy-unstamped")
    assert stamped is not None
    assert stamped["requests"] == 4
    assert stamped["tokens_saved"] == 110
    assert stamped["last_activity_at"] is not None


def test_stateless_tracker_does_not_accumulate_pending_session_deltas(tmp_path):
    tracker = SavingsTracker(path=str(tmp_path / "s.json"), stateless=True)
    for idx in range(DEFAULT_MAX_SESSIONS + 50):
        tracker.record_request(
            model="gpt-4o",
            input_tokens=100,
            tokens_saved=10,
            session_id=f"stateless-{idx}",
        )
    assert len(tracker.lifetime_response()["sessions"]) == DEFAULT_MAX_SESSIONS
    assert tracker._pending_session_deltas == {}


def test_multi_worker_merge_preserves_active_session_spanning_window_and_expires_idle_gap(
    tmp_path,
):
    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    t0 = now
    t1 = now + timedelta(hours=12)
    t_mid = now + timedelta(hours=15)
    t2 = now + timedelta(hours=25)

    # Two sibling workers start together before t0 saves.
    worker_a = SavingsTracker(path=str(path), save_flush_every=10)
    worker_b = SavingsTracker(path=str(path), save_flush_every=10)
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-bridge",
        timestamp=t0,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-gap",
        timestamp=t0,
    )
    worker_a.flush()

    # Worker B saves unrelated traffic at t_mid so disk stat changes while t0 rows remain.
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=20,
        session_id="sess-other",
        timestamp=t_mid,
    )
    worker_b.flush()

    # Contiguous activity bridges t0 -> t1 (12h) -> t2 (13h).
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-bridge",
        timestamp=t1,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=25,
        session_id="sess-bridge",
        timestamp=t2,
    )
    # Genuine 25h inactivity gap for sess-gap (t0 -> t2).
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=25,
        session_id="sess-gap",
        timestamp=t2,
    )

    bridge_live = worker_a.session_response("sess-bridge")
    assert bridge_live is not None
    assert bridge_live["requests"] == 3
    assert bridge_live["tokens_saved"] == 175
    assert "first_activity_at" not in bridge_live

    gap_live = worker_a.session_response("sess-gap")
    assert gap_live is not None
    assert gap_live["requests"] == 1
    assert gap_live["tokens_saved"] == 25

    worker_a.flush()
    reloaded = SavingsTracker(path=str(path))
    bridge_reloaded = reloaded.session_response("sess-bridge")
    assert bridge_reloaded is not None
    assert bridge_reloaded["requests"] == 3
    assert bridge_reloaded["tokens_saved"] == 175

    gap_reloaded = reloaded.session_response("sess-gap")
    assert gap_reloaded is not None
    assert gap_reloaded["requests"] == 1
    assert gap_reloaded["tokens_saved"] == 25


def test_cross_worker_untagged_traffic_expires_idle_sessions(tmp_path):
    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    stale_at = now - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS + 1)

    worker_a = SavingsTracker(path=str(path), save_flush_every=10)
    worker_b = SavingsTracker(path=str(path), save_flush_every=10)
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-stale",
        timestamp=stale_at,
    )
    worker_a.flush()

    # Worker A serves untagged traffic after the inactivity window and saves.
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=10,
        session_id=None,
        timestamp=now,
    )
    worker_a.flush()

    assert worker_b.session_response("sess-stale") is None

    # Saving untagged traffic from worker B also drops the stale row on disk.
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=10,
        session_id=None,
        timestamp=now,
    )
    worker_b.flush()
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert "sess-stale" not in persisted["sessions"]


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_streaming_finalizer_keeps_local_session_basis_separate_from_provider_usage(
    tmp_path, monkeypatch, provider
):
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / f"{provider}.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        session_id = f"stream-{provider}"
        stream_state = {
            "input_tokens": 800,
            "output_tokens": 25,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_ephemeral_5m_input_tokens": 0,
            "cache_creation_ephemeral_1h_input_tokens": 0,
            "ttfb_ms": 10.0,
            "total_bytes": 120,
        }
        body = (
            {"messages": [{"role": "user", "content": "hi"}]}
            if provider == "openai"
            else {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        )
        asyncio.run(
            proxy._finalize_stream_response(
                body=body,
                provider=provider,
                model="gpt-4o" if provider == "openai" else "gemini-2.5-pro",
                request_id=f"req-stream-{provider}",
                original_tokens=1000,
                optimized_tokens=600,
                tokens_saved=400,
                session_local_input_tokens=600,
                transforms_applied=[],
                optimization_latency=1.0,
                stream_state=stream_state,
                start_time=0.0,
                tags={SESSION_TAG: session_id},
            )
        )
        row = proxy.metrics.savings_tracker.session_response(session_id)
        assert row is not None
        assert row["total_input_tokens"] == 800
        assert row["savings_percent"] == pytest.approx(40.0)
        assert row["savings_percent_basis"] == "local"


def test_anthropic_session_local_input_includes_unchanged_system_and_tools(tmp_path, monkeypatch):
    from headroom.proxy.handlers.anthropic import _complete_anthropic_local_input_tokens

    class _StubTokenizer:
        def count_text(self, text: str) -> int:
            assert "deferred_tool" not in text
            return 400 if text == "SYS" else 600 if "eager_tool" in text else 999

    body = {
        "system": [{"type": "text", "text": "SYS"}],
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"name": "eager_tool", "description": "kept"},
            {"name": "deferred_tool", "description": "skipped", "defer_loading": True},
        ],
    }
    complete = _complete_anthropic_local_input_tokens(_StubTokenizer(), 600, body)
    assert complete == 1600

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "anthropic.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        outcome = RequestOutcome(
            request_id="req-anth",
            provider="anthropic",
            model="claude-sonnet-4-5",
            original_tokens=1000,
            optimized_tokens=600,
            provider_input_tokens=1600,
            session_local_input_tokens=complete,
            output_tokens=20,
            tokens_saved=400,
            attempted_input_tokens=1000,
            tags={SESSION_TAG: "anth-sess"},
        )
        asyncio.run(emit_request_outcome(proxy, outcome))
        row = proxy.metrics.savings_tracker.session_response("anth-sess")
        assert row is not None
        assert row["savings_percent"] == pytest.approx(20.0)
        assert row["savings_percent_basis"] == "local"

    # Image/document blocks have provider-specific token costs; fall back to estimated.
    media_body = {
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64"}}]}]
    }
    assert _complete_anthropic_local_input_tokens(_StubTokenizer(), 600, media_body) is None


def test_openai_chat_session_local_input_skips_recount_and_offloads_tools():
    from headroom.proxy.handlers.openai import (
        _complete_openai_chat_local_input_tokens,
        _openai_chat_has_non_text_media,
    )

    calls: list[tuple[str, object]] = []

    class _CountingTokenizer:
        def count_messages(self, messages):
            calls.append(("messages", messages))
            return 500

        def count_text(self, text: str) -> int:
            calls.append(("text", text))
            return 300 if "lookup" in text else 0

    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    }
    assert _complete_openai_chat_local_input_tokens(_CountingTokenizer(), 600, body) == 900
    assert [kind for kind, _ in calls] == ["text"]

    calls.clear()
    assert (
        _complete_openai_chat_local_input_tokens(
            _CountingTokenizer(), 600, body, recount_messages=True
        )
        == 800
    )
    assert [kind for kind, _ in calls] == ["messages", "text"]

    media_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    assert _openai_chat_has_non_text_media(media_msgs) is True
    assert (
        _complete_openai_chat_local_input_tokens(
            _CountingTokenizer(), 600, {"messages": media_msgs}
        )
        is None
    )


def test_openai_chat_event_loop_skips_sync_recount_and_untagged_tool_count(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "chat.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    config.optimize = False

    event_loop_thread = threading.get_ident()
    count_calls: list[tuple[str, int]] = []

    class _ThreadCheckingTokenizer:
        def count_messages(self, _messages):
            count_calls.append(("messages", threading.get_ident()))
            return 100

        def count_text(self, text: str) -> int:
            count_calls.append(("text", threading.get_ident()))
            return 40 if "lookup" in text else 0

    fake_response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"id":"r1","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":140,"completion_tokens":5}}',
        json=lambda: {
            "id": "r1",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 140, "completion_tokens": 5},
        },
    )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        monkeypatch.setattr(
            proxy,
            "_count_tokens_offloaded",
            AsyncMock(return_value=(_ThreadCheckingTokenizer(), 100)),
        )
        monkeypatch.setattr(proxy, "_retry_request", AsyncMock(return_value=fake_response))
        payload = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        }
        # Untagged request skips session-only tool schema counting entirely.
        resp_untagged = client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"authorization": "Bearer sk-test"},
        )
        assert resp_untagged.status_code == 200
        assert not any(kind == "text" for kind, _ in count_calls)

        # Tagged request runs tool counting off the event loop and never calls count_messages inline.
        count_calls.clear()
        resp_tagged = client.post(
            "/v1/chat/completions",
            json=payload,
            headers={
                "authorization": "Bearer sk-test",
                "x-headroom-session-id": "chat-offload-sess",
            },
        )
        assert resp_tagged.status_code == 200
        text_threads = [tid for kind, tid in count_calls if kind == "text"]
        assert text_threads, "expected tool schema count for tagged session"
        assert all(tid != event_loop_thread for tid in text_threads)
        msg_threads = [tid for kind, tid in count_calls if kind == "messages"]
        assert all(tid != event_loop_thread for tid in msg_threads)
        row = proxy.metrics.savings_tracker.session_response("chat-offload-sess")
        assert row is not None
        assert row["savings_percent_basis"] == "local"


def test_gemini_session_local_input_includes_function_responses_and_rejects_binary_or_cached():
    from headroom.proxy.handlers.gemini import _complete_gemini_local_input_tokens

    class _StubTokenizer:
        def count_messages(self, messages) -> int:
            return sum(len(str(m.get("content", ""))) for m in messages)

        def count_text(self, text: str) -> int:
            if "functionResponse" in text:
                return 500
            if "functionDeclarations" in text:
                return 200
            return 0

    body = {
        "systemInstruction": {"parts": [{"text": "SYS"}]},
        "contents": [
            {"role": "user", "parts": [{"text": "post-comp text"}]},
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "read", "response": {"out": "big"}}}],
            },
        ],
        "tools": [{"functionDeclarations": [{"name": "read"}]}],
    }
    expected_text = len("SYS") + len("post-comp text")
    assert _complete_gemini_local_input_tokens(_StubTokenizer(), body) == expected_text + 500 + 200
    assert (
        _complete_gemini_local_input_tokens(
            _StubTokenizer(), {**body, "cachedContent": "cachedContents/123"}
        )
        is None
    )
    binary_body = {
        "contents": [
            {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}]}
        ]
    }
    assert _complete_gemini_local_input_tokens(_StubTokenizer(), binary_body) is None


@pytest.mark.parametrize(
    "media",
    [
        {"inlineData": {"mimeType": "image/png", "data": "AA=="}},
        {"inline_data": {"mime_type": "image/png", "data": "AA=="}},
        {"fileData": {"mimeType": "application/pdf", "fileUri": "files/abc"}},
        {"file_data": {"mime_type": "application/pdf", "file_uri": "files/abc"}},
    ],
)
@pytest.mark.parametrize("response_key", ["functionResponse", "function_response"])
def test_gemini_nested_function_response_media_has_no_local_count(response_key, media):
    from headroom.proxy.handlers.gemini import _complete_gemini_local_input_tokens

    class _LenTokenizer:
        def count_messages(self, messages) -> int:
            return sum(len(str(m.get("content", ""))) for m in messages)

        def count_text(self, text: str) -> int:
            return len(text)

    body = {
        "contents": [
            {
                "role": "user",
                "parts": [{response_key: {"name": "lookup", "response": {}, "parts": [media]}}],
            }
        ]
    }
    assert _complete_gemini_local_input_tokens(_LenTokenizer(), body) is None


@pytest.mark.parametrize(
    "function_response",
    [
        {"name": "lookup", "response": {"out": "text"}},
        {"name": "lookup", "response": {"inlineData": "a tool field, not media"}},
        {"name": "lookup", "response": {}, "parts": [{"text": "nested text"}]},
    ],
)
def test_gemini_text_function_response_keeps_local_count(function_response):
    from headroom.proxy.handlers.gemini import _complete_gemini_local_input_tokens

    class _LenTokenizer:
        def count_messages(self, messages) -> int:
            return sum(len(str(m.get("content", ""))) for m in messages)

        def count_text(self, text: str) -> int:
            return len(text)

    body = {"contents": [{"role": "user", "parts": [{"functionResponse": function_response}]}]}
    assert _complete_gemini_local_input_tokens(_LenTokenizer(), body) > 0


def test_openai_responses_buffered_sets_session_local_input_when_complete(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "responses.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    config.optimize = True

    class _StubTokenizer:
        def count_messages(self, _messages):
            return 1000

        def count_text(self, _text: str) -> int:
            return 600

    fake_response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"id":"resp_1","output":[],"usage":{"input_tokens":800,"output_tokens":20}}',
        json=lambda: {
            "id": "resp_1",
            "output": [],
            "usage": {"input_tokens": 800, "output_tokens": 20},
        },
    )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        monkeypatch.setattr(
            proxy, "_count_tokens_offloaded", AsyncMock(return_value=(_StubTokenizer(), 1000))
        )
        monkeypatch.setattr(proxy, "_retry_request", AsyncMock(return_value=fake_response))
        monkeypatch.setattr(
            proxy,
            "_compress_openai_responses_payload_in_executor",
            AsyncMock(
                side_effect=lambda b, **_kw: (
                    {**b, "input": "short"},
                    True,
                    400,
                    ["comp"],
                    None,
                    1000,
                    600,
                    1000,
                    {},
                )
            ),
        )
        resp = client.post(
            "/v1/responses",
            json={"model": "gpt-4o", "input": "long text", "stream": False},
            headers={
                "authorization": "Bearer sk-test",
                "x-headroom-session-id": "resp-local-sess",
            },
        )
        assert resp.status_code == 200
        row = proxy.metrics.savings_tracker.session_response("resp-local-sess")
        assert row is not None
        assert row["total_input_tokens"] == 800
        assert row["savings_percent"] == pytest.approx(40.0)
        assert row["savings_percent_basis"] == "local"

        # Incremental requests with previous_response_id stay on the estimated basis.
        resp_inc = client.post(
            "/v1/responses",
            json={
                "model": "gpt-4o",
                "input": "next",
                "previous_response_id": "resp_1",
                "stream": False,
            },
            headers={
                "authorization": "Bearer sk-test",
                "x-headroom-session-id": "resp-inc-sess",
            },
        )
        assert resp_inc.status_code == 200
        inc_row = proxy.metrics.savings_tracker.session_response("resp-inc-sess")
        assert inc_row is not None
        assert inc_row["savings_percent_basis"] == "estimated"


def test_anthropic_bedrock_stream_forwards_session_local_input_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "bedrock.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)

    from types import SimpleNamespace

    class _FakeBedrockBackend:
        name = "bedrock"

        async def stream_message(self, _body, _headers):
            yield SimpleNamespace(
                event_type="message_start",
                data={
                    "message": {
                        "usage": {
                            "input_tokens": 800,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        }
                    }
                },
                raw_sse=None,
            )
            yield SimpleNamespace(
                event_type="message_delta",
                data={"usage": {"output_tokens": 10}},
                raw_sse=None,
            )
            yield SimpleNamespace(event_type="message_stop", data={}, raw_sse=None)

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy

        async def _run():
            resp = await proxy._stream_response_bedrock(
                body={"messages": [{"role": "user", "content": "hi"}]},
                headers={},
                provider="anthropic",
                model="claude-sonnet-4-5",
                request_id="req-bedrock",
                original_tokens=1000,
                optimized_tokens=600,
                tokens_saved=400,
                transforms_applied=[],
                tags={SESSION_TAG: "bedrock-sess"},
                optimization_latency=1.0,
                backend=_FakeBedrockBackend(),
                session_local_input_tokens=600,
            )
            async for _chunk in resp.body_iterator:
                pass

        asyncio.run(_run())
        row = proxy.metrics.savings_tracker.session_response("bedrock-sess")
        assert row is not None
        assert row["savings_percent"] == pytest.approx(40.0)
        assert row["savings_percent_basis"] == "local"


def test_cross_worker_pending_delta_preserved_when_sibling_keeps_session_active(tmp_path):
    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    t_a = now - timedelta(hours=25)
    t_b = now - timedelta(hours=12)
    t_gap_a = now - timedelta(hours=30)
    t_gap_b = now - timedelta(hours=1)
    t_idle_a = now - timedelta(hours=40)
    t_idle_b = now - timedelta(hours=26)

    worker_a = SavingsTracker(path=str(path), save_flush_every=10)
    worker_b = SavingsTracker(path=str(path), save_flush_every=10)

    # Worker A buffers hour 0 (25h ago) without flushing.
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-active",
        timestamp=t_a,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=80,
        session_id="sess-gap-b",
        timestamp=t_gap_a,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=60,
        session_id="sess-idle-both",
        timestamp=t_idle_a,
    )

    # Worker B persists newer turns: continuous for sess-active, >24h gap for sess-gap-b, stale for sess-idle-both.
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-active",
        timestamp=t_b,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=40,
        session_id="sess-gap-b",
        timestamp=t_gap_b,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=30,
        session_id="sess-idle-both",
        timestamp=t_idle_b,
    )
    worker_b.flush()

    live_active = worker_a.session_response("sess-active")
    assert live_active is not None
    assert live_active["requests"] == 2
    assert live_active["tokens_saved"] == 150

    live_gap = worker_a.session_response("sess-gap-b")
    assert live_gap is not None
    assert live_gap["requests"] == 1
    assert live_gap["tokens_saved"] == 40

    assert worker_a.session_response("sess-idle-both") is None

    worker_a.flush()
    reloaded = SavingsTracker(path=str(path))
    reloaded_active = reloaded.session_response("sess-active")
    assert reloaded_active is not None
    assert reloaded_active["requests"] == 2
    assert reloaded_active["tokens_saved"] == 150

    reloaded_gap = reloaded.session_response("sess-gap-b")
    assert reloaded_gap is not None
    assert reloaded_gap["requests"] == 1
    assert reloaded_gap["tokens_saved"] == 40

    assert reloaded.session_response("sess-idle-both") is None


def test_openai_responses_encrypted_reasoning_uses_estimated_basis(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from headroom.proxy.handlers.openai import _responses_has_encrypted_reasoning

    body = {
        "model": "gpt-4o",
        "input": [
            {"type": "reasoning", "encrypted_content": "gAAAAA-opaque-ciphertext"},
            {"role": "user", "content": "hi"},
        ],
        "stream": False,
    }
    assert _responses_has_encrypted_reasoning(body) is True
    assert (
        _responses_has_encrypted_reasoning({"input": [{"role": "user", "content": "hi"}]}) is False
    )

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "resp-enc.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    config.optimize = True

    class _StubTokenizer:
        def count_messages(self, _messages):
            return 1000

        def count_text(self, _text: str) -> int:
            return 600

    fake_response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"id":"resp_enc","output":[],"usage":{"input_tokens":1800,"output_tokens":20}}',
        json=lambda: {
            "id": "resp_enc",
            "output": [],
            "usage": {"input_tokens": 1800, "output_tokens": 20},
        },
    )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        monkeypatch.setattr(
            proxy, "_count_tokens_offloaded", AsyncMock(return_value=(_StubTokenizer(), 1000))
        )
        monkeypatch.setattr(proxy, "_retry_request", AsyncMock(return_value=fake_response))
        monkeypatch.setattr(
            proxy,
            "_compress_openai_responses_payload_in_executor",
            AsyncMock(
                side_effect=lambda b, **_kw: (
                    b,
                    True,
                    400,
                    ["comp"],
                    None,
                    1000,
                    600,
                    1000,
                    {},
                )
            ),
        )
        resp = client.post(
            "/v1/responses",
            json=body,
            headers={
                "authorization": "Bearer sk-test",
                "x-headroom-session-id": "resp-enc-sess",
            },
        )
        assert resp.status_code == 200
        row = proxy.metrics.savings_tracker.session_response("resp-enc-sess")
        assert row is not None
        assert row["savings_percent_basis"] == "estimated"


@pytest.mark.parametrize(
    "reference", [{"type": "item_reference", "id": "msg_123"}, {"id": "msg_123"}]
)
def test_openai_responses_item_reference_uses_estimated_basis(tmp_path, monkeypatch, reference):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    body = {"model": "gpt-4o", "input": [reference], "stream": False}

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "resp-ref.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    config.optimize = True

    class _StubTokenizer:
        def count_messages(self, _messages):
            return 1000

        def count_text(self, _text: str) -> int:
            return 600

    fake_response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"id":"resp_ref","output":[],"usage":{"input_tokens":1800,"output_tokens":20}}',
        json=lambda: {
            "id": "resp_ref",
            "output": [],
            "usage": {"input_tokens": 1800, "output_tokens": 20},
        },
    )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        monkeypatch.setattr(
            proxy, "_count_tokens_offloaded", AsyncMock(return_value=(_StubTokenizer(), 1000))
        )
        monkeypatch.setattr(proxy, "_retry_request", AsyncMock(return_value=fake_response))
        monkeypatch.setattr(
            proxy,
            "_compress_openai_responses_payload_in_executor",
            AsyncMock(
                side_effect=lambda b, **_kw: (
                    b,
                    True,
                    400,
                    ["comp"],
                    None,
                    1000,
                    600,
                    1000,
                    {},
                )
            ),
        )
        resp = client.post(
            "/v1/responses",
            json=body,
            headers={
                "authorization": "Bearer sk-test",
                "x-headroom-session-id": "resp-ref-sess",
            },
        )
        assert resp.status_code == 200
        row = proxy.metrics.savings_tracker.session_response("resp-ref-sess")
        assert row is not None
        assert row["savings_percent_basis"] == "estimated"


def test_session_cleanup_below_flush_threshold_preserves_sibling_history_and_lifetime(tmp_path):
    import json

    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    t_a = now - timedelta(hours=25)
    t_b = now - timedelta(hours=12)
    t_b_recent = now - timedelta(hours=1)

    worker_a = SavingsTracker(path=str(path), save_flush_every=25)
    worker_b = SavingsTracker(path=str(path), save_flush_every=25)

    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-bridged",
        timestamp=t_a,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-stale",
        timestamp=t_a,
    )

    worker_b.record_request(
        model="gpt-4o",
        input_tokens=300,
        local_input_tokens=300,
        tokens_saved=75,
        session_id="sess-bridged",
        timestamp=t_b,
    )
    for _ in range(24):
        worker_b.record_request(
            model="gpt-4o",
            input_tokens=100,
            local_input_tokens=100,
            tokens_saved=10,
            session_id="sess-b",
            timestamp=t_b_recent,
        )

    raw_before = path.read_text(encoding="utf-8")
    mtime_before = path.stat().st_mtime_ns
    before_data = json.loads(raw_before)
    assert before_data["lifetime"]["requests"] == 25
    assert len(before_data["history"]) > 0

    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=25,
        session_id="sess-bridged",
        timestamp=now,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=10,
        session_id="sess-other",
        timestamp=now,
    )

    assert path.read_text(encoding="utf-8") == raw_before
    assert path.stat().st_mtime_ns == mtime_before

    live_bridged = worker_a.session_response("sess-bridged")
    assert live_bridged is not None
    assert live_bridged["requests"] == 3
    assert live_bridged["tokens_saved"] == 200
    assert worker_a.session_response("sess-stale") is None

    worker_a.flush()
    reloaded = SavingsTracker(path=str(path))
    reloaded_bridged = reloaded.session_response("sess-bridged")
    assert reloaded_bridged is not None
    assert reloaded_bridged["requests"] == 3
    assert reloaded_bridged["tokens_saved"] == 200
    assert reloaded.session_response("sess-stale") is None


def test_cross_worker_expired_delta_preserves_undated_saved_session(tmp_path):
    import json

    from headroom.proxy.savings_tracker import SCHEMA_VERSION

    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    t_expired = now - timedelta(hours=25)
    seed = {
        "schema_version": SCHEMA_VERSION,
        "lifetime": {
            "requests": 3,
            "tokens_saved": 300,
            "compression_savings_usd": 0.01,
            "compression_savings_list_usd": 0.01,
            "savings_basis": "list",
            "savings_basis_migrated_at": None,
            "tool_tokens_saved": 0,
            "tool_schema_savings_usd": 0.0,
            "cache_read_tokens": 0,
            "cache_savings_usd": 0.0,
            "total_input_tokens": 700,
            "total_input_cost_usd": 0.02,
            "output_tokens_saved": 0,
            "output_savings_usd": 0.0,
            "output_tokens_saved_high": 0,
            "output_savings_usd_high": 0.0,
            "output_tokens": 0,
            "total_output_cost_usd": 0.0,
        },
        "display_session": {},
        "history": [],
        "projects": {},
        "sessions": {
            "legacy-undated": {
                "requests": 3,
                "tokens_saved": 300,
                "compression_savings_usd": 0.01,
                "total_input_tokens": 700,
                "total_input_cost_usd": 0.02,
                "local_input_tokens": 700,
                "last_activity_at": None,
            }
        },
        "by_model": {},
        "lifetime_metrics": {
            "started_at": now.isoformat().replace("+00:00", "Z"),
            "last_activity_at": None,
            "full_fidelity_started_at": now.isoformat().replace("+00:00", "Z"),
            "requests": {"total": 3},
            "tokens": {"input": 700, "attempted_input": 1000, "saved": 300},
            "prefix_cache": {"cache_read_tokens": 0},
            "cost": {
                "input_usd": 0.02,
                "compression_savings_usd": 0.01,
                "cache_savings_usd": 0.0,
            },
            "models": {"tracked": {}, "other": {}},
        },
    }
    path.write_text(json.dumps(seed), encoding="utf-8")

    worker_a = SavingsTracker(path=str(path), save_flush_every=10)
    worker_b = SavingsTracker(path=str(path), save_flush_every=10)

    worker_a.record_request(
        model="gpt-4o",
        input_tokens=210,
        local_input_tokens=210,
        tokens_saved=90,
        session_id="legacy-undated",
        timestamp=t_expired,
    )

    worker_b.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=20,
        session_id="other-sess",
        timestamp=now,
    )
    worker_b.flush()

    live_undated = worker_a.session_response("legacy-undated")
    assert live_undated is not None
    assert live_undated["requests"] == 3
    assert live_undated["tokens_saved"] == 300
    assert live_undated["total_input_tokens"] == 700
    assert live_undated["last_activity_at"] is None

    worker_a.flush()
    reloaded = SavingsTracker(path=str(path))
    reloaded_undated = reloaded.session_response("legacy-undated")
    assert reloaded_undated is not None
    assert reloaded_undated["requests"] == 3
    assert reloaded_undated["tokens_saved"] == 300
    assert reloaded_undated["total_input_tokens"] == 700
    assert reloaded_undated["last_activity_at"] is None
    other = reloaded.session_response("other-sess")
    assert other is not None
    assert other["requests"] == 1


def test_cross_worker_bridged_delta_survives_subsequent_sibling_saves(tmp_path):
    import json

    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    t_a = now - timedelta(hours=27)
    t_b1 = now - timedelta(hours=15)
    t_cleanup = now - timedelta(hours=2)
    t_b2 = now - timedelta(hours=1)

    worker_a = SavingsTracker(path=str(path), save_flush_every=25)
    worker_b = SavingsTracker(path=str(path), save_flush_every=25)
    worker_c = SavingsTracker(path=str(path), save_flush_every=25)

    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-chain",
        timestamp=t_a,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-legacy-hop",
        timestamp=t_a,
    )
    worker_c.record_request(
        model="gpt-4o",
        input_tokens=160,
        local_input_tokens=160,
        tokens_saved=40,
        session_id="sess-direct",
        timestamp=t_a,
    )

    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-chain",
        timestamp=t_b1,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-legacy-hop",
        timestamp=t_b1,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=80,
        local_input_tokens=80,
        tokens_saved=20,
        session_id="sess-direct",
        timestamp=t_b1,
    )
    worker_b.flush()

    # Worker A runs cleanup on an unrelated session without flushing, recording the -15h bridge.
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=10,
        session_id="sess-other",
        timestamp=t_cleanup,
    )

    # Worker B saves again at -1h (26h after A's initial turn, 14h after B's first turn).
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=300,
        local_input_tokens=300,
        tokens_saved=75,
        session_id="sess-chain",
        timestamp=t_b2,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=300,
        local_input_tokens=300,
        tokens_saved=75,
        session_id="sess-legacy-hop",
        timestamp=t_b2,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=120,
        local_input_tokens=120,
        tokens_saved=30,
        session_id="sess-direct",
        timestamp=t_b2,
    )
    worker_b.flush()

    # Simulate a legacy disk row missing first_activity_at for sess-legacy-hop.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["sessions"]["sess-legacy-hop"].pop("first_activity_at", None)
    path.write_text(json.dumps(raw), encoding="utf-8")

    live_chain = worker_a.session_response("sess-chain")
    assert live_chain is not None
    assert live_chain["requests"] == 3
    assert live_chain["tokens_saved"] == 225
    assert "first_activity_at" not in live_chain
    assert "bridged_activity_at" not in live_chain

    live_direct = worker_c.session_response("sess-direct")
    assert live_direct is not None
    assert live_direct["requests"] == 3
    assert live_direct["tokens_saved"] == 90

    live_legacy = worker_a.session_response("sess-legacy-hop")
    assert live_legacy is not None
    assert live_legacy["requests"] == 3
    assert live_legacy["tokens_saved"] == 225

    worker_a.flush()
    worker_c.flush()
    reloaded = SavingsTracker(path=str(path))
    reloaded_chain = reloaded.session_response("sess-chain")
    assert reloaded_chain is not None
    assert reloaded_chain["requests"] == 3
    assert reloaded_chain["tokens_saved"] == 225

    reloaded_direct = reloaded.session_response("sess-direct")
    assert reloaded_direct is not None
    assert reloaded_direct["requests"] == 3
    assert reloaded_direct["tokens_saved"] == 90

    reloaded_legacy = reloaded.session_response("sess-legacy-hop")
    assert reloaded_legacy is not None
    assert reloaded_legacy["requests"] == 3
    assert reloaded_legacy["tokens_saved"] == 225


def test_cross_worker_bridged_timestamp_cannot_revive_after_real_idle_gap(tmp_path):
    path = tmp_path / "savings.json"
    now = datetime.now(UTC)
    t_a = now - timedelta(hours=38)
    t_b1 = now - timedelta(hours=26)
    t_cleanup = now - timedelta(hours=13)
    t_b2 = now - timedelta(hours=1)

    worker_a = SavingsTracker(path=str(path), save_flush_every=25)
    worker_b = SavingsTracker(path=str(path), save_flush_every=25)

    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-gap",
        timestamp=t_a,
    )
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=400,
        local_input_tokens=400,
        tokens_saved=100,
        session_id="sess-removed",
        timestamp=t_a,
    )

    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-gap",
        timestamp=t_b1,
    )
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="sess-removed",
        timestamp=t_b1,
    )
    worker_b.flush()

    # Worker A validates -26h as bridged_activity_at during cleanup at -13h.
    worker_a.record_request(
        model="gpt-4o",
        input_tokens=100,
        local_input_tokens=100,
        tokens_saved=10,
        session_id="sess-other",
        timestamp=t_cleanup,
    )

    # After a real 25-hour idle gap, Worker B starts a fresh sess-gap and sweeps sess-removed.
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=240,
        local_input_tokens=240,
        tokens_saved=60,
        session_id="sess-gap",
        timestamp=t_b2,
    )
    worker_b.flush()

    live_gap = worker_a.session_response("sess-gap")
    assert live_gap is not None
    assert live_gap["requests"] == 1
    assert live_gap["tokens_saved"] == 60
    assert worker_a.session_response("sess-removed") is None

    worker_a.flush()
    reloaded = SavingsTracker(path=str(path))
    reloaded_gap = reloaded.session_response("sess-gap")
    assert reloaded_gap is not None
    assert reloaded_gap["requests"] == 1
    assert reloaded_gap["tokens_saved"] == 60
    assert reloaded.session_response("sess-removed") is None


def test_startup_interleaving_binds_stat_token_to_loaded_snapshot(tmp_path, monkeypatch):
    from pathlib import Path

    import headroom.proxy.savings_tracker as savings_tracker_module

    # Existing-file race: worker B writes after worker A reads the old fd, before A finishes init.
    path = tmp_path / "existing.json"
    seed_tracker = SavingsTracker(path=str(path))
    seed_tracker.record_request(
        model="gpt-4o", input_tokens=100, tokens_saved=10, session_id="sess-init"
    )

    orig_load = savings_tracker_module.json.load
    fired_existing = False

    def load_with_sibling_race(fp):
        nonlocal fired_existing
        data = orig_load(fp)
        if not fired_existing and Path(getattr(fp, "name", "")) == path:
            fired_existing = True
            worker_b = SavingsTracker(path=str(path))
            worker_b.record_request(
                model="gpt-4o", input_tokens=200, tokens_saved=20, session_id="sess-b"
            )
        return data

    monkeypatch.setattr(savings_tracker_module.json, "load", load_with_sibling_race)
    worker_a = SavingsTracker(path=str(path))
    assert fired_existing
    monkeypatch.setattr(savings_tracker_module.json, "load", orig_load)

    worker_a.record_request(model="gpt-4o", input_tokens=300, tokens_saved=30, session_id="sess-a")
    reloaded = SavingsTracker(path=str(path))
    assert set(reloaded.lifetime_response()["sessions"]) == {"sess-init", "sess-b", "sess-a"}

    # Absent-file race: worker B creates the file after worker A hits FileNotFoundError during init.
    path2 = tmp_path / "absent.json"
    orig_default = SavingsTracker._default_state
    fired_absent = False

    def default_with_sibling_race(self):
        nonlocal fired_absent
        state = orig_default(self)
        if not fired_absent and self._path == path2:
            fired_absent = True
            worker_b = SavingsTracker(path=str(path2))
            worker_b.record_request(
                model="gpt-4o", input_tokens=200, tokens_saved=25, session_id="sess-b"
            )
        return state

    monkeypatch.setattr(SavingsTracker, "_default_state", default_with_sibling_race)
    worker_a2 = SavingsTracker(path=str(path2))
    assert fired_absent
    monkeypatch.setattr(SavingsTracker, "_default_state", orig_default)

    worker_a2.record_request(model="gpt-4o", input_tokens=300, tokens_saved=35, session_id="sess-a")
    reloaded2 = SavingsTracker(path=str(path2))
    assert set(reloaded2.lifetime_response()["sessions"]) == {"sess-a", "sess-b"}


def test_idle_expiry_applies_to_local_stateless_reads_and_unchanged_file_saves(
    tmp_path, monkeypatch
):
    import headroom.proxy.savings_tracker as savings_tracker_module
    from headroom.proxy.savings_tracker import SCHEMA_VERSION

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    path = tmp_path / "savings.json"
    seed = {
        "schema_version": SCHEMA_VERSION,
        "lifetime": {
            "requests": 3,
            "tokens_saved": 300,
            "compression_savings_usd": 0.01,
            "compression_savings_list_usd": 0.01,
            "savings_basis": "list",
            "savings_basis_migrated_at": None,
            "tool_tokens_saved": 0,
            "tool_schema_savings_usd": 0.0,
            "cache_read_tokens": 0,
            "cache_savings_usd": 0.0,
            "total_input_tokens": 700,
            "total_input_cost_usd": 0.02,
            "output_tokens_saved": 0,
            "output_savings_usd": 0.0,
            "output_tokens_saved_high": 0,
            "output_savings_usd_high": 0.0,
            "output_tokens": 0,
            "total_output_cost_usd": 0.0,
        },
        "display_session": {},
        "history": [],
        "projects": {},
        "sessions": {
            "legacy-undated": {
                "requests": 3,
                "tokens_saved": 300,
                "compression_savings_usd": 0.01,
                "total_input_tokens": 700,
                "total_input_cost_usd": 0.02,
                "local_input_tokens": 700,
                "last_activity_at": None,
            }
        },
        "by_model": {},
        "lifetime_metrics": {
            "started_at": t0.isoformat().replace("+00:00", "Z"),
            "last_activity_at": None,
            "full_fidelity_started_at": t0.isoformat().replace("+00:00", "Z"),
            "requests": {"total": 3},
            "tokens": {"input": 700, "attempted_input": 1000, "saved": 300},
            "prefix_cache": {"cache_read_tokens": 0},
            "cost": {
                "input_usd": 0.02,
                "compression_savings_usd": 0.01,
                "cache_savings_usd": 0.0,
            },
            "models": {"tracked": {}, "other": {}},
        },
    }
    path.write_text(json.dumps(seed), encoding="utf-8")

    persisted_tracker = SavingsTracker(path=str(path))
    stateless_tracker = SavingsTracker(path=str(path), stateless=True)

    for tracker in (persisted_tracker, stateless_tracker):
        tracker.record_request(
            model="gpt-4o",
            input_tokens=400,
            tokens_saved=100,
            session_id="sess-expired",
            timestamp=t0,
        )

    clock[0] = t0 + timedelta(hours=20)
    for tracker in (persisted_tracker, stateless_tracker):
        tracker.record_request(
            model="gpt-4o",
            input_tokens=200,
            tokens_saved=50,
            session_id="sess-active",
            timestamp=clock[0],
        )
        assert set(tracker.lifetime_response()["sessions"]) == {
            "legacy-undated",
            "sess-expired",
            "sess-active",
        }

    clock[0] = t0 + timedelta(hours=25)
    for tracker in (persisted_tracker, stateless_tracker):
        assert tracker.session_response("sess-expired") is None
        sessions = tracker.lifetime_response()["sessions"]
        assert "sess-expired" not in sessions
        assert sessions["sess-active"]["tokens_saved"] == 50
        assert sessions["legacy-undated"]["requests"] == 3
        assert sessions["legacy-undated"]["last_activity_at"] is None

    # Record an untagged request on the persisted tracker with the file unchanged on disk.
    persisted_tracker.record_request(
        model="gpt-4o", input_tokens=100, tokens_saved=25, timestamp=clock[0]
    )
    persisted_raw = json.loads(path.read_text(encoding="utf-8"))
    assert "sess-expired" not in persisted_raw["sessions"]
    assert persisted_raw["sessions"]["sess-active"]["tokens_saved"] == 50
    assert persisted_raw["sessions"]["legacy-undated"]["requests"] == 3
    assert persisted_raw["sessions"]["legacy-undated"]["last_activity_at"] is None
    assert persisted_raw["lifetime"]["requests"] == 6
    assert len(persisted_raw["history"]) > 0

    reloaded = SavingsTracker(path=str(path))
    reloaded_sessions = reloaded.lifetime_response()["sessions"]
    assert "sess-expired" not in reloaded_sessions
    assert reloaded_sessions["sess-active"]["tokens_saved"] == 50
    assert reloaded_sessions["legacy-undated"]["requests"] == 3
    assert reloaded_sessions["legacy-undated"]["last_activity_at"] is None


def test_untagged_save_prune_preserves_sibling_buffered_continuation(tmp_path, monkeypatch):
    import headroom.proxy.savings_tracker as savings_tracker_module

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    # Sub-case 1: pre-existing worker C and post-flush worker B both buffer continuations.
    path = tmp_path / "active.json"
    worker_a = SavingsTracker(path=str(path), save_flush_every=25)
    worker_c = SavingsTracker(path=str(path), save_flush_every=25)
    for _ in range(25):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-active",
            timestamp=t0,
        )
    worker_b = SavingsTracker(path=str(path), save_flush_every=25)

    clock[0] = t0 + timedelta(hours=19)
    worker_c.record_request(
        model="gpt-4o",
        input_tokens=60,
        local_input_tokens=60,
        tokens_saved=15,
        session_id="sess-active",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=20)
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=80,
        local_input_tokens=80,
        tokens_saved=20,
        session_id="sess-active",
        timestamp=clock[0],
    )

    clock[0] = t0 + timedelta(hours=25)
    for _ in range(25):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=10,
            tokens_saved=2,
            timestamp=clock[0],
        )
    assert "sess-active" not in json.loads(path.read_text(encoding="utf-8"))["sessions"]

    clock[0] = t0 + timedelta(hours=26)
    live_b = worker_b.session_response("sess-active")
    assert live_b is not None
    assert live_b["requests"] == 26
    assert live_b["tokens_saved"] == 270
    assert "base_snapshot" not in live_b

    worker_b.flush()
    reloaded_b = SavingsTracker(path=str(path)).session_response("sess-active")
    assert reloaded_b is not None
    assert reloaded_b["requests"] == 26
    assert reloaded_b["tokens_saved"] == 270

    worker_c.flush()
    reloaded_c = SavingsTracker(path=str(path)).session_response("sess-active")
    assert reloaded_c is not None
    assert reloaded_c["requests"] == 27
    assert reloaded_c["tokens_saved"] == 285
    assert all(
        "base_snapshot" not in row
        for row in json.loads(path.read_text(encoding="utf-8"))["sessions"].values()
    )

    # Sub-case 2: pruned-then-recreated row preserves base_snapshot bridged by worker B.
    clock[0] = t0
    path2 = tmp_path / "recreated.json"
    a2 = SavingsTracker(path=str(path2), save_flush_every=25)
    for _ in range(25):
        a2.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-recreated",
            timestamp=t0,
        )
    b2 = SavingsTracker(path=str(path2), save_flush_every=25)
    clock[0] = t0 + timedelta(hours=20)
    b2.record_request(
        model="gpt-4o",
        input_tokens=80,
        local_input_tokens=80,
        tokens_saved=20,
        session_id="sess-recreated",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=25)
    for _ in range(25):
        a2.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    assert "sess-recreated" not in json.loads(path2.read_text(encoding="utf-8"))["sessions"]

    clock[0] = t0 + timedelta(hours=25, minutes=30)
    d2 = SavingsTracker(path=str(path2), save_flush_every=1)
    d2.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=5,
        session_id="sess-recreated",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=25, minutes=45)
    b2.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-recreated",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=26)
    b2.flush()
    reloaded2 = SavingsTracker(path=str(path2)).session_response("sess-recreated")
    assert reloaded2 is not None
    assert reloaded2["requests"] == 28
    assert reloaded2["tokens_saved"] == 285

    # Sub-case 3: an expired continuation never revives base_snapshot.
    clock[0] = t0
    path3 = tmp_path / "idle.json"
    a3 = SavingsTracker(path=str(path3), save_flush_every=25)
    for _ in range(25):
        a3.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-truly-idle",
            timestamp=t0,
        )
    b3 = SavingsTracker(path=str(path3), save_flush_every=25)
    clock[0] = t0 + timedelta(hours=20)
    b3.record_request(
        model="gpt-4o",
        input_tokens=80,
        local_input_tokens=80,
        tokens_saved=20,
        session_id="sess-truly-idle",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=25)
    for _ in range(25):
        a3.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])

    clock[0] = t0 + timedelta(hours=46)
    assert b3.session_response("sess-truly-idle") is None
    b3.flush()
    assert SavingsTracker(path=str(path3)).session_response("sess-truly-idle") is None


def test_bounded_merge_base_survives_fresh_writer_and_excludes_true_idle_gaps(
    tmp_path, monkeypatch
):
    import headroom.proxy.savings_tracker as savings_tracker_module
    from headroom.proxy.savings_tracker import SCHEMA_VERSION

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    # Case 1: exact newly-started writer C interleaving from review.
    path1 = tmp_path / "fresh_writer.json"
    worker_a = SavingsTracker(path=str(path1), save_flush_every=25)
    for _ in range(25):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-fresh-writer",
            timestamp=t0,
        )
    worker_b = SavingsTracker(path=str(path1), save_flush_every=25)
    clock[0] = t0 + timedelta(hours=20)
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-fresh-writer",
        timestamp=clock[0],
    )

    clock[0] = t0 + timedelta(hours=25)
    worker_c = SavingsTracker(path=str(path1), save_flush_every=1)
    assert worker_c.session_response("sess-fresh-writer") is None
    assert "sess-fresh-writer" not in worker_c.lifetime_response()["sessions"]

    worker_c.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    assert worker_c.session_response("sess-fresh-writer") is None
    persisted1 = json.loads(path1.read_text(encoding="utf-8"))
    assert "sess-fresh-writer" not in persisted1["sessions"]
    assert "sess-fresh-writer" in persisted1["session_merge_base"]

    worker_b.flush()
    reloaded1 = SavingsTracker(path=str(path1)).session_response("sess-fresh-writer")
    assert reloaded1 is not None
    assert reloaded1["requests"] == 26
    assert reloaded1["tokens_saved"] == 260
    persisted1_after = json.loads(path1.read_text(encoding="utf-8"))
    assert "sess-fresh-writer" not in persisted1_after.get("session_merge_base", {})

    # Case 2: deferred flush on A after B buffered with no disk row yet.
    clock[0] = t0
    path2 = tmp_path / "deferred.json"
    a2 = SavingsTracker(path=str(path2), save_flush_every=25)
    b2 = SavingsTracker(path=str(path2), save_flush_every=25)
    for _ in range(10):
        a2.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-deferred",
            timestamp=t0,
        )
    clock[0] = t0 + timedelta(hours=20)
    b2.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-deferred",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=21)
    for _ in range(15):
        a2.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])

    clock[0] = t0 + timedelta(hours=25)
    c2 = SavingsTracker(path=str(path2), save_flush_every=1)
    c2.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    assert c2.session_response("sess-deferred") is None
    persisted2 = json.loads(path2.read_text(encoding="utf-8"))
    assert "sess-deferred" not in persisted2["sessions"]
    assert "sess-deferred" in persisted2["session_merge_base"]

    clock[0] = t0 + timedelta(hours=26)
    b2.flush()
    reloaded2 = SavingsTracker(path=str(path2)).session_response("sess-deferred")
    assert reloaded2 is not None
    assert reloaded2["requests"] == 11
    assert reloaded2["tokens_saved"] == 110

    # Case 3: true idle gap (> 24h) does not merge, and merge base expires after 48h.
    clock[0] = t0
    path3 = tmp_path / "true_gap.json"
    a3 = SavingsTracker(path=str(path3), save_flush_every=25)
    for _ in range(25):
        a3.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-true-gap",
            timestamp=t0,
        )
    clock[0] = t0 + timedelta(hours=25)
    c3 = SavingsTracker(path=str(path3), save_flush_every=1)
    c3.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    assert c3.session_response("sess-true-gap") is None
    persisted3 = json.loads(path3.read_text(encoding="utf-8"))
    assert "sess-true-gap" not in persisted3["sessions"]
    assert "sess-true-gap" in persisted3["session_merge_base"]

    b3 = SavingsTracker(path=str(path3), save_flush_every=25)
    b3.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-true-gap",
        timestamp=clock[0],
    )
    b3.flush()
    reloaded3 = SavingsTracker(path=str(path3)).session_response("sess-true-gap")
    assert reloaded3 is not None
    assert reloaded3["requests"] == 1
    assert reloaded3["tokens_saved"] == 10

    clock[0] = t0 + timedelta(hours=49)
    c3.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    persisted3_after = json.loads(path3.read_text(encoding="utf-8"))
    assert "session_merge_base" not in persisted3_after

    # Case 4: session_merge_base is capped at DEFAULT_MAX_SESSIONS.
    cap_now = t0 + timedelta(hours=25)
    clock[0] = cap_now
    cap_path = tmp_path / "merge_base_cap.json"
    expired_rows = {
        f"exp-{i:04d}": {
            "requests": 1,
            "tokens_saved": 5,
            "first_activity_at": (t0 + timedelta(seconds=i)).isoformat().replace("+00:00", "Z"),
            "last_activity_at": (t0 + timedelta(seconds=i)).isoformat().replace("+00:00", "Z"),
        }
        for i in range(DEFAULT_MAX_SESSIONS + 5)
    }
    cap_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "lifetime": {},
                "display_session": None,
                "history": [],
                "sessions": expired_rows,
            }
        ),
        encoding="utf-8",
    )
    cap_tracker = SavingsTracker(path=str(cap_path), save_flush_every=1)
    assert cap_tracker.lifetime_response()["sessions"] == {}
    cap_tracker.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=cap_now)
    cap_persisted = json.loads(cap_path.read_text(encoding="utf-8"))
    assert cap_persisted["sessions"] == {}
    assert len(cap_persisted["session_merge_base"]) == DEFAULT_MAX_SESSIONS
    assert "exp-0000" not in cap_persisted["session_merge_base"]
    assert f"exp-{DEFAULT_MAX_SESSIONS + 4:04d}" in cap_persisted["session_merge_base"]


def test_merge_base_edge_cases_across_stale_workers_and_recreated_epochs(tmp_path, monkeypatch):
    import headroom.proxy.savings_tracker as savings_tracker_module
    from headroom.proxy.savings_tracker import _merge_session_deltas

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    # Finding 1: stale local worker expiry never overrides authoritative disk totals.
    path1 = tmp_path / "stale_worker.json"
    worker_a = SavingsTracker(path=str(path1), save_flush_every=25)
    for _ in range(25):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-three",
            timestamp=t0,
        )
    worker_b = SavingsTracker(path=str(path1), save_flush_every=25)
    worker_c = SavingsTracker(path=str(path1), save_flush_every=25)

    clock[0] = t0 + timedelta(hours=1)
    for _ in range(25):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-three",
            timestamp=clock[0],
        )
    clock[0] = t0 + timedelta(hours=2)
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-three",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=20)
    worker_c.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-three",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=27)
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=2,
        session_id="sess-other",
        timestamp=clock[0],
    )
    worker_b.flush()
    persisted1 = json.loads(path1.read_text(encoding="utf-8"))
    assert persisted1["session_merge_base"]["sess-three"]["requests"] == 51
    assert persisted1["session_merge_base"]["sess-three"]["tokens_saved"] == 510

    worker_c.flush()
    reloaded1 = SavingsTracker(path=str(path1)).session_response("sess-three")
    assert reloaded1 is not None
    assert reloaded1["requests"] == 52
    assert reloaded1["tokens_saved"] == 520

    # Finding 2: unrelated save from an older worker keeps expired epoch alongside active epoch.
    clock[0] = t0
    path2 = tmp_path / "dual_epoch.json"
    a2 = SavingsTracker(path=str(path2), save_flush_every=26)
    b2 = SavingsTracker(path=str(path2), save_flush_every=25)
    for _ in range(25):
        a2.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-dual",
            timestamp=t0,
        )
    clock[0] = t0 + timedelta(hours=20)
    b2.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-dual",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=21)
    a2.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    d2 = SavingsTracker(path=str(path2), save_flush_every=1)

    clock[0] = t0 + timedelta(hours=25)
    a2.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-dual",
        timestamp=clock[0],
    )
    a2.flush()

    clock[0] = t0 + timedelta(hours=26)
    d2.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    persisted2 = json.loads(path2.read_text(encoding="utf-8"))
    assert persisted2["sessions"]["sess-dual"]["requests"] == 1
    assert persisted2["session_merge_base"]["sess-dual"]["requests"] == 25

    b2.flush()
    reloaded2 = SavingsTracker(path=str(path2)).session_response("sess-dual")
    assert reloaded2 is not None
    assert reloaded2["requests"] == 27
    assert reloaded2["tokens_saved"] == 270

    # Finding 3: continuation recording a 2nd request after recreation cannot mask expired base.
    clock[0] = t0
    path3 = tmp_path / "masked_epoch.json"
    a3 = SavingsTracker(path=str(path3), save_flush_every=26)
    b3 = SavingsTracker(path=str(path3), save_flush_every=25)
    for _ in range(25):
        a3.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-masked",
            timestamp=t0,
        )
    clock[0] = t0 + timedelta(hours=20)
    b3.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-masked",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=21)
    a3.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])

    clock[0] = t0 + timedelta(hours=25)
    a3.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-masked",
        timestamp=clock[0],
    )
    a3.flush()

    clock[0] = t0 + timedelta(hours=26)
    b3.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-masked",
        timestamp=clock[0],
    )
    b3.flush()
    reloaded3 = SavingsTracker(path=str(path3)).session_response("sess-masked")
    assert reloaded3 is not None
    assert reloaded3["requests"] == 28
    assert reloaded3["tokens_saved"] == 280

    # Direct _merge_session_deltas check when base_snapshot explicitly equals recreated active row.
    t0_iso = t0.isoformat().replace("+00:00", "Z")
    t20_iso = (t0 + timedelta(hours=20)).isoformat().replace("+00:00", "Z")
    t25_iso = (t0 + timedelta(hours=25)).isoformat().replace("+00:00", "Z")
    t26_iso = (t0 + timedelta(hours=26)).isoformat().replace("+00:00", "Z")
    active_row = {
        "requests": 1,
        "tokens_saved": 10,
        "compression_savings_usd": 0.0,
        "total_input_tokens": 40,
        "total_input_cost_usd": 0.0,
        "local_input_tokens": 40,
        "first_activity_at": t25_iso,
        "last_activity_at": t25_iso,
    }
    expired_row = {
        "requests": 25,
        "tokens_saved": 250,
        "compression_savings_usd": 0.0,
        "total_input_tokens": 1000,
        "total_input_cost_usd": 0.0,
        "local_input_tokens": 1000,
        "first_activity_at": t0_iso,
        "last_activity_at": t0_iso,
    }
    direct_merged = _merge_session_deltas(
        {"sess-masked": active_row},
        {
            "sess-masked": {
                "requests": 2,
                "tokens_saved": 20,
                "compression_savings_usd": 0.0,
                "total_input_tokens": 80,
                "total_input_cost_usd": 0.0,
                "local_input_tokens": 80,
                "first_activity_at": t20_iso,
                "last_activity_at": t26_iso,
                "base_snapshot": dict(active_row),
            }
        },
        reference_time=t0 + timedelta(hours=26),
        base_merge_base={"sess-masked": expired_row},
    )
    assert direct_merged["sess-masked"]["requests"] == 28
    assert direct_merged["sess-masked"]["tokens_saved"] == 280


def test_expired_pending_increment_survives_unrelated_writer_and_flush_orders(
    tmp_path, monkeypatch
):
    import headroom.proxy.savings_tracker as savings_tracker_module

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    # Sub-case A: unrelated writer saves before B's local sweep and flush.
    path_a = tmp_path / "unrelated_before_sweep.json"
    a = SavingsTracker(path=str(path_a), save_flush_every=25)
    for _ in range(25):
        a.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-a",
            timestamp=t0,
        )
    b = SavingsTracker(path=str(path_a), save_flush_every=25)
    c = SavingsTracker(path=str(path_a), save_flush_every=25)
    d = SavingsTracker(path=str(path_a), save_flush_every=1)
    clock[0] = t0 + timedelta(hours=1)
    d.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    clock[0] = t0 + timedelta(hours=2)
    b.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-a",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=20)
    c.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-a",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=27)
    b.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=2,
        session_id="sess-other",
        timestamp=clock[0],
    )
    b.flush()
    persisted_a = json.loads(path_a.read_text(encoding="utf-8"))
    assert persisted_a["session_merge_base"]["sess-a"]["requests"] == 26
    assert persisted_a["session_merge_base"]["sess-a"]["tokens_saved"] == 260
    c.flush()
    reloaded_a = SavingsTracker(path=str(path_a)).session_response("sess-a")
    assert reloaded_a is not None
    assert reloaded_a["requests"] == 27
    assert reloaded_a["tokens_saved"] == 270

    # Sub-case B: unrelated writer saves after B's local sweep, before B flushes.
    clock[0] = t0
    path_b = tmp_path / "unrelated_after_sweep.json"
    a_b = SavingsTracker(path=str(path_b), save_flush_every=25)
    for _ in range(25):
        a_b.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-b",
            timestamp=t0,
        )
    b_b = SavingsTracker(path=str(path_b), save_flush_every=25)
    c_b = SavingsTracker(path=str(path_b), save_flush_every=25)
    d_b = SavingsTracker(path=str(path_b), save_flush_every=1)
    clock[0] = t0 + timedelta(hours=2)
    b_b.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-b",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=20)
    c_b.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-b",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=27)
    b_b.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=2,
        session_id="sess-other",
        timestamp=clock[0],
    )
    d_b.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    b_b.flush()
    persisted_b = json.loads(path_b.read_text(encoding="utf-8"))
    assert persisted_b["session_merge_base"]["sess-b"]["requests"] == 26
    assert persisted_b["session_merge_base"]["sess-b"]["tokens_saved"] == 260
    c_b.flush()
    reloaded_b = SavingsTracker(path=str(path_b)).session_response("sess-b")
    assert reloaded_b is not None
    assert reloaded_b["requests"] == 27
    assert reloaded_b["tokens_saved"] == 270

    # Sub-case C: untagged save on B with expired delta still in _pending_session_deltas.
    clock[0] = t0
    path_c = tmp_path / "untagged_save_on_b.json"
    a_c = SavingsTracker(path=str(path_c), save_flush_every=25)
    for _ in range(25):
        a_c.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-c",
            timestamp=t0,
        )
    b_c = SavingsTracker(path=str(path_c), save_flush_every=25)
    c_c = SavingsTracker(path=str(path_c), save_flush_every=25)
    d_c = SavingsTracker(path=str(path_c), save_flush_every=1)
    clock[0] = t0 + timedelta(hours=2)
    b_c.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-c",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=20)
    c_c.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-c",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=25)
    d_c.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    clock[0] = t0 + timedelta(hours=27)
    b_c.record_request(model="gpt-4o", input_tokens=10, tokens_saved=2, timestamp=clock[0])
    b_c.flush()
    persisted_c = json.loads(path_c.read_text(encoding="utf-8"))
    assert persisted_c["session_merge_base"]["sess-c"]["requests"] == 26
    assert persisted_c["session_merge_base"]["sess-c"]["tokens_saved"] == 260
    c_c.flush()
    reloaded_c = SavingsTracker(path=str(path_c)).session_response("sess-c")
    assert reloaded_c is not None
    assert reloaded_c["requests"] == 27
    assert reloaded_c["tokens_saved"] == 270

    # Sub-case D: reversed flush order (C flushes before B) preserves all 52 requests.
    clock[0] = t0
    path_d = tmp_path / "reversed_flush_order.json"
    a_d = SavingsTracker(path=str(path_d), save_flush_every=25)
    for _ in range(25):
        a_d.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-rev",
            timestamp=t0,
        )
    b_d = SavingsTracker(path=str(path_d), save_flush_every=25)
    c_d = SavingsTracker(path=str(path_d), save_flush_every=25)
    clock[0] = t0 + timedelta(hours=1)
    for _ in range(25):
        a_d.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id="sess-rev",
            timestamp=clock[0],
        )
    clock[0] = t0 + timedelta(hours=2)
    b_d.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-rev",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=20)
    c_d.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id="sess-rev",
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=27)
    b_d.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=2,
        session_id="sess-other",
        timestamp=clock[0],
    )
    c_d.flush()
    live_b_d = b_d.session_response("sess-rev")
    assert live_b_d is not None
    assert live_b_d["requests"] == 52
    assert live_b_d["tokens_saved"] == 520
    b_d.flush()
    reloaded_d = SavingsTracker(path=str(path_d)).session_response("sess-rev")
    assert reloaded_d is not None
    assert reloaded_d["requests"] == 52
    assert reloaded_d["tokens_saved"] == 520


def test_archived_expired_delta_reconnecting_active_row_folds_merge_base(tmp_path, monkeypatch):
    import headroom.proxy.savings_tracker as savings_tracker_module

    t0 = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    clock = [t0]
    monkeypatch.setattr(savings_tracker_module, "_utc_now", lambda: clock[0])

    path = tmp_path / "reconnect_merge_base.json"
    sid = "sess-bridge"
    worker_a = SavingsTracker(path=str(path), save_flush_every=25)
    for _ in range(25):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=40,
            local_input_tokens=40,
            tokens_saved=10,
            session_id=sid,
            timestamp=t0,
        )

    worker_b = SavingsTracker(path=str(path), save_flush_every=25)
    worker_c = SavingsTracker(path=str(path), save_flush_every=25)
    worker_d = SavingsTracker(path=str(path), save_flush_every=25)

    clock[0] = t0 + timedelta(hours=20)
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id=sid,
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=21)
    worker_d.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id=sid,
        timestamp=clock[0],
    )
    clock[0] = t0 + timedelta(hours=40)
    worker_c.record_request(
        model="gpt-4o",
        input_tokens=40,
        local_input_tokens=40,
        tokens_saved=10,
        session_id=sid,
        timestamp=clock[0],
    )

    clock[0] = t0 + timedelta(hours=46)
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=2,
        session_id="sess-other",
        timestamp=clock[0],
    )
    worker_d.record_request(
        model="gpt-4o",
        input_tokens=10,
        tokens_saved=2,
        session_id="sess-other",
        timestamp=clock[0],
    )
    assert sid in worker_b._pending_expired_deltas
    assert sid in worker_d._pending_expired_deltas

    worker_c.flush()
    persisted_after_c = json.loads(path.read_text(encoding="utf-8"))
    assert persisted_after_c["sessions"][sid]["requests"] == 1
    assert persisted_after_c["session_merge_base"][sid]["requests"] == 25

    live_b = worker_b.session_response(sid)
    assert live_b is not None
    assert live_b["requests"] == 27
    assert live_b["tokens_saved"] == 270

    worker_b.flush()
    persisted_after_b = json.loads(path.read_text(encoding="utf-8"))
    assert persisted_after_b["sessions"][sid]["requests"] == 27
    assert persisted_after_b["sessions"][sid]["tokens_saved"] == 270
    assert sid not in persisted_after_b.get("session_merge_base", {})

    reloaded_b = SavingsTracker(path=str(path)).session_response(sid)
    assert reloaded_b is not None
    assert reloaded_b["requests"] == 27
    assert reloaded_b["tokens_saved"] == 270

    # A second sibling flushing its bridged delta afterwards must not double-count the folded base.
    worker_d.flush()
    persisted_after_d = json.loads(path.read_text(encoding="utf-8"))
    assert persisted_after_d["sessions"][sid]["requests"] == 28
    assert persisted_after_d["sessions"][sid]["tokens_saved"] == 280
    assert sid not in persisted_after_d.get("session_merge_base", {})

    reloaded_d = SavingsTracker(path=str(path)).session_response(sid)
    assert reloaded_d is not None
    assert reloaded_d["requests"] == 28
    assert reloaded_d["tokens_saved"] == 280


def test_sanitize_session_id_is_idempotent_and_preserves_percent_escapes():
    for value in ("run%252F1", "run%2F1", "run/1", "workspace/run%201"):
        once = sanitize_session_id(value)
        assert once == value
        assert sanitize_session_id(once) == value

    assert classify_session({HEADROOM_SESSION_HEADER: "run%252F1"}) == "run%252F1"
    set_current_session(None)
    set_current_session(classify_session({HEADROOM_SESSION_HEADER: "run%252F1"}))
    assert get_current_session() == "run%252F1"
    set_current_session(None)

    tags: dict[str, object] = {}
    bind_session_tag(tags, {HEADROOM_SESSION_HEADER: "run%252F1"})
    assert tags == {SESSION_TAG: "run%252F1"}
    assert session_from_tags(tags) == "run%252F1"

    observed: list[str | None] = []

    async def _inner(scope, receive, send):
        observed.append(get_current_session())

    middleware = WebSocketProjectPrefixMiddleware(_inner)
    scope = {
        "type": "websocket",
        "path": "/v1/responses",
        "headers": [(b"x-headroom-session-id", b"run%252F1")],
    }
    asyncio.run(middleware(scope, None, None))
    assert observed == ["run%252F1"]
    set_current_session(None)

    assert sanitize_session_id("\x00  run%252F1\n\t ") == "run%252F1"
    truncated = sanitize_session_id("a" * 127 + "   b")
    assert truncated == "a" * 127
    assert sanitize_session_id(truncated) == "a" * 127
    assert sanitize_session_id("  \x00\n\t  ") is None
    assert sanitize_session_id(None) is None
    assert sanitize_session_id(123) is None


def test_percent_escaped_and_slash_session_ids_stay_distinct_across_http_reload_and_ledger(
    tmp_path, monkeypatch
):
    import httpx

    savings_path = tmp_path / "savings.json"
    events_path = tmp_path / "events.jsonl"
    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(savings_path))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(events_path))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=True)

    counts = iter([120, 340])

    def _upstream(_request: httpx.Request) -> httpx.Response:
        prompt_tokens = next(counts)
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{prompt_tokens}",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 5,
                    "total_tokens": prompt_tokens + 5,
                },
            },
        )

    def _assert_http_lookups(client: TestClient) -> None:
        resp = client.get("/stats/sessions?session_id=run%25252F1")
        assert resp.status_code == 200, resp.text
        assert resp.json()["requests"] == 1
        assert resp.json()["total_input_tokens"] == 120

        for url in (
            "/stats/sessions?session_id=run%2F1",
            "/stats/sessions?session_id=run/1",
            "/stats/sessions/run/1",
            "/stats/sessions/run%2F1",
        ):
            resp = client.get(url)
            assert resp.status_code == 200, (url, resp.text)
            assert resp.json()["requests"] == 1
            assert resp.json()["total_input_tokens"] == 340

        assert client.get("/stats/sessions?session_id=run%252F1").status_code == 404

        # Starlette's TestClient calls unquote(request.url.path), double-decoding percent escapes in scope["path"]; verify the path route with ASGITransport, which decodes raw_path once like uvicorn.
        async def _check_asgi_paths() -> None:
            transport = httpx.ASGITransport(app=client.app, client=("127.0.0.1", 12345))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
                esc = await ac.get("/stats/sessions/run%25252F1")
                assert esc.status_code == 200, esc.text
                assert esc.json()["requests"] == 1
                assert esc.json()["total_input_tokens"] == 120

                for url in ("/stats/sessions/run/1", "/stats/sessions/run%2F1"):
                    slash = await ac.get(url)
                    assert slash.status_code == 200, (url, slash.text)
                    assert slash.json()["requests"] == 1
                    assert slash.json()["total_input_tokens"] == 340

                miss = await ac.get("/stats/sessions/run%252F1")
                assert miss.status_code == 404, miss.text

        asyncio.run(_check_asgi_paths())

    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as client:
        proxy = client.app.state.proxy
        proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_upstream))
        for raw_session_id in ("run%252F1", "run/1"):
            resp = client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": "Bearer sk-test",
                    HEADROOM_SESSION_HEADER: raw_session_id,
                },
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200, resp.text

        _assert_http_lookups(client)
        proxy.metrics.savings_tracker.flush()

    persisted = json.loads(savings_path.read_text(encoding="utf-8"))
    assert set(persisted["sessions"].keys()) == {"run%252F1", "run/1"}
    assert persisted["sessions"]["run%252F1"]["total_input_tokens"] == 120
    assert persisted["sessions"]["run/1"]["total_input_tokens"] == 340

    reloaded = SavingsTracker(path=str(savings_path))
    esc_row = reloaded.session_response("run%252F1")
    slash_row = reloaded.session_response("run/1")
    assert esc_row is not None and esc_row["total_input_tokens"] == 120
    assert slash_row is not None and slash_row["total_input_tokens"] == 340
    assert reloaded.session_response("run%2F1") is None

    with TestClient(
        create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    ) as reloaded_client:
        _assert_http_lookups(reloaded_client)

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert [event.get("session") for event in events] == ["run%252F1", "run/1"]
    assert [event.get("new_input") for event in events] == [120, 340]

    direct_ledger = tmp_path / "direct_events.jsonl"
    assert L.record_savings_event(
        tokens_before=500,
        tokens_after=200,
        session="run%252F1",
        path=direct_ledger,
    )
    assert L.record_savings_event(
        tokens_before=700,
        tokens_after=300,
        session="run/1",
        path=direct_ledger,
    )
    direct_events = [
        json.loads(line) for line in direct_ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert [event.get("session") for event in direct_events] == ["run%252F1", "run/1"]


def test_classify_session_normalizes_mixed_case_headers_before_native_precedence():
    from starlette.datastructures import Headers

    assert (
        classify_session(
            {
                "X-Claude-Code-Session-Id": "native",
                "x-headroom-session-id": "fallback",
            }
        )
        == "native"
    )
    assert (
        classify_session(
            {
                "x-headroom-session-id": "fallback",
                "X-CLAUDE-CODE-SESSION-ID": "native",
            }
        )
        == "native"
    )
    assert classify_session({"X-Headroom-Session-Id": "fallback"}) == "fallback"
    assert (
        classify_session(
            {
                "X-Claude-Code-Session-Id": "   ",
                "x-headroom-session-id": "fallback",
            }
        )
        == "fallback"
    )
    assert (
        classify_session(
            {
                "X-Claude-Code-Session-Id": "   ",
                "x-claude-code-session-id": "native",
                "x-headroom-session-id": "fallback",
            }
        )
        == "native"
    )
    assert (
        classify_session(
            Headers(
                raw=[
                    (b"X-Claude-Code-Session-Id", b"native"),
                    (b"x-headroom-session-id", b"fallback"),
                ]
            )
        )
        == "native"
    )

    class _GetOnly:
        def __init__(self, data: dict[str, str]) -> None:
            self._data = data

        def get(self, key: str) -> str | None:
            return self._data.get(key)

    assert (
        classify_session(
            _GetOnly(
                {
                    CLAUDE_CODE_SESSION_HEADER: "native",
                    HEADROOM_SESSION_HEADER: "fallback",
                }
            )
        )
        == "native"
    )
    assert (
        classify_session(
            _GetOnly(
                {
                    CLAUDE_CODE_SESSION_HEADER: "   ",
                    HEADROOM_SESSION_HEADER: "fallback",
                }
            )
        )
        == "fallback"
    )

    observed: list[str | None] = []

    async def _inner(scope, receive, send):
        observed.append(get_current_session())

    middleware = WebSocketProjectPrefixMiddleware(_inner)
    scope = {
        "type": "websocket",
        "path": "/v1/responses",
        "headers": [
            (b"X-Claude-Code-Session-Id", b"native"),
            (b"x-headroom-session-id", b"fallback"),
        ],
    }
    try:
        asyncio.run(middleware(scope, None, None))
        assert observed == ["native"]
    finally:
        set_current_session(None)


def test_pending_session_deltas_bounded_during_deferred_and_failed_saves_and_retry_recovery(
    tmp_path, monkeypatch
):
    t0 = datetime.now(UTC) - timedelta(hours=1)
    expected_deferred = {f"d-{i:03d}" for i in range(DEFAULT_MAX_SESSIONS, 512)}

    # Case 1: deferred flushes stay bounded at DEFAULT_MAX_SESSIONS.
    deferred_path = tmp_path / "deferred.json"
    deferred = SavingsTracker(path=str(deferred_path), save_flush_every=1000)
    for i in range(512):
        deferred.record_request(
            model="gpt-4o",
            input_tokens=100 + i,
            local_input_tokens=100 + i,
            tokens_saved=10,
            session_id=f"d-{i:03d}",
            timestamp=t0 + timedelta(seconds=i),
        )
    assert not deferred_path.exists()
    assert len(deferred._state["sessions"]) == DEFAULT_MAX_SESSIONS
    assert len(deferred._pending_session_deltas) == DEFAULT_MAX_SESSIONS
    assert set(deferred._state["sessions"]) == expected_deferred
    assert set(deferred._pending_session_deltas) == expected_deferred

    deferred.flush()
    assert len(deferred._pending_session_deltas) == 0
    reloaded_deferred = SavingsTracker(path=str(deferred_path))
    assert set(reloaded_deferred._state["sessions"]) == expected_deferred

    # Selective failure wrapper for Path.replace.
    orig_replace = Path.replace
    fail_writes = [False]
    fail_targets: set[Path] = set()

    def _maybe_fail_replace(self: Path, target: Path) -> Path:
        if fail_writes[0] and Path(target) in fail_targets:
            raise OSError("simulated disk full")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _maybe_fail_replace)

    # Case 2: persistent save failures stay bounded and recover via automatic retry.
    path_failed = tmp_path / "failed.json"
    fail_targets.add(path_failed)
    fail_writes[0] = True
    expected_failed = {f"f-{i:03d}" for i in range(DEFAULT_MAX_SESSIONS, 512)}
    tracker = SavingsTracker(path=str(path_failed), save_flush_every=1)
    for i in range(512):
        tracker.record_request(
            model="gpt-4o",
            input_tokens=100 + i,
            local_input_tokens=100 + i,
            tokens_saved=20,
            session_id=f"f-{i:03d}",
            timestamp=t0 + timedelta(seconds=i),
        )
    tracker.record_request(
        model="gpt-4o",
        input_tokens=150,
        local_input_tokens=150,
        tokens_saved=20,
        session_id="f-511",
        timestamp=t0 + timedelta(seconds=512),
    )

    assert tracker._persistence_healthy is False
    assert tracker._persistence_error is not None
    assert len(tracker._state["sessions"]) == DEFAULT_MAX_SESSIONS
    assert len(tracker._pending_session_deltas) == DEFAULT_MAX_SESSIONS
    assert set(tracker._state["sessions"]) == expected_failed
    assert set(tracker._pending_session_deltas) == expected_failed
    assert tracker.session_response("f-000") is None
    assert tracker.session_response("f-255") is None
    f256 = tracker.session_response("f-256")
    f511 = tracker.session_response("f-511")
    assert f256 is not None and f256["requests"] == 1
    assert f511 is not None and f511["requests"] == 2

    fail_writes[0] = False
    tracker.record_request(
        model="gpt-4o",
        input_tokens=200,
        local_input_tokens=200,
        tokens_saved=50,
        session_id="f-511",
        timestamp=t0 + timedelta(seconds=513),
    )
    assert tracker._persistence_healthy is True
    assert tracker._persistence_error is None
    assert len(tracker._pending_session_deltas) == 0
    assert len(tracker._state["sessions"]) == DEFAULT_MAX_SESSIONS
    assert path_failed.exists()

    reloaded_failed = SavingsTracker(path=str(path_failed))
    assert set(reloaded_failed._state["sessions"]) == expected_failed
    assert reloaded_failed.session_response("f-000") is None
    assert reloaded_failed.session_response("f-255") is None
    reloaded_f256 = reloaded_failed.session_response("f-256")
    reloaded_f511 = reloaded_failed.session_response("f-511")
    assert reloaded_f256 is not None and reloaded_f256["requests"] == 1
    assert reloaded_f511 is not None and reloaded_f511["requests"] == 3
    assert reloaded_f511["tokens_saved"] == 90

    # Case 3: cross-worker failed-save merge recovery keeps retained count bounded.
    path_merge = tmp_path / "merge_failed.json"
    fail_targets.add(path_merge)
    worker_a = SavingsTracker(path=str(path_merge), save_flush_every=1)
    worker_b = SavingsTracker(path=str(path_merge), save_flush_every=1)

    fail_writes[0] = True
    for i in range(300):
        worker_a.record_request(
            model="gpt-4o",
            input_tokens=100 + i,
            local_input_tokens=100 + i,
            tokens_saved=10,
            session_id=f"a-{i:03d}",
            timestamp=t0 + timedelta(seconds=i),
        )
    assert worker_a._persistence_healthy is False
    assert len(worker_a._state["sessions"]) == DEFAULT_MAX_SESSIONS
    assert len(worker_a._pending_session_deltas) == DEFAULT_MAX_SESSIONS

    fail_writes[0] = False
    worker_b.record_request(
        model="gpt-4o",
        input_tokens=300,
        local_input_tokens=300,
        tokens_saved=30,
        session_id="b-latest",
        timestamp=t0 + timedelta(seconds=400),
    )
    worker_a.flush()

    assert worker_a._persistence_healthy is True
    assert len(worker_a._pending_session_deltas) == 0
    assert len(worker_a._state["sessions"]) == DEFAULT_MAX_SESSIONS

    reloaded_merge = SavingsTracker(path=str(path_merge))
    expected_merge = {"b-latest"} | {f"a-{i:03d}" for i in range(45, 300)}
    assert len(expected_merge) == DEFAULT_MAX_SESSIONS
    assert set(reloaded_merge._state["sessions"]) == expected_merge
    assert reloaded_merge.session_response("a-000") is None
    assert reloaded_merge.session_response("a-044") is None
    b_latest = reloaded_merge.session_response("b-latest")
    assert b_latest is not None and b_latest["requests"] == 1
    for i in range(45, 300):
        row = reloaded_merge.session_response(f"a-{i:03d}")
        assert row is not None and row["requests"] == 1


def test_anthropic_tool_result_nested_media_falls_back_to_estimated_basis(tmp_path, monkeypatch):
    from headroom.proxy.handlers.anthropic import (
        _anthropic_has_non_text_media,
        _complete_anthropic_local_input_tokens,
    )

    class _StubTokenizer:
        def count_text(self, _text: str) -> int:
            return 0

    tokenizer = _StubTokenizer()
    image_block = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "abc"},
    }
    doc_block = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "pdf"},
    }

    direct_image = {"messages": [{"role": "user", "content": [image_block]}]}
    direct_doc = {"messages": [{"role": "user", "content": [doc_block]}]}
    tool_result_image_list = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_img_list",
                        "content": [{"type": "text", "text": "screenshot"}, image_block],
                    }
                ],
            }
        ]
    }
    tool_result_image_dict = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_img_dict",
                        "content": image_block,
                    }
                ],
            }
        ]
    }
    tool_result_doc_list = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_doc_list",
                        "content": [doc_block],
                    }
                ],
            }
        ]
    }
    tool_result_doc_dict = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_doc_dict",
                        "content": doc_block,
                    }
                ],
            }
        ]
    }
    nested_container_doc = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_nested_doc",
                        "content": [
                            {
                                "type": "web_fetch_result",
                                "content": doc_block,
                            }
                        ],
                    }
                ],
            }
        ]
    }
    nested_tool_result_image = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_outer",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tu_inner",
                                "content": [image_block],
                            }
                        ],
                    }
                ],
            }
        ]
    }

    for media_body in (
        direct_image,
        direct_doc,
        tool_result_image_list,
        tool_result_image_dict,
        tool_result_doc_list,
        tool_result_doc_dict,
        nested_container_doc,
        nested_tool_result_image,
    ):
        assert _anthropic_has_non_text_media(media_body) is True
        assert (
            _complete_anthropic_local_input_tokens(
                tokenizer, 600, media_body, deferred_billed_eagerly=True
            )
            is None
        )

    tool_result_text_str = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_txt", "content": "ok"}],
            }
        ]
    }
    tool_result_text_list = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_txt_list",
                        "content": [{"type": "text", "text": "ok"}],
                    }
                ],
            }
        ]
    }
    tool_use_image_input = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "render",
                        "input": {"type": "image"},
                    }
                ],
            }
        ]
    }
    for text_body in (tool_result_text_str, tool_result_text_list, tool_use_image_input):
        assert _anthropic_has_non_text_media(text_body) is False
        assert (
            _complete_anthropic_local_input_tokens(
                tokenizer, 600, text_body, deferred_billed_eagerly=True
            )
            == 600
        )

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "anthropic_media.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        for session_id, req_id, media_body in (
            ("anth-tool-result-image", "req-anth-tr-img", tool_result_image_list),
            ("anth-tool-result-doc", "req-anth-tr-doc", tool_result_doc_list),
        ):
            local_tokens = _complete_anthropic_local_input_tokens(
                tokenizer, 600, media_body, deferred_billed_eagerly=True
            )
            assert local_tokens is None
            asyncio.run(
                emit_request_outcome(
                    proxy,
                    RequestOutcome(
                        request_id=req_id,
                        provider="anthropic",
                        model="claude-sonnet-4-5",
                        original_tokens=1000,
                        optimized_tokens=600,
                        provider_input_tokens=1600,
                        session_local_input_tokens=local_tokens,
                        output_tokens=20,
                        tokens_saved=400,
                        attempted_input_tokens=1000,
                        tags={SESSION_TAG: session_id},
                    ),
                )
            )
            row = proxy.metrics.savings_tracker.session_response(session_id)
            assert row is not None
            assert row["savings_percent_basis"] == "estimated"
            assert row["total_input_tokens"] == 1600
            assert row["savings_percent"] == pytest.approx(20.0)

        text_local_tokens = _complete_anthropic_local_input_tokens(
            tokenizer, 600, tool_result_text_list, deferred_billed_eagerly=True
        )
        assert text_local_tokens == 600
        asyncio.run(
            emit_request_outcome(
                proxy,
                RequestOutcome(
                    request_id="req-anth-tr-text",
                    provider="anthropic",
                    model="claude-sonnet-4-5",
                    original_tokens=1000,
                    optimized_tokens=600,
                    provider_input_tokens=1600,
                    session_local_input_tokens=text_local_tokens,
                    output_tokens=20,
                    tokens_saved=400,
                    attempted_input_tokens=1000,
                    tags={SESSION_TAG: "anth-tool-result-text"},
                ),
            )
        )
        text_row = proxy.metrics.savings_tracker.session_response("anth-tool-result-text")
        assert text_row is not None
        assert text_row["savings_percent_basis"] == "local"
        assert text_row["savings_percent"] == pytest.approx(40.0)


def test_extract_tags_reserves_internal_session_and_headroom_tags(tmp_path, monkeypatch):
    import httpx

    both = {
        "x-claude-code-session-id": "native",
        "x-headroom-_headroom_session_id": "other",
        "x-headroom-project": "alpha",
    }
    assert classify_session(both) == "native"
    extracted_both = extract_tags(both)
    assert SESSION_TAG not in extracted_both
    assert session_from_tags(extracted_both) is None
    assert extracted_both == {"project": "alpha"}

    spoof_only = {
        "x-headroom-_headroom_session_id": "other",
        "X-Headroom-_Headroom_Session_Id": "other-upper",
        "x-headroom-_headroom_x-headroom-session_id": "smuggled",
        "x-headroom-x-headroom-_headroom_session_id": "prefixed",
        "x-headroom-_headroom_savings_attribution": "[]",
        "x-headroom-_headroom_stage_timing": "{}",
        "x-headroom-_headroom_turn": "fake",
        "x-headroom-project": "alpha",
    }
    assert classify_session(spoof_only) is None
    extracted_spoof = extract_tags(spoof_only)
    assert SESSION_TAG not in extracted_spoof
    assert session_from_tags(extracted_spoof) is None
    assert "_headroom_savings_attribution" not in extracted_spoof
    assert "_headroom_stage_timing" not in extracted_spoof
    assert "_headroom_turn" not in extracted_spoof
    assert extracted_spoof["project"] == "alpha"

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "reserved_tags.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)

    def _upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-reserved",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
            },
        )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_upstream))

        resp = client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer sk-test",
                "x-claude-code-session-id": "native",
                "x-headroom-_headroom_session_id": "other",
            },
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200, resp.text
        native_row = proxy.metrics.savings_tracker.session_response("native")
        assert native_row is not None and native_row["requests"] == 1
        assert proxy.metrics.savings_tracker.session_response("other") is None

        for hdr_name, hdr_val in (
            ("x-headroom-_headroom_session_id", "other-alone"),
            ("X-Headroom-_Headroom_Session_Id", "other-alone-upper"),
        ):
            alone_resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-test", hdr_name: hdr_val},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert alone_resp.status_code == 200, alone_resp.text
            assert proxy.metrics.savings_tracker.session_response(hdr_val) is None

        assert set(proxy.metrics.savings_tracker._sessions_snapshot_locked().keys()) == {"native"}


@pytest.mark.parametrize(
    "item",
    [
        {"type": "function_call_output", "output": [{"type": "input_image", "file_id": "f"}]},
        {"type": "function_call_output", "output": [{"type": "input_file", "file_id": "f"}]},
        {"type": "custom_tool_call_output", "output": [{"type": "input_image", "file_id": "f"}]},
        {"type": "computer_call_output", "output": {"type": "computer_screenshot", "file_id": "f"}},
        {"type": "image_generation_call", "result": "aGk="},
    ],
)
def test_responses_media_in_tool_output_falls_back_to_estimated_basis(item):
    from headroom.proxy.handlers.openai import (
        _complete_openai_responses_local_input_tokens,
        _responses_has_non_text_media,
    )

    body = {"input": [{"call_id": "a", **item}]}
    assert _responses_has_non_text_media(body) is True
    assert (
        _complete_openai_responses_local_input_tokens(
            None, body, base_tokens=600, recount_messages=False, include_tools=False
        )
        is None
    )


@pytest.mark.parametrize("output", ["done", [{"type": "input_text", "text": "done"}]])
def test_responses_text_tool_output_keeps_local_count(output):
    from headroom.proxy.handlers.openai import _complete_openai_responses_local_input_tokens

    body = {"input": [{"type": "function_call_output", "call_id": "a", "output": output}]}
    assert (
        _complete_openai_responses_local_input_tokens(
            None, body, base_tokens=600, recount_messages=False, include_tools=False
        )
        == 600
    )


def test_openai_chat_replayed_assistant_audio_uses_estimated_basis(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "chat.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    config.optimize = False

    class _Tokenizer:
        def count_messages(self, _messages):
            return 100

        def count_text(self, _text: str) -> int:
            return 40

    reply = {
        "id": "r1",
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 140, "completion_tokens": 5},
    }
    fake_response = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        content=json.dumps(reply).encode(),
        json=lambda: reply,
    )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        monkeypatch.setattr(
            proxy, "_count_tokens_offloaded", AsyncMock(return_value=(_Tokenizer(), 100))
        )
        monkeypatch.setattr(proxy, "_retry_request", AsyncMock(return_value=fake_response))
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    {"role": "assistant", "content": None, "audio": {"id": "audio_123"}},
                    {"role": "user", "content": "repeat"},
                ],
            },
            headers={
                "authorization": "Bearer sk-test",
                "x-headroom-session-id": "chat-audio-sess",
            },
        )
        assert response.status_code == 200
        row = proxy.metrics.savings_tracker.session_response("chat-audio-sess")
        assert row is not None
        assert row["savings_percent_basis"] == "estimated"


@pytest.mark.parametrize("failing_call", ["open", "stat", "decode", "root"])
def test_unreadable_sibling_snapshot_defers_save_until_recovery(
    tmp_path, monkeypatch, failing_call
):
    import builtins

    path = tmp_path / "savings.json"
    first = SavingsTracker(path=str(path), save_flush_every=100)
    first.record_request(model="gpt-4o", input_tokens=1000, tokens_saved=400, session_id="a")
    second = SavingsTracker(path=str(path))
    second.record_request(model="gpt-4o", input_tokens=500, tokens_saved=100, session_id="b")

    def _fails(real):
        def wrapper(target, *args, **kwargs):
            if str(target) == str(path):
                raise OSError("transient")
            return real(target, *args, **kwargs)

        return wrapper

    with monkeypatch.context() as patch:
        if failing_call in ("decode", "root"):

            def _bad_load(_handle, *args, **kwargs):
                if failing_call == "decode":
                    raise json.JSONDecodeError("transient", "", 0)
                return []

            patch.setattr(json, "load", _bad_load)
        elif failing_call == "open":
            patch.setattr(builtins, "open", _fails(builtins.open))
        else:
            patch.setattr(type(path), "stat", _fails(type(path).stat))
        first.flush()

    assert set(json.loads(path.read_text())["sessions"]) == {"b"}

    first.flush()

    sessions = json.loads(path.read_text())["sessions"]
    assert {key: row["tokens_saved"] for key, row in sessions.items()} == {"a": 400, "b": 100}


class _SchemaTokenizer:
    def count_messages(self, _messages):
        return 100

    def count_text(self, _text: str) -> int:
        return 40


@pytest.mark.parametrize(
    "extra",
    [
        {"functions": [{"name": "lookup", "parameters": {"type": "object"}}]},
        {"response_format": {"type": "json_schema", "json_schema": {"name": "r"}}},
    ],
)
def test_openai_chat_local_input_counts_forwarded_schemas(extra):
    from headroom.proxy.handlers.openai import (
        _chat_has_countable_schemas,
        _complete_openai_chat_local_input_tokens,
    )

    body = {"messages": [{"role": "user", "content": "hi"}], **extra}
    assert _chat_has_countable_schemas(body) is True
    assert _complete_openai_chat_local_input_tokens(_SchemaTokenizer(), 600, body) == 640


@pytest.mark.parametrize(
    "extra",
    [{"prompt": {"id": "pmpt_1"}}, {"text": {"format": {"type": "json_schema"}}}],
)
def test_responses_uncounted_prompt_inputs_use_estimated_basis(extra):
    from headroom.proxy.handlers.openai import _complete_openai_responses_local_input_tokens

    assert (
        _complete_openai_responses_local_input_tokens(
            None,
            {"input": "hi", **extra},
            base_tokens=600,
            recount_messages=False,
            include_tools=False,
        )
        is None
    )


def test_anthropic_and_gemini_output_schemas_use_estimated_basis():
    from headroom.proxy.handlers.anthropic import _complete_anthropic_local_input_tokens
    from headroom.proxy.handlers.gemini import _complete_gemini_local_input_tokens

    for extra in (
        {"output_config": {"format": {"type": "json_schema"}}},
        {"output_format": {"type": "json_schema"}},
    ):
        anthropic = {"messages": [], **extra}
        assert _complete_anthropic_local_input_tokens(_SchemaTokenizer(), 600, anthropic) is None
    for key in ("responseSchema", "responseJsonSchema", "response_schema"):
        gemini = {"contents": [], "generationConfig": {key: {"type": "object"}}}
        assert _complete_gemini_local_input_tokens(_SchemaTokenizer(), gemini) is None


def test_streaming_continuation_usage_drops_the_local_session_basis(tmp_path, monkeypatch):
    from headroom.proxy.handlers.streaming import _add_round_usage

    monkeypatch.setenv("HEADROOM_SAVINGS_PATH", str(tmp_path / "savings.json"))
    monkeypatch.setenv("HEADROOM_SAVINGS_EVENTS_PATH", str(tmp_path / "events.jsonl"))
    config = ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        stream_state = {
            "input_tokens": 600,
            "output_tokens": 25,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_creation_ephemeral_5m_input_tokens": 0,
            "cache_creation_ephemeral_1h_input_tokens": 0,
            "ttfb_ms": 10.0,
            "total_bytes": 120,
        }
        _add_round_usage(stream_state, {"input_tokens": 1000})
        asyncio.run(
            proxy._finalize_stream_response(
                body={"messages": [{"role": "user", "content": "hi"}]},
                provider="openai",
                model="gpt-4o",
                request_id="req-stream-continued",
                original_tokens=1000,
                optimized_tokens=600,
                tokens_saved=400,
                session_local_input_tokens=600,
                transforms_applied=[],
                optimization_latency=1.0,
                stream_state=stream_state,
                start_time=0.0,
                tags={SESSION_TAG: "stream-continued"},
            )
        )
        row = proxy.metrics.savings_tracker.session_response("stream-continued")
        assert row is not None
        assert row["total_input_tokens"] == 1600
        assert row["savings_percent"] == pytest.approx(20.0)
        assert row["savings_percent_basis"] == "estimated"
