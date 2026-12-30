"""Tests for per-session savings attribution (x-claude-code-session-id)."""

import asyncio
import json
import os
import stat
from datetime import datetime, timedelta, timezone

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


def test_tracker_evicts_sessions_idle_beyond_inactivity_window(tmp_path):
    tracker = SavingsTracker(path=str(tmp_path / "savings.json"))
    now = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=1, session_id="old", timestamp=now
    )
    idle_at = now - timedelta(hours=DEFAULT_SESSION_INACTIVITY_HOURS + 1)
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=2, session_id="idle", timestamp=idle_at
    )
    assert set(tracker.lifetime_response()["sessions"]) == {"old", "idle"}

    # A later session's record sweeps the one that has now been idle too long.
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=3, session_id="fresh", timestamp=now
    )
    sessions = tracker.lifetime_response()["sessions"]
    assert "idle" not in sessions
    assert set(sessions) == {"old", "fresh"}
    # A session already evicted starts a fresh entry when it resumes: the prior figure was discarded by design, and resurrecting it would make the idle bound unenforceable.
    tracker.record_request(
        model="gpt-4o", input_tokens=10, tokens_saved=5, session_id="idle", timestamp=now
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


def test_tracker_caps_session_cardinality_by_recency(tmp_path):
    tracker = SavingsTracker(path=str(tmp_path / "savings.json"))
    base = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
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


def test_tracker_retains_unstamped_session_when_another_session_records(tmp_path):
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
    now = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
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
