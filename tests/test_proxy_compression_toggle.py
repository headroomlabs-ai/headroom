"""Runtime compression toggle: GET/POST /compression and the dashboard state."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.compression_decision import CompressionDecision  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402


def _make_config(**overrides):
    values = {
        "optimize": True,
        "cache_enabled": False,
        "rate_limit_enabled": False,
        "cost_tracking_enabled": False,
        "log_requests": False,
        "ccr_inject_tool": False,
        "ccr_handle_responses": False,
        "ccr_context_tracking": False,
        "image_optimize": False,
    }
    values.update(overrides)
    return ProxyConfig(**values)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("HEADROOM_PROXY_CONFIG_JSON", raising=False)
    return _make_config()


@pytest.fixture
def app(config):
    app = create_app(config)
    # Tests must not depend on whether the native extension loaded here.
    app.state.rust_core_status = "enabled"
    return app


@pytest.fixture
def client(app):
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))


def _decide(config) -> CompressionDecision:
    return CompressionDecision.decide(
        headers={},
        config=config,
        usage_reporter=None,
        messages=[{"role": "user", "content": "hi"}],
    )


def test_get_reports_current_state(client, config) -> None:
    assert client.get("/compression").json() == {"enabled": True}
    config.optimize = False
    assert client.get("/compression").json() == {"enabled": False}


def test_post_pauses_and_resumes_compression(client, config) -> None:
    resp = client.post("/compression", json={"enabled": False})
    assert resp.status_code == 200
    assert resp.json() == {"enabled": False}
    assert config.optimize is False
    decision = _decide(config)
    assert decision.should_compress is False
    assert decision.passthrough_reason == "compression_disabled"

    resp = client.post("/compression", json={"enabled": True})
    assert resp.status_code == 200
    assert resp.json() == {"enabled": True}
    assert config.optimize is True
    assert _decide(config).should_compress is True


def test_dashboard_stats_follow_the_toggle(client) -> None:
    assert client.get("/stats?cached=1").json()["config"]["optimize"] is True
    client.post("/compression", json={"enabled": False})
    assert client.get("/stats?cached=1").json()["config"]["optimize"] is False


@pytest.mark.parametrize(
    "body",
    [None, [], {}, {"enabled": "false"}, {"enabled": 0}, {"values": {"enabled": False}}],
)
def test_post_rejects_malformed_body(client, config, body) -> None:
    resp = client.post("/compression", json=body)
    assert resp.status_code == 400
    assert config.optimize is True


def test_post_refuses_non_loopback_client(app, config) -> None:
    remote = TestClient(app, base_url="http://127.0.0.1", client=("203.0.113.7", 12345))
    resp = remote.post("/compression", json={"enabled": False})
    assert resp.status_code in (401, 403, 404)
    assert config.optimize is True


def test_post_refuses_cross_origin_request(client, config) -> None:
    resp = client.post(
        "/compression",
        json={"enabled": False},
        headers={"Origin": "https://evil.example"},
    )
    assert resp.status_code in (403, 404)
    assert config.optimize is True


def test_enabling_is_refused_without_rust_core(app, client, config) -> None:
    config.optimize = False
    app.state.rust_core_status = "disabled"
    resp = client.post("/compression", json={"enabled": True})
    assert resp.status_code == 409
    assert resp.json()["enabled"] is False
    assert config.optimize is False

    # Pausing is still allowed: it only moves further toward passthrough.
    assert client.post("/compression", json={"enabled": False}).status_code == 200


def test_toggle_refused_with_multiple_workers(client, config, monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_CONFIG_JSON", "{}")
    resp = client.post("/compression", json={"enabled": False})
    assert resp.status_code == 409
    assert resp.json()["enabled"] is True
    assert config.optimize is True


def test_stats_allow_the_toggle_for_loopback(client) -> None:
    assert client.get("/stats?cached=1").json()["config"]["compression_toggle_allowed"] is True


def test_stats_mark_the_toggle_read_only_for_token_callers(tmp_path, monkeypatch) -> None:
    """A dashboard behind an authenticating reverse proxy reads config with the
    proxy token but cannot write it, so the UI must not offer the button."""
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("HEADROOM_PROXY_CONFIG_JSON", raising=False)
    app = create_app(_make_config(proxy_token="s3cret-token"))
    app.state.rust_core_status = "enabled"
    remote = TestClient(app, base_url="http://headroom.example", client=("203.0.113.7", 12345))
    headers = {"x-headroom-proxy-token": "s3cret-token"}

    stats_config = remote.get("/stats?cached=1", headers=headers).json()["config"]
    assert stats_config["optimize"] is True
    assert stats_config["compression_toggle_allowed"] is False

    resp = remote.post("/compression", json={"enabled": False}, headers=headers)
    assert resp.status_code == 404


def test_dashboard_offers_the_button_only_when_writable() -> None:
    from headroom.dashboard import get_dashboard_html

    html = get_dashboard_html()
    button = html[html.index('id="compression-toggle"') :]
    button = button[: button.index(">")]
    assert "stats.config.compression_toggle_allowed" in button
    status = html[html.index('id="compression-status"') :]
    status = status[: status.index(">")]
    assert "!stats.config.compression_toggle_allowed" in status
