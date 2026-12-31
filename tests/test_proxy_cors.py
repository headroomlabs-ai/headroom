"""CORS scoping tests.

The proxy binds on localhost and serves content endpoints (e.g. ``/v1/retrieve``
returns raw, uncompressed tool outputs). A wildcard CORS origin combined with
``allow_credentials=True`` let any web page the user had open read those
responses via a cross-origin fetch to ``127.0.0.1`` (CWE-346). By default the
proxy now allows no cross-origin reads at all: a same-origin dashboard does not
need CORS, and a page on another loopback port is a different origin. Set
``HEADROOM_CORS_ORIGINS`` to permit specific origins (or ``*`` for the old
wildcard read behaviour). See #863 / #864.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app


def _make_client(base_url: str | None = None) -> TestClient:
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    app = create_app(config)
    return TestClient(app, base_url=base_url) if base_url else TestClient(app)


def _preflight(client: TestClient, origin: str) -> httpx.Response:
    """Send a CORS preflight; CORSMiddleware answers it directly."""
    return client.options(
        "/v1/messages",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:8787",
        "http://127.0.0.1:8787",
        "http://localhost:9000",
        "http://127.0.0.1:54321",
        "https://localhost:8787",
        "http://[::1]:8787",
        "http://localhost",
    ],
)
def test_default_cors_does_not_allow_loopback_origins_on_any_port(
    monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    monkeypatch.delenv("HEADROOM_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    resp = _preflight(_make_client(base_url="http://127.0.0.1:8787"), origin)
    assert resp.headers.get("access-control-allow-origin") is None
    # The original vulnerability was wildcard + credentials; credentials stay off.
    assert resp.headers.get("access-control-allow-credentials") != "true"


def test_same_origin_browser_request_does_not_need_cors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HEADROOM_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    client = _make_client(base_url="http://127.0.0.1:8787")

    resp = client.get("/health", headers={"Origin": "http://127.0.0.1:8787"})

    assert resp.status_code == 200, resp.text
    assert resp.headers.get("access-control-allow-origin") is None


def test_explicit_allowlist_permits_loopback_origin_on_another_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "http://localhost:9000")
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    client = _make_client()

    resp = _preflight(client, "http://localhost:9000")

    assert resp.status_code == 200, resp.text
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:9000"
    assert resp.headers.get("access-control-allow-credentials") != "true"


def test_explicit_allowlist_permits_cross_scheme_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "http://localhost:3000")
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    client = _make_client(base_url="https://testserver")

    resp = _preflight(client, "http://localhost:3000")

    assert resp.status_code == 200, resp.text
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_listed_origin_matches_full_origin_regardless_of_scheme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.proxy.server import _is_cors_listed_origin

    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "http://localhost:3000, https://dash.example")
    assert _is_cors_listed_origin("http://localhost:3000") is True
    assert _is_cors_listed_origin("https://dash.example") is True
    assert _is_cors_listed_origin("https://localhost:3000") is False
    assert _is_cors_listed_origin("http://evil.example") is False
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "*")
    assert _is_cors_listed_origin("http://localhost:3000") is False


@pytest.mark.parametrize(
    "origin",
    [
        "http://evil.com",
        "https://attacker.example",
        "http://localhost.evil.com",  # suffix smuggling
        "http://127.0.0.1.evil.com",
        "http://notlocalhost",  # prefix smuggling
    ],
)
def test_cross_origin_pages_rejected(monkeypatch: pytest.MonkeyPatch, origin: str) -> None:
    monkeypatch.delenv("HEADROOM_CORS_ORIGINS", raising=False)
    resp = _preflight(_make_client(), origin)
    # No allow-origin header at all, so the browser blocks the read. Checking
    # only that the origin is not echoed would accept a "*" answer. Today the
    # security gate refuses these origins before CORS runs; this assertion
    # still holds if the gate ever lets one through to a "*" CORS layer.
    assert resp.headers.get("access-control-allow-origin") is None


def test_explicit_allowlist_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "https://dash.example.com, http://10.0.0.5:3000")
    client = _make_client(base_url="https://testserver")

    allowed = _preflight(client, "https://dash.example.com")
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "https://dash.example.com"

    # Once an explicit list is set, loopback is no longer implicitly trusted.
    blocked = _preflight(client, "http://localhost:8787")
    assert blocked.headers.get("access-control-allow-origin") is None


def test_wildcard_optback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "*")
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    client = _make_client(base_url="http://127.0.0.1:8787")

    # "*" widens which pages may read a response; it does not let a foreign
    # page drive the proxy, so the security gate refuses it before CORS runs.
    foreign = _preflight(client, "http://evil.com")
    assert foreign.status_code == 403
    assert foreign.headers.get("access-control-allow-origin") is None
    refused_post = client.post("/v1/messages", content="{}", headers={"Origin": "http://evil.com"})
    assert refused_post.status_code == 403

    # A page the proxy trusts still gets the wildcard answer.
    local = _preflight(client, "http://127.0.0.1:8787")
    assert local.status_code == 200
    assert local.headers.get("access-control-allow-origin") == "*"
    # Wildcard opt-back must not silently re-enable credentialed reads.
    assert local.headers.get("access-control-allow-credentials") != "true"
