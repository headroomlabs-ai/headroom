"""Requests from a browser page the proxy does not trust never reach the upstream.

The proxy adds operator-held credentials (``*_extra_headers``, the Copilot
token, provider env keys) to what it forwards, and loopback callers skip
``HEADROOM_PROXY_TOKEN``. A page open in the user's browser reaches the proxy as
a loopback caller and can send a ``text/plain`` JSON body without a CORS
preflight, so the HTTP routes apply the same Origin rule as the WebSocket
routes. Clients that send no ``Origin`` (CLI tools, SDKs, coding agents) and
same-origin loopback pages (the dashboard) are unaffected; a page on another
loopback port is a different origin and is refused.
"""

from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

OPERATOR_SECRET = "operator-held-secret"
FOREIGN_ORIGIN = "https://page.example"


@pytest.fixture(autouse=True)
def _default_origin_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    monkeypatch.delenv("HEADROOM_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("HEADROOM_PROXY_TOKEN", raising=False)
    monkeypatch.delenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", raising=False)


class _Capturing(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async for _ in request.stream:
            pass
        self.requests.append(request)
        if request.url.path.endswith("/chat/completions"):
            body = {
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
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }
        else:
            body = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 5, "output_tokens": 1},
            }
        return httpx.Response(200, json=body)


def _client(
    *,
    client_addr: tuple[str, int] = ("127.0.0.1", 51000),
    base_url: str = "http://testserver",
    host: str | None = None,
) -> tuple[TestClient, _Capturing]:
    config = ProxyConfig(
        host=host or "127.0.0.1",
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
        anthropic_extra_headers={"x-api-key": OPERATOR_SECRET},
        openai_extra_headers={"Authorization": f"Bearer {OPERATOR_SECRET}"},
    )
    app = create_app(config)
    transport = _Capturing()
    app.state.proxy.http_client = httpx.AsyncClient(transport=transport)
    # The browser and the proxy share the host, so the peer is loopback.
    return TestClient(app, base_url=base_url, client=client_addr), transport


_ROUTES = {
    "/v1/messages": {
        "model": "claude-sonnet-4-6",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
    },
    "/v1/chat/completions": {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
    },
}


def _simple_post(client: TestClient, path: str, headers: dict[str, str]) -> httpx.Response:
    # A browser "simple" request: text/plain body, no custom headers, no preflight.
    return client.post(
        path,
        content=json.dumps(_ROUTES[path]),
        headers={"Content-Type": "text/plain", **headers},
    )


@pytest.mark.parametrize("path", sorted(_ROUTES))
@pytest.mark.parametrize(
    "browser_headers",
    [
        {"Origin": FOREIGN_ORIGIN},
        {"Origin": "null"},
        {"Origin": "http://localhost.page.example"},
    ],
)
def test_foreign_page_request_is_refused_before_the_upstream(
    path: str, browser_headers: dict[str, str]
) -> None:
    client, transport = _client()

    resp = _simple_post(client, path, browser_headers)

    assert resp.status_code == 403
    assert transport.requests == []


@pytest.mark.parametrize("path", sorted(_ROUTES))
def test_request_without_origin_still_forwards(path: str) -> None:
    client, transport = _client()

    resp = _simple_post(client, path, {})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1
    assert any(OPERATOR_SECRET in value for value in transport.requests[0].headers.values())


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        ("http://127.0.0.1:8787", "127.0.0.1:8787"),
        ("http://localhost:3000", "localhost:3000"),
    ],
)
def test_same_origin_loopback_page_still_forwards(origin: str, host: str) -> None:
    client, transport = _client()

    resp = _simple_post(client, "/v1/messages", {"Origin": origin, "Host": host})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:3000"])
def test_loopback_page_on_another_port_is_refused_for_provider_routes(origin: str) -> None:
    client, transport = _client()

    resp = _simple_post(client, "/v1/messages", {"Origin": origin, "Host": "127.0.0.1:8787"})

    assert resp.status_code == 403
    assert transport.requests == []


def test_explicitly_listed_loopback_origin_on_another_port_still_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "http://localhost:3000")
    client, transport = _client()

    resp = _simple_post(
        client, "/v1/messages", {"Origin": "http://localhost:3000", "Host": "127.0.0.1:8787"}
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_configured_origin_still_forwards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    client, transport = _client(base_url="https://testserver")

    allowed = _simple_post(client, "/v1/messages", {"Origin": "https://dash.example"})
    refused = _simple_post(client, "/v1/messages", {"Origin": FOREIGN_ORIGIN})

    assert allowed.status_code == 200, allowed.text
    assert refused.status_code == 403
    assert len(transport.requests) == 1


def test_http_origin_scheme_must_match_request_scheme() -> None:
    client, transport = _client()

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "https://127.0.0.1:8787", "Host": "127.0.0.1:8787"},
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_allowlisted_origin_is_granted_across_schemes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    client, transport = _client()

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "https://dash.example", "Host": "dash.example"},
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_implicit_same_origin_path_still_rejects_scheme_mismatch_for_remote_peer() -> None:
    client, transport = _client(client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "https://203.0.113.10:8787", "Host": "203.0.113.10:8787"},
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_settings_post_from_cross_scheme_allowlisted_origin_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    client, transport = _client(base_url="http://127.0.0.1:8787")

    resp = client.post(
        "/settings",
        json={"values": {"target_ratio": 0.4}},
        headers={"Origin": "https://dash.example", "Host": "127.0.0.1:8787"},
    )

    assert resp.status_code == 403, resp.text
    assert transport.requests == []


def test_trusted_gateway_peer_same_origin_https_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "203.0.113.0/24")
    client, transport = _client(client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {
            "Origin": "https://203.0.113.10:8787",
            "Host": "203.0.113.10:8787",
            "X-Forwarded-Proto": "https",
        },
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize("cidrs", [None, "198.51.100.0/24"])
def test_untrusted_peer_forwarded_proto_is_ignored(
    monkeypatch: pytest.MonkeyPatch, cidrs: str | None
) -> None:
    if cidrs is None:
        monkeypatch.delenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", raising=False)
    else:
        monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", cidrs)
    client, transport = _client(client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {
            "Origin": "https://203.0.113.10:8787",
            "Host": "203.0.113.10:8787",
            "X-Forwarded-Proto": "https",
        },
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_trusted_gateway_peer_allowlisted_https_origin_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "203.0.113.0/24")
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    client, transport = _client(client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {
            "Origin": "https://dash.example",
            "Host": "dash.example",
            "X-Forwarded-Proto": "https",
        },
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_effective_request_scheme_honors_trusted_gateway_cidrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from headroom.proxy.loopback_guard import effective_request_scheme

    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "203.0.113.0/24")

    def _request(peer: str):
        return SimpleNamespace(
            client=SimpleNamespace(host=peer),
            headers={"x-forwarded-proto": "https"},
            url=SimpleNamespace(scheme="ws"),
            state=None,
        )

    assert effective_request_scheme(_request("127.0.0.1")) == "https"
    assert effective_request_scheme(_request("203.0.113.9")) == "https"
    assert effective_request_scheme(_request("198.51.100.9")) == "http"


def test_cross_site_subresource_without_origin_is_refused() -> None:
    client, transport = _client()

    resp = client.get(
        "/v1/models",
        headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_cross_site_navigation_to_the_dashboard_still_loads() -> None:
    client, _ = _client()

    resp = client.get(
        "/health",
        headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"},
    )

    assert resp.status_code == 200


def test_loopback_peer_with_a_repointed_hostname_is_refused() -> None:
    # Origin matches Host, but Host is not loopback while the peer is.
    client, transport = _client()

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "http://page.example:8787", "Host": "page.example:8787"},
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_origin_listed_only_for_cors_still_forwards_when_both_lists_are_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://ws.example")
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "https://dash.example")
    client, transport = _client(base_url="https://testserver")

    resp = _simple_post(client, "/v1/messages", {"Origin": "https://dash.example"})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def _container_gateway_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TestClient, _Capturing]:
    monkeypatch.setenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", "1")
    monkeypatch.setenv("HEADROOM_CONTAINER_HOST_GATEWAY", "172.17.0.1")
    return _client(host="0.0.0.0", client_addr=("172.17.0.1", 51000))


def test_container_gateway_peer_dns_rebinding_request_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, transport = _container_gateway_client(monkeypatch)

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "http://attacker.example:8787", "Host": "attacker.example:8787"},
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_container_gateway_peer_loopback_host_still_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, transport = _container_gateway_client(monkeypatch)

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "http://127.0.0.1:8787", "Host": "127.0.0.1:8787"},
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_local_peer_get_after_dns_rebinding_with_browser_headers_is_refused() -> None:
    client, transport = _client()

    resp = client.get(
        "/v1/models",
        headers={
            "Host": "attacker.example:8787",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        },
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_local_peer_get_with_loopback_host_and_browser_headers_still_forwards() -> None:
    client, transport = _client()

    resp = client.get(
        "/v1/models",
        headers={
            "Host": "127.0.0.1:8787",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        },
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize("env_name", ["HEADROOM_WS_ORIGINS", "HEADROOM_CORS_ORIGINS"])
def test_allowlisted_host_origin_get_without_origin_still_forwards(
    monkeypatch: pytest.MonkeyPatch, env_name: str
) -> None:
    monkeypatch.setenv(env_name, "https://dash.example")
    client, transport = _client()

    resp = client.get(
        "/v1/models",
        headers={
            "Host": "dash.example",
            "X-Forwarded-Proto": "https",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        },
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_local_peer_same_origin_navigation_get_after_dns_rebinding_is_refused() -> None:
    client, _ = _client()

    resp = client.get(
        "/stats",
        headers={
            "Host": "attacker.example:8787",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "navigate",
        },
    )

    assert resp.status_code == 403


@pytest.mark.parametrize("fetch_site", ["cross-site", "none"])
def test_local_peer_top_level_navigation_still_loads(fetch_site: str) -> None:
    client, _ = _client()

    resp = client.get(
        "/health",
        headers={
            "Host": "attacker.example:8787",
            "Sec-Fetch-Site": fetch_site,
            "Sec-Fetch-Mode": "navigate",
        },
    )

    assert resp.status_code == 200


NONLOCAL = ("203.0.113.9", 51000)


def test_remote_peer_hostname_same_origin_is_refused() -> None:
    client, transport = _client(client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "http://attacker.example:8787", "Host": "attacker.example:8787"},
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_remote_peer_ip_literal_same_origin_still_forwards() -> None:
    client, transport = _client(client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "http://203.0.113.10:8787", "Host": "203.0.113.10:8787"},
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_remote_peer_allowlisted_hostname_same_origin_still_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    client, transport = _client(base_url="https://testserver", client_addr=NONLOCAL)

    resp = _simple_post(
        client,
        "/v1/messages",
        {"Origin": "https://dash.example", "Host": "dash.example"},
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_remote_peer_hostname_no_origin_browser_get_is_refused() -> None:
    client, transport = _client(client_addr=NONLOCAL)

    resp = client.get(
        "/v1/models",
        headers={
            "Host": "attacker.example:8787",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        },
    )

    assert resp.status_code == 403
    assert transport.requests == []


def test_remote_peer_non_browser_request_with_hostname_still_forwards() -> None:
    client, transport = _client(client_addr=NONLOCAL)

    resp = client.get("/v1/models", headers={"Host": "attacker.example:8787"})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


def test_remote_peer_allowlisted_hostname_no_origin_browser_get_still_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    client, transport = _client(base_url="https://testserver", client_addr=NONLOCAL)

    resp = client.get(
        "/v1/models",
        headers={
            "Host": "dash.example",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
        },
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1
