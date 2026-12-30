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

from headroom.proxy.server import (  # noqa: E402
    FRONT_RELAY_PROOF_HEADER,
    ProxyConfig,
    create_app,
    front_relay_proof,
)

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
    base_url: str = "http://127.0.0.1:8787",
    peer: str = "127.0.0.1",
    *,
    client_addr: tuple[str, int] | None = None,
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
    # base_url sets the Host a local client sends (TestClient defaults to "testserver").
    return TestClient(app, base_url=base_url, client=client_addr or (peer, 51000)), transport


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
    client, transport = _client(base_url="https://127.0.0.1:8787")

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


REBOUND_HOST = "page.example:8787"
_PATH = "/v1/messages/batches"  # a passthrough GET forwarded with the operator credential


@pytest.mark.parametrize(
    "browser_headers",
    [
        # fetch() from the page itself: same-origin, so no Origin header.
        {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"},
        # A window the page opened through a cross-site redirect.
        {
            "Sec-Fetch-Site": "cross-site",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Dest": "document",
        },
        # A browser that sends no Sec-Fetch-* headers.
        {"User-Agent": "Mozilla/5.0 (Macintosh) AppleWebKit/605.1.15 Version/15.6 Safari/605.1.15"},
    ],
)
def test_loopback_peer_under_a_foreign_host_is_refused(browser_headers: dict[str, str]) -> None:
    client, transport = _client()

    resp = client.get(_PATH, headers={"Host": REBOUND_HOST, **browser_headers})

    assert resp.status_code == 403
    assert "page.example" in resp.json()["hint"]
    assert "HEADROOM_WS_ORIGINS" in resp.json()["hint"]
    assert transport.requests == []


@pytest.mark.parametrize(
    ("listed", "host"),
    [
        ("http://page.example:8787", REBOUND_HOST),
        # TLS ends at a reverse proxy on this host: the page is https, the proxy sees http.
        ("https://dash.example", "dash.example"),
        ("https://Dash.Example.", "dash.example:443"),
        # An explicit port is kept on both sides, even a scheme's other default.
        ("https://dash.example:80", "dash.example:80"),
    ],
)
def test_listed_host_is_accepted_whatever_the_scheme(
    monkeypatch: pytest.MonkeyPatch, listed: str, host: str
) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", listed)
    client, transport = _client()

    resp = client.get(_PATH, headers={"Host": host})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1:8787",  # CLIs, SDKs, coding agents, the dashboard
        "localhost:8787",
        "[::1]:8787",
        "host.docker.internal:8787",  # a container on Docker Desktop
    ],
)
def test_local_hosts_still_forward(host: str) -> None:
    client, transport = _client()

    resp = client.get(_PATH, headers={"Host": host})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    "headers",
    [
        # A network's DNS can answer the alias too: a page under it is not local.
        {"Host": "host.docker.internal:8787", "Sec-Fetch-Site": "same-origin"},
        {"Host": "host.docker.internal:8787", "Referer": "http://host.docker.internal:8787/"},
        # Not this proxy's port.
        {"Host": "host.docker.internal:9999"},
    ],
)
def test_container_alias_counts_only_without_browser_provenance_on_our_port(
    headers: dict[str, str],
) -> None:
    client, transport = _client()

    resp = client.get(_PATH, headers=headers)

    assert resp.status_code == 403
    assert transport.requests == []


@pytest.mark.parametrize(
    ("base_url", "host"),
    [
        ("http://127.0.0.1:443", "host.docker.internal:443"),
        ("https://127.0.0.1", "host.docker.internal"),  # no port: the scheme's default
    ],
)
def test_container_alias_matches_the_listener_port(base_url: str, host: str) -> None:
    client, transport = _client(base_url)

    resp = client.get(_PATH, headers={"Host": host})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize("host", ["host.docker.internal:8787", "127.0.0.1:8787", "localhost:8787"])
def test_rust_front_remote_marker_is_never_local(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    # A front relaying a remote caller to this proxy as host.docker.internal
    # arrives from loopback (Docker Desktop) under a name trusted as local;
    # its remote marker takes that trust away: refused at the local-Host
    # check like any foreign name (a front with --python-upstream sends the
    # relay Host and proof instead).
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, transport = _client()

    marked = client.get(_PATH, headers={"Host": host, "X-Headroom-Front-Remote": "1"})
    unmarked = client.get(_PATH, headers={"Host": host})

    assert marked.status_code == 403, marked.text
    assert unmarked.status_code == 200, unmarked.text
    assert len(transport.requests) == 1


RELAY_HOST = "headroom-remote.invalid"


@pytest.mark.parametrize("proof", [None, "0" * 64, front_relay_proof("another-token")])
def test_rust_front_relay_host_without_its_proof_is_refused(
    monkeypatch: pytest.MonkeyPatch, proof: str | None
) -> None:
    # Without the proof the relay Host is just a foreign name: a front that
    # relays a rebound page must not turn it into a trusted caller.
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, transport = _client()
    headers = {"Host": RELAY_HOST}
    if proof is not None:
        headers[FRONT_RELAY_PROOF_HEADER] = proof

    resp = client.get(_PATH, headers=headers)

    assert resp.status_code == 403
    assert transport.requests == []


def test_rust_front_relay_without_a_token_anywhere_is_a_remote_caller() -> None:
    # A token-less front (acknowledged open bind) has nothing to prove with:
    # its remote callers reach the data plane but never the local-only routes.
    client, transport = _client()

    resp = client.get(_PATH, headers={"Host": RELAY_HOST})
    admin = client.get("/debug/tasks", headers={"Host": RELAY_HOST})

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1
    assert admin.status_code == 404


def test_rust_front_relay_loads_the_dashboard_and_refuses_unverified_pages() -> None:
    # The front judges the authority the browser addressed and relays a verified
    # same-origin request without its provenance headers (the Rust half is
    # integration_browser_origin.rs). What still carries them was not verified,
    # and no header can claim otherwise.
    client, _ = _client()
    relay = {"Host": RELAY_HOST, "X-Headroom-Front-Remote": "1"}
    script = "/dashboard/static/alpine.min.js"
    rebound = {**relay, "Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "no-cors"}

    page = client.get(
        "/dashboard", headers={**relay, "Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate"}
    )
    loaded = client.get(script, headers=relay)
    refused = client.get(script, headers=rebound)
    forged = client.get(script, headers={**rebound, FRONT_RELAY_PROOF_HEADER: "1"})
    admin = client.get("/debug/tasks", headers=relay)

    assert page.status_code == 200 and script in page.text
    assert loaded.status_code == 200
    assert refused.status_code == 403
    assert forged.status_code == 403
    assert admin.status_code == 404


@pytest.mark.parametrize(
    ("path", "statuses", "payload_key"),
    [
        ("/health", {200}, "checks"),
        ("/livez", {200}, "alive"),
        # Not ready until startup has run, which this client skips.
        ("/readyz", {200, 503}, "ready"),
    ],
)
def test_health_probe_relayed_without_a_proof_still_answers(
    monkeypatch: pytest.MonkeyPatch, path: str, statuses: set[int], payload_key: str
) -> None:
    # The Rust front relays a remote monitor's probe without the token, so
    # without a proof; it gets the probe's own answer, minus local-only detail.
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, _ = _client()
    local = client.get(path)

    resp = client.get(path, headers={"Host": RELAY_HOST})

    assert resp.status_code in statuses, resp.text
    assert resp.status_code == local.status_code
    body = resp.json()
    assert body["service"] == local.json()["service"]
    assert payload_key in body
    assert "config" not in body  # operator config is for local callers only


def test_rust_front_relay_from_a_container_gateway_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A front in a container on Linux reaches this proxy from the bridge
    # gateway, not loopback; its proof stands in for the token all the same.
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, transport = _client(peer="172.17.0.1")

    resp = client.get(
        _PATH,
        headers={
            "Host": RELAY_HOST,
            "X-Headroom-Front-Remote": "1",
            FRONT_RELAY_PROOF_HEADER: front_relay_proof("proxy-token"),
        },
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1
    assert FRONT_RELAY_PROOF_HEADER not in {k.lower() for k in transport.requests[0].headers}


def test_a_caller_local_to_a_container_front_is_accepted_by_its_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The second hop of the Rust test
    # local_caller_with_the_token_is_relayed_with_the_proof_and_no_remote_marker:
    # no marker, the alias as Host, and this proxy sees the bridge gateway.
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, transport = _client(peer="172.17.0.1")
    hop = {"Host": "host.docker.internal:8787"}

    proved = client.get(
        _PATH, headers={**hop, FRONT_RELAY_PROOF_HEADER: front_relay_proof("proxy-token")}
    )
    unproved = client.get(_PATH, headers=hop)

    assert proved.status_code == 200, proved.text
    assert unproved.status_code == 401, unproved.text
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    ("announced", "token"),
    [
        ("authorization,content-type", {"Authorization": "Bearer proxy-token"}),
        # The dedicated header leaves Authorization to the provider's credential.
        (
            "authorization,content-type,x-headroom-proxy-token",
            {"Authorization": "Bearer provider-key", "X-Headroom-Proxy-Token": "proxy-token"},
        ),
    ],
    ids=["bearer", "dedicated-header"],
)
def test_an_allowed_pages_preflight_passes_the_token_gate_but_its_post_does_not(
    monkeypatch: pytest.MonkeyPatch, announced: str, token: dict[str, str]
) -> None:
    # A same-host reverse proxy keeps the public Host; the browser announces
    # the token header in a preflight, which can never carry it.
    page = "https://dashboard.example"
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", f"{page},https://proxy.example")
    client, transport = _client(base_url="http://proxy.example")
    preflight = {
        "Origin": page,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": announced,
    }
    body = _ROUTES["/v1/messages"]

    allowed = client.options("/v1/messages", headers=preflight)
    foreign = client.options("/v1/messages", headers={**preflight, "Origin": FOREIGN_ORIGIN})
    plain_options = client.options("/v1/messages", headers={"Origin": page})
    without_token = {k: v for k, v in token.items() if "proxy-token" not in v}
    unauthenticated = client.post(
        "/v1/messages", json=body, headers={"Origin": page, **without_token}
    )

    assert allowed.status_code == 200, allowed.text
    assert allowed.headers["access-control-allow-origin"] == page
    assert foreign.status_code == 403, foreign.text
    assert plain_options.status_code == 401, plain_options.text
    assert unauthenticated.status_code == 401, unauthenticated.text
    assert transport.requests == []

    authenticated = client.post(
        "/v1/messages",
        json=body,
        headers={"Origin": page, **token},
    )
    assert authenticated.status_code == 200, authenticated.text
    (sent,) = transport.requests
    assert "proxy-token" not in str(sent.headers.raw)


def test_front_relay_proof_matches_the_rust_front() -> None:
    # The same vector as relay_proof_matches_python in
    # crates/headroom-proxy/src/inbound_auth.rs: both processes must agree.
    assert (
        front_relay_proof("abc")
        == "33d9db219abd5b185118a8980948fe91930384fdf1a44fa3a964fcdb670be2e3"
    )


@pytest.mark.parametrize("host", ["host.docker.internal:8787", "host.containers.internal:8787"])
def test_rust_front_relay_to_a_container_alias_upstream_is_accepted(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    # A containerised front dialling this proxy as a container alias sends
    # that alias as Host on a WebSocket handshake, with the marker and the
    # proof (the Rust test relay_identity_for_a_container_alias_upstream).
    # The marker takes local trust away; the proof authenticates the caller.
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "abc")
    client, transport = _client()
    marked = {"Host": host, "X-Headroom-Front-Remote": "1"}

    proved = client.get(
        _PATH, headers={**marked, FRONT_RELAY_PROOF_HEADER: front_relay_proof("abc")}
    )
    unproved = client.get(_PATH, headers=marked)

    assert proved.status_code == 200, proved.text
    assert unproved.status_code == 403, unproved.text
    assert len(transport.requests) == 1


def test_rust_front_relay_with_its_proof_forwards_without_the_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, transport = _client()

    resp = client.get(
        _PATH,
        headers={"Host": RELAY_HOST, FRONT_RELAY_PROOF_HEADER: front_relay_proof("proxy-token")},
    )

    assert resp.status_code == 200, resp.text
    assert len(transport.requests) == 1
    assert FRONT_RELAY_PROOF_HEADER not in transport.requests[0].headers


def test_proxy_token_is_required_for_a_listed_non_loopback_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A same-host reverse proxy relays remote callers from loopback: its listed
    # name lets them past the Host check but not past the token.
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://dash.example")
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "proxy-token")
    client, transport = _client()

    refused = client.get(_PATH, headers={"Host": "dash.example"})
    local = client.get(_PATH)
    with_token = client.get(
        _PATH, headers={"Host": "dash.example", "X-Headroom-Proxy-Token": "proxy-token"}
    )

    assert refused.status_code == 401
    assert local.status_code == 200, local.text
    assert with_token.status_code == 200, with_token.text
    assert len(transport.requests) == 2


def test_origin_listed_only_for_cors_still_forwards_when_both_lists_are_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_WS_ORIGINS", "https://ws.example")
    monkeypatch.setenv("HEADROOM_CORS_ORIGINS", "https://dash.example")
    client, transport = _client(base_url="https://127.0.0.1:8787")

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
    client, transport = _client(base_url="https://127.0.0.1:8787", client_addr=NONLOCAL)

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
    client, transport = _client(base_url="https://127.0.0.1:8787", client_addr=NONLOCAL)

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
