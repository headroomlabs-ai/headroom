"""Contract tests for the Headroom Streamable HTTP MCP transport."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("mcp")

# MCP SDK 2 clients take an httpx2 client (a dependency of the SDK itself).
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from headroom.ccr import mcp_http
from headroom.ccr.mcp_http import (
    create_streamable_http_app,
    create_streamable_http_session_manager,
)
from headroom.ccr.mcp_server import create_ccr_mcp_server
from headroom.exceptions import ConfigurationError

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_streamable_http_initialize_and_list_tools() -> None:
    server = create_ccr_mcp_server()
    session_manager = create_streamable_http_session_manager(server)
    app = create_streamable_http_app(session_manager, path="/mcp")
    transport = httpx2.ASGITransport(app=app)
    # SDK 2's client no longer yields a session-id getter; read the header instead.
    session_ids: list[str] = []

    async def record_session_id(response: httpx2.Response) -> None:
        if session_id := response.headers.get("mcp-session-id"):
            session_ids.append(session_id)

    async with session_manager.run():
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8788",
            event_hooks={"response": [record_session_id]},
        ) as http_client:
            async with streamable_http_client(
                "http://127.0.0.1:8788/mcp",
                http_client=http_client,
                terminate_on_close=False,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    initialize_result = await session.initialize()
                    list_tools_result = await session.list_tools()

    tool_names = [tool.name for tool in list_tools_result.tools]
    assert initialize_result.protocol_version
    assert session_ids
    assert "headroom_compress" in tool_names
    assert "headroom_retrieve" in tool_names
    assert "headroom_stats" in tool_names


_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}


async def _post_initialize(
    app: Any,
    base_url: str,
    headers: dict[str, str] | list[tuple[bytes, bytes]],
    *,
    client: tuple[str, int] | None = ("127.0.0.1", 123),
    path: str = "/mcp",
) -> httpx2.Response:
    transport = httpx2.ASGITransport(app=app, client=client)  # type: ignore[arg-type]
    merged = httpx2.Headers({"Accept": "application/json, text/event-stream"})
    merged.update(headers)
    async with httpx2.AsyncClient(transport=transport, base_url=base_url) as http_client:
        return await http_client.post(path, json=_INITIALIZE, headers=merged)


@pytest.mark.parametrize(
    ("base_url", "headers", "status"),
    [
        # A page whose hostname now resolves to 127.0.0.1: Host names that page.
        ("http://page.example:8788", {"Origin": "http://page.example:8788"}, 421),
        # Right Host, but the request comes from another page's script.
        ("http://127.0.0.1:8788", {"Origin": "https://page.example"}, 403),
    ],
)
async def test_streamable_http_refuses_foreign_host_or_origin(
    base_url: str, headers: dict[str, str], status: int
) -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="127.0.0.1", port=8788
    )
    app = create_streamable_http_app(session_manager, path="/mcp")

    async with session_manager.run():
        response = await _post_initialize(app, base_url, headers)

    assert response.status_code == status
    assert "mcp-session-id" not in response.headers


async def test_streamable_http_accepts_configured_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_MCP_ALLOWED_HOSTS", "mcp.internal:8788")
    monkeypatch.setenv("HEADROOM_MCP_TOKEN", "test-token")
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788
    )
    app = create_streamable_http_app(session_manager, path="/mcp")

    async with session_manager.run():
        configured = await _post_initialize(app, "http://mcp.internal:8788", {})
        loopback = await _post_initialize(app, "http://localhost:8788", {})
        other = await _post_initialize(app, "http://other.internal:8788", {})

    assert configured.status_code == 200, configured.text
    assert loopback.status_code == 200, loopback.text
    assert other.status_code == 421


@pytest.mark.parametrize(
    ("host", "port", "base_url"),
    [
        ("127.0.0.1", 80, "http://localhost"),
        ("[::1]", 8788, "http://[::1]:8788"),
        ("127.0.0.2", 8788, "http://127.0.0.2:8788"),
    ],
)
async def test_streamable_http_accepts_loopback_as_clients_address_it(
    host: str, port: int, base_url: str
) -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host=host, port=port
    )
    app = create_streamable_http_app(session_manager, path="/mcp")

    async with session_manager.run():
        response = await _post_initialize(app, base_url, {"Origin": base_url})

    assert response.status_code == 200, response.text


MCP_TOKEN = "s3cr3t-mcp-token"


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "mcp.internal"])
async def test_non_loopback_bind_without_token_is_refused(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.delenv("HEADROOM_MCP_TOKEN", raising=False)
    monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
    with pytest.raises(ConfigurationError) as exc_info:
        create_streamable_http_session_manager(create_ccr_mcp_server(), host=host, port=8788)
    message = str(exc_info.value)
    assert "Refusing to bind" in message
    assert "HEADROOM_MCP_TOKEN" in message
    assert "HEADROOM_ALLOW_UNAUTHENTICATED_BIND" in message


async def test_acknowledged_open_bind_serves_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HEADROOM_MCP_TOKEN", raising=False)
    monkeypatch.setenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", "1")
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788
    )
    app = create_streamable_http_app(session_manager, path="/mcp")

    async with session_manager.run():
        response = await _post_initialize(
            app, "http://127.0.0.1:8788", {}, client=("10.0.0.5", 4321)
        )

    assert response.status_code == 200, response.text


async def test_non_loopback_peer_requires_bearer_token() -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788, token=MCP_TOKEN
    )
    app = create_streamable_http_app(session_manager, path="/mcp", token=MCP_TOKEN)
    remote = ("10.0.0.5", 4321)

    async with session_manager.run():
        missing = await _post_initialize(app, "http://127.0.0.1:8788", {}, client=remote)
        wrong = await _post_initialize(
            app, "http://127.0.0.1:8788", {"Authorization": "Bearer wrong"}, client=remote
        )
        non_ascii = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            [(b"authorization", "Bearer töken".encode("latin-1"))],
            client=remote,
        )
        accepted = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            {"Authorization": f"Bearer {MCP_TOKEN}"},
            client=remote,
        )

    for rejected in (missing, wrong, non_ascii):
        assert rejected.status_code == 401
        assert rejected.headers.get("www-authenticate") == "Bearer"
        assert "mcp-session-id" not in rejected.headers
    assert accepted.status_code == 200, accepted.text
    assert "mcp-session-id" in accepted.headers


async def test_session_manager_token_enforces_auth_without_app_token() -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788, token=MCP_TOKEN
    )
    app = create_streamable_http_app(session_manager, path="/mcp")
    remote = ("10.0.0.5", 4321)

    async with session_manager.run():
        missing = await _post_initialize(app, "http://127.0.0.1:8788", {}, client=remote)
        accepted = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            {"Authorization": f"Bearer {MCP_TOKEN}"},
            client=remote,
        )

    assert missing.status_code == 401
    assert accepted.status_code == 200, accepted.text


async def test_manager_token_wins_over_different_env_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_MCP_TOKEN", "old-env-token")
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788, token="new-token"
    )
    app = create_streamable_http_app(session_manager, path="/mcp")
    remote = ("10.0.0.5", 4321)

    async with session_manager.run():
        old = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            {"Authorization": "Bearer old-env-token"},
            client=remote,
        )
        accepted = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            {"Authorization": "Bearer new-token"},
            client=remote,
        )

    assert old.status_code == 401
    assert accepted.status_code == 200, accepted.text


async def test_serve_empty_host_binds_loopback_not_wildcard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeConfig:
        def __init__(
            self, app: Any, *, host: str, port: int, log_level: str, proxy_headers: bool
        ) -> None:
            del app, port, log_level
            captured["host"] = host
            captured["proxy_headers"] = proxy_headers

    class FakeServer:
        def __init__(self, config: Any) -> None:
            del config

        async def serve(self) -> None:
            captured["served"] = True

    monkeypatch.setitem(
        sys.modules, "uvicorn", SimpleNamespace(Config=FakeConfig, Server=FakeServer)
    )
    await mcp_http.serve_streamable_http(create_ccr_mcp_server(), host="", port=8788, path="/mcp")

    assert captured == {"host": "127.0.0.1", "proxy_headers": False, "served": True}


def test_invalid_app_token_is_rejected_before_start() -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="127.0.0.1", port=8788
    )
    with pytest.raises(ConfigurationError):
        create_streamable_http_app(session_manager, path="/mcp", token="team€2026")


def test_invalid_env_token_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.proxy.bind_policy import resolve_mcp_http_token

    monkeypatch.setenv("HEADROOM_MCP_TOKEN", "team€2026")
    with pytest.raises(ConfigurationError):
        resolve_mcp_http_token()


def test_whitespace_token_falls_back_to_env() -> None:
    from headroom.proxy.bind_policy import resolve_mcp_http_token

    assert resolve_mcp_http_token("   ", environ={"HEADROOM_MCP_TOKEN": " secret "}) == "secret"


async def test_loopback_peer_is_exempt_on_non_loopback_bind() -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788, token=MCP_TOKEN
    )
    app = create_streamable_http_app(session_manager, path="/mcp", token=MCP_TOKEN)

    async with session_manager.run():
        response = await _post_initialize(app, "http://127.0.0.1:8788", {})

    assert response.status_code == 200, response.text


async def test_missing_peer_address_is_not_treated_as_loopback() -> None:
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788, token=MCP_TOKEN
    )
    app = create_streamable_http_app(session_manager, path="/mcp", token=MCP_TOKEN)

    async with session_manager.run():
        response = await _post_initialize(app, "http://127.0.0.1:8788", {}, client=None)

    assert response.status_code == 401


async def test_env_token_protects_non_loopback_peer_and_keeps_host_origin_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_MCP_TOKEN", "env-secret")
    monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788
    )
    app = create_streamable_http_app(session_manager, path="/mcp")
    remote = ("10.0.0.5", 4321)

    async with session_manager.run():
        missing = await _post_initialize(app, "http://127.0.0.1:8788", {}, client=remote)
        accepted = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            {"Authorization": "Bearer env-secret"},
            client=remote,
        )
        foreign_origin = await _post_initialize(
            app,
            "http://127.0.0.1:8788",
            {"Authorization": "Bearer env-secret", "Origin": "https://page.example"},
            client=remote,
        )

    assert missing.status_code == 401
    assert accepted.status_code == 200, accepted.text
    assert foreign_origin.status_code == 403


@pytest.mark.parametrize("configured_path", ["/mcp", "/mcp/"])
@pytest.mark.parametrize("request_path", ["/mcp", "/mcp/"])
async def test_both_slash_variants_are_served_behind_tls_termination(
    monkeypatch: pytest.MonkeyPatch, configured_path: str, request_path: str
) -> None:
    """A slash redirect would name the backend's http:// scheme and leak the token."""
    monkeypatch.setenv("HEADROOM_MCP_ALLOWED_HOSTS", "mcp.example")
    session_manager = create_streamable_http_session_manager(
        create_ccr_mcp_server(), host="0.0.0.0", port=8788, token=MCP_TOKEN
    )
    app = create_streamable_http_app(session_manager, path=configured_path)
    # The proxy's own address is the peer; the forwarded loopback is not trusted.
    proxy = ("10.0.0.5", 4321)
    forwarded = {"X-Forwarded-Proto": "https", "X-Forwarded-For": "127.0.0.1"}

    async with session_manager.run():
        missing = await _post_initialize(
            app, "http://mcp.example", forwarded, client=proxy, path=request_path
        )
        accepted = await _post_initialize(
            app,
            "http://mcp.example",
            {**forwarded, "Authorization": f"Bearer {MCP_TOKEN}"},
            client=proxy,
            path=request_path,
        )

    assert missing.status_code == 401
    assert accepted.status_code == 200, (accepted.status_code, accepted.headers.get("location"))
    assert "mcp-session-id" in accepted.headers
