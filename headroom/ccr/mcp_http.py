"""Streamable HTTP transport helpers for the Headroom MCP server."""

from __future__ import annotations

import hmac
import logging
import os
from typing import Any

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from headroom.log_safety import safe_id
from headroom.proxy.bind_policy import (
    effective_mcp_http_host,
    enforce_mcp_http_bind_policy,
    resolve_mcp_http_token,
    validate_mcp_http_token,
)
from headroom.proxy.loopback_guard import is_loopback_host

logger = logging.getLogger(__name__)

#: Extra ``Host`` values (``name:port``, comma-separated) the HTTP transport
#: accepts, for a server reached through a hostname or a reverse proxy.
ALLOWED_HOSTS_ENV = "HEADROOM_MCP_ALLOWED_HOSTS"
_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
_WILDCARD_BINDS = ("0.0.0.0", "::", "")


def _normalize_path(path: str) -> str:
    normalized = path.strip()
    if not normalized.startswith("/"):
        normalized = f"/{normalized}"
    if normalized != "/":
        normalized = normalized.rstrip("/")
    return normalized


def _bearer_token(scope: Scope) -> str | None:
    """Return the ``Authorization: Bearer <token>`` credential from raw ASGI headers."""
    for name, value in scope.get("headers") or ():
        if name.lower() != b"authorization":
            continue
        auth = value.decode("latin-1")
        if not auth.lower().startswith("bearer "):
            return None
        return auth[7:].strip() or None
    return None


class _HTTPAuthMiddleware:
    """Require the MCP bearer token from non-loopback Streamable HTTP peers.

    Loopback peers are exempt, the same trust boundary the proxy's inbound
    auth uses (and the SDK's Host/Origin transport check still runs inside
    this layer for DNS-rebinding protection). A missing ASGI ``client``
    address is not loopback, so the gate fails closed.
    """

    def __init__(self, app: Any, *, token: str) -> None:
        if not token:
            raise ValueError("MCP HTTP auth middleware requires a token")
        self.app = app
        # Pre-encode for constant-time comparison; compare_digest on str raises
        # TypeError for non-ASCII input, which would turn a 401 into a 500.
        self.token_bytes = token.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        peer = client[0] if client else None
        if is_loopback_host(peer):
            await self.app(scope, receive, send)
            return
        provided = _bearer_token(scope)
        if provided is not None and hmac.compare_digest(
            provided.encode("utf-8", "replace"), self.token_bytes
        ):
            await self.app(scope, receive, send)
            return
        logger.warning(
            "event=mcp_http_auth_rejected path=%s client=%s reason=%s",
            safe_id(scope.get("path")),
            safe_id(peer) if peer else "-",
            "missing_token" if provided is None else "bad_token",
        )
        response = JSONResponse(
            {"error": "unauthorized"},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)


class StreamableHTTPASGIApp:
    """Delegate ASGI requests to the SDK session manager."""

    def __init__(self, session_manager: StreamableHTTPSessionManager):
        self.session_manager = session_manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.session_manager.handle_request(scope, receive, send)


def transport_security_settings(host: str, port: int) -> TransportSecuritySettings:
    """Host/Origin allowlist for a server bound to ``host:port``.

    The SDK checks neither header unless it is given settings. Without the
    Host check, a page whose hostname is re-pointed at 127.0.0.1 can reach
    this server from the user's browser. A loopback or wildcard bind accepts
    the loopback names; any other bind accepts its own address. More names
    come from ``HEADROOM_MCP_ALLOWED_HOSTS``.
    """
    bare = host.strip("[]")
    bound = f"[{bare}]" if ":" in bare else bare
    if bare in _WILDCARD_BINDS or is_loopback_host(bare):
        names = list(_LOOPBACK_NAMES)
        if bare not in _WILDCARD_BINDS and bound not in names:
            names.append(bound)
    else:
        names = [bound]
    allowed_hosts = [f"{name}:{port}" for name in names]
    if port in (80, 443):
        # Clients leave a scheme-default port out of Host and Origin.
        allowed_hosts.extend(names)
    extra = [entry.strip() for entry in os.environ.get(ALLOWED_HOSTS_ENV, "").split(",")]
    allowed_hosts.extend(entry for entry in extra if entry)
    if bare in _WILDCARD_BINDS and not any(extra):
        logger.warning(
            "MCP HTTP server bound to %s accepts only loopback Host headers; "
            "set %s=<name:port,...> for the names remote clients use",
            host or "all interfaces",
            ALLOWED_HOSTS_ENV,
        )
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=[
            f"{scheme}://{allowed}" for allowed in allowed_hosts for scheme in ("http", "https")
        ],
    )


def create_streamable_http_session_manager(
    server: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8788,
    token: str | None = None,
) -> StreamableHTTPSessionManager:
    """Build the SDK session manager for an existing MCP server bound to ``host:port``.

    A non-loopback bind with no token (``token`` or ``HEADROOM_MCP_TOKEN``)
    raises :class:`~headroom.proxy.bind_policy.OpenBindRefused` unless the open
    bind is acknowledged via ``HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1``. The
    resolved token is carried to :func:`create_streamable_http_app`, which
    enables its auth middleware even when the caller passes no ``token`` there.
    """
    effective_host = effective_mcp_http_host(host)
    resolved_token = enforce_mcp_http_bind_policy(effective_host, token)
    session_manager = StreamableHTTPSessionManager(
        app=server.server,
        security_settings=transport_security_settings(effective_host, port),
    )
    session_manager._headroom_mcp_token = resolved_token  # type: ignore[attr-defined]
    return session_manager


def create_streamable_http_app(
    session_manager: StreamableHTTPSessionManager,
    *,
    path: str,
    debug: bool = False,
    token: str | None = None,
) -> Starlette:
    """Build the Starlette app that exposes the MCP server over HTTP.

    With ``token`` (or ``HEADROOM_MCP_TOKEN``) set — or a token resolved by
    :func:`create_streamable_http_session_manager` — non-loopback callers must
    send ``Authorization: Bearer <token>``; loopback callers are exempt.
    """
    streamable_http_app = StreamableHTTPASGIApp(session_manager)
    # An explicit app token wins, then the token the session manager froze at
    # bind time, then the environment.
    explicit_token = (token or "").strip()
    if explicit_token:
        auth_token: str | None = validate_mcp_http_token(explicit_token)
    else:
        auth_token = (
            getattr(session_manager, "_headroom_mcp_token", None) or resolve_mcp_http_token()
        )
    middleware = (
        [Middleware(_HTTPAuthMiddleware, token=auth_token)] if auth_token is not None else []
    )
    # Serve both slash variants. Starlette's slash redirect builds its Location
    # from the backend's own scheme, so behind a TLS-terminating proxy it would
    # send clients, and their bearer token, to a plain http:// URL.
    route_path = _normalize_path(path)
    route_paths = [route_path] if route_path == "/" else [route_path, f"{route_path}/"]
    return Starlette(
        debug=debug,
        routes=[
            Route(
                route,
                endpoint=streamable_http_app,
                methods=["GET", "POST", "DELETE", "OPTIONS"],
            )
            for route in route_paths
        ],
        middleware=middleware,
        lifespan=lambda app: session_manager.run(),
    )


async def serve_streamable_http(
    server: Any,
    *,
    host: str,
    port: int,
    path: str,
    debug: bool = False,
    token: str | None = None,
) -> None:
    """Serve the MCP server over Streamable HTTP with uvicorn."""
    import uvicorn

    effective_host = effective_mcp_http_host(host)
    if not is_loopback_host(effective_host) and resolve_mcp_http_token(token) is not None:
        logger.warning(
            "event=mcp_http_plaintext_bearer host=%s — MCP bearer tokens travel over "
            "plain HTTP when clients connect directly; put a TLS-terminating proxy or "
            "private network in front, or bind loopback.",
            effective_host,
        )
    session_manager = create_streamable_http_session_manager(
        server, host=effective_host, port=port, token=token
    )
    starlette_app = create_streamable_http_app(session_manager, path=path, debug=debug)
    config = uvicorn.Config(
        starlette_app,
        host=effective_host,
        port=port,
        log_level="debug" if debug else "warning",
        # The auth middleware trusts scope["client"]; ProxyHeadersMiddleware
        # rewrites it from X-Forwarded-For when FORWARDED_ALLOW_IPS is broad,
        # which would let a remote caller claim loopback and skip the token.
        # Keep the raw TCP peer, matching the proxy server's own uvicorn config.
        proxy_headers=False,
    )
    uvicorn_server = uvicorn.Server(config)
    await uvicorn_server.serve()
