"""Tests for the SSRF upstream guard (WEB-01).

All cases use IP literals or ``localhost`` so no external network is required.
"""

from __future__ import annotations

import contextlib
import errno
import ipaddress
import logging
import os
import re
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import anyio
import httpcore
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from headroom.proxy.server import ProxyConfig, create_app
from headroom.proxy.upstream_guard import is_safe_upstream_url


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "http://127.0.0.1:8080/admin",  # loopback
        "http://10.0.0.1:8080/",  # RFC1918
        "http://192.168.1.10/",  # RFC1918
        "http://172.16.0.1/",  # RFC1918
        "https://localhost/v1",  # resolves to loopback
        "http://[::1]/",  # IPv6 loopback
        "ftp://example.com/",  # non-http(s)/ws scheme
        "not-a-url",
        "",
    ],
)
def test_blocks_internal_and_invalid(url: str) -> None:
    assert is_safe_upstream_url(url) is False


@pytest.mark.parametrize(
    "url",
    [
        "https://8.8.8.8/v1",
        "https://1.1.1.1/",
        "wss://9.9.9.9/rt",
        # NAT64 well-known prefix embedding 8.8.8.8: the translator delivers it there.
        "https://[64:ff9b::808:808]/v1",
    ],
)
def test_allows_public(url: str) -> None:
    assert is_safe_upstream_url(url) is True


@pytest.mark.parametrize(
    ("label", "url"),
    [
        # RFC 6598 shared address space: `is_private` does not flag it, but it
        # routes to ISP and cloud-internal infrastructure.
        ("shared address space", "http://100.64.0.1/"),
        ("shared address space top", "http://100.127.255.254/"),
        ("benchmarking", "http://198.18.0.1/"),
        ("TEST-NET-1", "http://192.0.2.1/"),
        ("TEST-NET-3", "http://203.0.113.1/"),
        ("reserved 240/4", "http://240.0.0.1/"),
        ("IETF protocol assignments", "http://192.0.0.1/"),
        # IPv6 forms that embed an internal IPv4 address.
        ("6to4 embedding loopback", "http://[2002:7f00:1::]/"),
        ("6to4 embedding RFC1918", "http://[2002:a00:1::]/"),
        ("NAT64 embedding loopback", "http://[64:ff9b::7f00:1]/"),
        ("NAT64 embedding RFC1918", "http://[64:ff9b::a00:1]/"),
        ("NAT64 embedding metadata", "http://[64:ff9b::a9fe:a9fe]/"),
        ("NAT64 local-use prefix", "http://[64:ff9b:1::7f00:1]/"),
        # Local-use embedding depends on the operator's prefix length, so the
        # low 32 bits are not reliably the destination: never unwrapped.
        ("NAT64 local-use prefix embedding a public IPv4", "http://[64:ff9b:1::808:808]/"),
        ("teredo", "http://[2001:0::7f00:1]/"),
        ("IPv4-mapped metadata", "http://[::ffff:169.254.169.254]/"),
        ("IPv4-mapped loopback", "http://[::ffff:127.0.0.1]/"),
        # Credential-prefix confusion: the authority is what counts.
        ("userinfo before loopback", "http://api.openai.com@127.0.0.1/"),
    ],
)
def test_blocks_non_globally_routable_and_embedded_forms(label: str, url: str) -> None:
    assert is_safe_upstream_url(url) is False, label


@pytest.mark.parametrize(
    "url",
    [
        "http://[2002:a9fe:a9fe::]/",  # embeds 169.254.169.254
        "http://[2002:a00:1::]/",  # embeds 10.0.0.1
        "http://[2002:7f00:1::]/",  # embeds 127.0.0.1
    ],
)
def test_6to4_is_refused_without_the_stdlib_tables(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """Python releases before the 2024 `ipaddress` table fix call 2002::/16 global.

    Simulate such a release so the guard is shown not to depend on it.
    """
    import ipaddress

    real_is_global = ipaddress.IPv6Address.is_global
    real_is_private = ipaddress.IPv6Address.is_private
    six_to_four = ipaddress.IPv6Network("2002::/16")

    def old_is_global(self: ipaddress.IPv6Address) -> bool:
        return True if self in six_to_four else real_is_global.fget(self)  # type: ignore[attr-defined]

    def old_is_private(self: ipaddress.IPv6Address) -> bool:
        return False if self in six_to_four else real_is_private.fget(self)  # type: ignore[attr-defined]

    monkeypatch.setattr(ipaddress.IPv6Address, "is_global", property(old_is_global))
    monkeypatch.setattr(ipaddress.IPv6Address, "is_private", property(old_is_private))

    assert is_safe_upstream_url(url) is False


def test_multicast_is_still_blocked() -> None:
    """`is_global` is True for multicast, so the category checks must remain."""
    assert is_safe_upstream_url("http://224.0.0.1/") is False


def test_dns_failure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_resolution(*args: object, **kwargs: object) -> list[object]:
        raise socket.gaierror("temporary failure")

    monkeypatch.setattr(socket, "getaddrinfo", fail_resolution)
    assert is_safe_upstream_url("https://temporarily-unresolved.example/v1") is False


def test_allowlist_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "api.internal.example, https://llm.corp:8443")
    # Allowlisted hosts pass — including internal ones the operator opted into,
    # without a DNS lookup.
    assert is_safe_upstream_url("https://api.internal.example/v1") is True
    assert is_safe_upstream_url("https://llm.corp:8443/v1") is True
    # URL entries are exact origins, not implicit host-wide grants.
    assert is_safe_upstream_url("https://llm.corp:22/v1") is False
    assert is_safe_upstream_url("http://llm.corp:8443/v1") is False
    assert is_safe_upstream_url("https://llm.corp/v1") is False
    # Anything not on the list is rejected in allowlist mode, even public hosts.
    assert is_safe_upstream_url("https://8.8.8.8/v1") is False
    assert is_safe_upstream_url("https://api.openai.com/v1") is False


# ---------------------------------------------------------------------------
# Enforcement at the sinks (CVE-2026-77775).
#
# The tests above cover `is_safe_upstream_url` in isolation. They passed while
# `/v1/alpha/search` still forwarded to any caller-named host, because nothing
# asserted the guard was actually *reached*. `select_passthrough_base_url`
# returns the `x-headroom-base-url` value whenever an `api-key` header is
# present -- both attacker-supplied -- so every caller of it is a sink.
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _InternalService:
    """Stands in for an internal host the caller should never be able to reach."""

    def __init__(self) -> None:
        self.hits: list[str] = []
        self.headers: list[dict[str, str]] = []
        self.port = _free_port()
        hits = self.hits
        seen_headers = self.headers

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                hits.append(self.path)
                seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                body = b'{"secret":"internal-only"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            # Every method a route might forward with, so a forwarded PUT or
            # DELETE is recorded rather than answered 501 and missed.
            do_GET = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_POST  # noqa: N815

            def do_HEAD(self) -> None:  # noqa: N802
                hits.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                return

        self._server = HTTPServer(("127.0.0.1", self.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _InternalService:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _app(**overrides: object):  # noqa: ANN202
    return create_app(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            **overrides,  # type: ignore[arg-type]
        )
    )


def test_alpha_search_rejects_a_caller_named_loopback_upstream() -> None:
    """The route that shipped unguarded. 400, and the host is never contacted."""
    with _InternalService() as internal, TestClient(_app()) as client:
        response = client.post(
            "/v1/alpha/search",
            headers={
                "api-key": "attacker-supplied",
                "Authorization": "Bearer client-token",
                "x-headroom-base-url": internal.url,
            },
            json={"query": "x"},
        )

    assert response.status_code == 400
    assert internal.hits == [], "proxy forwarded to a loopback address"
    assert "internal-only" not in response.text


# A body most provider handlers accept, so a route that validates its body
# before resolving the upstream is still driven past that check. ``request``
# is the Cloud Code Assist envelope (``/v1internal:streamGenerateContent``).
_CONTENTS = [{"role": "user", "parts": [{"text": "x"}]}]
_PROVIDER_SHAPED_BODY = {
    "model": "gpt-4o-mini",
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "x"}],
    "input": "x",
    "contents": _CONTENTS,
    "query": "x",
    "project": "probe",
    "request": {"contents": _CONTENTS},
}
_PROBE_BODIES = ({"q": "x"}, _PROVIDER_SHAPED_BODY)
_BODY_METHODS = {"POST", "PUT", "PATCH"}
_UNLOCK_HEADERS = ({"api-key": "x"}, {"x-goog-api-key": "x"})

# Path parameters that pick a handler: each Vertex publisher has its own
# (Gemini for google, the Anthropic handler for anthropic, passthrough for the
# rest), so every one is probed. Any other parameter is filled with "probe".
_PATH_PARAM_VALUES: dict[str, tuple[str, ...]] = {
    "api_version": ("v1",),
    "location": ("us-central1",),
    "publisher": ("google", "anthropic", "probe"),
}


def _expand_path(path: str) -> list[str]:
    """Every concrete path for a route template, one per parameter combination."""
    paths = [path]
    for name in re.findall(r"\{([^}:]+)(?::[^}]*)?\}", path):
        pattern = re.compile(r"\{" + re.escape(name) + r"(?::[^}]*)?\}")
        values = _PATH_PARAM_VALUES.get(name, ("probe",))
        paths = [pattern.sub(value, p, count=1) for p in paths for value in values]
    return paths


def _route_probes(app: FastAPI) -> tuple[set[tuple[str, str]], set[str]]:
    """Every (method, path) of the HTTP routes, and every WebSocket path."""
    http: set[tuple[str, str]] = set()
    websocket: set[str] = set()
    for route in app.routes:
        template = getattr(route, "path", None)
        if not template:
            continue
        for path in _expand_path(template):
            if isinstance(route, WebSocketRoute):
                websocket.add(path)
                continue
            for method in getattr(route, "methods", None) or ():
                http.add((method, path))
    return http, websocket


def _ip(host: object) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    text = host.decode() if isinstance(host, bytes) else str(host)
    try:
        return ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return None


def _is_loopback(host: object) -> bool:
    if host in (None, "localhost", b"localhost"):
        return True
    ip = _ip(host)
    return ip is not None and ip.is_loopback


_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


_BLOCKED = "outbound network blocked in test"
# The first frame of a Responses WebSocket session; the handlers that accept
# before dialing pick their upstream when it arrives.
_WS_FIRST_FRAME = {"type": "response.create", "response": {"model": "gpt-5", "input": "x"}}
_WS_MAX_FRAMES = 20
# Each WebSocket probe must close within this, handshake and frames included: a
# socket that goes silent fails the sweep naming its route instead of hanging.
_WS_PROBE_DEADLINE_SECONDS = 10.0


def _expected_ws_close(exc: WebSocketDisconnect, frames: list[str]) -> bool:
    """A policy refusal, or a failed dial to the blocked default upstream.

    A handler that dials at the handshake closes 1011; one that accepted first
    reports the failed dial in an error frame and then closes normally. An
    origin refusal is not expected: the probes send no Origin, and a probe
    stopped there would never reach the upstream choice it is meant to test.
    """
    if exc.code == 1008:
        return exc.reason != "origin not allowed"
    if exc.code == 1000:
        return any('"type": "error"' in f and _BLOCKED in f for f in frames)
    return (exc.code, exc.reason) == (1011, "upstream connection failed")


def _probe_websocket(
    client: TestClient,
    path: str,
    headers: dict[str, str],
    deadline_seconds: float = _WS_PROBE_DEADLINE_SECONDS,
) -> str | None:
    """Open ``path``, send one frame and read to the close; describe a failure.

    A policy refusal or a failed dial to the blocked default upstream is
    expected and returns None. Any other close, a socket left open past the
    frame cap, or one silent past the deadline (before or after accepting)
    returns a description naming the route. A handler crash is re-raised by
    the test client.
    """
    deadline = time.monotonic() + deadline_seconds
    frames: list[str] = []
    stalled = accepted = False
    session = client.websocket_connect(path, headers=headers)

    def receive() -> Any:
        async def receive_by_deadline() -> Any:
            with anyio.fail_after(max(deadline - time.monotonic(), 0)):
                return await session._send_rx.receive()

        nonlocal stalled
        try:
            return session.portal.call(receive_by_deadline)
        except TimeoutError:
            stalled = True
            raise

    # The session's own receive has no timeout, and entering the session waits
    # in it for the handler to accept or close. Replacing it before entering
    # puts the handshake under the same deadline as the frames.
    session.receive = receive  # type: ignore[method-assign]
    try:
        with session as ws:
            accepted = True
            ws.send_json(_WS_FIRST_FRAME)
            for _ in range(_WS_MAX_FRAMES):
                frames.append(ws.receive_text())
    except Exception as exc:
        # Leaving a stalled session cancels or disconnects the waiting handler,
        # and whatever it raises then can surface here in place of the timeout;
        # the stall is the failure to report.
        if stalled:
            waited = f"within {deadline_seconds:g}s"
            if not accepted:
                return f"{path}: handshake neither accepted nor closed {waited}"
            return f"{path}: no frame or close {waited} after {len(frames)} frames"
        if not isinstance(exc, WebSocketDisconnect):
            raise
        if _expected_ws_close(exc, frames):
            return None
        return f"{path}: {exc.code} {exc.reason!r} {frames}"
    return f"{path}: still open after {len(frames)} frames"


def _block_outbound_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Refuse every non-loopback name lookup and connect, and record the attempts.

    A probe that falls through to a provider's default upstream then fails at
    once instead of waiting on a live host, and nothing leaves the machine.
    Inherited proxy settings are cleared too: with ``HTTPS_PROXY`` set, a
    client would dial the (refused) proxy instead of a loopback target, so a
    route that forwards to the stand-in would go unseen.
    """
    refused: list[str] = []
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        # An IP literal resolves locally; only a name lookup reaches DNS.
        if _ip(host) is None and not _is_loopback(host):
            refused.append(f"dns:{host}")
            raise socket.gaierror(socket.EAI_NONAME, _BLOCKED)
        return real_getaddrinfo(host, *args, **kwargs)

    def _check(address: object) -> None:
        # Non-tuple addresses are AF_UNIX paths: local by definition.
        host = address[0] if isinstance(address, tuple) else None
        if not _is_loopback(host):
            refused.append(f"connect:{host}")
            raise OSError(errno.ENETUNREACH, _BLOCKED)

    def connect(self: socket.socket, address: Any) -> None:
        _check(address)
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        _check(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    for name in _PROXY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    # LiteLLM would otherwise fetch its price map at app startup.
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    # Prove the blocker is installed before any probe runs: a TEST-NET-1
    # connect and a name lookup must both be refused and recorded.
    with pytest.raises(OSError, match="blocked in test"):
        socket.create_connection(("192.0.2.1", 9), timeout=1)
    with pytest.raises(socket.gaierror, match="blocked in test"):
        socket.getaddrinfo("blocked.example", 443)
    assert refused == ["connect:192.0.2.1", "dns:blocked.example"]
    refused.clear()
    return refused


@pytest.fixture
def no_outbound_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return _block_outbound_network(monkeypatch)


@pytest.mark.usefixtures("no_outbound_network")
def test_no_route_forwards_to_a_loopback_upstream() -> None:
    """Sweep the whole route table -- the guard must hold everywhere.

    This is the generalisation of the fix: a future route that resolves a
    caller-named upstream without validating it fails here rather than in a
    CVE. Every method a route accepts is tried, body-carrying methods with a
    provider-shaped body as well as a minimal one, every Vertex publisher, and
    WebSocket routes are opened too. Outbound network is blocked, so a probe
    that reaches a provider's default upstream fails fast and stays local.
    """
    app = _app(connect_timeout_seconds=1, retry_max_attempts=1)
    http_probes, ws_probes = _route_probes(app)

    assert len(http_probes) > 50, "route discovery found suspiciously few routes"
    assert {method for method, _ in http_probes} >= {"GET", "POST", "PUT", "DELETE"}
    assert any("/publishers/google/" in path for _, path in http_probes)
    assert any("/publishers/anthropic/" in path for _, path in http_probes)
    assert ws_probes, "route discovery found no WebSocket routes"

    # Route errors are not the subject: a 500 is a response like any other,
    # and only a hit on the internal service fails the sweep.
    unexpected_closes: list[str] = []
    with _InternalService() as internal:
        with TestClient(app, raise_server_exceptions=False) as client:
            for method, path in sorted(http_probes):
                bodies = _PROBE_BODIES if method in _BODY_METHODS else (None,)
                for unlock in _UNLOCK_HEADERS:
                    headers = {**unlock, "x-headroom-base-url": internal.url}
                    for body in bodies:
                        client.request(method, path, headers=headers, json=body)

            # Some WebSocket handlers dial their upstream at the handshake, others
            # accept first and dial on the first client frame. So each probe sends
            # one frame and reads until the server closes, within a deadline.
            for path in sorted(ws_probes):
                for unlock in _UNLOCK_HEADERS:
                    headers = {**unlock, "x-headroom-base-url": internal.url}
                    failure = _probe_websocket(client, path, headers)
                    if failure:
                        unexpected_closes.append(failure)
        # Read after the client exits: leaving it joins the app's portal, so a
        # handler still forwarding after a probe returned has finished by now.
        reached = list(internal.hits)

    assert reached == [], f"routes forwarded to a loopback upstream: {reached}"
    assert unexpected_closes == [], f"WebSocket probes closed unexpectedly: {unexpected_closes}"


def test_a_silent_websocket_fails_the_probe_within_its_deadline() -> None:
    """An accepted socket that reads the first frame and then waits must not hang."""
    app = FastAPI()

    @app.websocket("/v1/silent")
    async def silent(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.receive_text()
        await websocket.receive_text()  # never sent: the probe only sends one

    started = time.monotonic()
    with TestClient(app) as client:
        failure = _probe_websocket(client, "/v1/silent", {}, deadline_seconds=0.5)

    assert failure == "/v1/silent: no frame or close within 0.5s after 0 frames"
    assert time.monotonic() - started < 5


def test_a_websocket_that_never_accepts_fails_the_probe_within_its_deadline() -> None:
    """A handler waiting before it accepts or closes must not hang the handshake."""
    app = FastAPI()

    @app.websocket("/v1/never-accepts")
    async def never_accepts(websocket: WebSocket) -> None:
        # Bounded so a probe without a handshake deadline fails instead of hanging.
        with anyio.move_on_after(4):
            await anyio.Event().wait()
        await websocket.close()

    started = time.monotonic()
    with TestClient(app) as client:
        failure = _probe_websocket(client, "/v1/never-accepts", {}, deadline_seconds=0.5)

    assert failure == "/v1/never-accepts: handshake neither accepted nor closed within 0.5s"
    assert time.monotonic() - started < 3


def test_sweep_blocker_ignores_an_inherited_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """An inherited HTTPS_PROXY must not route loopback probes to a refused proxy."""
    for name in _PROXY_ENV_VARS:
        monkeypatch.setenv(name, "http://10.0.0.1:3128")
    _block_outbound_network(monkeypatch)
    inherited = [n for v in _PROXY_ENV_VARS for n in (v, v.lower()) if n in os.environ]
    assert inherited == [], f"proxy settings left in place: {inherited}"

    with _InternalService() as internal, httpx.Client() as client:
        assert client.get(internal.url + "/via-env").status_code == 200

    assert internal.hits == ["/via-env"]


_GATEWAY = "my-resource.openai.azure.com"


@pytest.fixture
def bundled_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep app startup off the network: LiteLLM reads its bundled price map."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")


@pytest.mark.parametrize("auth", [{"api-key": "x"}, {"Authorization": "Bearer client-token"}])
def test_alpha_search_dials_the_override_it_checked(
    monkeypatch: pytest.MonkeyPatch, bundled_pricing: None, auth: dict[str, str]
) -> None:
    """One resolution, and its answer is the destination.

    The gateway name resolves publicly once and then stops resolving. A second
    lookup after the route's check must not happen: when it did, its failure
    sent the caller's request and credential to the configured provider.
    """
    from fastapi.responses import JSONResponse

    from headroom.proxy.server import HeadroomProxy

    lookups: list[object] = []
    real_getaddrinfo = socket.getaddrinfo

    def resolve_once(host: object, *args: object, **kwargs: object) -> list[object]:
        if host != _GATEWAY:
            return real_getaddrinfo(host, *args, **kwargs)  # type: ignore[arg-type]
        lookups.append(host)
        if len(lookups) > 1:
            raise socket.gaierror(socket.EAI_NONAME, "no longer resolves")
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("20.10.10.10", 443))]

    forwarded: list[str] = []

    async def fake_passthrough(self, request, base_url, *args, **kwargs):  # type: ignore[no-untyped-def]
        forwarded.append(base_url)
        return JSONResponse({})

    monkeypatch.setattr(socket, "getaddrinfo", resolve_once)
    monkeypatch.setattr(HeadroomProxy, "handle_passthrough", fake_passthrough)
    headers = {**auth, "x-headroom-base-url": f"https://{_GATEWAY}/"}
    with TestClient(_app()) as client:
        response = client.post("/v1/alpha/search", headers=headers, json={"q": "x"})

    assert response.status_code == 200
    assert forwarded == [f"https://{_GATEWAY}"]
    assert lookups == [_GATEWAY]


@pytest.mark.parametrize("auth", [{"api-key": "x"}, {"Authorization": "Bearer client-token"}])
def test_alpha_search_forwards_to_the_checked_override_through_the_real_handler(
    monkeypatch: pytest.MonkeyPatch, bundled_pricing: None, auth: dict[str, str]
) -> None:
    """The real passthrough handler delivers the request, and its credential, there."""
    # The gateway is on loopback and must be dialled directly. Clearing the
    # proxy variables is not enough: without them httpx falls back to the
    # system proxy settings (macOS, Windows), so loopback is also exempted.
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost,::1")
    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "127.0.0.1")
    unreachable_provider = f"http://127.0.0.1:{_free_port()}"
    with (
        _InternalService() as gateway,
        TestClient(_app(openai_api_url=unreachable_provider)) as client,
    ):
        response = client.post(
            "/v1/alpha/search",
            headers={**auth, "x-headroom-base-url": gateway.url},
            json={"q": "x"},
        )
        hits, received = list(gateway.hits), list(gateway.headers)

    assert response.status_code == 200
    assert hits == ["/v1/alpha/search"]
    for name, value in auth.items():
        assert received[0][name.lower()] == value
    assert "x-headroom-base-url" not in received[0]


def test_operator_allowlist_still_permits_an_internal_override_on_alpha_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On-prem/split-horizon deployments opt in explicitly rather than being stuck."""
    from fastapi.responses import JSONResponse

    from headroom.proxy.server import HeadroomProxy

    forwarded: list[str] = []

    async def fake_passthrough(self, request, base_url, *args, **kwargs):  # type: ignore[no-untyped-def]
        forwarded.append(base_url)
        return JSONResponse({})

    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "gateway.internal")
    monkeypatch.setattr(HeadroomProxy, "handle_passthrough", fake_passthrough)
    headers = {"api-key": "x", "x-headroom-base-url": "https://gateway.internal/v1"}
    with TestClient(_app()) as client:
        response = client.post("/v1/alpha/search", headers=headers, json={"q": "x"})

    assert response.status_code == 200
    assert forwarded == ["https://gateway.internal/v1"]


def test_slow_resolution_is_bounded_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hostile hostname must not hold the caller for the resolver's timeout.

    `socket.getaddrinfo` takes no timeout and runs on the calling thread, which
    for the proxy is the event loop -- so an unbounded lookup is an
    unauthenticated stall of every in-flight request.
    """
    import time as _time

    def slow_resolution(*args: object, **kwargs: object) -> list[object]:
        _time.sleep(5.0)
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.25")
    monkeypatch.setattr(socket, "getaddrinfo", slow_resolution)

    started = _time.perf_counter()
    result = is_safe_upstream_url("https://slow.example/v1")
    elapsed = _time.perf_counter() - started

    assert result is False, "a lookup that overruns its budget must fail closed"
    assert elapsed < 2.0, f"resolution was not bounded (took {elapsed:.2f}s)"


async def test_async_guard_matches_the_sync_policy() -> None:
    """The off-loop wrapper must not diverge from the blocking form."""
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    assert await is_safe_upstream_url_async("http://127.0.0.1/") is False
    assert await is_safe_upstream_url_async("http://169.254.169.254/") is False
    assert await is_safe_upstream_url_async("https://8.8.8.8/v1") is True


# ---------------------------------------------------------------------------
# DNS rebinding (A-4).
#
# The guard used to resolve the hostname, judge the answer, and then hand the
# *name* to httpx -- which resolves it a second time when it opens the socket.
# An attacker who controls the authoritative DNS for that name simply answers
# the two lookups differently: a public address for the check, an internal one
# for the connection. Every check above still passes while the proxy talks to
# 127.0.0.1, so the tests here assert on where the socket actually went rather
# than on what `is_safe_upstream_url` returned.
# ---------------------------------------------------------------------------


# A path no route claims, so it lands on the catch-all passthrough -- the sink
# that forwards to `x-headroom-base-url` verbatim once the guard has cleared it.
_PROBE_PATH = "/v1/rebind-probe"


class _RebindingResolver:
    """A `getaddrinfo` that answers the first lookup differently from the rest.

    Only the attacker-controlled hostname is intercepted; every other name is
    delegated to the real resolver, so patching this in globally -- which is
    what it takes to reach asyncio's own resolution, not just the guard's --
    leaves the rest of the process alone.
    """

    def __init__(self, hostname: str, first: str, then: str) -> None:
        self.hostname = hostname
        self.first = first
        self.then = then
        self.calls = 0
        self._real = socket.getaddrinfo
        self._lock = threading.Lock()

    def __call__(self, host: object, port: object, *args: object, **kwargs: object) -> list:
        # anyio hands the resolver an ASCII/IDNA-encoded name, the guard a str.
        name = host.decode("ascii") if isinstance(host, bytes) else host
        if name != self.hostname:
            return self._real(host, port, *args, **kwargs)  # type: ignore[arg-type]
        with self._lock:
            self.calls += 1
            address = self.first if self.calls == 1 else self.then
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                (address, port or 0),
            )
        ]


def _refuse_non_loopback_connects(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Make a connect to anything but loopback fail at once, and record it.

    The rebinding test pins a *public* address (8.8.8.8) so the guard accepts
    the URL; the pinned dial must not actually leave the machine.
    """
    refused: list[object] = []
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: object) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            refused.append(address)
            raise ConnectionRefusedError(f"test refused a non-loopback connect to {address!r}")
        real_connect(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", connect)
    return refused


def test_rebinding_after_the_check_cannot_move_the_forward_to_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The validated address is the one dialled, not whatever DNS says later.

    The first lookup (the guard's) answers with a public address so the URL
    passes validation; every later one answers with the internal service.
    Before the pin, httpx re-resolved and delivered both the request and the
    response to loopback.
    """
    resolver = _RebindingResolver("rebind.example", first="8.8.8.8", then="127.0.0.1")
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    refused = _refuse_non_loopback_connects(monkeypatch)

    with (
        _InternalService() as internal,
        TestClient(_app(connect_timeout_seconds=1)) as client,
    ):
        try:
            response = client.post(
                _PROBE_PATH,
                headers={"x-headroom-base-url": f"http://rebind.example:{internal.port}"},
                json={"query": "x"},
            )
            status, text = response.status_code, response.text
        except Exception as exc:  # noqa: BLE001 - an upstream failure is a pass here
            status, text = 0, repr(exc)

    assert resolver.calls >= 1, "the guard never resolved the hostname"
    assert status != 400, f"the guard rejected the URL; the pin was never exercised: {text}"
    assert status != 404, f"the route did not forward at all: {text}"
    assert internal.hits == [], "the connection followed the rebound answer to loopback"
    assert "internal-only" not in text
    assert refused, "the pinned public address was never dialled"
    assert all(address[0] == "8.8.8.8" for address in refused), refused  # type: ignore[index]


def _self_signed_cert(tmp_path: Path, hostname: str) -> tuple[str, str]:
    """Write a self-signed leaf for ``hostname``; return (cert path, key path).

    The certificate is its own issuer, so the same file doubles as the trust
    bundle the proxy is pointed at through ``SSL_CERT_FILE``.
    """
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(hostname)]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(cert_path), str(key_path)


class _TLSUpstream:
    """An HTTPS upstream on loopback that records the SNI and Host it was sent."""

    def __init__(self, cert_pem: str, key_pem: str) -> None:
        self.sni: list[str | None] = []
        self.host_headers: list[str] = []
        host_headers = self.host_headers

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                host_headers.append(self.headers.get("Host", ""))
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST  # noqa: N815

            def log_message(self, *args: object) -> None:
                return

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        # Nothing here is about protocol versions -- the assertions are on SNI,
        # the Host header, and certificate verification -- but a bare
        # `PROTOCOL_TLS_SERVER` context nominally admits TLS 1.0/1.1, which is a
        # finding in its own right. Pinning the floor keeps the test's subject
        # unchanged and says out loud which versions it means.
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert_pem, key_pem)
        context.sni_callback = lambda _sock, name, _ctx: self.sni.append(name)
        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self._server.socket = context.wrap_socket(self._server.socket, server_side=True)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _TLSUpstream:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()


def _tls_rebinding_app(
    monkeypatch: pytest.MonkeyPatch,
    resolver: _RebindingResolver,
    ca_pem: str,
):  # noqa: ANN202
    """Point the proxy at ``ca_pem`` and at ``resolver``'s answers.

    ``_is_internal_address`` is neutered so a loopback answer passes
    validation: the subject of these two tests is what happens *after* an
    address is accepted, and faking it this way keeps the upstream on 127.0.0.1
    instead of requiring real egress to a genuinely public address.
    """
    from headroom.proxy import upstream_guard

    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    monkeypatch.setattr(upstream_guard, "_is_internal_address", lambda _ip: False)
    monkeypatch.setenv("SSL_CERT_FILE", ca_pem)
    return _app(connect_timeout_seconds=1)


def test_pinned_connection_presents_the_original_hostname_to_tls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dialling an IP literal must not cost us SNI, the Host header, or the cert.

    The upstream's certificate names `pinned.example` only, so a handshake
    verified against the pinned address -- or one that relaxed verification to
    make pinning work at all -- fails here. And because the second DNS answer
    points off-box, a request arriving at all is proof the first, validated
    answer is what was dialled.
    """
    cert_pem, key_pem = _self_signed_cert(tmp_path, "pinned.example")
    resolver = _RebindingResolver("pinned.example", first="127.0.0.1", then="8.8.8.8")

    with _TLSUpstream(cert_pem, key_pem) as upstream:
        app = _tls_rebinding_app(monkeypatch, resolver, cert_pem)
        with TestClient(app) as client:
            try:
                status = client.post(
                    _PROBE_PATH,
                    headers={"x-headroom-base-url": f"https://pinned.example:{upstream.port}"},
                    json={"query": "x"},
                ).status_code
            except Exception as exc:  # noqa: BLE001
                pytest.fail(f"pinned TLS request never reached the upstream: {exc!r}")

    assert status == 200, "the pinned upstream was not reached"
    assert upstream.sni == ["pinned.example"], f"wrong SNI: {upstream.sni}"
    assert upstream.host_headers, "no request arrived at the pinned upstream"
    assert upstream.host_headers[0].startswith("pinned.example"), (
        f"Host header was rewritten to the pinned address: {upstream.host_headers[0]}"
    )


def test_pinning_does_not_disable_certificate_hostname_verification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The mirror of the test above: a cert for the wrong name must still fail.

    Identical setup with one difference -- the upstream's certificate names
    `other.example` while the caller asked for `pinned.example`. Pinning
    implemented by rewriting the URL to the address without carrying the
    hostname into the handshake, or by loosening `verify`, would pass this
    request straight through.
    """
    cert_pem, key_pem = _self_signed_cert(tmp_path, "other.example")
    resolver = _RebindingResolver("pinned.example", first="127.0.0.1", then="8.8.8.8")

    with _TLSUpstream(cert_pem, key_pem) as upstream:
        app = _tls_rebinding_app(monkeypatch, resolver, cert_pem)
        with TestClient(app) as client:
            try:
                status = client.post(
                    _PROBE_PATH,
                    headers={"x-headroom-base-url": f"https://pinned.example:{upstream.port}"},
                    json={"query": "x"},
                ).status_code
            except Exception:  # noqa: BLE001 - a refused handshake is the pass
                status = 0

    assert status != 200, "a certificate for the wrong hostname was accepted"
    assert upstream.host_headers == [], "the request reached a mis-named upstream"


def test_a_check_pins_every_address_it_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """All of them, in resolver order -- see the IPv6-fallback note on the pin."""
    from headroom.proxy import upstream_guard

    def two_answers(*args: object, **kwargs: object) -> list[object]:
        return [
            (None, None, None, None, ("8.8.8.8", 443)),
            (None, None, None, None, ("1.1.1.1", 443)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", two_answers)
    upstream_guard.clear_validated_addresses()

    assert is_safe_upstream_url("https://Multi.Homed.Example/v1") is True
    # Hostnames are case-insensitive; the connection will ask in lower case.
    assert upstream_guard.validated_addresses("multi.homed.example") == ("8.8.8.8", "1.1.1.1")


def test_a_dns64_answer_for_a_public_host_is_accepted_and_pinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a DNS64 network an IPv4-only host also gets a synthesized `64:ff9b::` AAAA.

    Judging that AAAA as reserved rejected every IPv4-only upstream there, and
    the OpenAI handler then sent the request -- key included -- to the
    configured upstream instead.
    """
    from headroom.proxy import upstream_guard

    def dns64_answer(*args: object, **kwargs: object) -> list[object]:
        return [
            (None, None, None, None, ("8.8.8.8", 443)),
            (None, None, None, None, ("64:ff9b::808:808", 443, 0, 0)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", dns64_answer)
    upstream_guard.clear_validated_addresses()

    assert is_safe_upstream_url("https://ipv4-only.example/v1") is True
    assert upstream_guard.validated_addresses("ipv4-only.example") == (
        "8.8.8.8",
        "64:ff9b::808:808",
    )


def test_a_rejected_or_allowlisted_destination_pins_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an address that was judged may be pinned.

    A rejected destination is never dialled, and an allowlisted one is admitted
    by name without resolving at all -- pinning either would be recording a
    verdict that was not reached.
    """
    from headroom.proxy import upstream_guard

    def internal_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("10.1.2.3", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", internal_answer)
    upstream_guard.clear_validated_addresses()

    assert is_safe_upstream_url("https://rejected.example/v1") is False
    assert upstream_guard.validated_addresses("rejected.example") is None

    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "gateway.internal")
    assert is_safe_upstream_url("https://gateway.internal/v1") is True
    assert upstream_guard.validated_addresses("gateway.internal") is None


def test_an_expired_pin_still_marks_the_destination_as_guarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lapsed addresses, but the record that the guard ran must survive.

    An aged-out pin that simply vanished would be indistinguishable from a host
    that was never checked, and "never checked" resolves by name. Keeping the
    record is what lets the connect path deny instead.
    """
    from headroom.proxy import upstream_guard

    def public_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    monkeypatch.setattr(upstream_guard, "_PIN_TTL_SECONDS", 0.0)
    upstream_guard.clear_validated_addresses()

    assert is_safe_upstream_url("https://briefly.example/v1") is True
    # No usable addresses...
    assert upstream_guard.validated_addresses("briefly.example") is None
    # ...but still, unmistakably, a destination this request had guarded.
    pin = upstream_guard.guarded_pin("briefly.example")
    assert pin is not None, "an expired pin must not decay into 'never checked'"
    assert pin.is_expired() is True
    assert pin.addresses == ("8.8.8.8",)


def test_a_pin_is_scoped_to_the_request_that_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """One caller's pin is not visible to another caller's connection.

    The check runs inside a copied context, so the pin it writes stays there.
    A process-global store keyed by hostname leaked it to every other in-flight
    request instead, which is both a cross-tenant leak and the reason expiry
    could not be made to mean anything.
    """
    import contextvars

    from headroom.proxy import upstream_guard

    def public_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    upstream_guard.clear_validated_addresses()

    other_request = contextvars.copy_context()
    assert other_request.run(is_safe_upstream_url, "https://tenant-a.example/v1") is True
    assert other_request.run(upstream_guard.validated_addresses, "tenant-a.example") == ("8.8.8.8",)
    assert upstream_guard.guarded_pin("tenant-a.example") is None, (
        "another request's pin was visible here"
    )


def test_the_pin_scope_is_bounded_and_overflow_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hostnames are caller-supplied, so a scope cannot grow without limit.

    Overflow is a rejection rather than an eviction: an evicted host would pass
    validation while leaving the connection to resolve the name itself, which is
    the failure mode this whole module exists to remove.
    """
    from headroom.proxy import upstream_guard

    def public_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    monkeypatch.setattr(upstream_guard, "_PIN_MAX_ENTRIES", 4)
    upstream_guard.clear_validated_addresses()

    accepted = [index for index in range(20) if is_safe_upstream_url(f"https://f{index}.example/")]

    assert accepted == [0, 1, 2, 3]
    assert len(upstream_guard.begin_pin_scope()) == 4
    assert upstream_guard.validated_addresses("f0.example") == ("8.8.8.8",)
    assert upstream_guard.guarded_pin("f19.example") is None
    # Re-checking a host already in the scope refreshes it rather than
    # overflowing, so a retry of the same upstream is never spuriously refused.
    assert is_safe_upstream_url("https://f0.example/") is True


# ---------------------------------------------------------------------------
# The connect-time half: what the backend does with each of the three states it
# can find a destination in -- unguarded, pinned, guarded-but-lapsed -- and what
# happens when the route cannot honour a pin at all.
# ---------------------------------------------------------------------------


class _RecordingBackend(httpcore.AsyncNetworkBackend):
    """Inner backend that records what it was asked to dial and never dials it."""

    def __init__(self) -> None:
        self.targets: list[str] = []

    async def connect_tcp(self, host: str, port: int, *args: object, **kwargs: object) -> object:
        self.targets.append(host)
        return object()


async def _connect(host: str) -> tuple[_RecordingBackend, object | None, Exception | None]:
    from headroom.proxy.upstream_pinning import PinnedAddressBackend

    inner = _RecordingBackend()
    backend = PinnedAddressBackend(inner)
    try:
        return inner, await backend.connect_tcp(host, 443), None
    except Exception as exc:  # noqa: BLE001 - the refusal is the subject
        return inner, None, exc


async def test_a_pin_expiring_before_the_socket_opens_denies_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reviewer's case: a guarded request outliving the pin must be refused.

    A request can legitimately sit between the guard's verdict and its socket
    for longer than the TTL -- pool saturation, connection limits, a slow
    upstream ahead of it in the queue. When it finally connects, the hostname is
    still attacker-controlled, so re-resolving it is exactly the rebinding this
    module prevents. Denial is the only safe answer; the caller can retry, which
    re-checks and re-pins.
    """
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import UnpinnableUpstreamError

    def public_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    upstream_guard.clear_validated_addresses()
    assert is_safe_upstream_url("https://rebind.example/v1") is True

    # The socket is opened while the request waits; wind the pin past its TTL.
    scope = upstream_guard.begin_pin_scope()
    lapsed = scope["rebind.example"]
    scope["rebind.example"] = upstream_guard.UpstreamPin(
        lapsed.addresses, lapsed.expires_at - upstream_guard._PIN_TTL_SECONDS - 1.0
    )

    inner, stream, error = await _connect("rebind.example")

    assert stream is None, "an expired pin was treated as an unchecked destination"
    assert isinstance(error, UnpinnableUpstreamError), f"wrong failure: {error!r}"
    assert inner.targets == [], (
        f"the hostname was handed to the resolver a second time: {inner.targets}"
    )


async def test_a_live_pin_dials_the_address_and_an_unguarded_host_dials_the_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two states either side of the denial, so the denial is not blanket."""
    from headroom.proxy import upstream_guard

    def public_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    upstream_guard.clear_validated_addresses()
    assert is_safe_upstream_url("https://pinned.example/v1") is True

    inner, stream, error = await _connect("pinned.example")
    assert error is None and stream is not None
    assert inner.targets == ["8.8.8.8"], "a live pin did not reach the socket"

    # An operator-configured upstream never passes through the guard, has no
    # pin, and must keep resolving by name exactly as it always has.
    inner, stream, error = await _connect("api.anthropic.com")
    assert error is None and stream is not None
    assert inner.targets == ["api.anthropic.com"]


async def test_a_pin_expiring_during_a_failed_dial_is_not_carried_to_the_next_address(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """A dial that fails after the deadline must not start another one."""
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import PinnedAddressBackend, UnpinnableUpstreamError

    def two_answers(*args: object, **kwargs: object) -> list[object]:
        return [
            (None, None, None, None, ("8.8.8.8", 443)),
            (None, None, None, None, ("1.1.1.1", 443)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", two_answers)
    upstream_guard.clear_validated_addresses()
    assert is_safe_upstream_url("https://dual.example/v1") is True

    class _SlowFailingBackend(_RecordingBackend):
        async def connect_tcp(
            self, host: str, port: int, *args: object, **kwargs: object
        ) -> object:
            self.targets.append(host)
            clock.offset = upstream_guard._PIN_TTL_SECONDS + 1.0  # the dial outlives the pin
            raise httpcore.ConnectTimeout("no route to host")

    inner = _SlowFailingBackend()
    with pytest.raises(UnpinnableUpstreamError):
        await PinnedAddressBackend(inner).connect_tcp("dual.example", 443)
    assert inner.targets == ["8.8.8.8"], f"dialled past the deadline: {inner.targets}"


def _client_through_proxy(proxy_url: str) -> httpx.AsyncClient:
    """A client routing everything through ``proxy_url``, SOCKS included.

    All three transports build a real pool. SOCKS needs httpx's ``socks`` extra
    (``socksio``), which is in the dev dependencies for exactly this test: without
    it httpcore substitutes a stub ``AsyncSOCKSProxy`` that cannot be constructed,
    and the case degrades into asserting on a type instead of exercising the pool
    the refusal actually has to classify.
    """
    return httpx.AsyncClient(proxy=proxy_url)


@pytest.mark.parametrize(
    ("label", "proxy_url"),
    [
        ("http", "http://proxy.internal:3128"),
        ("https", "https://proxy.internal:3129"),
        ("socks", "socks5://proxy.internal:1080"),
    ],
)
async def test_a_guarded_upstream_through_a_proxy_is_refused(
    monkeypatch: pytest.MonkeyPatch, label: str, proxy_url: str
) -> None:
    """Every supported proxy transport refuses a guarded upstream, loudly.

    A proxy is handed the target *by name* -- in the request line, in CONNECT,
    in the SOCKS5 address -- and resolves it itself, on its own network, after
    the guard ran. Pinning the proxy's address does nothing about that, so the
    honest answer is a refusal rather than a forward on a verdict nothing
    enforces.
    """
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import (
        GuardedUpstreamRefusingTransport,
        UnpinnableUpstreamError,
        install_upstream_pinning,
    )

    def public_answer(*args: object, **kwargs: object) -> list[object]:
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    upstream_guard.clear_validated_addresses()

    client = install_upstream_pinning(_client_through_proxy(proxy_url))
    try:
        transport = client._transport_for_url(httpx.URL("https://rebind.example/v1"))
        assert isinstance(transport, GuardedUpstreamRefusingTransport), (
            f"the {label} proxy transport was left able to resolve the target itself"
        )

        # Unguarded traffic is untouched: it never reaches the refusal at all.
        assert upstream_guard.guarded_pin("rebind.example") is None

        assert is_safe_upstream_url("https://rebind.example/v1") is True
        with pytest.raises(UnpinnableUpstreamError) as refused:
            await transport.handle_async_request(httpx.Request("POST", "https://rebind.example/v1"))
    finally:
        # The stubbed SOCKS pool above was never initialised, so it has no
        # connection state to close.
        with contextlib.suppress(AttributeError):
            await client.aclose()

    assert "rebind.example" in str(refused.value)
    assert "proxy" in str(refused.value)


class _ResolvingProxy(httpx.AsyncBaseTransport):
    """Stands in for the proxy: resolves the target by name, as a real one does.

    Its lookup is the second, independent resolution the guard cannot see, so a
    test can hand it a different answer from the one the guard judged.
    """

    def __init__(self) -> None:
        self.dialled: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        infos = socket.getaddrinfo(request.url.host, None)
        self.dialled.append(str(infos[0][4][0]))
        return httpx.Response(200)


def _proxied_transport(client: httpx.AsyncClient, url: str) -> _ResolvingProxy:
    from headroom.proxy.upstream_pinning import GuardedUpstreamRefusingTransport

    transport = client._transport_for_url(httpx.URL(url))
    assert isinstance(transport, GuardedUpstreamRefusingTransport)
    proxy = _ResolvingProxy()
    transport._inner = proxy
    return proxy


@pytest.mark.parametrize("listed", [None, "api.example.com"])
async def test_proxy_rebinding_to_an_internal_address_stays_refused(
    monkeypatch: pytest.MonkeyPatch, listed: str | None
) -> None:
    """Headroom sees a public answer, the proxy would see metadata: refused.

    Neither with HEADROOM_PROXIED_BASE_URLS unset nor with it naming some other
    host may a guarded destination reach the proxy, because the proxy's own
    lookup is the one an attacker who controls the name answers differently.
    The refusal lands before the proxy is contacted, so that lookup never runs.
    """
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import UnpinnableUpstreamError, install_upstream_pinning

    resolver = _RebindingResolver("rebind.example", first="8.8.8.8", then="169.254.169.254")
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    if listed is None:
        monkeypatch.delenv("HEADROOM_PROXIED_BASE_URLS", raising=False)
    else:
        monkeypatch.setenv("HEADROOM_PROXIED_BASE_URLS", listed)
    upstream_guard.clear_validated_addresses()

    client = install_upstream_pinning(_client_through_proxy("http://proxy.internal:3128"))
    try:
        proxy = _proxied_transport(client, "https://rebind.example/v1")
        assert is_safe_upstream_url("https://rebind.example/v1") is True
        with pytest.raises(UnpinnableUpstreamError):
            await client._transport_for_url(
                httpx.URL("https://rebind.example/v1")
            ).handle_async_request(httpx.Request("POST", "https://rebind.example/v1"))
    finally:
        await client.aclose()

    assert proxy.dialled == []
    assert resolver.calls == 1  # the guard's lookup only


async def test_a_listed_host_leaves_through_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """HEADROOM_PROXIED_BASE_URLS forwards the destinations the operator named.

    Behind a proxy a local agent integration (Grok, OpenCode) was refused
    outright. Listing its provider lets the guarded request out through the
    proxy after the guard has judged it; an unlisted host on the same client,
    and a listed URL's other ports, are still refused.
    """
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import UnpinnableUpstreamError, install_upstream_pinning

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("8.8.8.8", 443))]
    )
    monkeypatch.setenv("HEADROOM_PROXIED_BASE_URLS", "api.example, https://gw.example")
    upstream_guard.clear_validated_addresses()

    client = install_upstream_pinning(_client_through_proxy("http://proxy.internal:3128"))
    try:
        for url, forwarded in [
            ("https://api.example/v1", True),
            ("http://api.example:8080/v1", True),
            ("https://gw.example/v1", True),
            ("https://gw.example:8443/v1", False),
            ("https://other.example/v1", False),
        ]:
            proxy = _proxied_transport(client, url)
            transport = client._transport_for_url(httpx.URL(url))
            assert is_safe_upstream_url(url) is True
            request = httpx.Request("POST", url)
            if forwarded:
                assert (await transport.handle_async_request(request)).status_code == 200, url
                assert proxy.dialled == ["8.8.8.8"], url
            else:
                with pytest.raises(UnpinnableUpstreamError):
                    await transport.handle_async_request(request)
                assert proxy.dialled == [], url
    finally:
        await client.aclose()


async def test_a_listed_host_keeps_every_other_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Listing covers proxy routes only, and never admits an internal answer."""
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import (
        GuardedUpstreamRefusingTransport,
        UnpinnableUpstreamError,
    )

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("8.8.8.8", 443))]
    )
    monkeypatch.setenv("HEADROOM_PROXIED_BASE_URLS", "api.example,internal.example")
    upstream_guard.clear_validated_addresses()

    assert is_safe_upstream_url("https://api.example/v1") is True
    poolless = GuardedUpstreamRefusingTransport(_ResolvingProxy(), "no pool")
    with pytest.raises(UnpinnableUpstreamError):
        await poolless.handle_async_request(httpx.Request("POST", "https://api.example/v1"))

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("10.0.0.5", 443))]
    )
    upstream_guard.clear_validated_addresses()
    assert is_safe_upstream_url("https://internal.example/v1") is False


async def test_a_proxied_client_still_pins_its_direct_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configuring a proxy for some traffic must not unpin the rest.

    httpx keeps the direct pool as the primary transport and mounts the proxy
    per URL pattern, so a `NO_PROXY`-style carve-out still leaves through the
    pinned path -- and the refusal above applies only to what actually routes
    via the proxy.
    """
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_pinning import (
        GuardedUpstreamRefusingTransport,
        PinnedAddressBackend,
        install_upstream_pinning,
    )

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    monkeypatch.setenv("NO_PROXY", "direct.example")
    upstream_guard.clear_validated_addresses()

    client = install_upstream_pinning(httpx.AsyncClient())
    try:
        direct = client._transport_for_url(httpx.URL("https://direct.example/v1"))
        assert not isinstance(direct, GuardedUpstreamRefusingTransport)
        assert isinstance(direct._pool._network_backend, PinnedAddressBackend)

        proxied = client._transport_for_url(httpx.URL("https://elsewhere.example/v1"))
        assert isinstance(proxied, GuardedUpstreamRefusingTransport)
    finally:
        await client.aclose()


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_openai_routes_refuse_a_private_override_instead_of_using_the_default(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected ``x-headroom-base-url`` is a 400, like on the other routes.

    Dropping the header and continuing sent the prompt and the client's
    Authorization, meant for its own gateway, to the configured OpenAI target.
    """
    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    with (
        _InternalService() as configured,
        TestClient(_app(openai_api_url=configured.url)) as client,
    ):
        response = client.post(
            path,
            headers={
                "Authorization": "Bearer client-gateway-key",
                "x-headroom-base-url": "http://192.168.1.50:8000/v1",
            },
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "input": "hi",
            },
        )

    assert response.status_code == 400, response.text
    assert configured.hits == [], "the request went to the configured upstream instead"


# ---------------------------------------------------------------------------
# A non-ASCII host is checked and pinned under the name httpcore connects with
# ---------------------------------------------------------------------------


async def test_a_non_ascii_host_is_resolved_and_pinned_under_its_connect_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """httpx IDNA-encodes the host, so httpcore asks ``connect_tcp`` for the A-label.

    The check used to resolve and pin the Unicode spelling. The connection's
    lookup by A-label then found no pin, treated the host as never checked, and
    resolved it again. ``ß`` also shows the check must resolve the A-label
    itself: the resolver's own encoding would have looked up ``strasse.example``.
    """
    from headroom.proxy import upstream_guard

    looked_up: list[str] = []

    def public_answer(host: str, *args: object, **kwargs: object) -> list[object]:
        looked_up.append(host)
        return [(None, None, None, None, ("8.8.8.8", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", public_answer)
    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    upstream_guard.clear_validated_addresses()
    url = "https://Straße.example/v1"
    assert is_safe_upstream_url(url) is True

    connect_name = httpx.URL(url).raw_host.decode("ascii")
    assert connect_name == "xn--strae-oqa.example"
    assert looked_up == [connect_name]
    assert upstream_guard.guarded_pin(connect_name) is not None
    assert upstream_guard.guarded_pin("straße.example") is not None

    inner, stream, error = await _connect(connect_name)
    assert error is None and stream is not None
    assert inner.targets == ["8.8.8.8"], f"the name was resolved again: {inner.targets}"


# ---------------------------------------------------------------------------
# A slow DNS zone must not lock every client out of its upstream.
#
# An overrun lookup keeps its resolver worker until the system resolver gives
# up, so a caller naming many hosts under a slow zone used to occupy every
# worker and an unbounded queue; every other caller's upstream then timed out.
# ---------------------------------------------------------------------------


class _SlowZone:
    """`getaddrinfo` where names under ``slow.example`` hang until released.

    Released names, and every other name, answer with a public address; names
    in ``internal`` answer with loopback.
    """

    def __init__(self) -> None:
        self.release = threading.Event()
        self.slow_calls = 0
        self.calls: list[str] = []
        self.internal: set[str] = set()
        self._lock = threading.Lock()

    def __call__(self, host: object, *args: object, **kwargs: object) -> list[object]:
        with self._lock:
            self.calls.append(str(host))
        if str(host).endswith(".slow.example"):
            with self._lock:
                self.slow_calls += 1
            self.release.wait(10)
        address = "127.0.0.1" if host in self.internal else "20.10.10.10"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, 0))]


@pytest.fixture
def slow_zone(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    from headroom.proxy.upstream_guard import _RESOLVER_POOL

    zone = _SlowZone()
    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", zone)
    yield zone
    zone.release.set()
    _RESOLVER_POOL.submit(lambda: None).result(timeout=10)


def _as_peer(ip: str) -> None:
    from headroom.proxy.upstream_guard import bind_upstream_client, upstream_client_key

    bind_upstream_client(upstream_client_key(ip))


_LEGIT = "198.51.100.7"


def _rotating_peers(count: int) -> list[str]:
    """Distinct addresses inside one /48, as one IPv6 end site can mint them."""
    return [f"2001:db8:1:{index:x}::1" for index in range(count)]


def _flood(names: int, prefix: str = "n") -> None:
    for index in range(names):
        assert is_safe_upstream_url(f"https://{prefix}{index}.slow.example/v1") is False


def _drain() -> None:
    """Wait until every lookup in flight has finished and been recorded."""
    from headroom.proxy import upstream_guard

    _wait_for(lambda: not upstream_guard._RESOLVER._in_flight)


class _Clock:
    """Stands in for the guard's ``time`` module, so a test can skip ahead."""

    def __init__(self) -> None:
        import time as _time

        self._real = _time.monotonic
        self.offset = 0.0

    def monotonic(self) -> float:
        return self._real() + self.offset


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from headroom.proxy import upstream_guard

    fake = _Clock()
    monkeypatch.setattr(upstream_guard, "time", fake)
    return fake


def _remember_names(peer: str, names: list[str]) -> None:
    from headroom.proxy import upstream_guard

    _as_peer(peer)
    for name in names:
        upstream_guard.clear_validated_addresses()  # one request per name
        assert is_safe_upstream_url(f"https://{name}/v1") is True
    _drain()


def test_a_sustained_flood_does_not_lock_out_another_client(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """Hundreds of addresses from one /48 keep flooding slow names for an hour."""
    _as_peer(_LEGIT)
    assert is_safe_upstream_url("https://api.legit.example/v1") is True
    _drain()
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")

    for index, peer in enumerate(_rotating_peers(300)):
        _as_peer(peer)
        assert is_safe_upstream_url(f"https://n{index}.slow.example/v1") is False
    clock.offset = 3600.0
    _as_peer(_LEGIT)

    assert is_safe_upstream_url("https://api.legit.example/v1") is True
    assert is_safe_upstream_url("https://new.legit.example/v1") is True


def test_a_few_networks_cannot_evict_remembered_hosts_then_flood(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy import upstream_guard

    _remember_names(_LEGIT, ["a.legit.example", "b.legit.example", "c.legit.example"])
    quota = upstream_guard._REMEMBER_MAX_PER_CLIENT
    for network in range(8):
        _remember_names(f"192.0.2.{network}", [f"w{network}-{i}.example" for i in range(quota)])
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")
    for network in range(3):
        _as_peer(f"198.18.0.{network}")
        for index in range(upstream_guard._MAX_LOOKUPS_PER_CLIENT):
            is_safe_upstream_url(f"https://f{network}-{index}.slow.example/v1")
    _as_peer(_LEGIT)

    assert [
        is_safe_upstream_url(f"https://{name}.legit.example/v1") for name in ("a", "b", "c")
    ] == [True, True, True]


def test_a_remembered_host_keeps_serving_when_its_refresh_is_starved(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four networks hold every lookup slot refreshing their own slow names."""
    from headroom.proxy import upstream_guard

    _remember_names(_LEGIT, ["victim.legit.example"])
    slow_zone.release.set()
    per_network = upstream_guard._MAX_LOOKUPS_PER_CLIENT
    attackers = {
        f"203.0.113.{n}": [f"r{n}-{i}.slow.example" for i in range(per_network)] for n in range(4)
    }
    for peer, names in attackers.items():
        _remember_names(peer, names)
    slow_zone.release.clear()
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")

    for peer, names in attackers.items():
        _as_peer(peer)
        for name in names:
            upstream_guard.clear_validated_addresses()
            is_safe_upstream_url(f"https://{name}/v1")
    _as_peer(_LEGIT)

    assert is_safe_upstream_url("https://victim.legit.example/v1") is True


def test_many_addresses_cannot_evict_another_clients_upstreams(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One name per address from one /48 fills the memory, then a slow flood."""
    from headroom.proxy import upstream_guard

    _as_peer(_LEGIT)
    for name in ("a", "b", "c"):
        assert is_safe_upstream_url(f"https://{name}.legit.example/v1") is True
    _drain()
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")

    for index, peer in enumerate(_rotating_peers(300)):
        _as_peer(peer)
        upstream_guard.clear_validated_addresses()  # one request per name
        assert is_safe_upstream_url(f"https://w{index}.attacker.example/v1") is True
        _drain()
    for index, peer in enumerate(_rotating_peers(100)):
        _as_peer(peer)
        is_safe_upstream_url(f"https://n{index}.slow.example/v1")
    _as_peer(_LEGIT)

    for name in ("a", "b", "c"):
        assert is_safe_upstream_url(f"https://{name}.legit.example/v1") is True


def test_refreshes_of_many_remembered_names_leave_room_for_others(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remembered names that turn slow, refreshed from many addresses at once."""
    from headroom.proxy import upstream_guard

    slow_zone.release.set()
    for index, peer in enumerate(_rotating_peers(40)):
        _as_peer(peer)
        upstream_guard.clear_validated_addresses()
        assert is_safe_upstream_url(f"https://r{index}.slow.example/v1") is True
    _drain()
    slow_zone.release.clear()
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")

    for index, peer in enumerate(_rotating_peers(40)):
        _as_peer(peer)
        upstream_guard.clear_validated_addresses()
        is_safe_upstream_url(f"https://r{index}.slow.example/v1")
    _as_peer(_LEGIT)

    assert is_safe_upstream_url("https://fresh.legit.example/v1") is True


def test_one_clients_lookups_stay_bounded(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy import upstream_guard

    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")
    _flood(100)
    slow_zone.release.set()
    _drain()

    assert slow_zone.slow_calls <= upstream_guard._MAX_LOOKUPS_PER_CLIENT


def test_concurrent_checks_of_one_name_share_one_lookup(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy import upstream_guard

    # DNS is released only once every caller holds the lookup, so a straggler
    # cannot arrive after it finished and legitimately start a second one.
    joined: list[object] = []
    start = upstream_guard._RESOLVER.start

    def join(*args: object, **kwargs: object) -> object:
        lookup = start(*args, **kwargs)  # type: ignore[arg-type]
        joined.append(lookup)
        return lookup

    monkeypatch.setattr(upstream_guard._RESOLVER, "start", join)
    results: list[bool] = []
    callers = [
        threading.Thread(
            target=lambda: results.append(is_safe_upstream_url("https://one.slow.example/v1"))
        )
        for _ in range(5)
    ]
    for caller in callers:
        caller.start()
    _wait_for(lambda: len(joined) == 5)
    slow_zone.release.set()
    for caller in callers:
        caller.join(10)

    assert results == [True] * 5
    assert slow_zone.slow_calls == 1
    assert all(lookup is joined[0] for lookup in joined)


def _wait_for(condition) -> None:  # noqa: ANN001
    import time as _time

    deadline = _time.monotonic() + 5
    while not condition():
        assert _time.monotonic() < deadline, "condition never became true"
        _time.sleep(0.01)


async def test_an_async_caller_that_gives_up_does_not_cancel_the_shared_lookup(
    slow_zone: _SlowZone,
) -> None:
    import asyncio

    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    first = asyncio.create_task(is_safe_upstream_url_async("https://shared.slow.example/v1"))
    second = asyncio.create_task(is_safe_upstream_url_async("https://shared.slow.example/v1"))
    while slow_zone.slow_calls < 1:
        await asyncio.sleep(0.01)
    first.cancel()
    slow_zone.release.set()

    assert await second is True
    assert first.cancelled()
    assert slow_zone.slow_calls == 1


async def test_a_remembered_host_is_answered_while_its_lookup_is_slow(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    slow_zone.release.set()
    assert await is_safe_upstream_url_async("https://known.slow.example/v1") is True
    _drain()
    slow_zone.release.clear()
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")

    assert await is_safe_upstream_url_async("https://known.slow.example/v1") is True
    assert await is_safe_upstream_url_async("https://unknown.slow.example/v1") is False


def test_an_answer_that_turns_internal_refuses_and_drops_the_remembered_one(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import guarded_pin

    assert is_safe_upstream_url("https://moving.example/v1") is True
    _drain()
    slow_zone.internal.add("moving.example")
    upstream_guard.clear_validated_addresses()

    # The fresh answer decides at once, and the old public answer is dropped,
    # so it cannot stand in when the next lookup is slow.
    assert is_safe_upstream_url("https://moving.example/v1") is False
    assert guarded_pin("moving.example") is None
    _drain()
    assert upstream_guard._RESOLVER.remembered("moving.example") is None


def test_a_name_that_no_longer_exists_is_dropped_from_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter([None, socket.gaierror(socket.EAI_NONAME, "no such name")])

    def resolve(*args: object, **kwargs: object) -> list[object]:
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("20.10.10.10", 0))]

    from headroom.proxy import upstream_guard

    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    assert is_safe_upstream_url("https://deleted.example/v1") is True
    _drain()
    # The lookup is told the name is gone: refused, and dropped from memory,
    # so nothing stands in for a later lookup that is slow.
    assert is_safe_upstream_url("https://deleted.example/v1") is False
    _drain()
    assert upstream_guard._RESOLVER.remembered("deleted.example") is None


def test_lookups_are_charged_to_the_network_not_the_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rotating a credential must not mint a new allowance."""
    from headroom.proxy import upstream_guard

    charged: list[str] = []
    real_start = upstream_guard._Resolver.start

    def recording_start(self, host, client, *, refresh):  # type: ignore[no-untyped-def]
        charged.append(client)
        return real_start(self, host, client, refresh=refresh)

    monkeypatch.setattr(upstream_guard._Resolver, "start", recording_start)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("20.10.10.10", 0))],
    )
    # A loopback caller counts as trusted, which is where a credential used to
    # become part of the key.
    with TestClient(_app(), client=("127.0.0.1", 50000), base_url="http://127.0.0.1") as client:
        for index in range(2):
            client.get(
                "/v1/models",
                headers={
                    "x-headroom-base-url": f"https://gw{index}.example",
                    "Authorization": f"Bearer rotated-{index}",
                },
            )

    assert len(charged) == 2
    assert charged[0] == charged[1]
    assert charged[0].startswith("peer:")


def test_lookups_outside_a_request_are_not_charged_to_a_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.proxy import upstream_guard

    charged: list[str] = []
    real_start = upstream_guard._Resolver.start

    def recording_start(self, host, client, *, refresh):  # type: ignore[no-untyped-def]
        charged.append(client)
        return real_start(self, host, client, refresh=refresh)

    monkeypatch.setattr(upstream_guard._Resolver, "start", recording_start)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("20.10.10.10", 0))],
    )

    assert is_safe_upstream_url("https://batch.example/v1") is True
    assert charged == [upstream_guard._INTERNAL_CLIENT]
    assert not charged[0].startswith("peer:")


def _answers(monkeypatch: pytest.MonkeyPatch, host: str, outcomes: list[object]) -> None:
    """Make ``host`` resolve to each outcome in turn: an address, or an error to raise."""
    real_getaddrinfo = socket.getaddrinfo
    pending = iter(outcomes)

    def resolve(name: object, *args: object, **kwargs: object) -> list[object]:
        if name != host:
            return real_getaddrinfo(name, *args, **kwargs)  # type: ignore[arg-type]
        outcome = next(pending)
        if isinstance(outcome, BaseException):
            raise outcome
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (outcome, 0))]

    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)


async def test_a_lookup_failing_after_the_caller_gave_up_is_not_left_unretrieved(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import gc

    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    def slow_then_unavailable(*args: object, **kwargs: object) -> list[object]:
        slow_zone.release.wait(5)
        raise socket.gaierror(socket.EAI_AGAIN, "temporary failure")

    monkeypatch.setattr(socket, "getaddrinfo", slow_then_unavailable)
    loop = asyncio.get_running_loop()
    reports: list[object] = []
    loop.set_exception_handler(lambda _loop, context: reports.append(context.get("message")))
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")
    assert await is_safe_upstream_url_async("https://flaky.example/v1") is False

    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "5")
    other = asyncio.create_task(is_safe_upstream_url_async("https://flaky.example/v1"))
    await asyncio.sleep(0.05)
    slow_zone.release.set()
    assert await other is False
    await asyncio.sleep(0.05)
    gc.collect()
    await asyncio.sleep(0.05)

    assert reports == []


@pytest.mark.parametrize(
    ("error", "still_served"),
    [
        pytest.param(getattr(socket, "EAI_NODATA", socket.EAI_NONAME), False, id="no-address"),
        pytest.param(socket.EAI_AGAIN, True, id="temporary-failure"),
    ],
)
def test_only_a_definitive_answer_drops_a_remembered_host(
    monkeypatch: pytest.MonkeyPatch, error: int, still_served: bool
) -> None:
    _answers(
        monkeypatch,
        "gw.example",
        ["20.10.10.10", socket.gaierror(error, "first"), socket.gaierror(error, "second")],
    )
    assert is_safe_upstream_url("https://gw.example/v1") is True
    _drain()
    assert is_safe_upstream_url("https://gw.example/v1") is still_served
    _drain()

    assert is_safe_upstream_url("https://gw.example/v1") is still_served


def test_a_remembered_host_that_moved_is_dialled_at_its_new_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DNS cutover is followed by the next request, not when the memory ages."""
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import guarded_pin

    _answers(monkeypatch, "gw.example", ["20.10.10.10", "20.10.10.11"])
    assert is_safe_upstream_url("https://gw.example/v1") is True
    _drain()
    upstream_guard.clear_validated_addresses()

    assert is_safe_upstream_url("https://gw.example/v1") is True
    pin = guarded_pin("gw.example")
    assert pin is not None and pin.addresses == ("20.10.10.11",)


class _KeepAliveBackend(httpcore.AsyncNetworkBackend):
    """Records each address dialled; every socket answers two keep-alive requests."""

    def __init__(self) -> None:
        self.targets: list[str] = []

    async def connect_tcp(self, host: str, port: int, *args: object, **kwargs: object) -> object:
        self.targets.append(host)
        return httpcore.AsyncMockStream([b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"] * 2)


async def test_a_pooled_connection_does_not_carry_a_request_past_a_dns_cutover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second request after a cutover reaches the new address, not the kept-alive one."""
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import install_upstream_pinning

    _answers(monkeypatch, "gw.example", ["20.10.10.10", "20.10.10.11"])
    dialled = _KeepAliveBackend()
    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        for _ in range(2):
            upstream_guard.clear_validated_addresses()  # one request per check
            assert await is_safe_upstream_url_async("http://gw.example/v1") is True
            assert (await client.get("http://gw.example/v1")).status_code == 200

    assert dialled.targets == ["20.10.10.10", "20.10.10.11"]


async def test_a_pooled_connection_keeps_serving_requests_its_pin_still_accepts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import install_upstream_pinning

    _answers(monkeypatch, "gw.example", ["20.10.10.10", "20.10.10.10"])
    dialled = _KeepAliveBackend()
    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        for _ in range(2):
            upstream_guard.clear_validated_addresses()
            assert await is_safe_upstream_url_async("http://gw.example/v1") is True
            assert (await client.get("http://gw.example/v1")).status_code == 200

    assert dialled.targets == ["20.10.10.10"]


def _h2_frames(data: bytes) -> list[object]:
    import hyperframe.frame

    frames = []
    while data:
        frame, length = hyperframe.frame.Frame.parse_frame_header(memoryview(data[:9]))
        frame.parse_body(memoryview(data[9 : 9 + length]))
        frames.append(frame)
        data = data[9 + length :]
    return frames


class _H2RecordingStream(httpcore.AsyncMockStream):
    """An HTTP/2 server that allows one stream at a time; records what is written."""

    def __init__(self) -> None:
        import hpack
        import hyperframe.frame
        from h2.settings import SettingCodes

        super().__init__(
            [
                hyperframe.frame.SettingsFrame(
                    settings={SettingCodes.MAX_CONCURRENT_STREAMS: 1}
                ).serialize(),
                hyperframe.frame.HeadersFrame(
                    stream_id=1,
                    data=hpack.Encoder().encode([(b":status", b"200")]),
                    flags=["END_HEADERS"],
                ).serialize(),
                hyperframe.frame.DataFrame(
                    stream_id=1, data=b"ok", flags=["END_STREAM"]
                ).serialize(),
            ]
        )
        self.written: list[bytes] = []

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.written.append(buffer)


async def test_a_pin_expiring_while_waiting_for_an_http2_stream_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """The deadline holds at dispatch, not only when the connection takes the request."""
    import asyncio

    import hyperframe.frame

    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import UnpinnableUpstreamError, install_upstream_pinning

    _answers(monkeypatch, "gw.example", ["20.10.10.10"])
    server = _H2RecordingStream()

    class _Backend(_RecordingBackend):
        async def connect_tcp(
            self, host: str, port: int, *args: object, **kwargs: object
        ) -> object:
            self.targets.append(host)
            return server

    upstream_guard.clear_validated_addresses()
    assert await is_safe_upstream_url_async("http://gw.example/v1") is True
    async with install_upstream_pinning(httpx.AsyncClient(http1=False, http2=True)) as client:
        pool = client._transport._pool  # type: ignore[attr-defined]
        pool._network_backend._inner = _Backend()
        async with client.stream("GET", "http://gw.example/v1") as first:
            assert first.status_code == 200
            second = asyncio.create_task(client.get("http://gw.example/v1"))
            # Wait until the second request has been taken by the connection and
            # is queued behind the only stream.
            h2_connection = pool.connections[0]._inner._connection
            for _ in range(1000):
                if h2_connection._request_count == 2:
                    break
                await asyncio.sleep(0)
            assert h2_connection._request_count == 2, "the second request never queued"
            clock.offset = upstream_guard._PIN_TTL_SECONDS + 1.0
            written_before_expiry = len(server.written)
        with pytest.raises(UnpinnableUpstreamError):
            await second

    assert not [
        frame
        for frame in _h2_frames(b"".join(server.written[written_before_expiry:]))
        if isinstance(frame, hyperframe.frame.HeadersFrame)
    ], "request headers were written on an expired pin"


def test_a_remembered_answer_that_lapses_during_the_lookup_is_not_used(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    from headroom.proxy import upstream_guard

    def resolve(*args: object, **kwargs: object) -> list[object]:
        if not calls:
            calls.append("first")
            return [
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("20.10.10.10", 0))
            ]
        clock.offset = upstream_guard._REMEMBER_MAX_AGE_S + 1.0  # the lookup outlives it
        raise socket.gaierror(socket.EAI_AGAIN, "resolver unavailable")

    calls: list[str] = []
    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    assert is_safe_upstream_url("https://gw.example/v1") is True
    _drain()
    upstream_guard.clear_validated_addresses()
    clock.offset = upstream_guard._REMEMBER_MAX_AGE_S - 1.0  # still usable when the check starts

    assert is_safe_upstream_url("https://gw.example/v1") is False


def test_a_pin_from_a_remembered_answer_lapses_with_it(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import guarded_pin

    down = socket.gaierror(socket.EAI_AGAIN, "resolver unavailable")
    _answers(monkeypatch, "gw.example", ["20.10.10.10", down])
    assert is_safe_upstream_url("https://gw.example/v1") is True
    _drain()
    upstream_guard.clear_validated_addresses()
    clock.offset = upstream_guard._REMEMBER_MAX_AGE_S - 10.0

    assert is_safe_upstream_url("https://gw.example/v1") is True
    pin = guarded_pin("gw.example")
    assert pin is not None and pin.expires_at - clock.monotonic() <= 10.0


def test_a_remembered_answer_stops_standing_in_once_it_is_too_old(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """While DNS stays down, an address the name may have given up is not dialled forever."""
    from headroom.proxy import upstream_guard

    down = socket.gaierror(socket.EAI_AGAIN, "resolver unavailable")
    _answers(monkeypatch, "gw.example", ["20.10.10.10", down, down])
    assert is_safe_upstream_url("https://gw.example/v1") is True
    _drain()
    assert is_safe_upstream_url("https://gw.example/v1") is True  # stands in for the outage
    _drain()
    clock.offset = upstream_guard._REMEMBER_MAX_AGE_S

    assert is_safe_upstream_url("https://gw.example/v1") is False


def test_a_destination_left_to_the_outbound_proxy_is_never_answered_from_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proxy resolves it by name, so only this request's own answer may admit it."""
    monkeypatch.setenv("HEADROOM_PROXIED_BASE_URLS", "gw.example")
    _answers(monkeypatch, "gw.example", ["20.10.10.10", "10.0.0.5"])
    assert is_safe_upstream_url("https://gw.example/v1") is True
    _drain()

    assert is_safe_upstream_url("https://gw.example/v1") is False


def test_a_network_at_its_quota_replaces_its_own_oldest_name(
    slow_zone: _SlowZone, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy import upstream_guard

    monkeypatch.setattr(upstream_guard, "_REMEMBER_MAX_PER_CLIENT", 2)
    slow_zone.release.set()
    _remember_names(_LEGIT, ["old.slow.example", "mid.slow.example", "new.slow.example"])
    slow_zone.release.clear()
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.05")

    # With DNS slow, only a remembered name can still be answered.
    assert is_safe_upstream_url("https://new.slow.example/v1") is True
    assert is_safe_upstream_url("https://mid.slow.example/v1") is True
    assert is_safe_upstream_url("https://old.slow.example/v1") is False


_IDN_SPELLINGS = ("faß.example", "xn--fa-hia.example")


@pytest.mark.parametrize("listed", _IDN_SPELLINGS)
@pytest.mark.parametrize("requested", _IDN_SPELLINGS)
async def test_guard_and_transport_agree_on_every_spelling_of_a_proxied_idn(
    monkeypatch: pytest.MonkeyPatch, listed: str, requested: str
) -> None:
    """A name forwarded by the proxy is never answered from memory, in any spelling."""
    from headroom.proxy.upstream_pinning import GuardedUpstreamRefusingTransport

    monkeypatch.setenv("HEADROOM_PROXIED_BASE_URLS", listed)
    _answers(monkeypatch, "xn--fa-hia.example", ["20.10.10.10", "10.0.0.5"])
    url = f"https://{requested}/v1"
    assert is_safe_upstream_url(url) is True

    # The transport lets the guarded request leave through the proxy by name ...
    forwarded: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        forwarded.append(str(request.url))
        return httpx.Response(200)

    transport = GuardedUpstreamRefusingTransport(
        httpx.MockTransport(upstream), "proxy route", via_proxy=True
    )
    async with httpx.AsyncClient(transport=transport) as client:
        assert (await client.get(url)).status_code == 200
    assert forwarded == ["https://xn--fa-hia.example/v1"]

    # ... so the guard must look the name up again rather than reuse its answer.
    _drain()
    assert is_safe_upstream_url(url) is False


@pytest.mark.parametrize("env", ["HEADROOM_PROXIED_BASE_URLS", "HEADROOM_ALLOWED_BASE_URLS"])
def test_a_malformed_destination_entry_is_skipped_not_fatal(
    monkeypatch: pytest.MonkeyPatch, env: str
) -> None:
    from headroom.proxy.upstream_guard import allowlisted_destinations, destination_listed

    _answers(monkeypatch, "public.example", ["20.10.10.10"])
    monkeypatch.setenv(env, "[::1, gw.example")

    allow = allowlisted_destinations(env)
    assert allow is not None and destination_listed(allow, "https", "gw.example", None)
    if env == "HEADROOM_PROXIED_BASE_URLS":
        assert is_safe_upstream_url("https://public.example/v1") is True


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.mark.parametrize("env", ["HEADROOM_ALLOWED_BASE_URLS", "HEADROOM_PROXIED_BASE_URLS"])
@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("https://demo:dummy-password@gateway.example:bad", "not a valid host, port or URL"),
        ("ftp://demo:dummy-password@gateway.example", "unsupported scheme"),
    ],
)
def test_a_rejected_destination_entry_is_logged_without_its_text(
    monkeypatch: pytest.MonkeyPatch, env: str, entry: str, reason: str
) -> None:
    """Entries can carry credentials; the warning names the setting and position only."""
    from headroom.proxy import upstream_guard

    # Attached to the module's own logger: caplog misses `headroom.*` records
    # once the proxy's logging setup has run elsewhere in the session.
    records = _Records()
    upstream_guard.logger.addHandler(records)
    previous_level = upstream_guard.logger.level
    upstream_guard.logger.setLevel(logging.WARNING)
    try:
        monkeypatch.setenv(env, f"{entry}, backup.example")
        upstream_guard._parse_destinations.cache_clear()  # parse, and log, now
        allow = upstream_guard.allowlisted_destinations(env)
    finally:
        upstream_guard.logger.removeHandler(records)
        upstream_guard.logger.setLevel(previous_level)

    assert allow is not None
    assert upstream_guard.destination_listed(allow, "https", "backup.example", None)
    assert any(f"{env} entry 1: {reason}" in message for message in records.messages)
    assert not any("dummy-password" in m or "demo:" in m for m in records.messages)


@pytest.mark.parametrize("listed", _IDN_SPELLINGS)
@pytest.mark.parametrize("requested", _IDN_SPELLINGS)
def test_the_allowlist_matches_every_spelling_of_an_idn(
    monkeypatch: pytest.MonkeyPatch, listed: str, requested: str
) -> None:
    def no_lookup(*args: object, **kwargs: object) -> list[object]:
        raise AssertionError("allowlist mode must not resolve")

    monkeypatch.setattr(socket, "getaddrinfo", no_lookup)
    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", listed)

    assert is_safe_upstream_url(f"https://{requested}/v1") is True


# ---------------------------------------------------------------------------
# Pool saturation and long-request pin refresh regressions (GH #5276).
# ---------------------------------------------------------------------------


def _saturate_resolver_pool(
    count: int,
) -> tuple[threading.Event, list[object]]:
    """Block ``count`` workers in ``_RESOLVER_POOL`` until the returned event is set."""
    from headroom.proxy.upstream_guard import _RESOLVER_POOL

    release = threading.Event()
    entered = threading.Barrier(count + 1, timeout=5)

    def _hold() -> None:
        entered.wait()
        release.wait(10)

    futures = [_RESOLVER_POOL.submit(_hold) for _ in range(count)]
    entered.wait()
    return release, futures  # type: ignore[return-value]


def _release_pool(release: threading.Event, futures: list[object]) -> None:
    release.set()
    for fut in futures:
        fut.result(timeout=10)  # type: ignore[attr-defined]


def test_remembered_host_is_not_falsely_rejected_near_expiry_under_pool_saturation(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """A previously-validated public host must not stall 3s and expire under pool saturation."""
    import time as _time

    from headroom.proxy import upstream_guard

    _answers(monkeypatch, "api.subq.ai", ["99.83.234.4", "99.83.234.4"])
    upstream_guard.clear_validated_addresses()
    assert is_safe_upstream_url("https://api.subq.ai/v1") is True
    _drain()

    upstream_guard.clear_validated_addresses()
    clock.offset = upstream_guard._REMEMBER_MAX_AGE_S - 1.0
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "3.0")

    workers = upstream_guard._RESOLVER_POOL._max_workers
    release, futures = _saturate_resolver_pool(workers)
    try:
        started = _time.perf_counter()
        result = is_safe_upstream_url("https://api.subq.ai/v1")
        elapsed = _time.perf_counter() - started
    finally:
        _release_pool(release, futures)
        _drain()

    assert result is True
    assert elapsed < 1.0, f"remembered lookup stalled for {elapsed:.2f}s under pool saturation"


async def test_async_remembered_host_is_not_falsely_rejected_near_expiry_under_pool_saturation(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """Async twin: a remembered host returns promptly under pool saturation without expiring."""
    import time as _time

    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    _answers(monkeypatch, "api.subq.ai", ["99.83.234.4", "99.83.234.4"])
    upstream_guard.clear_validated_addresses()
    assert await is_safe_upstream_url_async("https://api.subq.ai/v1") is True
    _drain()

    upstream_guard.clear_validated_addresses()
    clock.offset = upstream_guard._REMEMBER_MAX_AGE_S - 1.0
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "3.0")

    workers = upstream_guard._RESOLVER_POOL._max_workers
    release, futures = _saturate_resolver_pool(workers)
    try:
        started = _time.perf_counter()
        result = await is_safe_upstream_url_async("https://api.subq.ai/v1")
        elapsed = _time.perf_counter() - started
    finally:
        _release_pool(release, futures)
        _drain()

    assert result is True
    assert elapsed < 1.0, f"async remembered lookup stalled for {elapsed:.2f}s"


def test_concurrent_same_host_requests_succeed_under_pool_contention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent callers for one uncached public host share a single lookup when only 1 worker is free."""
    from headroom.proxy import upstream_guard

    calls = 0
    calls_lock = threading.Lock()
    dns_release = threading.Event()
    real_getaddrinfo = socket.getaddrinfo

    def _resolve(host: object, *args: object, **kwargs: object) -> list[object]:
        nonlocal calls
        if host != "api.subq.ai":
            return real_getaddrinfo(host, *args, **kwargs)  # type: ignore[arg-type]
        with calls_lock:
            calls += 1
        assert dns_release.wait(timeout=5), "fake DNS lookup was never released"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("99.83.234.4", 0))]

    joined: list[object] = []
    joined_lock = threading.Lock()
    start = upstream_guard._RESOLVER.start

    def _join(*args: object, **kwargs: object) -> object:
        lookup = start(*args, **kwargs)  # type: ignore[arg-type]
        with joined_lock:
            joined.append(lookup)
        return lookup

    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _resolve)
    monkeypatch.setattr(upstream_guard._RESOLVER, "start", _join)
    upstream_guard.clear_validated_addresses()

    workers = upstream_guard._RESOLVER_POOL._max_workers
    release, futures = _saturate_resolver_pool(workers - 1)
    results: list[bool] = []
    results_lock = threading.Lock()

    def _worker() -> None:
        verdict = is_safe_upstream_url("https://api.subq.ai/v1")
        with results_lock:
            results.append(verdict)

    try:
        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for t in threads:
            t.start()
        # Hold the fake DNS response until all 8 callers share the in-flight lookup.
        _wait_for(lambda: len(joined) == 8)
        dns_release.set()
        for t in threads:
            t.join(10)
    finally:
        dns_release.set()
        _release_pool(release, futures)
        _drain()

    assert results == [True] * 8
    assert calls == 1
    assert all(lookup is joined[0] for lookup in joined)


def test_ip_literals_are_judged_without_pool_under_saturation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IP literals need no DNS lookup and must stay fast and fail-closed under pool saturation."""
    import time as _time

    from headroom.proxy import upstream_guard

    def _no_dns(*args: object, **kwargs: object) -> list[object]:
        raise AssertionError("canonical IP literals must not touch socket.getaddrinfo")

    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _no_dns)
    upstream_guard.clear_validated_addresses()

    workers = upstream_guard._RESOLVER_POOL._max_workers
    release, futures = _saturate_resolver_pool(workers)
    try:
        started = _time.perf_counter()
        assert is_safe_upstream_url("https://8.8.8.8/v1") is True
        assert is_safe_upstream_url("http://127.0.0.1/v1") is False
        assert is_safe_upstream_url("http://169.254.169.254/latest/meta-data/") is False
        assert is_safe_upstream_url("http://10.0.0.1/v1") is False
        assert is_safe_upstream_url("http://[::1]/v1") is False
        elapsed = _time.perf_counter() - started
    finally:
        _release_pool(release, futures)

    assert elapsed < 0.5
    assert upstream_guard.validated_addresses("8.8.8.8") == ("8.8.8.8",)


async def test_never_validated_host_still_fails_closed_under_pool_saturation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A never-validated host that cannot resolve before timeout MUST still fail closed."""
    from headroom.proxy import upstream_guard
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    monkeypatch.delenv("HEADROOM_ALLOWED_BASE_URLS", raising=False)
    monkeypatch.setenv("HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S", "0.1")
    upstream_guard.clear_validated_addresses()

    workers = upstream_guard._RESOLVER_POOL._max_workers
    release, futures = _saturate_resolver_pool(workers)
    try:
        assert is_safe_upstream_url("https://never-seen.example/v1") is False
        assert await is_safe_upstream_url_async("https://never-seen.example/v1") is False
    finally:
        _release_pool(release, futures)
        _drain()


async def test_retry_request_refreshes_expired_pin_and_rejects_rebind(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """A lapsed pin is re-validated before dialing in _retry_request instead of raising UnpinnableUpstreamError."""
    from fastapi import HTTPException

    from headroom.proxy import upstream_guard
    from headroom.proxy.server import HeadroomProxy, ProxyConfig
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import install_upstream_pinning

    _answers(monkeypatch, "gw.example", ["20.10.10.10", "20.10.10.10", "127.0.0.1"])
    dialled = _KeepAliveBackend()
    proxy = HeadroomProxy(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )
    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        proxy.http_client = client
        upstream_guard.clear_validated_addresses()
        assert await is_safe_upstream_url_async("http://gw.example/v1") is True

        # Outlive the 60s pin before _retry_request dials.
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        resp = await proxy._retry_request("POST", "http://gw.example/v1", {}, {"x": 1})
        assert resp.status_code == 200
        assert dialled.targets == ["20.10.10.10"]

        # If the host rebinds to an internal IP when the pin lapses, refuse with 400 and never dial.
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        with pytest.raises(HTTPException) as refused:
            await proxy._retry_request("POST", "http://gw.example/v1", {}, {"x": 1})
        assert refused.value.status_code == 400
        assert dialled.targets == ["20.10.10.10"]


async def test_stream_response_refreshes_expired_pin_and_rejects_rebind(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """Streaming requests that outlive the 60s pin re-validate before opening the upstream stream."""
    from fastapi import HTTPException

    from headroom.proxy import upstream_guard
    from headroom.proxy.server import HeadroomProxy, ProxyConfig
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import install_upstream_pinning

    class _SSEBackend(httpcore.AsyncNetworkBackend):
        def __init__(self) -> None:
            self.targets: list[str] = []

        async def connect_tcp(
            self, host: str, port: int, *args: object, **kwargs: object
        ) -> object:
            self.targets.append(host)
            return httpcore.AsyncMockStream(
                [b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n\n"]
            )

    _answers(monkeypatch, "gw.example", ["20.10.10.10", "20.10.10.10", "169.254.169.254"])
    dialled = _SSEBackend()
    proxy = HeadroomProxy(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )
    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        proxy.http_client = client
        upstream_guard.clear_validated_addresses()
        assert await is_safe_upstream_url_async("http://gw.example/v1/chat/completions") is True

        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        resp = await proxy._stream_response(
            "http://gw.example/v1/chat/completions",
            {"authorization": "Bearer k"},
            {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            "openai",
            "gpt-4o",
            "req-1",
            10,
            10,
            0,
            [],
            {},
            0.0,
        )
        assert resp.status_code == 200
        assert dialled.targets == ["20.10.10.10"]

        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        with pytest.raises(HTTPException) as refused:
            await proxy._stream_response(
                "http://gw.example/v1/chat/completions",
                {"authorization": "Bearer k"},
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
                "openai",
                "gpt-4o",
                "req-2",
                10,
                10,
                0,
                [],
                {},
                0.0,
            )
        assert refused.value.status_code == 400
        assert dialled.targets == ["20.10.10.10"]


async def test_openai_responses_and_passthrough_refresh_expired_pin_and_reject_rebind(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """handle_openai_responses and handle_passthrough refresh lapsed pins and return 400 on rebind."""
    from fastapi import HTTPException
    from starlette.requests import Request

    from headroom.proxy import upstream_guard
    from headroom.proxy.server import HeadroomProxy, ProxyConfig
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import install_upstream_pinning
    from tests.test_openai_codex_routing import _DummyTokenizer

    monkeypatch.setattr("headroom.tokenizers.get_tokenizer", lambda model: _DummyTokenizer())
    _answers(
        monkeypatch,
        "gw.example",
        ["20.10.10.10", "20.10.10.10", "127.0.0.1", "20.10.10.10", "20.10.10.10", "10.0.0.1"],
    )
    dialled = _KeepAliveBackend()
    proxy = HeadroomProxy(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )

    def _req(path: str, payload: bytes) -> Request:
        async def _receive() -> dict[str, object]:
            return {"type": "http.request", "body": payload, "more_body": False}

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "query_string": b"",
            "headers": [
                (b"authorization", b"Bearer sk-test"),
                (b"content-type", b"application/json"),
                (b"x-headroom-base-url", b"http://gw.example/v1"),
            ],
        }
        return Request(scope, _receive)

    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        proxy.http_client = client

        # 1. handle_openai_responses: expire pin right before _retry_request
        upstream_guard.clear_validated_addresses()
        orig_retry = proxy._retry_request

        async def _expire_then_retry(*args: object, **kwargs: object) -> httpx.Response:
            clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
            return await orig_retry(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(proxy, "_retry_request", _expire_then_retry)
        resp = await proxy.handle_openai_responses(
            _req("/v1/responses", b'{"model":"gpt-4o","input":"hello"}')
        )
        assert resp.status_code == 200
        assert dialled.targets == ["20.10.10.10"]

        # Rebind to 127.0.0.1 must surface HTTPException(400), not be swallowed into 502.
        upstream_guard.clear_validated_addresses()
        with pytest.raises(HTTPException) as refused:
            await proxy.handle_openai_responses(
                _req("/v1/responses", b'{"model":"gpt-4o","input":"hello"}')
            )
        assert refused.value.status_code == 400
        assert dialled.targets == ["20.10.10.10"]

        # 2. handle_passthrough: expire pin before send
        upstream_guard.clear_validated_addresses()
        assert await is_safe_upstream_url_async("http://gw.example/v1/models") is True
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        pt_resp = await proxy.handle_passthrough(
            _req("/v1/models", b""), "http://gw.example/v1", "models", "openai"
        )
        assert pt_resp.status_code == 200

        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        with pytest.raises(HTTPException) as pt_refused:
            await proxy.handle_passthrough(
                _req("/v1/models", b""), "http://gw.example/v1", "models", "openai"
            )
        assert pt_refused.value.status_code == 400
        assert dialled.targets == ["20.10.10.10"]


async def test_gemini_generate_content_and_count_tokens_preserve_400_on_lapsed_pin_refusal(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """Gemini generateContent (sync + stream) and countTokens must surface HTTP 400, never 502."""
    from fastapi import HTTPException
    from starlette.requests import Request

    from headroom.proxy import upstream_guard
    from headroom.proxy.server import HeadroomProxy, ProxyConfig
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async
    from headroom.proxy.upstream_pinning import install_upstream_pinning
    from tests.test_openai_codex_routing import _DummyTokenizer

    monkeypatch.setattr("headroom.tokenizers.get_tokenizer", lambda model: _DummyTokenizer())
    _answers(
        monkeypatch,
        "gw.example",
        ["20.10.10.10", "127.0.0.1", "20.10.10.10", "127.0.0.1", "20.10.10.10", "127.0.0.1"],
    )
    dialled = _KeepAliveBackend()
    proxy = HeadroomProxy(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )

    payload = b'{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}'

    def _gemini_req(path: str, query: bytes = b"") -> Request:
        async def _receive() -> dict[str, object]:
            return {"type": "http.request", "body": payload, "more_body": False}

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "query_string": query,
            "headers": [(b"content-type", b"application/json")],
        }
        return Request(scope, _receive)

    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        proxy.http_client = client

        # 1. Non-streaming generateContent: lapsed pin fails revalidation -> HTTP 400 (not 502)
        upstream_guard.clear_validated_addresses()
        assert await is_safe_upstream_url_async("http://gw.example") is True
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        with pytest.raises(HTTPException) as sync_refused:
            await proxy.handle_gemini_generate_content(
                _gemini_req("/v1beta/models/gemini-2.5-flash:generateContent"),
                "gemini-2.5-flash",
                upstream_base_url="http://gw.example",
            )
        assert sync_refused.value.status_code == 400

        # 2. Streaming streamGenerateContent: lapsed pin fails revalidation -> HTTP 400 (not 502)
        upstream_guard.clear_validated_addresses()
        assert await is_safe_upstream_url_async("http://gw.example") is True
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        with pytest.raises(HTTPException) as stream_refused:
            await proxy.handle_gemini_stream_generate_content(
                _gemini_req("/v1beta/models/gemini-2.5-flash:streamGenerateContent", b"alt=sse"),
                "gemini-2.5-flash",
                upstream_base_url="http://gw.example",
            )
        assert stream_refused.value.status_code == 400

        # 3. countTokens: lapsed pin fails revalidation -> HTTP 400 (not 502)
        upstream_guard.clear_validated_addresses()
        assert await is_safe_upstream_url_async("http://gw.example") is True
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        with pytest.raises(HTTPException) as count_refused:
            await proxy.handle_gemini_count_tokens(
                _gemini_req("/v1beta/models/gemini-2.5-flash:countTokens"),
                "gemini-2.5-flash",
                upstream_base_url="http://gw.example",
            )
        assert count_refused.value.status_code == 400

        assert dialled.targets == []


async def test_retry_request_pin_refusal_redacts_query_credentials_in_logs(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, caplog: pytest.LogCaptureFixture
) -> None:
    """Pin refusal warnings must strip query credentials (e.g. Gemini ?key=...) from logged URLs."""
    import logging

    from fastapi import HTTPException

    from headroom.proxy import upstream_guard
    from headroom.proxy.server import HeadroomProxy, ProxyConfig
    from headroom.proxy.upstream_guard import is_safe_upstream_url_async

    _answers(monkeypatch, "gw.example", ["20.10.10.10", "127.0.0.1"])
    proxy = HeadroomProxy(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )
    secret_key = "AIzaSuperSecretTestKey999"
    url_with_key = (
        f"http://gw.example/v1beta/models/gemini-2.5-flash:generateContent?key={secret_key}"
    )

    upstream_guard.clear_validated_addresses()
    assert await is_safe_upstream_url_async(url_with_key) is True
    clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0

    with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
        with pytest.raises(HTTPException) as refused:
            await proxy._retry_request("POST", url_with_key, {}, {"contents": []})

    assert refused.value.status_code == 400
    assert secret_key not in caplog.text
    assert "http://gw.example/v1beta/models/gemini-2.5-flash:generateContent" in caplog.text


async def test_chatgpt_responses_ignores_expired_unused_custom_gateway_override(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    """ChatGPT-authenticated Responses requests must not 400 on an expired unused custom gateway."""
    from starlette.requests import Request

    from headroom.proxy import upstream_guard
    from headroom.proxy.server import HeadroomProxy, ProxyConfig
    from headroom.proxy.upstream_pinning import install_upstream_pinning
    from tests.test_openai_codex_routing import _DummyTokenizer

    monkeypatch.setattr("headroom.tokenizers.get_tokenizer", lambda model: _DummyTokenizer())
    # Entry check sees public IP for gw.example; later re-check sees internal IP.
    _answers(monkeypatch, "gw.example", ["20.10.10.10", "127.0.0.1"])
    dialled = _KeepAliveBackend()
    proxy = HeadroomProxy(
        ProxyConfig(
            host="127.0.0.1",
            port=_free_port(),
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
        )
    )

    payload = b'{"model":"gpt-5","input":"hello","store":false}'

    async def _receive() -> dict[str, object]:
        return {"type": "http.request", "body": payload, "more_body": False}

    req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "query_string": b"",
            "headers": [
                (b"authorization", b"Bearer chatgpt-token"),
                (b"chatgpt-account-id", b"acct-test"),
                (b"content-type", b"application/json"),
                (b"x-headroom-base-url", b"http://gw.example/v1"),
            ],
        },
        _receive,
    )

    # Expire the unused custom gateway pin during pre-send processing (before dispatch).
    orig_count = proxy._count_tokens_offloaded

    async def _slow_count(*args: object, **kwargs: object) -> object:
        result = await orig_count(*args, **kwargs)  # type: ignore[arg-type]
        clock.offset += upstream_guard._PIN_TTL_SECONDS + 1.0
        return result

    monkeypatch.setattr(proxy, "_count_tokens_offloaded", _slow_count)

    async with install_upstream_pinning(httpx.AsyncClient()) as client:
        client._transport._pool._network_backend._inner = dialled  # type: ignore[attr-defined]
        proxy.http_client = client
        upstream_guard.clear_validated_addresses()

        resp = await proxy.handle_openai_responses(req)
        assert resp.status_code == 200
        assert dialled.targets == ["chatgpt.com"]
