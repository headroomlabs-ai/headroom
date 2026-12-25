"""Upstream watchdog against a real HTTP/2 connection, not a stand-in transport.

``test_upstream_watchdog.py`` models a jammed connection with a transport that
awaits an Event, which proves the deadline fires but not what httpcore does
when it is cancelled mid-wait. These tests run the proxy's real upstream
client (``_provider_httpx_client_options`` -> ``_new_upstream_client`` ->
watchdog, so real httpx, httpcore and h2) over TLS with ALPN ``h2`` against an
in-process loopback HTTP/2 server built on the ``h2`` package, which
``httpx[http2]`` already installs.

The server advertises ``SETTINGS_MAX_CONCURRENT_STREAMS`` and can hold a
stream open without answering, which is how a provider jams the shared
connection: the next request waits on httpcore's stream-slot semaphore, which
neither the pool nor the connect timeout bounds.

The stream-leak tests at the end drive the whole proxy app against the same
server: abandoned requests stay counted by ``h2`` until the connection is full.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import ipaddress
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h2.config
import h2.connection
import h2.errors
import h2.events
import h2.exceptions
import h2.settings
import httpx
import pytest
from hyperframe.frame import HeadersFrame

from headroom.proxy import request_limit_policy, upstream_watchdog
from headroom.proxy import server as server_module
from headroom.proxy.server import HeadroomProxy, ProxyConfig, create_app
from headroom.proxy.upstream_watchdog import (
    PHASE_SEND,
    UpstreamClientGeneration,
    UpstreamWatchdogTimeout,
    close_upstream_client,
    gateway_timeout_status,
    install_upstream_watchdog,
)

WATCHDOG_SECONDS = 0.5
MAX_STREAMS = h2.settings.SettingCodes.MAX_CONCURRENT_STREAMS


def _self_signed_loopback_cert(tmp_path: Path) -> tuple[str, str]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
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


@dataclass
class _Conn:
    index: int
    h2: h2.connection.H2Connection
    writer: asyncio.StreamWriter
    alpn: str | None
    settings_acks: int = 0
    paths: dict[int, str] = field(default_factory=dict)
    held: list[int] = field(default_factory=list)

    def flush(self) -> None:
        self.writer.write(self.h2.data_to_send())

    def respond(self, stream_id: int, body: bytes = b'{"ok": true}') -> None:
        self.h2.send_headers(
            stream_id,
            [
                (":status", "200"),
                ("content-type", "application/json"),
                ("content-length", str(len(body))),
            ],
        )
        self.h2.send_data(stream_id, body, end_stream=True)
        self.flush()


class _H2Upstream:
    """Loopback HTTP/2 server: answers every request except ``/hold``, which it holds.

    With ``hold_all`` set it holds every path, as a stalled provider does.
    """

    def __init__(self, cert: str, key: str, *, max_streams: int) -> None:
        self.max_streams = max_streams
        self.hold_all = False
        self.reset_head = False
        self.methods: list[str] = []
        self.conns: list[_Conn] = []
        # (connection index, stream id, path) for every request whose headers arrived.
        self.requests: list[tuple[int, int, str]] = []
        self.errors: list[BaseException] = []
        self._ssl = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        self._ssl.load_cert_chain(cert, key)
        self._ssl.set_alpn_protocols(["h2"])
        self._server: asyncio.Server | None = None
        self.port = 0

    async def __aenter__(self) -> _H2Upstream:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, ssl=self._ssl)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        for conn in self.conns:
            conn.writer.close()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._server.wait_closed(), 1.0)

    def url(self, path: str) -> str:
        return f"https://127.0.0.1:{self.port}{path}"

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        ssl_object = writer.get_extra_info("ssl_object")
        conn = _Conn(
            index=len(self.conns),
            h2=h2.connection.H2Connection(h2.config.H2Configuration(client_side=False)),
            writer=writer,
            alpn=ssl_object.selected_alpn_protocol() if ssl_object else None,
        )
        self.conns.append(conn)
        # One SETTINGS frame carrying the limit, as a provider sends it.
        conn.h2.local_settings = h2.settings.Settings(
            client=False, initial_values={MAX_STREAMS: self.max_streams}
        )
        conn.h2.initiate_connection()
        conn.flush()
        try:
            while data := await reader.read(65535):
                for event in conn.h2.receive_data(data):
                    self._on_event(conn, event)
                conn.flush()
        except (ConnectionError, asyncio.CancelledError):
            pass
        except Exception as exc:  # surfaced by ``_bounded`` and ``errors == []``
            self.errors.append(exc)
            # Fail the client's open streams now rather than at its read timeout.
            with contextlib.suppress(Exception):
                conn.h2.close_connection(error_code=h2.errors.ErrorCodes.INTERNAL_ERROR)
                conn.flush()
            writer.close()

    def _on_event(self, conn: _Conn, event: h2.events.Event) -> None:
        if isinstance(event, h2.events.RequestReceived):
            path = dict(event.headers)[b":path"].decode()
            conn.paths[event.stream_id] = path
            self.requests.append((conn.index, event.stream_id, path))
            self.methods.append(dict(event.headers)[b":method"].decode())
        elif isinstance(event, h2.events.DataReceived):
            conn.h2.acknowledge_received_data(event.flow_controlled_length, event.stream_id)
        elif isinstance(event, h2.events.StreamEnded):
            if self.reset_head and self.methods[-1] == "HEAD":
                conn.h2.reset_stream(event.stream_id, h2.errors.ErrorCodes.REFUSED_STREAM)
            elif self.hold_all or conn.paths[event.stream_id].startswith("/hold"):
                conn.held.append(event.stream_id)
            else:
                conn.respond(event.stream_id)
        elif isinstance(event, h2.events.SettingsAcknowledged):
            conn.settings_acks += 1

    def lower_max_streams(self, conn: _Conn, value: int) -> None:
        conn.h2.update_settings({MAX_STREAMS: value})
        conn.flush()


async def _until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


async def _bounded(upstream: _H2Upstream, awaitable: Any, timeout: float = 3.0) -> Any:
    """Await a request with a short bound; a fixture failure fails fast, naming its error."""
    try:
        return await asyncio.wait_for(awaitable, timeout)
    except UpstreamWatchdogTimeout:
        raise
    except (TimeoutError, httpx.TransportError) as exc:
        if upstream.errors:
            raise AssertionError(f"upstream fixture failed: {upstream.errors!r}") from exc
        raise


def _proxy(cert: str, *, watchdog_seconds: float, **config: Any) -> HeadroomProxy:
    """A proxy whose shared clients are built exactly as ``startup`` builds them."""
    proxy_config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        http2=True,
        upstream_watchdog_seconds=watchdog_seconds,
        # pool and connect timeouts both come from this: httpx's own pool
        # timeout is short, and the tests show it never fires on the jam.
        connect_timeout_seconds=0.2,
        **config,
    )
    proxy = HeadroomProxy(proxy_config)
    http2, kwargs = server_module._provider_httpx_client_options(
        proxy_config, ssl.create_default_context(cafile=cert)
    )
    assert http2
    proxy._upstream_http2 = http2
    proxy._upstream_client_kwargs = kwargs
    proxy._install_upstream_clients()
    return proxy


async def _close(proxy: HeadroomProxy, *tasks: asyncio.Task[Any]) -> None:
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    await proxy._upstream_retirer.shutdown(close_timeout=0.5)
    for client in {proxy.http_client, proxy.http_client_h1}:
        if client is not None:
            await close_upstream_client(client, timeout=0.5)


async def _hold_the_only_stream(
    upstream: _H2Upstream, client: httpx.AsyncClient
) -> asyncio.Task[httpx.Response]:
    """Open ``/hold`` and wait until the client has applied the server's limit."""
    held = asyncio.create_task(client.post(upstream.url("/hold"), json={"n": 1}))
    await _until(lambda: bool(upstream.conns) and bool(upstream.conns[0].held))
    # The client acks SETTINGS only after httpcore applied MAX_CONCURRENT_STREAMS.
    await _until(lambda: upstream.conns[0].settings_acks >= 1)
    return held


@pytest.fixture
def cert(tmp_path: Path) -> tuple[str, str]:
    return _self_signed_loopback_cert(tmp_path)


@pytest.fixture(autouse=True)
def _no_env_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    # The proxy's clients keep httpx's trust_env, so an HTTP(S)_PROXY in the
    # environment would route these loopback requests away from the fixture.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


@pytest.fixture(autouse=True)
def _no_native_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    # The send deadline is max(watchdog, pool + connect + margin); without the
    # margin the 0.5 s watchdog is the bound under test.
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)


async def test_held_stream_slot_times_out_recycles_and_fresh_client_answers(cert):
    async with _H2Upstream(*cert, max_streams=1) as upstream:
        proxy = _proxy(cert[0], watchdog_seconds=WATCHDOG_SECONDS)
        old_client, old_generation = proxy.http_client, proxy._upstream_generation
        assert old_client is not None and old_generation is not None
        old_transport = old_client._transport
        held = await _hold_the_only_stream(upstream, old_client)
        try:
            started = time.monotonic()
            with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
                await _bounded(upstream, old_client.post(upstream.url("/next"), json={"n": 2}))
            elapsed = time.monotonic() - started

            # (a) The jammed request fails at the watchdog bound, in the send
            # phase, and handlers answer it with 504.
            assert WATCHDOG_SECONDS * 0.8 < elapsed < WATCHDOG_SECONDS + 1.5
            assert excinfo.value.phase == PHASE_SEND
            assert gateway_timeout_status(excinfo.value, 502) == 504
            # It never reached the server: it was parked on the stream slot.
            assert upstream.conns[0].alpn == "h2"
            assert [path for _, _, path in upstream.requests] == ["/hold"]

            # (b) The jammed client was retired and a fresh generation installed.
            assert proxy.http_client._transport is not old_transport
            assert proxy._upstream_generation is not old_generation
            assert proxy._upstream_generation.number == 1
            assert proxy._upstream_retirer.pending == 1
            assert old_transport._pool.connections  # /hold is still open on it

            # (c) The next request goes out on a new connection and is answered
            # instead of queueing behind the held slot.
            response = await _bounded(
                upstream, proxy.http_client.post(upstream.url("/next"), json={"n": 3})
            )
            assert response.status_code == 200
            assert response.http_version == "HTTP/2"
            assert len(upstream.conns) == 2
            assert upstream.requests[-1][:1] == (1,)

            # The held stream still finishes on the retired client, which then closes.
            upstream.conns[0].respond(upstream.conns[0].held[0])
            assert (await _bounded(upstream, held)).status_code == 200
            await _until(lambda: proxy._upstream_retirer.pending == 0)
            assert not old_transport._pool.connections
            assert upstream.errors == []
        finally:
            await _close(proxy, held)


async def test_retry_path_recovers_from_held_stream_slot(cert):
    async with _H2Upstream(*cert, max_streams=1) as upstream:
        proxy = _proxy(
            cert[0],
            watchdog_seconds=WATCHDOG_SECONDS,
            retry_max_attempts=2,
            retry_base_delay_ms=0,
            retry_max_delay_ms=0,
        )
        assert proxy.http_client is not None
        held = await _hold_the_only_stream(upstream, proxy.http_client)
        try:
            started = time.monotonic()
            response = await _bounded(
                upstream,
                proxy._retry_request(
                    "POST", upstream.url("/v1/messages"), {"x-api-key": "k"}, {"model": "m"}
                ),
            )
            assert response.status_code == 200
            assert time.monotonic() - started < WATCHDOG_SECONDS + 1.5
            # First attempt parked on connection 0 and was never sent; the retry
            # went out on the fresh client's connection.
            assert [(i, p) for i, _, p in upstream.requests] == [
                (0, "/hold"),
                (1, "/v1/messages"),
            ]
            assert upstream.errors == []
        finally:
            await _close(proxy, held)


async def test_cancelled_slot_wait_leaves_stream_accounting_intact(cert):
    """httpcore frees nothing it did not take when the watchdog cancels the wait.

    Same connection throughout: the client is not recycled here. After the held
    stream ends, one request is answered (no slot leaked to the cancelled wait,
    and no read lock left held), and with a new stream held the next one is
    blocked again (no extra slot handed back by the cancellation).
    """
    async with _H2Upstream(*cert, max_streams=1) as upstream:
        proxy = _proxy(cert[0], watchdog_seconds=0)
        generation = UpstreamClientGeneration(0)
        fired: list[UpstreamClientGeneration] = []
        client = install_upstream_watchdog(
            proxy._new_upstream_client(http2=True),
            send_deadline=WATCHDOG_SECONDS,
            generation=generation,
            on_recycle=fired.append,
        )
        held = await _hold_the_only_stream(upstream, client)
        second_hold: asyncio.Task[httpx.Response] | None = None
        try:
            with pytest.raises(UpstreamWatchdogTimeout):
                await _bounded(upstream, client.post(upstream.url("/next"), json={"n": 2}))
            assert fired == [generation]

            conn = upstream.conns[0]
            conn.respond(conn.held.pop())
            assert (await _bounded(upstream, held)).status_code == 200
            response = await _bounded(upstream, client.post(upstream.url("/next"), json={}))
            assert response.status_code == 200
            assert len(upstream.conns) == 1

            second_hold = asyncio.create_task(client.post(upstream.url("/hold"), json={}))
            await _until(lambda: bool(conn.held))
            with pytest.raises(UpstreamWatchdogTimeout):
                await _bounded(upstream, client.post(upstream.url("/next"), json={"n": 4}))
            assert [p for _, _, p in upstream.requests] == ["/hold", "/next", "/hold"]
            assert generation.in_flight == 1  # only the second /hold
            assert upstream.errors == []
        finally:
            await _close(proxy, *[t for t in (held, second_hold) if t is not None])
            await close_upstream_client(client, timeout=0.5)


async def test_lowered_stream_limit_deadlocks_the_connection_and_recycle_escapes(cert):
    """The jam from the module docstring: the reader shrinking the slot count.

    Two streams are open when the server lowers MAX_CONCURRENT_STREAMS to 1.
    The task reading for them applies the change by acquiring a slot while it
    holds httpcore's read lock; no slot frees until a response is read, so the
    connection is deadlocked even though the server has answered. Only a fresh
    connection gets out.
    """
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        proxy = _proxy(cert[0], watchdog_seconds=WATCHDOG_SECONDS)
        old_client = proxy.http_client
        assert old_client is not None
        old_transport = old_client._transport
        first = asyncio.create_task(old_client.post(upstream.url("/hold"), json={"n": 1}))
        await _until(lambda: bool(upstream.conns) and upstream.conns[0].settings_acks >= 1)
        second = asyncio.create_task(old_client.post(upstream.url("/hold"), json={"n": 2}))
        conn = upstream.conns[0]
        await _until(lambda: len(conn.held) == 2)
        try:
            upstream.lower_max_streams(conn, 1)
            conn.respond(conn.held[0])
            await asyncio.sleep(0.3)
            # Answered by the server, never read by the client: the reader is
            # stuck applying the new limit, so the SETTINGS ack never comes.
            assert not first.done() and not second.done()
            assert conn.settings_acks == 1

            with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
                await _bounded(upstream, old_client.post(upstream.url("/next"), json={"n": 3}))
            assert excinfo.value.phase == PHASE_SEND
            assert proxy.http_client._transport is not old_transport

            response = await _bounded(
                upstream, proxy.http_client.post(upstream.url("/next"), json={"n": 4})
            )
            assert response.status_code == 200
            assert upstream.requests[-1][0] == 1
            assert upstream.errors == []
        finally:
            await _close(proxy, first, second)


async def test_without_the_watchdog_the_request_behind_a_held_slot_hangs(cert):
    """The failure the watchdog exists for, on the same server and client setup."""
    async with _H2Upstream(*cert, max_streams=1) as upstream:
        proxy = _proxy(cert[0], watchdog_seconds=0)
        client = proxy.http_client
        assert client is not None
        held = await _hold_the_only_stream(upstream, client)
        try:
            # httpx's pool and connect timeouts are 0.2 s here; neither fires.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(client.post(upstream.url("/next"), json={"n": 2}), 1.0)
            assert [p for _, _, p in upstream.requests] == ["/hold"]
            assert proxy.http_client is client
            assert proxy._upstream_generation is not None
            assert proxy._upstream_generation.number == 0
        finally:
            await _close(proxy, held)


# --- abandoned streams, through the proxy app -----------------------------------

MESSAGES = {
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "hi"}],
}
CHAT = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
BATCH = {"requests": [{"custom_id": "a", "params": MESSAGES}]}
GEMINI = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
HEADERS = {
    "x-api-key": "test-key",
    "authorization": "Bearer test-key",
    "x-goog-api-key": "test-key",
    "anthropic-version": "2023-06-01",
}


@contextlib.asynccontextmanager
async def _app(cert: str, upstream: _H2Upstream, **config: Any):
    """The proxy app over its real clients, and an ASGI client to call it with."""
    base = upstream.url("")
    config = {
        "optimize": False,
        "cache_enabled": False,
        "rate_limit_enabled": False,
        "cost_tracking_enabled": False,
        "log_requests": False,
        "ccr_inject_tool": False,
        "ccr_handle_responses": False,
        "ccr_context_tracking": False,
        "image_optimize": False,
        "http2": True,
        "retry_max_attempts": 1,
        "anthropic_api_url": base,
        "openai_api_url": base,
        "gemini_api_url": base,
        **config,
    }
    proxy_config = ProxyConfig(**config)
    app = create_app(proxy_config)
    proxy = app.state.proxy
    proxy._upstream_http2, proxy._upstream_client_kwargs = (
        server_module._provider_httpx_client_options(
            proxy_config, ssl.create_default_context(cafile=cert)
        )
    )
    proxy._install_upstream_clients()
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1", headers=HEADERS, timeout=None
    ) as caller:
        try:
            yield proxy, caller
        finally:
            await _close(proxy)


async def _abandon_streams(
    upstream: _H2Upstream, caller: httpx.AsyncClient, conn_index: int = 0
) -> None:
    """Fill one connection with requests whose callers gave up waiting for headers."""
    upstream.hold_all = True
    for n in range(upstream.max_streams):
        task = asyncio.create_task(caller.post("/v1/messages", json=MESSAGES))
        await _until(
            lambda n=n: (
                len(upstream.conns) > conn_index and len(upstream.conns[conn_index].held) == n + 1
            )
        )
        await _until(lambda: upstream.conns[conn_index].settings_acks >= 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    upstream.hold_all = False


@pytest.mark.parametrize(
    "path, body",
    [
        pytest.param("/v1/messages", MESSAGES, id="anthropic-buffered"),
        pytest.param("/v1/messages", {**MESSAGES, "stream": True}, id="anthropic-stream"),
        pytest.param("/v1/messages/count_tokens", MESSAGES, id="anthropic-count-tokens"),
        pytest.param("/v1/chat/completions", CHAT, id="openai-buffered"),
        pytest.param("/v1/chat/completions", {**CHAT, "stream": True}, id="openai-stream"),
        pytest.param("/v1beta/models/gemini-2.0-flash:generateContent", GEMINI, id="gemini"),
        pytest.param("/v1beta/models/gemini-2.0-flash:countTokens", GEMINI, id="gemini-count"),
        pytest.param("/v1/messages/batches", BATCH, id="anthropic-batch"),
        pytest.param("/v1/some/other/route", {"a": 1}, id="passthrough"),
        pytest.param("/v1/responses", {**CHAT, "input": "x" * 5000}, id="passthrough-oversize"),
    ],
)
async def test_app_recovers_when_abandoned_requests_exhaust_the_connection(
    cert, monkeypatch, path, body
):
    """Retries are off, so recovery cannot come from a handler's retry loop."""
    monkeypatch.setattr(request_limit_policy, "COMPRESSION_BODY_MAX_BYTES", 4096)
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream, retry_enabled=False) as (proxy, caller):
            await _abandon_streams(upstream, caller)
            before = len(upstream.requests)

            response = await _bounded(upstream, caller.post(path, json=body), 10)

            assert response.status_code == 200
            # One copy, on the replacement connection.
            assert [(i, p.split("?")[0]) for i, _, p in upstream.requests[before:]] == [(1, path)]
            assert proxy._upstream_generation.number == 1
            assert upstream.errors == []


async def test_readiness_probe_recovers_on_an_exhausted_connection(cert, monkeypatch):
    """The probe holds one client for HEAD and, when that fails, GET."""
    monkeypatch.delenv("HEADROOM_SKIP_UPSTREAM_CHECK", raising=False)
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream) as (proxy, caller):
            await _abandon_streams(upstream, caller)
            upstream.reset_head = True
            data = (await _bounded(upstream, caller.get("/readyz"), 10)).json()
            assert data["checks"]["upstream"]["error"] is None
            assert data["checks"]["upstream"]["status"] == "healthy"
            assert upstream.methods[2:] == ["HEAD", "GET"]
            assert proxy._upstream_generation.number == 1


async def test_upload_that_outlasts_a_swap_is_still_sent(cert):
    """This route picks its client, then awaits the caller's body."""
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream) as (proxy, caller):

            async def body():
                yield b'{"a":'
                assert proxy._recycle_upstream_clients(proxy._upstream_generation)
                await asyncio.gather(*proxy._upstream_retirer._tasks)
                yield b"1}"

            response = await _bounded(
                upstream, caller.post("/v1/responses/resp_1/cancel", content=body()), 10
            )
            assert response.status_code == 200
            assert len(upstream.requests) == 1


SLOW_PATHS = [
    pytest.param("/v1/messages", MESSAGES, id="buffered"),
    pytest.param("/v1/messages", {**MESSAGES, "stream": True}, id="stream"),
    pytest.param("/v1/chat/completions", CHAT, id="openai"),
    pytest.param("/v1beta/models/gemini-2.0-flash:generateContent", GEMINI, id="gemini"),
    pytest.param("/v1/some/other/route", {"a": 1}, id="passthrough"),
]


@pytest.mark.parametrize("ending", ["read-timeout", "drain"])
@pytest.mark.parametrize("path, body", SLOW_PATHS)
async def test_request_left_on_a_replaced_connection_is_not_sent_twice(cert, path, body, ending):
    """The swap takes away the traffic that kept the slow request's socket reads alive."""
    async with _H2Upstream(*cert, max_streams=100) as upstream:
        read = 0.5 if ending == "read-timeout" else 30
        async with _app(
            cert[0],
            upstream,
            retry_enabled=True,
            retry_max_attempts=3,
            retry_base_delay_ms=0,
            retry_max_delay_ms=0,
            request_timeout_seconds=read,
            anthropic_buffered_request_timeout_seconds=read,
        ) as (proxy, caller):
            if ending == "drain":
                proxy._upstream_retirer.grace_seconds = 0.2
            upstream.hold_all = True
            slow = asyncio.create_task(caller.post(path, json=body))
            await _until(lambda: bool(upstream.conns) and bool(upstream.conns[0].held))
            await _until(lambda: upstream.conns[0].settings_acks >= 1)
            assert proxy._recycle_upstream_clients(proxy._upstream_generation)
            upstream.hold_all = False  # a replay would be answered

            response = await _bounded(upstream, slow, 10)
            assert response.status_code == 504
            assert "TLS" not in response.text  # a timeout, not a certificate problem
            assert len(upstream.requests) == 1
            assert upstream.errors == []


@pytest.mark.parametrize("ending", ["read-timeout", "drain"])
async def test_answer_cut_off_on_a_replaced_connection_is_not_sent_twice(cert, ending):
    """The same once the buffered answer's headers have arrived."""
    async with _H2Upstream(*cert, max_streams=100) as upstream:
        read = 0.5 if ending == "read-timeout" else 30
        async with _app(
            cert[0],
            upstream,
            retry_enabled=True,
            retry_max_attempts=3,
            retry_base_delay_ms=0,
            upstream_watchdog_seconds=0,  # only httpx's own timeout can fire
            anthropic_buffered_request_timeout_seconds=read,
        ) as (proxy, caller):
            if ending == "drain":
                proxy._upstream_retirer.grace_seconds = 0.2
            upstream.hold_all = True
            slow = asyncio.create_task(caller.post("/v1/messages", json=MESSAGES))
            await _until(lambda: bool(upstream.conns) and bool(upstream.conns[0].held))
            conn, generation = upstream.conns[0], proxy._upstream_generation
            before = generation.last_progress
            conn.h2.send_headers(conn.held[0], [(":status", "200")])
            conn.flush()
            await _until(lambda: generation.last_progress > before)
            assert proxy._recycle_upstream_clients(generation)
            upstream.hold_all = False

            assert (await _bounded(upstream, slow, 10)).status_code == 504
            assert len(upstream.requests) == 1


@pytest.mark.parametrize("swapped, ending", [(False, "read-timeout"), (True, "peer-reset")])
async def test_other_failures_are_still_retried(cert, swapped, ending):
    """A native timeout without a swap, and an error the peer caused, behave as before."""
    async with _H2Upstream(*cert, max_streams=100) as upstream:
        async with _app(
            cert[0],
            upstream,
            retry_enabled=True,
            retry_max_attempts=2,
            retry_base_delay_ms=0,
            anthropic_buffered_request_timeout_seconds=0.5 if ending == "read-timeout" else 30,
        ) as (proxy, caller):
            upstream.hold_all = True
            slow = asyncio.create_task(caller.post("/v1/messages", json=MESSAGES))
            await _until(lambda: bool(upstream.conns) and bool(upstream.conns[0].held))
            if swapped:
                assert proxy._recycle_upstream_clients(proxy._upstream_generation)
            upstream.hold_all = False
            if ending == "peer-reset":
                conn = upstream.conns[0]
                conn.h2.reset_stream(conn.held[0], h2.errors.ErrorCodes.INTERNAL_ERROR)
                conn.flush()
            assert (await _bounded(upstream, slow, 10)).status_code == 200
            assert len(upstream.requests) == 2


async def test_request_already_sent_is_not_moved_when_the_peer_opens_too_many_streams(cert):
    """h2 raises ``TooManyStreamsError`` for the peer's streams as well as ours."""
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream) as (proxy, _caller):
            sent = asyncio.create_task(proxy.http_client.post(upstream.url("/hold"), json={}))
            await _until(lambda: bool(upstream.conns) and bool(upstream.conns[0].held))
            conn = upstream.conns[0]
            frames = b""
            for n in range(1, 105):  # httpcore lets a peer open 100
                frame = HeadersFrame(2 * n, conn.h2.encoder.encode([(":status", "200")]))
                frame.flags.add("END_HEADERS")
                frames += frame.serialize()
            conn.writer.write(frames)

            with pytest.raises(httpx.LocalProtocolError) as excinfo:
                await _bounded(upstream, sent)
            assert upstream_watchdog.is_stream_limit_error(excinfo.value)
            assert [p for _, _, p in upstream.requests] == ["/hold"]
            assert proxy._upstream_generation.number == 0


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"upstream_watchdog_seconds": 0}, id="watchdog-off"),
        pytest.param({"retry_enabled": True, "retry_max_attempts": 3}, id="retries-on"),
    ],
)
async def test_recovery_does_not_depend_on_the_watchdog_or_retry_settings(cert, config):
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream, **config) as (proxy, caller):
            for number in (1, 2):  # and it keeps working, one swap per exhaustion
                await _abandon_streams(upstream, caller, conn_index=number - 1)
                before = len(upstream.requests)
                response = await _bounded(upstream, caller.post("/v1/messages", json=MESSAGES), 10)
                assert response.status_code == 200
                assert [i for i, _, _ in upstream.requests[before:]] == [number]
                assert proxy._upstream_generation.number == number
            assert upstream.errors == []


async def test_concurrent_and_stale_failures_cause_one_swap(cert):
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream) as (proxy, caller):
            await _abandon_streams(upstream, caller)
            old_transport, old_generation = proxy.http_client._transport, proxy._upstream_generation
            old_generation.enter()  # keeps the retired transport open for the stale request
            try:
                responses = await _bounded(
                    upstream,
                    asyncio.gather(
                        *(caller.post("/v1/messages", json=MESSAGES) for _ in range(12))
                    ),
                    10,
                )
                assert [r.status_code for r in responses] == [200] * 12
                assert proxy._upstream_generation.number == 1

                # A request that fails on a retired transport is moved, not failed.
                request = httpx.Request("POST", upstream.url("/late"), json={})
                stale = await _bounded(upstream, old_transport.handle_async_request(request))
                assert stale.status_code == 200
                await stale.aclose()
                assert proxy._upstream_generation.number == 1
                assert [i for i, _, _ in upstream.requests] == [0] * 2 + [1] * 13
                assert upstream.errors == []
            finally:
                old_generation.leave()


async def test_healthy_stream_on_the_exhausted_connection_survives_the_swap(cert):
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream) as (proxy, caller):
            upstream.hold_all = True
            healthy = asyncio.create_task(
                caller.post("/v1/messages", json={**MESSAGES, "stream": True})
            )
            await _until(lambda: bool(upstream.conns) and bool(upstream.conns[0].held))
            await _until(lambda: upstream.conns[0].settings_acks >= 1)
            conn = upstream.conns[0]
            stream_id = conn.held[0]
            old_transport = proxy.http_client._transport
            conn.h2.send_headers(
                stream_id, [(":status", "200"), ("content-type", "text/event-stream")]
            )
            conn.h2.send_data(stream_id, b'event: ping\ndata: {"type": "ping"}\n\n')
            conn.flush()

            abandoned = asyncio.create_task(caller.post("/v1/messages", json=MESSAGES))
            await _until(lambda: len(conn.held) == 2)
            abandoned.cancel()
            with pytest.raises(asyncio.CancelledError):
                await abandoned
            upstream.hold_all = False

            response = await _bounded(upstream, caller.post("/v1/messages", json=MESSAGES), 10)
            assert response.status_code == 200
            assert proxy._upstream_generation.number == 1
            assert not healthy.done() and old_transport._pool.connections

            conn.h2.send_data(
                stream_id,
                b'event: message_stop\ndata: {"type": "message_stop"}\n\n',
                end_stream=True,
            )
            conn.flush()
            finished = await _bounded(upstream, healthy, 10)
            assert finished.status_code == 200
            assert b"ping" in finished.content and b"message_stop" in finished.content
            await _until(lambda: not old_transport._pool.connections)
            assert upstream.errors == []


async def test_response_header_timeout_replaces_the_client_but_is_not_replayed(cert):
    async with _H2Upstream(*cert, max_streams=100) as upstream:
        # PINGs keep the shared socket readable, so httpx's read timeout, which is
        # per socket read, never fires and only the watchdog ends the wait.
        async def ping() -> None:
            while True:
                for conn in upstream.conns:
                    conn.h2.ping(b"12345678")
                    conn.flush()
                await asyncio.sleep(0.05)

        async with _app(
            cert[0],
            upstream,
            retry_enabled=True,
            retry_max_attempts=3,
            retry_base_delay_ms=0,
            retry_max_delay_ms=0,
            anthropic_buffered_request_timeout_seconds=0.5,
            write_timeout_seconds=0.5,
        ) as (proxy, caller):
            upstream.hold_all = True
            pinger = asyncio.create_task(ping())
            try:
                timed_out = await _bounded(
                    upstream,
                    asyncio.gather(*(caller.post("/v1/messages", json=MESSAGES) for _ in range(4))),
                    10,
                )
                assert [r.status_code for r in timed_out] == [504] * 4
                # Upstream may be running them: one copy each, despite 3 attempts.
                assert [i for i, _, _ in upstream.requests] == [0] * 4
                assert proxy._upstream_generation.number == 1

                upstream.hold_all = False
                response = await _bounded(upstream, caller.post("/v1/messages", json=MESSAGES), 10)
                assert response.status_code == 200
                assert upstream.requests[-1][0] == 1
                assert upstream.errors == []
            finally:
                pinger.cancel()


async def test_other_h2_protocol_errors_keep_the_client(cert):
    """A real ``StreamClosedError`` takes the same route through httpcore and httpx."""
    async with _H2Upstream(*cert, max_streams=2) as upstream:
        async with _app(cert[0], upstream) as (proxy, _caller):
            client = proxy.http_client
            transport = client._transport
            # Warm up first: a new connection has one slot until SETTINGS is read.
            await _bounded(upstream, client.post(upstream.url("/warm"), json={}))

            async def body():
                yield b"{"
                # The server ends the stream mid-upload; the sibling request's
                # reads are what deliver that to the shared connection.
                await _until(lambda: len(upstream.requests) == 2)
                stream_id = upstream.requests[1][1]
                upstream.conns[0].h2.reset_stream(stream_id, h2.errors.ErrorCodes.NO_ERROR)
                upstream.conns[0].flush()
                await client.post(upstream.url("/sibling"), json={})
                yield b"}"

            with pytest.raises(httpx.LocalProtocolError) as excinfo:
                await _bounded(upstream, client.post(upstream.url("/upload"), content=body()))
            assert isinstance(excinfo.value.__cause__.args[0], h2.exceptions.StreamClosedError)
            assert client._transport is transport
            assert proxy._upstream_generation.number == 0

            response = await _bounded(upstream, client.post(upstream.url("/next"), json={}))
            assert response.status_code == 200
            assert len(upstream.conns) == 1
            assert upstream.errors == []
