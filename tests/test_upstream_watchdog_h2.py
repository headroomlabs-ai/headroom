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
import h2.settings
import httpx
import pytest

from headroom.proxy import server as server_module
from headroom.proxy import upstream_watchdog
from headroom.proxy.server import HeadroomProxy, ProxyConfig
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
    """Loopback HTTP/2 server: answers every request except ``/hold``, which it holds."""

    def __init__(self, cert: str, key: str, *, max_streams: int) -> None:
        self.max_streams = max_streams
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
        elif isinstance(event, h2.events.DataReceived):
            conn.h2.acknowledge_received_data(event.flow_controlled_length, event.stream_id)
        elif isinstance(event, h2.events.StreamEnded):
            if conn.paths[event.stream_id].startswith("/hold"):
                conn.held.append(event.stream_id)
            else:
                conn.respond(event.stream_id)
        elif isinstance(event, h2.events.SettingsAcknowledged):
            conn.settings_acks += 1

    def lower_max_streams(self, conn: _Conn, value: int) -> None:
        conn.h2.update_settings({MAX_STREAMS: value})
        conn.flush()


async def _until(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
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
            assert proxy.http_client is not old_client
            assert proxy._upstream_generation is not old_generation
            assert proxy._upstream_generation.number == 1
            assert proxy._upstream_retirer.pending == 1
            assert not old_client.is_closed  # /hold is still open on it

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
            assert old_client.is_closed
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
            on_send_timeout=fired.append,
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
            assert proxy.http_client is not old_client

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
        assert not isinstance(client._transport, upstream_watchdog.UpstreamWatchdogTransport)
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
