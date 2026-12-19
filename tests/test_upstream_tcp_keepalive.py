"""Upstream connections must notice a dead link without waiting for the model.

The read timeout cannot tell a model thinking from a link that died without a
reset (a network change, a tunnel, a NAT dropping state), so the proxy held such
a request for the whole read timeout, 600s on the buffered Anthropic path, per
attempt, while heartbeating the client so its own stall detection never fired.
TCP keepalive asks the peer's kernel instead, so every socket the upstream
client opens, direct or through a proxy, has to carry it.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time

import httpcore
import httpx
import pytest

from headroom.proxy.models import ProxyConfig
from headroom.proxy.tcp_keepalive import (
    DARWIN_TCP_RXT_CONNDROPTIME,
    PROBE_COUNT,
    PROBE_INTERVAL_SECONDS,
    WINDOWS_TCP_MAXRT,
    KeepaliveNetworkBackend,
    install_tcp_keepalive,
    keepalive_socket_options,
    unacked_timeout_option,
)

_IDLE = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None)


class _RecordingBackend(httpcore.AsyncNetworkBackend):
    """Hands out real connections and remembers their sockets."""

    def __init__(self) -> None:
        self._real = httpcore.AnyIOBackend()
        self.sockets: list[socket.socket] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        stream = await self._real.connect_tcp(
            host,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )
        self.sockets.append(stream.get_extra_info("socket"))
        return stream

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise NotImplementedError

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


async def _http_server(seen_paths: list[str]) -> asyncio.Server:
    """Answers every request 200; works as an origin and as a forward proxy."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            seen_paths.append(head.split(b" ", 2)[1].decode())
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()

    async def guarded(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await handle(reader, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()

    return await asyncio.start_server(guarded, "127.0.0.1", 0)


def _assert_keepalive(sock: socket.socket, idle_seconds: int) -> None:
    assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
    if _IDLE is not None:
        assert sock.getsockopt(socket.IPPROTO_TCP, _IDLE) == idle_seconds
    if hasattr(socket, "TCP_KEEPINTVL"):
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == PROBE_INTERVAL_SECONDS
    if hasattr(socket, "TCP_KEEPCNT"):
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == PROBE_COUNT
    window = idle_seconds + PROBE_INTERVAL_SECONDS * PROBE_COUNT
    # The kernel took the unacked-data bound: a request written to a dead pooled
    # connection fails over instead of retransmitting past the read timeout.
    if hasattr(socket, "TCP_USER_TIMEOUT"):
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == window * 1000
    elif sys.platform == "darwin":
        assert sock.getsockopt(socket.IPPROTO_TCP, DARWIN_TCP_RXT_CONNDROPTIME) == window


def _record_under_keepalive(client: httpx.AsyncClient) -> _RecordingBackend:
    """Put a recorder beneath every keepalive layer ``client`` dials through."""
    recorder = _RecordingBackend()
    for transport in (client._transport, *client._mounts.values()):
        backend = transport._pool._network_backend
        assert isinstance(backend, KeepaliveNetworkBackend)
        backend._inner = recorder
    return recorder


def test_options_turn_keepalive_on_with_the_idle_time_this_platform_names() -> None:
    options = keepalive_socket_options(42)

    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
    if _IDLE is not None:
        assert (socket.IPPROTO_TCP, _IDLE, 42) in options


def test_options_bound_unacknowledged_data_to_keepalives_whole_detection_window() -> None:
    unacked = unacked_timeout_option(42 + PROBE_INTERVAL_SECONDS * PROBE_COUNT)

    if sys.platform in ("linux", "darwin", "win32"):
        assert unacked is not None
        assert unacked in keepalive_socket_options(42)


@pytest.mark.parametrize(
    ("platform", "user_timeout", "expected"),
    [
        ("linux", 18, (socket.IPPROTO_TCP, 18, 30_000)),
        ("darwin", None, (socket.IPPROTO_TCP, DARWIN_TCP_RXT_CONNDROPTIME, 30)),
        ("win32", None, (socket.IPPROTO_TCP, WINDOWS_TCP_MAXRT, 30)),
        ("freebsd14", None, None),
    ],
)
def test_each_platform_names_its_own_unacked_timeout(
    monkeypatch: pytest.MonkeyPatch, platform: str, user_timeout: int | None, expected: tuple | None
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    if user_timeout is None:
        monkeypatch.delattr(socket, "TCP_USER_TIMEOUT", raising=False)
    else:
        monkeypatch.setattr(socket, "TCP_USER_TIMEOUT", user_timeout, raising=False)

    assert unacked_timeout_option(30) == expected


async def test_a_direct_upstream_connection_carries_keepalive() -> None:
    """The regression itself: a real socket to the upstream, probed when idle."""
    seen: list[str] = []
    server = await _http_server(seen)
    port = server.sockets[0].getsockname()[1]
    client = install_tcp_keepalive(httpx.AsyncClient(trust_env=False), 25)
    recorder = _record_under_keepalive(client)
    try:
        response = await client.get(f"http://127.0.0.1:{port}/v1/messages")
        assert response.status_code == 200
        assert len(recorder.sockets) == 1
        _assert_keepalive(recorder.sockets[0], 25)
    finally:
        await client.aclose()
        server.close()


async def test_a_proxied_upstream_connection_carries_keepalive() -> None:
    """httpcore's proxy pools drop ``socket_options``; the backend layer does not.

    The socket to the proxy is the one that dies with the user's network, so it
    is the one that has to be probed.
    """
    seen: list[str] = []
    proxy = await _http_server(seen)
    port = proxy.sockets[0].getsockname()[1]
    client = install_tcp_keepalive(
        httpx.AsyncClient(proxy=f"http://127.0.0.1:{port}", trust_env=False), 25
    )
    recorder = _record_under_keepalive(client)
    try:
        response = await client.get("http://upstream.example/v1/messages")
        assert response.status_code == 200
        assert seen == ["http://upstream.example/v1/messages"]  # it went via the proxy
        assert len(recorder.sockets) == 1
        _assert_keepalive(recorder.sockets[0], 25)
    finally:
        await client.aclose()
        proxy.close()


async def test_environment_proxy_mounts_are_covered(monkeypatch: pytest.MonkeyPatch) -> None:
    """System and env proxies become mounts httpx builds itself."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    client = install_tcp_keepalive(httpx.AsyncClient(), 30)
    try:
        transports = [client._transport, *client._mounts.values()]
        assert len(transports) > 1
        for transport in transports:
            assert isinstance(transport._pool._network_backend, KeepaliveNetworkBackend)
    finally:
        await client.aclose()


async def test_zero_leaves_the_client_untouched() -> None:
    client = httpx.AsyncClient(trust_env=False)
    backend = client._transport._pool._network_backend
    try:
        assert install_tcp_keepalive(client, 0) is client
        assert client._transport._pool._network_backend is backend
    finally:
        await client.aclose()


async def test_installing_twice_does_not_stack() -> None:
    client = install_tcp_keepalive(
        install_tcp_keepalive(httpx.AsyncClient(trust_env=False), 30), 30
    )
    try:
        backend = client._transport._pool._network_backend
        assert isinstance(backend, KeepaliveNetworkBackend)
        assert not isinstance(backend._inner, KeepaliveNetworkBackend)
    finally:
        await client.aclose()


async def test_a_refused_option_never_fails_the_connection() -> None:
    """Keepalive is best effort; a platform that rejects an option still connects."""
    seen: list[str] = []
    server = await _http_server(seen)
    port = server.sockets[0].getsockname()[1]
    bogus = (socket.IPPROTO_TCP, 0x7FFF, 1)
    backend = KeepaliveNetworkBackend(
        httpcore.AnyIOBackend(), [bogus, (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    )
    try:
        stream = await backend.connect_tcp("127.0.0.1", port)
        sock = stream.get_extra_info("socket")
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        await stream.aclose()
    finally:
        server.close()


def test_keepalive_defaults_on_and_fails_over_well_inside_the_read_timeouts() -> None:
    config = ProxyConfig()
    detection = config.upstream_tcp_keepalive_seconds + PROBE_INTERVAL_SECONDS * PROBE_COUNT

    assert config.upstream_tcp_keepalive_seconds > 0
    assert detection < config.request_timeout_seconds
    assert detection < config.anthropic_buffered_request_timeout_seconds


def test_env_sets_and_disables_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.proxy.server import _proxy_config_from_env

    monkeypatch.setenv("HEADROOM_UPSTREAM_TCP_KEEPALIVE_SECONDS", "45")
    assert _proxy_config_from_env().upstream_tcp_keepalive_seconds == 45
    monkeypatch.setenv("HEADROOM_UPSTREAM_TCP_KEEPALIVE_SECONDS", "0")
    assert _proxy_config_from_env().upstream_tcp_keepalive_seconds == 0


@pytest.mark.parametrize("http2", [False, True])
def test_the_proxy_dials_every_upstream_through_keepalive_and_pinning(http2: bool) -> None:
    """Keepalive sits under the pin, so a pinned dial is probed too."""
    from fastapi.testclient import TestClient

    from headroom.proxy.server import create_app
    from headroom.proxy.upstream_pinning import PinnedAddressBackend

    config = ProxyConfig(http2=http2, optimize=False, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        for upstream in (proxy.http_client, proxy.http_client_h1):
            backend = upstream._transport._pool._network_backend
            assert isinstance(backend, PinnedAddressBackend)
            assert isinstance(backend._inner, KeepaliveNetworkBackend)


def test_the_proxy_leaves_sockets_alone_when_disabled() -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.server import create_app

    config = ProxyConfig(
        upstream_tcp_keepalive_seconds=0,
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
    )
    with TestClient(create_app(config)) as client:
        backend = client.app.state.proxy.http_client._transport._pool._network_backend
        assert not isinstance(backend._inner, KeepaliveNetworkBackend)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a small receive buffer and TCP_KEEPCNT")
async def test_a_peer_that_pauses_reading_past_the_idle_time_still_gets_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full receive window is flow control, not a dead link (tcp(7): TCP_USER_TIMEOUT covers it).

    Idle 2s, probes 2s x 2 give a 6s window. The peer stops reading for 4s, past
    the 2s idle time the bound used to be, and the whole request must arrive.
    """
    monkeypatch.setattr("headroom.proxy.tcp_keepalive.PROBE_INTERVAL_SECONDS", 2)
    monkeypatch.setattr("headroom.proxy.tcp_keepalive.PROBE_COUNT", 2)
    body_size = 32 * 1024 * 1024
    received: list[int] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        await asyncio.sleep(4)  # not reading: the window fills and the sender stalls
        received.append(len(await reader.readexactly(body_size)))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        await writer.drain()
        writer.close()

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)  # inherited by accepted sockets
    listener.bind(("127.0.0.1", 0))
    server = await asyncio.start_server(handle, sock=listener)
    client = install_tcp_keepalive(httpx.AsyncClient(timeout=30), 2)

    async def body():
        for _ in range(body_size // (1024 * 1024)):
            yield b"x" * 1024 * 1024

    try:
        response = await client.post(
            f"http://127.0.0.1:{listener.getsockname()[1]}/",
            content=body(),
            headers={"Content-Length": str(body_size)},
        )
    finally:
        await client.aclose()
        server.close()

    assert response.status_code == 200
    assert received == [body_size]


@pytest.mark.skipif(
    sys.platform != "linux"
    or not hasattr(os, "geteuid")
    or os.geteuid() != 0
    or not shutil.which("nft"),
    reason="drops one keepalive probe with nft: Linux and root only",
)
def test_one_lost_keepalive_probe_does_not_cut_a_live_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost probe is a lossy link, not a dead one.

    Idle 2s, probes 2s x 2 give a 6s window. Probe one leaves about 2s after the
    request is ACKed and nft drops it; probe two at about 4s gets through, and
    the reply at 5s must arrive. A bound of the idle time alone (2s) aborts the
    connection when the second probe's timer fires.
    """
    monkeypatch.setattr("headroom.proxy.tcp_keepalive.PROBE_INTERVAL_SECONDS", 2)
    monkeypatch.setattr("headroom.proxy.tcp_keepalive.PROBE_COUNT", 2)
    nft_path = shutil.which("nft")
    assert nft_path is not None
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    table = f"headroom_lost_probe_{port}"
    request_read = threading.Event()

    def serve() -> None:
        conn, _ = listener.accept()
        with conn:
            conn.recv(1024)
            request_read.set()
            time.sleep(5)  # the model thinks; only keepalive probes cross the link
            conn.sendall(b"reply")
            time.sleep(1)

    def nft(*args: str) -> str:
        return subprocess.run([nft_path, *args], check=True, capture_output=True, text=True).stdout

    threading.Thread(target=serve, daemon=True).start()
    client = socket.create_connection(("127.0.0.1", port))
    try:
        for option in keepalive_socket_options(2):
            client.setsockopt(*option)
        client.sendall(b"request")
        assert request_read.wait(5)
        time.sleep(1)
        try:
            nft("add", "table", "inet", table)
            nft("add", "chain", "inet", table, "input", "{ type filter hook input priority -10 ; }")
            nft("add", "rule", "inet", table, "input", "tcp", "dport", str(port), "counter", "drop")
            time.sleep(2)  # probe one leaves about 2s after the request was ACKed
            listing = nft("list", "table", "inet", table)
        finally:
            subprocess.run([nft_path, "delete", "table", "inet", table], capture_output=True)
        dropped = re.search(r"packets (\d+)", listing)
        assert dropped is not None and dropped.group(1) == "1"  # exactly probe one
        client.settimeout(10)
        assert client.recv(1024) == b"reply"
    finally:
        client.close()
        listener.close()
