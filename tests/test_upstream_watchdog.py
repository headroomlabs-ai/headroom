"""Upstream watchdog: bounded waits where httpx's own timeouts do not reach.

httpcore's HTTP/2 connection waits on a stream-slot semaphore and a read lock
with no timeout, so one jammed shared connection parked every request (and the
/readyz probe) indefinitely. These tests stand in for that connection with a
transport that never answers: its handler awaits an Event nobody sets.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import ssl
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpcore
import httpx
import pytest
from fastapi.testclient import TestClient
from h2.exceptions import StreamClosedError, TooManyStreamsError

from headroom.proxy import server as server_module
from headroom.proxy import upstream_watchdog
from headroom.proxy.server import HeadroomProxy, ProxyConfig, create_app
from headroom.proxy.upstream_watchdog import (
    PHASE_BODY,
    PHASE_RESPONSE,
    PHASE_SEND,
    UpstreamClientGeneration,
    UpstreamClientRetirer,
    UpstreamWatchdogTimeout,
    close_upstream_client,
    install_upstream_watchdog,
    is_stream_limit_error,
)

URL = "https://api.anthropic.com/v1/messages"


class HangingTransport(httpx.AsyncBaseTransport):
    """Never answers, like a request parked on httpcore's stream semaphore."""

    def __init__(self, *, after_headers_sent: bool = False, protocol: str = "http2") -> None:
        self.calls = 0
        self.after_headers_sent = after_headers_sent
        self.protocol = protocol
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.after_headers_sent:
            trace = request.extensions.get("trace")
            if trace is not None:
                await trace(f"{self.protocol}.send_request_headers.complete", {})
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class OkTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return httpx.Response(200, json={"ok": True})


class GatedStream(httpx.AsyncByteStream):
    """A healthy streaming body that yields its second chunk only when released."""

    def __init__(self, release: asyncio.Event, *, stall_forever: bool = False) -> None:
        self.release = release
        self.stall_forever = stall_forever
        self.closed = False

    async def __aiter__(self):  # type: ignore[override]
        yield b"data: one\n\n"
        await (asyncio.Event().wait() if self.stall_forever else self.release.wait())
        yield b"data: two\n\n"

    async def aclose(self) -> None:
        self.closed = True


class RoutingTransport(httpx.AsyncBaseTransport):
    """``/stream`` serves a gated stream, everything else hangs."""

    def __init__(self, release: asyncio.Event) -> None:
        self.release = release
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/stream":
            return httpx.Response(200, stream=GatedStream(self.release))
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def _protocol_error(cause: BaseException | None) -> httpx.LocalProtocolError:
    error = httpx.LocalProtocolError("Max outbound streams is 256, 256 open")
    error.__cause__ = cause
    return error


class StreamLimitTransport(httpx.AsyncBaseTransport):
    """Fails like httpcore on a connection with no HTTP/2 streams left."""

    def __init__(self) -> None:
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        trace = request.extensions["trace"]
        await trace("http2.send_request_headers.started", {})
        await trace("http2.send_request_headers.failed", {})
        raise _protocol_error(httpcore.LocalProtocolError(TooManyStreamsError("full")))


def _watched(transport: httpx.AsyncBaseTransport, deadline: float, **client_kwargs: Any):
    generation = UpstreamClientGeneration(0)
    fired: list[UpstreamClientGeneration] = []
    client = install_upstream_watchdog(
        httpx.AsyncClient(transport=transport, **client_kwargs),
        send_deadline=deadline,
        generation=generation,
        on_recycle=fired.append,
    )
    return client, generation, fired


def _proxy(monkeypatch, transports: list[httpx.AsyncBaseTransport], **config: Any):
    """A proxy whose client factory hands out ``transports`` in order."""
    proxy = HeadroomProxy(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            upstream_watchdog_seconds=1,
            **config,
        )
    )
    built: list[httpx.AsyncClient] = []

    def factory(*, http2: bool) -> httpx.AsyncClient:
        # timeout=None leaves only the watchdog's own deadline in play.
        client = httpx.AsyncClient(transport=transports[len(built)], timeout=None)
        built.append(client)
        return client

    monkeypatch.setattr(proxy, "_new_upstream_client", factory)
    proxy._install_upstream_clients()
    return proxy, built


# --- transport ---------------------------------------------------------------


async def test_hung_send_fails_within_deadline_and_requests_recycle():
    transport = HangingTransport()
    client, generation, fired = _watched(transport, 0.2, timeout=None)

    started = time.monotonic()
    with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
        await client.post(URL, json={"x": 1})
    elapsed = time.monotonic() - started

    assert 0.15 < elapsed < 2.0
    assert excinfo.value.phase == PHASE_SEND
    assert isinstance(excinfo.value, httpx.TimeoutException)
    assert fired == [generation]
    assert generation.in_flight == 0


async def test_send_deadline_never_undercuts_the_request_pool_and_connect_timeouts(monkeypatch):
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    client, _, _ = _watched(HangingTransport(), 0.05, timeout=httpx.Timeout(0.25))

    started = time.monotonic()
    with pytest.raises(UpstreamWatchdogTimeout):
        await client.get(URL)
    # pool (0.25) + connect (0.25) outranks the 0.05s watchdog setting.
    assert time.monotonic() - started >= 0.45


@pytest.mark.parametrize("protocol, recycles", [("http2", 1), ("http11", 0)])
async def test_response_header_wait_is_bounded_and_recycles_http2_only(
    monkeypatch, protocol, recycles
):
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    client, generation, fired = _watched(
        HangingTransport(after_headers_sent=True, protocol=protocol),
        30,
        timeout=httpx.Timeout(10, read=0.1, write=0.1),
    )

    started = time.monotonic()
    with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
        await client.post(URL, json={})
    assert time.monotonic() - started < 2.0
    assert excinfo.value.phase == PHASE_RESPONSE
    # Nothing at all arrived. httpcore closes an abandoned HTTP/1.1 connection
    # itself, but keeps using an HTTP/2 one.
    assert fired == [generation] * recycles
    assert generation.in_flight == 0


@pytest.mark.parametrize(
    "arrives, host, recycles",
    [
        ("headers", "api.anthropic.com", 0),
        ("chunk", "api.anthropic.com", 0),
        ("chunk", "api.openai.com", 1),  # says nothing about the silent connection
    ],
)
async def test_slow_answer_recycles_only_if_its_origin_was_silent(
    monkeypatch, arrives, host, recycles
):
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    # A clock that advances on every reading, so no two events can tie.
    ticks = itertools.count(1.0)
    monkeypatch.setattr(upstream_watchdog, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    sent, gate = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/slow":
            return httpx.Response(200, stream=GatedStream(gate, stall_forever=True))
        await request.extensions["trace"]("http2.send_request_headers.complete", {})
        sent.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    client, generation, fired = _watched(
        httpx.MockTransport(handler), 30, timeout=httpx.Timeout(10, read=0.2, write=0.2)
    )
    other = client.build_request("GET", f"https://{host}/other")
    working = await client.send(other, stream=True) if arrives == "chunk" else None
    slow = asyncio.create_task(client.get("https://api.anthropic.com/slow"))
    await sent.wait()
    if working is None:
        working = await client.send(other, stream=True)
    else:
        await working.aiter_raw().__anext__()
    with pytest.raises(UpstreamWatchdogTimeout):
        await slow
    # The request reached upstream; a slow answer is not evidence of a jam.
    assert fired == [generation] * recycles

    # Whatever arrived before a request was sent does not vouch for its wait.
    with pytest.raises(UpstreamWatchdogTimeout):
        await client.get("https://api.anthropic.com/slow")
    assert fired == [generation] * (recycles + 1)
    await working.aclose()


async def test_stalled_stream_chunk_is_bounded_by_the_read_timeout(monkeypatch):
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    body = GatedStream(asyncio.Event(), stall_forever=True)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=body)

    client, generation, _ = _watched(
        httpx.MockTransport(handler), 30, timeout=httpx.Timeout(10, read=0.2)
    )
    chunks = []
    with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
        async with client.stream("POST", URL, json={}) as response:
            async for chunk in response.aiter_raw():
                chunks.append(chunk)
    assert chunks == [b"data: one\n\n"]
    assert excinfo.value.phase == PHASE_BODY
    assert body.closed
    assert generation.in_flight == 0


async def test_long_healthy_stream_is_not_cut(monkeypatch):
    """The body deadline is per chunk: total stream length is unbounded."""
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)

    class Steady(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[override]
            for _ in range(8):
                await asyncio.sleep(0.05)
                yield b"x"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=Steady())

    client, _, _ = _watched(httpx.MockTransport(handler), 0.1, timeout=httpx.Timeout(10, read=0.15))
    async with client.stream("GET", URL) as response:
        assert await response.aread() == b"x" * 8


async def test_disabled_watchdog_sets_no_deadlines(monkeypatch):
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    for transport in (HangingTransport(), HangingTransport(after_headers_sent=True)):
        client, generation, fired = _watched(transport, 0, timeout=0.01)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(client.post(URL, json={}), 0.3)
        assert transport.calls == 1
        assert fired == []
        assert generation.in_flight == 0


async def test_hung_aclose_is_abandoned_within_its_timeout():
    class HungClose(OkTransport):
        async def aclose(self) -> None:
            await asyncio.Event().wait()

    client = httpx.AsyncClient(transport=HungClose())
    started = time.monotonic()
    await close_upstream_client(client, timeout=0.1)
    assert time.monotonic() - started < 1.0


async def test_proxy_connect_headers_do_not_end_the_send_phase():
    class TunnelStall(httpx.AsyncBaseTransport):
        """Writes a CONNECT to an HTTPS proxy, then waits forever for its reply."""

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            trace = request.extensions["trace"]
            connect = MagicMock(method=b"CONNECT")
            await trace("http11.send_request_headers.started", {"request": connect})
            await trace("http11.send_request_headers.complete", {"return_value": None})
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    client, generation, fired = _watched(TunnelStall(), 0.2, timeout=None)
    with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
        await client.post(URL, json={})
    assert excinfo.value.phase == PHASE_SEND
    assert fired == [generation]


@pytest.mark.parametrize(
    "exc, expected",
    [
        (_protocol_error(httpcore.LocalProtocolError(TooManyStreamsError("full"))), True),
        (_protocol_error(httpcore.LocalProtocolError(StreamClosedError(5))), False),
        # The same text without the type is not enough.
        (_protocol_error(httpcore.LocalProtocolError("Max outbound streams is 1, 1 open")), False),
        (_protocol_error(httpcore.LocalProtocolError()), False),
        (_protocol_error(None), False),
        (httpx.RemoteProtocolError("closed"), False),
    ],
)
def test_stream_limit_is_recognised_by_type_only(exc, expected):
    assert is_stream_limit_error(exc) is expected


def test_watchdog_works_without_h2_installed():
    """HTTP/2 is an httpx extra; the proxy runs without it."""
    script = (
        "import sys; sys.modules['h2'] = sys.modules['h2.exceptions'] = None\n"
        "import httpx\n"
        "from headroom.proxy.upstream_watchdog import is_stream_limit_error\n"
        "error = httpx.LocalProtocolError('x'); error.__cause__ = ValueError('y')\n"
        "assert is_stream_limit_error(error) is False\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


# --- proxy recycle -------------------------------------------------------------


async def test_unsent_request_moves_once_even_if_the_replacement_is_full_too(monkeypatch):
    first, second, third = StreamLimitTransport(), StreamLimitTransport(), OkTransport()
    proxy, built = _proxy(monkeypatch, [first, second, third])

    with pytest.raises(httpx.LocalProtocolError):
        await proxy.http_client.post(URL, json={})
    assert (first.calls, second.calls) == (1, 1)

    # The full replacement is retired by the next request that meets it.
    assert (await proxy.http_client.post(URL, json={})).status_code == 200
    assert (second.calls, third.calls, len(built)) == (2, 1, 3)


async def test_moved_request_uses_the_replacement_transport_of_its_proxy_mount(monkeypatch):
    full, direct, mounted = StreamLimitTransport(), OkTransport(), OkTransport()
    proxy, _ = _proxy(monkeypatch, [OkTransport()])
    mounts = iter([full, mounted])
    monkeypatch.setattr(
        proxy,
        "_new_upstream_client",
        lambda *, http2: httpx.AsyncClient(transport=direct, mounts={"https://": next(mounts)}),
    )
    proxy._install_upstream_clients()

    assert (await proxy.http_client.post(URL, json={})).status_code == 200
    assert (full.calls, mounted.calls, direct.calls) == (1, 1, 0)


async def test_moved_request_is_not_replayed_after_the_replacement_sent_it(monkeypatch):
    """The first connection's failed write must not make a later SSL error retryable."""

    class SslErrorAfterSend(OkTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            self.calls += 1
            for step in ("headers.started", "headers.complete", "body.complete"):
                await request.extensions["trace"](f"http2.send_request_{step}", {})
            raise ssl.SSLError("record layer failure")

    sent = SslErrorAfterSend()
    proxy, _ = _proxy(
        monkeypatch,
        [StreamLimitTransport(), sent],
        retry_max_attempts=3,
        retry_base_delay_ms=0,
        retry_max_delay_ms=0,
    )
    with pytest.raises(ssl.SSLError):
        await proxy._retry_request("POST", URL, {}, {"model": "m"})
    assert sent.calls == 1


async def test_held_clients_reach_their_own_replacement_after_every_swap(monkeypatch):
    class Pool(OkTransport):
        closed = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            assert not self.closed, "a closed pool was used again"
            self.calls += 1
            return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

        async def aclose(self) -> None:
            self.closed += 1

    proxy, _ = _proxy(monkeypatch, [OkTransport()])
    pools: dict[bool, list[Pool]] = {True: [], False: []}

    def factory(*, http2: bool) -> httpx.AsyncClient:
        pools[http2].append(Pool())
        return httpx.AsyncClient(transport=pools[http2][-1])

    monkeypatch.setattr(proxy, "_new_upstream_client", factory)
    proxy._upstream_http2 = True
    proxy._install_upstream_clients()
    held, held_h1 = proxy.http_client, proxy.http_client_h1
    first_wrapper = held._transport

    for swap in range(1, 4):
        assert proxy._recycle_upstream_clients(proxy._upstream_generation)
        await asyncio.gather(*proxy._upstream_retirer._tasks)
        for client, http2 in ((held, True), (held_h1, False)):
            assert (await client.post(URL, json={})).status_code == 200
            assert [p.calls for p in pools[http2]] == [0] + [1] * swap
            assert [p.closed for p in pools[http2]] == [1] * swap + [0]

    # A retired transport refers to its client, not to a chain of successors.
    assert first_wrapper._owner is held
    assert proxy._upstream_retirer.pending == 0
    for client in (held, held_h1):
        await close_upstream_client(client)
        with pytest.raises(RuntimeError):
            await client.post(URL, json={})
    assert [p.closed for group in pools.values() for p in group] == [1] * 8


async def test_unsent_request_is_not_moved_onto_a_closed_client(monkeypatch):
    fresh = OkTransport()

    class LimitWhileClosing(StreamLimitTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            assert proxy._recycle_upstream_clients(proxy._upstream_generation)
            await proxy.http_client.aclose()
            return await super().handle_async_request(request)

    proxy, _ = _proxy(monkeypatch, [LimitWhileClosing(), fresh])
    with pytest.raises(httpx.LocalProtocolError):
        await proxy.http_client.post(URL, json={})
    assert fresh.calls == 0  # httpcore would reopen the closed pool


@pytest.mark.parametrize("lookup", ["missing", "raises"])
async def test_stream_limit_error_surfaces_if_the_replacement_cannot_be_found(monkeypatch, lookup):
    class Client(httpx.AsyncClient):
        broken = False

        def _transport_for_url(self, url: httpx.URL) -> httpx.AsyncBaseTransport:
            if self.broken:
                raise AttributeError("_transport_for_url")
            return super()._transport_for_url(url)

    class BreaksLookup(StreamLimitTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if lookup == "missing":
                wrapper._owner = SimpleNamespace(is_closed=False)
            else:
                Client.broken = True
            return await super().handle_async_request(request)

    fresh = OkTransport()
    proxy, _ = _proxy(monkeypatch, [OkTransport()])
    transports = iter([BreaksLookup(), fresh])
    monkeypatch.setattr(
        proxy, "_new_upstream_client", lambda *, http2: Client(transport=next(transports))
    )
    proxy._install_upstream_clients()
    wrapper = proxy.http_client._transport
    with pytest.raises(httpx.LocalProtocolError) as excinfo:
        await proxy.http_client.post(URL, json={})
    assert is_stream_limit_error(excinfo.value)
    assert fresh.calls == 0


async def test_origins_heard_from_stay_bounded():
    client, _, _ = _watched(OkTransport(), 30)
    wrapper = client._transport
    for n in range(upstream_watchdog.MAX_ORIGINS_HEARD + 10):
        wrapper._received(b"kept")
        wrapper._received(b"host-%d" % n)
        assert b"kept" in wrapper._heard  # recently heard from, so not the one dropped
    assert len(wrapper._heard) == upstream_watchdog.MAX_ORIGINS_HEARD


async def test_one_swap_logs_one_warning(monkeypatch, caplog):
    proxy, _ = _proxy(monkeypatch, [StreamLimitTransport(), OkTransport()])
    old = proxy.http_client._transport
    with caplog.at_level(logging.DEBUG, logger=upstream_watchdog.__name__):
        await proxy.http_client.post(URL + "?key=secret", json={})
        async with httpx.AsyncClient(transport=old) as stale:
            assert (await stale.post(URL, json={})).status_code == 200
    messages = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert [level for level, _ in messages] == ["WARNING", "DEBUG"]
    assert "replaced" in messages[0][1] and "replaced" not in messages[1][1]
    assert not any("secret" in text or "/v1" in text for _, text in messages)


def test_drain_grace_outlasts_the_longest_configured_wait():
    def grace(**config: Any) -> float:
        return HeadroomProxy(ProxyConfig(**config))._upstream_retirer.grace_seconds

    assert grace() == upstream_watchdog.RETIRE_GRACE_SECONDS
    assert grace(anthropic_buffered_request_timeout_seconds=3600) > 3600 + 150
    assert grace(request_timeout_seconds=3600) > 3600 + 150


async def test_stream_limit_during_shutdown_builds_no_new_clients(monkeypatch):
    full = StreamLimitTransport()
    proxy, built = _proxy(monkeypatch, [full, OkTransport()])
    proxy._get_shutdown_event().set()
    with pytest.raises(httpx.LocalProtocolError):
        await proxy.http_client.post(URL, json={})
    assert (full.calls, len(built)) == (1, 1)


async def test_concurrent_timeouts_recycle_the_client_exactly_once(monkeypatch):
    hanging, fresh = HangingTransport(), OkTransport()
    proxy, built = _proxy(monkeypatch, [hanging, fresh, OkTransport()])

    results = await asyncio.gather(
        *(proxy.http_client.post(URL, json={"n": n}) for n in range(8)),
        return_exceptions=True,
    )

    assert all(isinstance(r, UpstreamWatchdogTimeout) for r in results)
    assert hanging.calls == 8
    assert len(built) == 2  # the initial client and exactly one replacement
    assert proxy._upstream_generation is not None
    assert proxy._upstream_generation.number == 1

    # The old transport drains (all its requests failed) and closes in the background.
    for _ in range(50):
        if hanging.closed:
            break
        await asyncio.sleep(0.02)
    assert hanging.closed

    # A normal request works afterwards, on the fresh client.
    response = await proxy.http_client.post(URL, json={})
    assert response.status_code == 200
    assert fresh.calls == 1


async def test_retry_moves_to_the_fresh_client(monkeypatch):
    hanging, fresh = HangingTransport(), OkTransport()
    proxy, built = _proxy(
        monkeypatch,
        [hanging, fresh],
        retry_max_attempts=2,
        retry_base_delay_ms=0,
        retry_max_delay_ms=0,
    )

    started = time.monotonic()
    response = await proxy._retry_request("POST", URL, {"x-api-key": "k"}, {"model": "m"})

    assert response.status_code == 200
    assert time.monotonic() - started < 5.0
    assert (hanging.calls, fresh.calls, len(built)) == (1, 1, 2)


async def test_timeout_after_the_request_was_sent_is_not_retried(monkeypatch):
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    hanging, fresh = HangingTransport(after_headers_sent=True), OkTransport()
    proxy, built = _proxy(
        monkeypatch,
        [hanging, fresh],
        retry_max_attempts=2,
        retry_base_delay_ms=0,
        retry_max_delay_ms=0,
    )

    with pytest.raises(UpstreamWatchdogTimeout) as excinfo:
        await proxy._retry_request(
            "POST",
            URL,
            {"x-api-key": "k"},
            {"model": "m"},
            timeout=httpx.Timeout(10, read=0.1, write=0.1),
        )
    assert excinfo.value.phase == PHASE_RESPONSE
    # Upstream may already be running (and billing) the request: no replay, even
    # though a fresh client is in place.
    assert (hanging.calls, fresh.calls, len(built)) == (1, 0, 2)


async def test_stream_retry_moves_to_the_fresh_client():
    proxy = object.__new__(HeadroomProxy)
    proxy.config = MagicMock(
        memory_enabled=False,
        ccr_inject_tool=False,
        retry_enabled=True,
        retry_max_attempts=2,
        retry_base_delay_ms=0,
        retry_max_delay_ms=0,
    )
    proxy.memory_handler = None
    proxy.metrics = MagicMock()
    proxy._parse_sse_usage_from_buffer = MagicMock(return_value=None)
    proxy._finalize_stream_response = AsyncMock(return_value=None)

    good = AsyncMock()
    good.headers = httpx.Headers({"content-type": "text/event-stream"})
    good.status_code = 200

    async def aiter_bytes():
        yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    good.aiter_bytes = aiter_bytes
    fresh = MagicMock(spec=httpx.AsyncClient)
    fresh.build_request = MagicMock(return_value=MagicMock())
    fresh.send = AsyncMock(return_value=good)
    old = MagicMock(spec=httpx.AsyncClient)
    old.build_request = MagicMock(return_value=MagicMock())

    async def send_and_recycle(*args: Any, **kwargs: Any) -> httpx.Response:
        proxy.http_client = fresh  # what the watchdog's recycle does
        raise UpstreamWatchdogTimeout(
            "no stream", request=httpx.Request("POST", URL), phase=PHASE_SEND
        )

    old.send = AsyncMock(side_effect=send_and_recycle)
    proxy.http_client = old

    result = await proxy._stream_response(
        url=URL,
        headers={"x-api-key": "k"},
        body={"model": "m", "max_tokens": 1, "stream": True, "messages": []},
        provider="anthropic",
        model="m",
        request_id="watchdog-stream",
        original_tokens=1,
        optimized_tokens=1,
        tokens_saved=0,
        transforms_applied=[],
        tags={},
        optimization_latency=0.0,
        session_key="k",
    )
    body = b"".join([chunk async for chunk in result.body_iterator])

    assert (old.send.await_count, fresh.send.await_count) == (1, 1)
    assert b"message_stop" in body


async def test_healthy_stream_on_the_old_client_finishes_after_recycle(monkeypatch):
    release = asyncio.Event()
    old_transport = RoutingTransport(release)
    proxy, _ = _proxy(monkeypatch, [old_transport, OkTransport()])
    old = proxy.http_client
    stream_url = "https://api.anthropic.com/stream"

    response = await old.send(old.build_request("GET", stream_url), stream=True)
    chunks = response.aiter_raw()
    assert await chunks.__anext__() == b"data: one\n\n"

    with pytest.raises(UpstreamWatchdogTimeout):
        await old.post(URL, json={})
    assert proxy._upstream_retirer.pending == 1

    await asyncio.sleep(0.05)
    assert not old_transport.closed  # still serving the open stream
    release.set()
    assert await chunks.__anext__() == b"data: two\n\n"
    await response.aclose()

    for _ in range(50):
        if old_transport.closed:
            break
        await asyncio.sleep(0.02)
    assert old_transport.closed


async def test_retirer_closes_after_grace_even_if_a_stream_never_closes():
    generation = UpstreamClientGeneration(0)
    generation.enter()  # a leaked response that is never closed
    client = httpx.AsyncClient(transport=OkTransport())
    retirer = UpstreamClientRetirer(grace_seconds=0.1, close_timeout=0.1)
    await retirer.retire([client], generation)
    assert client.is_closed
    assert retirer.pending == 0


async def test_stream_that_keeps_receiving_outlasts_the_grace_period():
    pool_closed = asyncio.Event()

    class Steady(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[override]
            for _ in range(30):
                await asyncio.sleep(0.05)
                if pool_closed.is_set():
                    raise httpx.ReadError("cut")
                yield b"x"

    class Upstream(OkTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=Steady())

        async def aclose(self) -> None:
            pool_closed.set()

    client, generation, _ = _watched(Upstream(), 30, timeout=None)
    async with client.stream("GET", URL) as response:
        closing = UpstreamClientRetirer(grace_seconds=0.75).retire([client], generation)
        assert await response.aread() == b"x" * 30  # 1.5s in all
        assert not pool_closed.is_set()
    await closing
    assert pool_closed.is_set()


async def test_response_headers_and_chunks_count_as_progress():
    client, generation, _ = _watched(RoutingTransport(asyncio.Event()), 30, timeout=None)
    generation.last_progress = 0.0
    async with client.stream("GET", "https://api.anthropic.com/stream") as response:
        assert generation.last_progress > 0.0
        generation.last_progress = 0.0
        await response.aiter_raw().__anext__()
        assert generation.last_progress > 0.0


async def test_shutdown_closes_retired_clients_without_waiting_for_drain(monkeypatch):
    hanging = HangingTransport()
    proxy, _ = _proxy(monkeypatch, [hanging, OkTransport()])
    old = proxy.http_client
    old_generation = proxy._upstream_generation
    assert old_generation is not None
    old_generation.enter()  # keeps the old generation from draining
    with pytest.raises(UpstreamWatchdogTimeout):
        await old.post(URL, json={})
    assert proxy._upstream_retirer.pending == 1

    started = time.monotonic()
    await proxy._upstream_retirer.shutdown()
    assert time.monotonic() - started < 5.0
    assert hanging.closed
    assert proxy._upstream_retirer.pending == 0


async def test_shutdown_closes_hung_retired_clients_together_within_one_bound():
    class HungClose(OkTransport):
        async def aclose(self) -> None:
            await asyncio.Event().wait()

    retirer = UpstreamClientRetirer(grace_seconds=900, close_timeout=10)
    for number in range(3):
        generation = UpstreamClientGeneration(number)
        generation.enter()  # never drains
        retirer.retire([httpx.AsyncClient(transport=HungClose())], generation)
    await asyncio.sleep(0)

    started = time.monotonic()
    await retirer.shutdown(close_timeout=0.2)
    # Concurrent and bounded in total: not 3 x 0.2s, and never 3 x 10s.
    assert time.monotonic() - started < 0.5
    assert retirer.pending == 0


# --- HTTP surface ---------------------------------------------------------------


def _app_with_upstream(monkeypatch, transport_factory, **config: Any):
    app = create_app(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            ccr_inject_tool=False,
            ccr_handle_responses=False,
            ccr_context_tracking=False,
            image_optimize=False,
            upstream_watchdog_seconds=1,
            retry_max_attempts=1,
            **config,
        )
    )
    proxy = app.state.proxy
    monkeypatch.setattr(
        proxy,
        "_new_upstream_client",
        lambda *, http2: httpx.AsyncClient(transport=transport_factory(), timeout=None),
    )
    proxy._install_upstream_clients()
    return app, proxy


def test_hung_upstream_returns_504_in_the_anthropic_error_shape(monkeypatch):
    # The handler sets its own per-request timeouts; keep pool + connect small.
    monkeypatch.setattr(upstream_watchdog, "NATIVE_TIMEOUT_MARGIN_SECONDS", 0.0)
    transports = iter([HangingTransport(), OkTransport()])
    app, proxy = _app_with_upstream(
        monkeypatch, lambda: next(transports), connect_timeout_seconds=1
    )

    started = time.monotonic()
    response = TestClient(app).post(
        "/v1/messages",
        headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
        content=json.dumps(
            {
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ),
    )

    assert time.monotonic() - started < 10.0
    assert response.status_code == 504
    body = response.json()
    assert body["type"] == "error"
    assert body["error"]["code"] == "upstream_timeout"
    assert proxy._upstream_generation.number == 1


def test_readyz_answers_within_its_bound_while_upstream_hangs(monkeypatch):
    monkeypatch.delenv("HEADROOM_SKIP_UPSTREAM_CHECK", raising=False)
    monkeypatch.setattr(server_module, "READYZ_UPSTREAM_CHECK_DEADLINE_SECONDS", 0.5)
    app = create_app(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
        )
    )

    with TestClient(app) as test_client:
        # The probe's own HEAD timeout is 5s, so only the deadline can end it.
        test_client.app.state.proxy.http_client = httpx.AsyncClient(transport=HangingTransport())
        results: list[tuple[int, float, dict]] = []

        def probe() -> None:
            started = time.monotonic()
            response = test_client.get("/readyz")
            results.append((response.status_code, time.monotonic() - started, response.json()))

        # Two at once: the second waits on the probe lock, and is bounded too.
        threads = [threading.Thread(target=probe) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

    assert len(results) == 2
    for status, elapsed, data in results:
        # A hung upstream degrades the upstream check; it does not gate readiness.
        assert status == 200
        assert elapsed < 3.0
        assert data["ready"] is True
        assert data["checks"]["upstream"]["status"] == "degraded"
        assert "did not finish" in data["checks"]["upstream"]["error"]
