"""A deadline on the upstream waits httpx's own timeouts do not cover.

Why this exists
---------------
httpx's ``connect``/``read``/``write``/``pool`` timeouts bound socket
operations and the wait for a pooled connection. They do not bound the
locks and semaphores httpcore's HTTP/2 connection waits on, and all of a
provider's traffic shares one HTTP/2 connection. In httpcore 1.0.9:

* ``AsyncHTTP2Connection.handle_async_request`` waits for a stream slot on
  ``_max_streams_semaphore`` (``httpcore/_async/http2.py:131``) with no
  timeout. A slot is freed only when a response is closed (``_response_closed``,
  l.409), and the reader shrinking the semaphore after the server lowers
  ``MAX_CONCURRENT_STREAMS`` does so while holding ``_read_lock``
  (l.405-407), so every other stream's read then waits on that lock.
* ``is_available()`` (l.511) ignores stream usage, so the pool keeps routing
  new requests to the jammed connection instead of opening another one.
* A cancelled or timed-out request frees httpcore's own slot, but no
  ``RST_STREAM`` is sent (encode/httpcore#1022), so ``h2`` counts the stream as
  open until the peer ends it. Once those reach the peer's
  ``MAX_CONCURRENT_STREAMS``, every request on the connection fails with
  ``TooManyStreamsError``, and the pool keeps choosing that connection.

The proxy then stops answering without crashing: every request parks inside
httpcore, the pre-upstream queue fills, and nothing fails over. Only a
restart recovers it.

What this does
--------------
:class:`UpstreamWatchdogTransport` wraps each transport of the shared upstream
clients and puts an ``asyncio`` deadline on three phases of every request,
tracked through httpcore's ``trace`` extension:

1. **send**: until the request headers are written (pool wait, connect, TLS,
   the HTTP/2 stream slot). Bounded by ``upstream_watchdog_seconds``, raised to
   the request's own ``pool + connect`` timeouts when those are longer. A
   timeout here is unambiguous: nothing upstream can be slow before the request
   reached it, so the client is recycled (see below).
2. **response**: from then until the response headers arrive. A buffered
   request legitimately waits here for the whole generation, so the bound is
   the request's ``write + read`` timeouts plus a margin: httpx's own
   ``ReadTimeout`` fires first whenever it can, and this only catches waits
   httpcore leaves unbounded. Over HTTP/2 the client is recycled too if nothing
   at all arrived from that origin during the wait; a slow answer beside working
   traffic is not a jam. (Over HTTP/1.1 httpcore closes the abandoned connection
   itself.) Upstream may be running the request, so it is never replayed.
3. **body**: each chunk of the response body, bounded by ``read`` plus the
   margin. This is the streaming first-chunk (and every-chunk) deadline; it
   never bounds the total length of a stream.

Each expiry raises :class:`UpstreamWatchdogTimeout`, an
``httpx.TimeoutException``, so the existing retry and error paths handle it
(it classifies as ``upstream_timeout``), and handlers answer it with 504.

A ``TooManyStreamsError`` raised before the request's headers were written also
recycles the client, and the wrapper then sends the request once on the new
connections. Upstream never saw it, so this cannot run a request twice, and it
covers callers that have no retry loop. It works with the deadlines disabled too.

Recycling
---------
Recycling calls ``on_recycle(generation)``. The proxy keeps its shared
``httpx.AsyncClient`` objects and exchanges the transports inside them, so code
that holds a client across an ``await`` reaches the new connections on its next
request. This happens once per generation: the first failure on the current
generation swaps, later ones on the same (now retired) generation are no-ops, so
many requests failing together cause one swap, not a storm.
:class:`UpstreamClientRetirer` then closes the old transports in the background:
it waits until their in-flight requests and open response streams drain, or
until none of them has received anything for the grace period, then calls
``aclose()`` under ``CLOSE_TIMEOUT_SECONDS`` and abandons it if that hangs too.
Healthy streams on the old connection therefore finish, and a jammed pool is not
kept forever. A swap also moves new traffic off the old connection, and httpx's
read timeout is per socket read, so a slow request there can lose the bytes that
kept it alive. Upstream still has that request, so its ``ReadTimeout`` (or an
error from our closing the connection) becomes a response- or body-phase expiry,
which is never replayed. The grace period is ``RETIRE_GRACE_SECONDS``, or longer when the
configured timeouts let a request wait longer than that for its answer. A stream
that is silent for longer than the grace period is cut.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_UPSTREAM_WATCHDOG_SECONDS = 60
# Added to the request's own timeouts so httpx's native error wins the race
# whenever httpx can detect the stall itself.
NATIVE_TIMEOUT_MARGIN_SECONDS = 5.0
RETIRE_GRACE_SECONDS = 900.0
CLOSE_TIMEOUT_SECONDS = 10.0
# Per-client close bound at proxy shutdown, which has 5s for everything (the
# savings flush included); a client that will not close by then is abandoned.
SHUTDOWN_CLOSE_TIMEOUT_SECONDS = 1.0

PHASE_SEND = "send"
PHASE_RESPONSE = "response"
PHASE_BODY = "body"

REPLACED_MESSAGE = "Upstream did not finish answering on a replaced connection"
# Callers can choose their upstream, so the per-origin table is capped.
MAX_ORIGINS_HEARD = 256


class UpstreamWatchdogTimeout(httpx.TimeoutException):
    """An upstream wait outlived the watchdog deadline for its phase."""

    def __init__(self, message: str, *, request: httpx.Request, phase: str) -> None:
        super().__init__(message, request=request)
        self.phase = phase


def is_watchdog_timeout(exc: BaseException) -> bool:
    return isinstance(exc, UpstreamWatchdogTimeout)


def gateway_timeout_status(exc: BaseException, default: int) -> int:
    """504 for a watchdog expiry, else the status the call site already used."""
    return 504 if is_watchdog_timeout(exc) else default


def is_stream_limit_error(exc: BaseException) -> bool:
    """True when h2 refused to open a stream because too many are counted open.

    httpcore raises ``LocalProtocolError(h2_error)`` and httpx re-raises that
    from it. Other h2 errors take the same route (``StreamClosedError``, for
    one) and leave the connection usable, so only the type decides.
    """
    try:
        from h2.exceptions import TooManyStreamsError
    except ImportError:  # httpx without its http2 extra
        return False
    cause = exc.__cause__
    return (
        isinstance(exc, httpx.LocalProtocolError)
        and cause is not None
        and any(isinstance(arg, TooManyStreamsError) for arg in cause.args)
    )


class UpstreamClientGeneration:
    """One generation of the shared upstream clients and its in-flight count.

    A request counts from the moment it enters the transport until its response
    stream is closed (or it fails), which is also when httpcore frees its
    HTTP/2 stream slot.
    """

    def __init__(self, number: int) -> None:
        self.number = number
        self.in_flight = 0
        self.last_progress = time.monotonic()
        self.retired = False
        self.cut = False  # closed by us with requests still open
        self._idle: asyncio.Event | None = None

    def progress(self) -> None:
        self.last_progress = time.monotonic()

    def ended_by_replacement(self, exc: httpx.TransportError) -> bool:
        """True when our replacing this generation may be why a sent request failed."""
        return self.cut or (self.retired and isinstance(exc, httpx.ReadTimeout))

    def enter(self) -> None:
        self.in_flight += 1

    def leave(self) -> None:
        self.in_flight -= 1
        if self.in_flight <= 0 and self._idle is not None:
            self._idle.set()

    async def wait_idle(self) -> None:
        if self.in_flight <= 0:
            return
        if self._idle is None:
            self._idle = asyncio.Event()
        await self._idle.wait()


def _timeout_value(request: httpx.Request, key: str) -> float | None:
    timeout = request.extensions.get("timeout")
    if not isinstance(timeout, dict):
        return None
    value = timeout.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _sum_or_none(*values: float | None) -> float | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


class _WatchedResponseStream(httpx.AsyncByteStream):
    def __init__(
        self,
        inner: httpx.AsyncByteStream,
        *,
        request: httpx.Request,
        chunk_budget: float | None,
        generation: UpstreamClientGeneration,
        on_chunk: Callable[[], None],
    ) -> None:
        self._inner = inner
        self._request = request
        self._on_chunk = on_chunk
        self._chunk_budget = chunk_budget
        self._generation = generation
        self._closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        iterator = self._inner.__aiter__()
        while True:
            deadline = asyncio.timeout(self._chunk_budget)
            try:
                async with deadline:
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                if not deadline.expired():
                    raise
                raise UpstreamWatchdogTimeout(
                    f"Upstream response body stalled for {self._chunk_budget:.0f}s",
                    request=self._request,
                    phase=PHASE_BODY,
                ) from exc
            except httpx.TransportError as exc:
                if not self._generation.ended_by_replacement(exc):
                    raise
                raise UpstreamWatchdogTimeout(
                    REPLACED_MESSAGE, request=self._request, phase=PHASE_BODY
                ) from exc
            self._on_chunk()
            yield chunk

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._inner.aclose()
        finally:
            self._generation.leave()


class UpstreamWatchdogTransport(httpx.AsyncBaseTransport):
    """Deadline-bounded wrapper around one transport of a shared client."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        send_deadline: float,
        generation: UpstreamClientGeneration,
        on_recycle: Callable[[UpstreamClientGeneration], bool | None],
        owner: httpx.AsyncClient,
    ) -> None:
        self._inner = inner
        self._send_deadline = send_deadline
        self._generation = generation
        self._on_recycle = on_recycle
        self._owner = owner
        # When response headers or a body chunk last arrived, per origin.
        self._heard: dict[bytes, float] = {}

    def _recycle(self, host: str, reason: str) -> None:
        """Retire this generation; a no-op when it already is."""
        generation = self._generation
        try:
            swapped = self._on_recycle(generation)
        except Exception:
            logger.exception("Upstream watchdog: recycling the upstream client failed")
            return
        logger.log(
            logging.WARNING if swapped else logging.DEBUG,
            "Upstream watchdog: %s on %s (generation %d, %d other request(s) open); %s",
            reason,
            host,
            generation.number,
            generation.in_flight,
            "replaced the upstream connections" if swapped else "not the current generation",
        )

    def _received(self, origin: bytes) -> None:
        self._heard.pop(origin, None)  # re-inserted last: oldest first
        self._heard[origin] = time.monotonic()
        if len(self._heard) > MAX_ORIGINS_HEARD:
            del self._heard[next(iter(self._heard))]
        self._generation.progress()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._send(request, may_move=True)

    async def _send(self, request: httpx.Request, *, may_move: bool) -> httpx.Response:
        loop = asyncio.get_running_loop()
        native_send = _sum_or_none(
            _timeout_value(request, "pool"), _timeout_value(request, "connect")
        )
        send_budget: float | None = (
            self._send_deadline
            if native_send is None
            else max(self._send_deadline, native_send + NATIVE_TIMEOUT_MARGIN_SECONDS)
        )
        response_budget = _sum_or_none(
            _timeout_value(request, "write"),
            _timeout_value(request, "read"),
            NATIVE_TIMEOUT_MARGIN_SECONDS,
        )
        chunk_budget = _sum_or_none(_timeout_value(request, "read"), NATIVE_TIMEOUT_MARGIN_SECONDS)
        if self._send_deadline <= 0:
            send_budget = response_budget = chunk_budget = None

        deadline = asyncio.timeout(send_budget)
        phase = PHASE_SEND
        http2 = False
        sent_at = 0.0
        origin = request.url.netloc
        extensions = request.extensions
        chained = extensions.get("trace")
        # Through an HTTPS proxy, httpcore first sends a CONNECT on the same
        # trace; its headers being written says nothing about the real request.
        writing_connect = False

        async def trace(event: str, info: dict[str, Any]) -> None:
            nonlocal phase, http2, sent_at, writing_connect
            if phase == PHASE_SEND and event.endswith(".send_request_headers.started"):
                writing_connect = getattr(info.get("request"), "method", None) == b"CONNECT"
            elif (
                phase == PHASE_SEND
                and event.endswith(".send_request_headers.complete")
                and not writing_connect
            ):
                phase = PHASE_RESPONSE
                http2 = event.startswith("http2.")
                sent_at = time.monotonic()
                deadline.reschedule(
                    None if response_budget is None else loop.time() + response_budget
                )
            if chained is not None:
                await chained(event, info)

        request.extensions = {**extensions, "trace": trace}
        generation = self._generation
        generation.enter()
        try:
            async with deadline:
                response = await self._inner.handle_async_request(request)
        except TimeoutError as exc:
            generation.leave()
            if not deadline.expired():
                raise
            if phase == PHASE_SEND:
                message = f"Upstream request could not be sent within {send_budget:.0f}s"
                self._recycle(request.url.host, f"request not sent after {send_budget:.0f}s")
            else:
                message = f"Upstream response headers did not arrive within {response_budget:.0f}s"
                if http2 and self._heard.get(origin, 0.0) <= sent_at:
                    self._recycle(request.url.host, f"nothing received for {response_budget:.0f}s")
            raise UpstreamWatchdogTimeout(message, request=request, phase=phase) from exc
        except httpx.TransportError as exc:
            generation.leave()
            if phase != PHASE_SEND:
                # Includes h2's error for the *peer* opening too many streams.
                if not generation.ended_by_replacement(exc):
                    raise
                raise UpstreamWatchdogTimeout(
                    REPLACED_MESSAGE, request=request, phase=phase
                ) from exc
            if not may_move or not is_stream_limit_error(exc):
                raise
            self._recycle(request.url.host, "HTTP/2 stream limit reached")
            replacement = None
            with contextlib.suppress(Exception):  # private httpx API
                replacement = self._owner._transport_for_url(request.url)
            if (
                self._owner.is_closed
                or replacement is self
                or not isinstance(replacement, UpstreamWatchdogTransport)
            ):
                raise
            # Ours is bound to the finished deadline above.
            request.extensions = extensions
            # Once per request: the peer's limit may be too low for the new one too.
            return await replacement._send(request, may_move=False)
        except BaseException:
            generation.leave()
            raise
        self._received(origin)
        assert isinstance(response.stream, httpx.AsyncByteStream)
        response.stream = _WatchedResponseStream(
            response.stream,
            request=request,
            chunk_budget=chunk_budget,
            generation=generation,
            on_chunk=lambda: self._received(origin),
        )
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __getattr__(self, name: str) -> Any:
        # Keep the wrapped transport's attributes (its ``_pool``, say) reachable,
        # as they were before the wrap.
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


def install_upstream_watchdog(
    client: httpx.AsyncClient,
    *,
    send_deadline: float,
    generation: UpstreamClientGeneration,
    on_recycle: Callable[[UpstreamClientGeneration], bool | None],
    owner: httpx.AsyncClient | None = None,
) -> httpx.AsyncClient:
    """Wrap the client's primary and mounted transports.

    ``send_deadline <= 0`` turns the deadlines off; a client whose HTTP/2 stream
    count is exhausted is still recycled. ``on_recycle`` returns whether it
    swapped. ``owner`` is the client these transports will serve, when they are
    built to be moved into another one.
    """

    def wrap(transport: httpx.AsyncBaseTransport) -> UpstreamWatchdogTransport:
        return UpstreamWatchdogTransport(
            transport,
            send_deadline=send_deadline,
            generation=generation,
            on_recycle=on_recycle,
            owner=client if owner is None else owner,
        )

    client._transport = wrap(client._transport)
    mounts = getattr(client, "_mounts", None)
    if mounts:
        for pattern, transport in list(mounts.items()):
            if transport is not None:  # None defers to the primary transport
                mounts[pattern] = wrap(transport)
    return client


def exchange_transports(client: httpx.AsyncClient, other: httpx.AsyncClient) -> None:
    """Swap the connection pools of two clients, proxy mounts included."""
    client._transport, other._transport = other._transport, client._transport
    client._mounts, other._mounts = other._mounts, client._mounts


async def close_upstream_client(
    client: httpx.AsyncClient, *, timeout: float = CLOSE_TIMEOUT_SECONDS
) -> None:
    """``aclose()`` that gives up after ``timeout`` instead of hanging with the pool."""
    try:
        await asyncio.wait_for(client.aclose(), timeout)
    except TimeoutError:
        logger.warning("Upstream client did not close within %.0fs; abandoning it", timeout)
    except Exception:
        logger.warning("Upstream client close failed", exc_info=True)


class UpstreamClientRetirer:
    """Closes recycled upstream clients in the background, never inline."""

    def __init__(
        self,
        *,
        grace_seconds: float = RETIRE_GRACE_SECONDS,
        close_timeout: float = CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        self.grace_seconds = grace_seconds
        self.close_timeout = close_timeout
        self._tasks: dict[asyncio.Task[None], list[httpx.AsyncClient]] = {}

    @property
    def pending(self) -> int:
        return len(self._tasks)

    def retire(
        self, clients: list[httpx.AsyncClient], generation: UpstreamClientGeneration
    ) -> asyncio.Task[None]:
        generation.retired = True
        task = asyncio.get_running_loop().create_task(self._retire(clients, generation))
        self._tasks[task] = clients
        task.add_done_callback(lambda done: self._tasks.pop(done, None))
        return task

    async def _retire(
        self, clients: list[httpx.AsyncClient], generation: UpstreamClientGeneration
    ) -> None:
        generation.progress()  # the grace period starts now
        while generation.in_flight > 0:
            remaining = generation.last_progress + self.grace_seconds - time.monotonic()
            if remaining <= 0:
                logger.warning(
                    "Upstream watchdog: closing generation %d with %d request(s) still open "
                    "and silent for %.0fs",
                    generation.number,
                    generation.in_flight,
                    self.grace_seconds,
                )
                generation.cut = True
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(generation.wait_idle(), remaining)
        for client in clients:
            await close_upstream_client(client, timeout=self.close_timeout)

    async def shutdown(self, *, close_timeout: float = SHUTDOWN_CLOSE_TIMEOUT_SECONDS) -> None:
        """Stop waiting for drains and close every retired client concurrently.

        Bounded by ``close_timeout`` in total, not per client, so retired
        clients cannot eat the shutdown budget the rest of cleanup needs.
        """
        pending = dict(self._tasks)
        self._tasks.clear()
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        clients = [client for group in pending.values() for client in group]
        if clients:
            await asyncio.gather(
                *(close_upstream_client(client, timeout=close_timeout) for client in clients)
            )
