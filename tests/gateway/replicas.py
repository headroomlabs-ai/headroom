"""Several Headroom replicas in one process, sharing one fake Redis.

* :func:`share_one_redis` - point every app built afterwards at one
  ``fakeredis`` server (session store and, by default, the CCR store).
* :class:`RoundRobin` - a load balancer without affinity: each ``post`` goes
  to the next replica. Hand it to :class:`FakeGateway` as the headroom client.
* :func:`address_replicas` - give each replica an internal URL that only
  the other in-process replicas can reach, so they forward to each other.
* :class:`FakeClock` - shifts ``time.time`` (Headroom, the pending-turn
  registries and fakeredis expiry all read it) without sleeping.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from headroom.cache import shared_sessions
from headroom.cache.compression_store import reset_compression_store


def share_one_redis(monkeypatch: pytest.MonkeyPatch, *, ccr_backend: str | None = None) -> Any:
    """Every replica created after this call shares one fake Redis; returns a
    client on it. The global CCR store is rebuilt from the settings: on Redis
    too, unless ``ccr_backend`` names another (``HEADROOM_CCR_BACKEND``). The
    caller resets the CCR store at teardown (``reset_compression_store``)."""
    import fakeredis
    import redis

    server = fakeredis.FakeServer()
    monkeypatch.setenv(shared_sessions.STORE_ENV, "redis://127.0.0.1:6399/0")
    if ccr_backend is None:
        monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
    else:
        monkeypatch.setenv("HEADROOM_CCR_BACKEND", ccr_backend)
    monkeypatch.setattr(
        redis.Redis,
        "from_url",
        classmethod(lambda cls, *a, **k: fakeredis.FakeRedis(server=server)),
    )
    reset_compression_store()
    return fakeredis.FakeRedis(server=server)


def address_replicas(replicas: list[Any], *, owner_token: str | None = None) -> None:
    """Replica ``i`` advertises ``https://replica-{i}``; every replica forwards
    through a transport that hands the request to that replica's client.

    In-process clients are loopback, which the proxy token gate exempts, so
    the transport plays the owner's gate: with ``owner_token`` a forward that
    does not carry it gets 401, as a remote replica's would."""
    import httpx

    def route(request: httpx.Request) -> httpx.Response:
        if owner_token and request.headers.get("x-headroom-proxy-token") != owner_token:
            return httpx.Response(401, json={"error": "unauthorized"})
        target = replicas[int(request.url.host.removeprefix("replica-"))]
        headers = {k: v for k, v in request.headers.items() if k != "host"}
        resp = target.post(request.url.path, content=request.content, headers=headers)
        return httpx.Response(resp.status_code, content=resp.content, headers=resp.headers)

    for index, replica in enumerate(replicas):
        directory = replica.app.state.proxy.gateway_replica
        directory.url = f"https://replica-{index}"
        directory.transport = httpx.MockTransport(route)
        directory.advertise()


class RoundRobin:
    """Sends each call to the next replica; ``hits`` records ``(index, path)``."""

    def __init__(self, replicas: list[Any]) -> None:
        self.replicas = replicas
        self.hits: list[tuple[int, str]] = []
        self._next = 0

    def post(self, path: str, **kwargs: Any) -> Any:
        index = self._next % len(self.replicas)
        self._next += 1
        self.hits.append((index, path))
        return self.replicas[index].post(path, **kwargs)


class FakeClock:
    """``time.time`` plus an offset that only :meth:`advance` moves."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, replicas: list[Any]) -> None:
        real = time.time
        self.offset = 0.0
        self.now = lambda: real() + self.offset
        monkeypatch.setattr(time, "time", self.now)
        # The registry bound ``time.time`` as a default argument at import.
        for replica in replicas:
            monkeypatch.setattr(replica.app.state.proxy.gateway_turns, "_clock", self.now)

    def advance(self, seconds: float) -> None:
        self.offset += seconds
