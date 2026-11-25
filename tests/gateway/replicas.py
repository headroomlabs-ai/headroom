"""Several Headroom replicas in one process, sharing one fake Redis.

* :func:`share_one_redis` - point every app built afterwards at one
  ``fakeredis`` server (session store and, through it, the CCR store).
* :class:`RoundRobin` - a load balancer without affinity: each ``post`` goes
  to the next replica. Hand it to :class:`FakeGateway` as the headroom client.
* :class:`FakeClock` - shifts ``time.time`` (Headroom, the pending-turn
  registries and fakeredis expiry all read it) without sleeping.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from headroom.cache import shared_sessions
from headroom.cache.compression_store import detach_compression_store, reset_compression_store


def share_one_redis(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every replica created after this call shares one fake Redis; returns a
    client on it. The global CCR store is rebuilt so it uses Redis too."""
    import fakeredis
    import redis

    server = fakeredis.FakeServer()
    monkeypatch.setenv(shared_sessions.STORE_ENV, "redis://127.0.0.1:6399/0")
    monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
    monkeypatch.setattr(
        redis.Redis,
        "from_url",
        classmethod(lambda cls, *a, **k: fakeredis.FakeRedis(server=server)),
    )
    reset_compression_store()
    return fakeredis.FakeRedis(server=server)


def forget_local_ccr() -> None:
    """In-process replicas share one global CCR store object; drop it so the
    next lookup builds a fresh one that can only answer from Redis."""
    detach_compression_store()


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
            registry = getattr(replica.app.state.proxy, "gateway_turns", None)
            if registry is not None:
                monkeypatch.setattr(registry, "_clock", self.now)

    def advance(self, seconds: float) -> None:
        self.offset += seconds
