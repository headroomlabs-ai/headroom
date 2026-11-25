"""Which Headroom replica owns a gateway turn, and how to reach it.

A turn that re-drives parks a hook coroutine in the replica that answered its
request half; it cannot move. So its ``turn_id`` names that replica
(``{replica_id}.{hex}``, opaque to the gateway, which only echoes it) and the
``/v1/compress`` answer carries ``x-headroom-replica`` for balancers that can
hash on a header. When the response half still lands elsewhere, the replica
that got it forwards it to the owner, if the owner advertised an internal URL
(``HEADROOM_REPLICA_URL``) in the shared session store: the key
``<prefix>:replica:{replica_id}`` holds it and expires unless the owner's
heartbeat renews it, so a stopped replica stops being forwarded to.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid
from typing import Any

from headroom.cache.redis_client import Guard, key_prefix
from headroom.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

REPLICA_ID_ENV = "HEADROOM_REPLICA_ID"
REPLICA_URL_ENV = "HEADROOM_REPLICA_URL"
REPLICA_HEADER = "x-headroom-replica"
#: Set on a forwarded response half, so it is never forwarded again.
FORWARDED_HEADER = "x-headroom-forwarded-from"
HEARTBEAT_SECONDS = 10.0
#: An advertisement outlives three missed heartbeats, no more.
ADVERTISEMENT_SECONDS = 3 * HEARTBEAT_SECONDS
FORWARD_TIMEOUT_SECONDS = 120.0
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _replica_id() -> str:
    value = os.environ.get(REPLICA_ID_ENV, "").strip()
    if not value:
        return uuid.uuid4().hex[:12]
    if not _ID.fullmatch(value):
        raise ConfigurationError(
            f"{REPLICA_ID_ENV} must be 1-64 letters, digits, '-' or '_'; got {value!r}"
        )
    return value


def owner_of(turn_id: str) -> str | None:
    """The replica id a turn id names; ``None`` for an unaddressed (legacy) id."""
    owner, dot, _ = turn_id.partition(".")
    return owner if dot and _ID.fullmatch(owner) else None


class ReplicaDirectory:
    """This replica's identity and, with a shared store, where the others are."""

    def __init__(self, client: Any | None) -> None:
        self.replica_id = _replica_id()
        self.url = os.environ.get(REPLICA_URL_ENV, "").strip().rstrip("/") or None
        #: An ``httpx`` transport for forwarding; ``None`` uses the network.
        self.transport: Any = None
        self._client: Any = client
        self._guard = Guard("gateway replicas", "gateway_replica") if client else None
        self._prefix = f"{key_prefix()}:replica:"

    def new_turn_id(self) -> str:
        return f"{self.replica_id}.{uuid.uuid4().hex}"

    def advertise(self) -> None:
        """Publish this replica's URL for :data:`ADVERTISEMENT_SECONDS`."""
        if self._guard is None or self.url is None:
            return
        key, url, ttl_ms = (
            self._prefix + self.replica_id,
            self.url,
            int(ADVERTISEMENT_SECONDS * 1000),
        )
        self._guard.call("write", lambda: self._client.set(key, url, px=ttl_ms), None)

    async def heartbeat(self) -> None:
        while True:
            self.advertise()
            await asyncio.sleep(HEARTBEAT_SECONDS)

    def url_of(self, replica_id: str) -> str | None:
        if self._guard is None or replica_id == self.replica_id:
            return None
        key = self._prefix + replica_id
        raw = self._guard.call("read", lambda: self._client.get(key), None)
        return raw.decode() if isinstance(raw, bytes) else raw

    async def forward(self, url: str, body: dict[str, Any]) -> Any:
        """Post a response half to its owner; its answer, or ``None`` when the
        owner could not be reached."""
        import httpx
        from fastapi.responses import JSONResponse

        try:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=FORWARD_TIMEOUT_SECONDS
            ) as client:
                resp = await client.post(
                    f"{url}/v1/compress/response",
                    json=body,
                    headers={FORWARDED_HEADER: self.replica_id},
                )
            content = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("gateway turn: forwarding to %s failed (%s)", url, type(exc).__name__)
            return None
        return JSONResponse(content, status_code=resp.status_code)


def open_replica_directory(proxy: Any) -> ReplicaDirectory:
    sessions = getattr(proxy, "shared_compress_sessions", None)
    return ReplicaDirectory(sessions.client if sessions is not None else None)
