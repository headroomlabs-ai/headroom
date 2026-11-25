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

Forwarding is opt-in: the forwarded call carries the provider response and the
proxy token, so a URL read from Redis is used only when it is http(s) and its
host is in ``HEADROOM_REPLICA_URL_ALLOW`` (hostnames and/or CIDRs). An owner
that refuses (401/403), fails (5xx) or cannot be reached counts as unreachable.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import uuid
from typing import Any
from urllib.parse import urlsplit

from headroom.cache.redis_client import Guard, key_prefix
from headroom.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

REPLICA_ID_ENV = "HEADROOM_REPLICA_ID"
REPLICA_URL_ENV = "HEADROOM_REPLICA_URL"
REPLICA_URL_ALLOW_ENV = "HEADROOM_REPLICA_URL_ALLOW"
PROXY_TOKEN_HEADER = "x-headroom-proxy-token"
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


def _parse_allow(raw: str) -> tuple[frozenset[str], tuple[Any, ...]]:
    """``HEADROOM_REPLICA_URL_ALLOW``: hostnames and CIDRs, comma-separated."""
    hosts: set[str] = set()
    nets: list[Any] = []
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            continue
        try:
            nets.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            hosts.add(entry.lower().rstrip("."))
    return frozenset(hosts), tuple(nets)


def owner_of(turn_id: str) -> str | None:
    """The replica id a turn id names; ``None`` for an unaddressed (legacy) id."""
    owner, dot, _ = turn_id.partition(".")
    return owner if dot and _ID.fullmatch(owner) else None


class ReplicaDirectory:
    """This replica's identity and, with a shared store, where the others are."""

    def __init__(self, client: Any | None, proxy_token: str | None = None) -> None:
        self.replica_id = _replica_id()
        self.url = os.environ.get(REPLICA_URL_ENV, "").strip().rstrip("/") or None
        self._allow_hosts, self._allow_nets = _parse_allow(
            os.environ.get(REPLICA_URL_ALLOW_ENV, "")
        )
        self._proxy_token = proxy_token
        if self.url is not None and not (self._allow_hosts or self._allow_nets):
            logger.warning(
                "%s is set but %s is not: this replica advertises its URL, but no "
                "replica forwards response halves until the allowlist is set",
                REPLICA_URL_ENV,
                REPLICA_URL_ALLOW_ENV,
            )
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

    def allows(self, url: str) -> bool:
        """``url`` is http(s) without userinfo, and its host is on the
        allowlist (a trailing dot is the same DNS name)."""
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        if parts.scheme not in ("http", "https") or not host or "@" in parts.netloc:
            return False
        if host in self._allow_hosts:
            return True
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return False
        return any(address in net for net in self._allow_nets)

    async def forward(self, url: str, body: dict[str, Any]) -> Any:
        """Post a response half to its owner; its answer, or ``None`` when the
        owner is not allowed, refuses, fails or cannot be reached."""
        import httpx
        from fastapi.responses import JSONResponse

        # Log the host only: the URL comes from Redis and may carry userinfo.
        host = urlsplit(url).hostname
        if not self.allows(url):
            logger.warning("gateway turn: owner host %s is not in %s", host, REPLICA_URL_ALLOW_ENV)
            return None
        headers = {FORWARDED_HEADER: self.replica_id}
        if self._proxy_token:
            headers[PROXY_TOKEN_HEADER] = self._proxy_token
        try:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=FORWARD_TIMEOUT_SECONDS
            ) as client:
                resp = await client.post(f"{url}/v1/compress/response", json=body, headers=headers)
            if resp.status_code in (401, 403) or resp.status_code >= 500:
                logger.warning(
                    "gateway turn: owner %s answered %d; treating it as unreachable",
                    host,
                    resp.status_code,
                )
                return None
            content = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("gateway turn: forwarding to %s failed (%s)", host, type(exc).__name__)
            return None
        return JSONResponse(content, status_code=resp.status_code)


def open_replica_directory(proxy: Any) -> ReplicaDirectory:
    sessions = getattr(proxy, "shared_compress_sessions", None)
    config = getattr(proxy, "config", None)
    token = getattr(config, "proxy_token", None) or os.environ.get("HEADROOM_PROXY_TOKEN")
    return ReplicaDirectory(sessions.client if sessions is not None else None, token or None)
