"""Usage-only gateway turns shared by several Headroom replicas.

A gateway without session affinity can post a turn's response half
(``/v1/compress/response``) to a replica other than the one that answered its
request half. When the turn owes only ``relay_usage`` (no parked re-drive
coroutine, which cannot leave its process), the request half also writes a
compact record of what booking the outcome needs to the shared session store
(``HEADROOM_COMPRESS_SESSION_STORE``), under ``<prefix>:turn:{turn_id}``.

Whoever books the outcome first takes the record with ``GETDEL``: the replica
that receives the relay, or the owner when its local copy expires. A replica
whose ``GETDEL`` finds nothing knows another one booked it, so a turn is booked
once. A Redis error is a miss (:class:`~headroom.cache.redis_client.Guard`):
the owner then books from its local copy, as without the store.

A turn booked on expiry (without usage) leaves a tombstone,
``<prefix>:turn:done:{turn_id}``, for :data:`TOMBSTONE_SECONDS`, so a relay that
arrives later still books its usage as a correction on any replica.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import Any

from headroom.cache.redis_client import Guard, key_prefix
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.savings import ItemMeasure

logger = logging.getLogger(__name__)

#: Extra life of the shared record past the turn's own deadline, so the owner's
#: expiry (the sweeper runs every HEADROOM_GATEWAY_TURN_SWEEP_SECONDS) still
#: finds it to claim: a record gone by then reads as booked elsewhere.
GRACE_SECONDS = 600.0
#: How long a turn booked on expiry still accepts its late usage relay.
TOMBSTONE_SECONDS = 3600.0
#: Returned by :meth:`SharedTurns.take` when Redis could not be asked.
UNAVAILABLE = object()

# Transcript copies are left out: the record stays small, and full-message
# logging (``log_full_messages``) keeps them on the owning replica only.
_DROPPED_FIELDS = frozenset({"request_messages", "compressed_messages"})


def encode_outcome(outcome: RequestOutcome) -> dict[str, Any]:
    fields = {
        f.name: getattr(outcome, f.name)
        for f in dataclasses.fields(outcome)
        if f.name not in _DROPPED_FIELDS
    }
    if fields["savings_measure"] is not None:
        fields["savings_measure"] = dataclasses.asdict(fields["savings_measure"])
    return fields


def decode_outcome(fields: dict[str, Any]) -> RequestOutcome:
    fields = dict(fields)
    if isinstance(fields.get("savings_measure"), dict):
        fields["savings_measure"] = ItemMeasure(**fields["savings_measure"])
    fields["transforms_applied"] = tuple(fields.get("transforms_applied") or ())
    return RequestOutcome(**fields)


class SharedTurns:
    """``<prefix>:turn:{turn_id}`` records on the shared session store's client."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._guard = Guard("gateway turns", "gateway_turn")
        self._prefix = f"{key_prefix()}:turn:"

    def put(self, turn_id: str, record: dict[str, Any], ttl_seconds: float) -> bool:
        """Store ``record``; ``False`` when it is not JSON or Redis failed."""
        return self._put(self._prefix + turn_id, record, ttl_seconds + GRACE_SECONDS)

    def take(self, turn_id: str) -> Any:
        """The record, removed; ``None`` when absent; :data:`UNAVAILABLE` on a
        Redis error. An unreadable record is dropped and reported absent."""
        return self._take(self._prefix + turn_id)

    def discard(self, turn_id: str) -> bool:
        """Delete the record; ``False`` when Redis failed."""
        key = self._prefix + turn_id
        return self._guard.call("write", lambda: self._client.delete(key), None) is not None

    def bury(self, turn_id: str, tombstone: dict[str, Any]) -> bool:
        return self._put(f"{self._prefix}done:{turn_id}", tombstone, TOMBSTONE_SECONDS)

    def dig_up(self, turn_id: str) -> Any:
        """The tombstone, removed (see :meth:`take`)."""
        return self._take(f"{self._prefix}done:{turn_id}")

    def _put(self, key: str, record: dict[str, Any], ttl_seconds: float) -> bool:
        try:
            value = json.dumps(record, default=str)
        except (TypeError, ValueError) as exc:
            logger.debug("gateway turns: %s not shareable (%s)", key, exc)
            return False
        ttl_ms = max(1000, int(ttl_seconds * 1000))
        return bool(
            self._guard.call("write", lambda: self._client.set(key, value, px=ttl_ms), False)
        )

    def _take(self, key: str) -> Any:
        raw = self._guard.call("read", lambda: self._client.getdel(key), UNAVAILABLE)
        if raw is None or raw is UNAVAILABLE:
            return raw
        try:
            record = json.loads(raw)  # type: ignore[arg-type]
            if not isinstance(record, dict):
                raise ValueError("record is not an object")
            return record
        except (TypeError, ValueError) as exc:
            logger.warning("gateway turns: unreadable record %s (%s)", key, exc)
            return None


def open_shared_turns(proxy: Any) -> SharedTurns | None:
    """Shared turns on the compress session store's Redis, or ``None``."""
    sessions = getattr(proxy, "shared_compress_sessions", None)
    if sessions is None:
        return None
    return SharedTurns(sessions.client)
