"""Usage-only gateway turns shared by several Headroom replicas.

A gateway without session affinity can post a turn's response half
(``/v1/compress/response``) to a replica other than the one that answered its
request half. When the turn owes only ``relay_usage`` (no parked re-drive
coroutine, which cannot leave its process), the request half also writes a
compact record of what booking the outcome needs to the shared session store
(``HEADROOM_COMPRESS_SESSION_STORE``), under ``<prefix>:turn:{turn_id}``.

Whoever books the outcome first takes the record, atomically leaving a
``taken`` marker in its place that lives until :data:`TOMBSTONE_SECONDS` after
the record itself would have expired: the replica that receives the relay, or
the owner when its local copy expires. A replica that finds the marker knows
another one booked the turn, so a turn is booked once. The owner books a
record that is simply gone (it expired before anyone took it, as when the
owner's sweep runs late) from its local copy, but only while a marker would
still be there (:func:`claim_window_open`); past that it cannot tell the two
apart and drops the turn with a WARNING rather than risk booking it twice. A Redis error is a miss (:class:`~headroom.cache.redis_client.Guard`):
when the owner's take fails it deletes the record instead, keeping another
replica's marker; when Redis answers neither, the owner books nothing until it
can tell whether another replica took the turn.

A turn booked on expiry (without usage) leaves a tombstone,
``<prefix>:turn:done:{turn_id}``, for :data:`TOMBSTONE_SECONDS`, so a relay that
arrives later still books its usage as a correction on any replica.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import uuid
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
#: Returned by :meth:`SharedTurns.take` when another replica took the record.
TAKEN = object()
#: Returned by :meth:`SharedTurns.take` when this replica already took it (a
#: take whose reply was lost): the claim is this replica's.
MINE = object()
# A taken marker is this prefix plus the claimant's id, so a claimant whose
# take committed but whose reply was lost recognises its own claim.
_TAKEN_PREFIX = "__taken__"
# GET, and when there was a record, replace it with the taken marker for the
# record's remaining life plus ARGV[2] ms: atomic, so two replicas can never
# both read the record, and the marker outlives the record's own window.
# Delete the record unless another replica's taken marker is there; returns 0
# when it is (the claim is kept), 1 otherwise.
_DISCARD = """
local v = redis.call('GET', KEYS[1])
if v and string.sub(v, 1, string.len(ARGV[2])) == ARGV[2] then
  if v == ARGV[1] then return 1 end
  return 0
end
redis.call('DEL', KEYS[1])
return 1
"""
# The tombstone, deleted only when the relay answers the round it waits for
# (ARGV[1], empty for a relay naming none): {1, v} when deleted, {0, v} when
# left with its TTL as it was, nil when absent. One step, so a stale round
# never takes the correction away from the right one, even for a moment.
_DIG_UP = """
local v = redis.call('GET', KEYS[1])
if not v then return nil end
if ARGV[1] ~= '' then
  local ok, t = pcall(cjson.decode, v)
  if ok and type(t) == 'table' and type(t['round']) == 'number'
      and t['round'] ~= tonumber(ARGV[1]) then
    return {0, v}
  end
end
redis.call('DEL', KEYS[1])
return {1, v}
"""
_TAKE = """
local v = redis.call('GET', KEYS[1])
if v and string.sub(v, 1, string.len(ARGV[3])) ~= ARGV[3] then
  local left = redis.call('PTTL', KEYS[1])
  if left < 0 then left = 0 end
  redis.call('SET', KEYS[1], ARGV[1], 'PX', left + tonumber(ARGV[2]))
end
return v
"""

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
        # This replica's taken marker (see _TAKEN_PREFIX).
        self._marker = f"{_TAKEN_PREFIX}:{uuid.uuid4().hex}"
        self._guard = Guard("gateway turns", "gateway_turn")
        self._prefix = f"{key_prefix()}:turn:"
        self._take_script = client.register_script(_TAKE)
        self._discard_script = client.register_script(_DISCARD)
        self._dig_up_script = client.register_script(_DIG_UP)

    def put(self, turn_id: str, record: dict[str, Any], ttl_seconds: float) -> bool:
        """Store ``record``; ``False`` when it is not JSON or Redis failed."""
        return self._put(self._prefix + turn_id, record, ttl_seconds + GRACE_SECONDS)

    def take(self, turn_id: str) -> Any:
        """The record, replaced by a taken marker; :data:`TAKEN` when another
        replica took it; :data:`MINE` when this one did (an earlier take whose
        reply was lost); ``None`` when absent (never stored, or expired);
        :data:`UNAVAILABLE` on a Redis error. An unreadable record is reported
        absent."""
        key = self._prefix + turn_id
        marker_ms = int(TOMBSTONE_SECONDS * 1000)
        raw = self._guard.call(
            "read",
            lambda: self._take_script(keys=[key], args=[self._marker, marker_ms, _TAKEN_PREFIX]),
            UNAVAILABLE,
        )
        if raw is not None and raw is not UNAVAILABLE and _text(raw).startswith(_TAKEN_PREFIX):
            return MINE if _text(raw) == self._marker else TAKEN
        return self._decode(key, raw)

    def discard(self, turn_id: str) -> Any:
        """Delete the record, atomically keeping any claim: :data:`TAKEN` when
        another replica's is there, ``True`` when deleted (or absent, or this
        replica's own claim is there), ``False`` when Redis failed."""
        key = self._prefix + turn_id
        done = self._guard.call(
            "write",
            lambda: self._discard_script(keys=[key], args=[self._marker, _TAKEN_PREFIX]),
            None,
        )
        if done is None:
            return False
        return TAKEN if int(done) == 0 else True

    def bury(self, turn_id: str, tombstone: dict[str, Any]) -> bool:
        return self._put(f"{self._prefix}done:{turn_id}", tombstone, TOMBSTONE_SECONDS)

    def dig_up(self, turn_id: str, round_no: int | None) -> tuple[Any, bool]:
        """``(tombstone, consumed)`` for a relay naming ``round_no``: removed
        only when it answers the tombstone's round; the record is ``None``
        when absent or unreadable, :data:`UNAVAILABLE` on a Redis error."""
        key = f"{self._prefix}done:{turn_id}"
        arg = "" if round_no is None else str(round_no)
        found: Any = self._guard.call(
            "read", lambda: self._dig_up_script(keys=[key], args=[arg]), UNAVAILABLE
        )
        if found is None or found is UNAVAILABLE:
            return found, False
        consumed, raw = found
        return self._decode(key, raw), bool(int(consumed))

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

    @staticmethod
    def _decode(key: str, raw: Any) -> Any:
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


def claim_window_open(created_at: float, ttl_seconds: float, now: float) -> bool:
    """Whether a missing record for a turn registered at ``created_at`` with
    ``ttl_seconds`` still means "never taken": a taken marker for it lives
    until the record's own expiry plus :data:`TOMBSTONE_SECONDS`."""
    return now < created_at + ttl_seconds + GRACE_SECONDS + TOMBSTONE_SECONDS


def _text(raw: Any) -> str:
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)


def open_shared_turns(proxy: Any) -> SharedTurns | None:
    """Shared turns on the compress session store's Redis, or ``None``."""
    sessions = getattr(proxy, "shared_compress_sessions", None)
    if sessions is None:
        return None
    return SharedTurns(sessions.client)
