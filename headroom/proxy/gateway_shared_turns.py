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

A claim keeps the record inside its marker until the claimant has booked it
and settles the claim (:meth:`SharedTurns.settle`). A claimant whose take
committed but whose reply was lost therefore recovers the record on retry.
Another replica that finds a claim within :data:`CLAIM_LEASE_SECONDS` gets
:data:`CLAIMED` and answers with a retryable error; past the lease the claim
reads as taken, booked or not: no replica can tell a claimant that never came
back from one whose settle was lost, and a missing row is safer than a double
booking. The claimant itself refuses a second relay for a claim it is still
booking, however long that takes: its guard has no lease and ends only when the
handler settles or releases the claim, which every way out of a handler does.
It also remembers a booking whose settle Redis dropped, so neither a concurrent
retry nor a later one books the turn twice.

A turn booked on expiry (without usage) leaves a tombstone,
``<prefix>:turn:done:{turn_id}``, for :data:`TOMBSTONE_SECONDS`, so a relay that
arrives later still books its usage as a correction on any replica. A late
relay claims the tombstone as a relay claims a turn's record (take, lease,
settle), so its correction is booked once: a claim whose reply was lost is
retried at once, and recovered by a later delivery to the same replica; a
delivery that overlaps an unsettled claim gets a retryable answer.

A replica shut down in the middle of booking a turn leaves the rows it had not
written under ``<prefix>:turn:left:{turn_id}:{id}``, for :data:`LEFT_SECONDS`,
with the name in the set ``<prefix>:turn:left``. The next relay of that turn, or
any replica's sweep, claims them as it claims a turn's record and books them.

A write whose reply was lost (a connection or timeout error) may have run in
Redis: :meth:`SharedTurns.put` then answers :data:`AMBIGUOUS`, and the owner
asks Redis before booking the turn, counting it when Redis cannot answer.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import uuid
from typing import Any

from headroom.cache.redis_client import Guard, key_prefix
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.savings import ItemMeasure
from headroom.telemetry.turns import TURN_TAG

logger = logging.getLogger(__name__)

#: Extra life of the shared record past the turn's own deadline, so the owner's
#: expiry (the sweeper runs every HEADROOM_GATEWAY_TURN_SWEEP_SECONDS) still
#: finds it to claim: a record gone by then reads as booked elsewhere.
GRACE_SECONDS = 600.0
#: How long a turn booked on expiry still accepts its late usage relay.
TOMBSTONE_SECONDS = 3600.0
#: How long rows a shutdown left unwritten wait for a replica to book them.
LEFT_SECONDS = 86400.0
#: Returned by :meth:`SharedTurns.take` when Redis could not be asked.
UNAVAILABLE = object()
#: Returned by :meth:`SharedTurns.put` when the write's reply was lost: the
#: record may or may not be in Redis.
AMBIGUOUS = object()
#: Attempts of a late relay's claim whose reply is lost, and the pause
#: before each retry.
DIG_UP_ATTEMPTS = 3
DIG_UP_RETRY_SECONDS = 0.05
#: Returned by :meth:`SharedTurns.take` when another replica took the record.
TAKEN = object()
#: Returned by :meth:`SharedTurns.take` when this replica already took and
#: booked it: the claim is this replica's.
MINE = object()
#: Returned by :meth:`SharedTurns.take` when another replica claimed the record
#: but has not settled it yet, within :data:`CLAIM_LEASE_SECONDS`.
CLAIMED = object()
#: How long another replica treats an unsettled claim as still being booked
#: (retryable) before it reads as taken. The claimant itself guards a claim
#: until its handler settles or releases it.
CLAIM_LEASE_SECONDS = 60.0
# A taken marker is this prefix plus the claimant's id, so a claimant whose
# take committed but whose reply was lost recognises its own claim. Until the
# claimant settles it, the marker is ``<marker>|<claimed at, ms>|<record>``.
_TAKEN_PREFIX = "__taken__"
# GET, and when there was a record, replace it with the taken marker for the
# record's remaining life plus ARGV[2] ms: atomic, so two replicas can never
# both read the record, and the marker outlives the record's own window.
# Delete the record unless another replica's taken marker is there; returns 0
# when it is (the claim is kept), 1 otherwise.
_DISCARD = """
local v = redis.call('GET', KEYS[1])
if v and string.sub(v, 1, string.len(ARGV[2])) == ARGV[2] then
  if v == ARGV[1] or string.sub(v, 1, string.len(ARGV[1]) + 1) == ARGV[1] .. '|' then
    return 1
  end
  return 0
end
redis.call('DEL', KEYS[1])
return 1
"""
# ARGV: marker, extra marker life (ms), taken prefix, now (ms), lease (ms).
# Returns {1, record} when this call claims it (a fresh record, or this
# replica's own unsettled claim), {2, claimant} for a settled claim or another
# replica's past its lease, {3, ''} for another's within its lease, nil when absent.
_TAKE = """
local v = redis.call('GET', KEYS[1])
if not v then return nil end
local left = redis.call('PTTL', KEYS[1])
if left < 0 then left = 0 end
if string.sub(v, 1, string.len(ARGV[3])) ~= ARGV[3] then
  redis.call('SET', KEYS[1], ARGV[1] .. '|' .. ARGV[4] .. '|' .. v, 'PX',
             left + tonumber(ARGV[2]))
  return {1, v}
end
local bar = string.find(v, '|', 1, true)
if not bar then return {2, v} end
local claimant = string.sub(v, 1, bar - 1)
local rest = string.sub(v, bar + 1)
local bar2 = string.find(rest, '|', 1, true)
local claimed_at = tonumber(string.sub(rest, 1, bar2 - 1)) or 0
local record = string.sub(rest, bar2 + 1)
if claimant ~= ARGV[1] then
  if tonumber(ARGV[4]) - claimed_at < tonumber(ARGV[5]) then return {3, ''} end
  return {2, claimant}
end
redis.call('SET', KEYS[1], ARGV[1] .. '|' .. ARGV[4] .. '|' .. record, 'PX', left)
return {1, record}
"""
# Put the record back in place of this replica's unsettled claim, for the
# record's own remaining life (the claim added ARGV[2] ms): claimable again.
_UNCLAIM = """
local v = redis.call('GET', KEYS[1])
if not v or string.sub(v, 1, string.len(ARGV[1]) + 1) ~= ARGV[1] .. '|' then return 0 end
local rest = string.sub(v, string.len(ARGV[1]) + 2)
local record = string.sub(rest, string.find(rest, '|', 1, true) + 1)
local left = redis.call('PTTL', KEYS[1]) - tonumber(ARGV[2])
if left < 1000 then left = 1000 end
redis.call('SET', KEYS[1], record, 'PX', left)
return 1
"""
# Strip the record from this replica's unsettled claim: the turn is booked.
_SETTLE = """
local v = redis.call('GET', KEYS[1])
if not v or string.sub(v, 1, string.len(ARGV[1]) + 1) ~= ARGV[1] .. '|' then return 0 end
local left = redis.call('PTTL', KEYS[1])
if left < 1 then left = 1 end
redis.call('SET', KEYS[1], ARGV[1], 'PX', left)
return 1
"""

# Transcript copies are left out: the record stays small, and full-message
# logging (``log_full_messages``) keeps them on the owning replica only.
# ``attribution`` travels beside the outcome (see ``handler_labels``): a replica of
# an older version rejects an outcome with a field it does not know.
_DROPPED_FIELDS = frozenset({"request_messages", "compressed_messages", "attribution"})


def encode_outcome(outcome: RequestOutcome) -> dict[str, Any]:
    fields = {
        f.name: getattr(outcome, f.name)
        for f in dataclasses.fields(outcome)
        if f.name not in _DROPPED_FIELDS
    }
    # A turn's beacon capture is a live object of this process: with it the
    # record would not be JSON, and the turn would not be shared at all.
    fields["tags"] = {k: v for k, v in (outcome.tags or {}).items() if k != TURN_TAG}
    if fields["savings_measure"] is not None:
        fields["savings_measure"] = dataclasses.asdict(fields["savings_measure"])
    return fields


def handler_labels(outcome: RequestOutcome) -> dict[str, str] | None:
    """``outcome.attribution`` for the record around the encoded outcome, where a
    replica that does not know it ignores it."""
    return dict(outcome.attribution) if outcome.attribution else None


def decode_outcome(fields: dict[str, Any], attribution: Any = None) -> RequestOutcome:
    fields = dict(fields)
    if isinstance(attribution, dict):
        fields["attribution"] = attribution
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
        import redis

        # Errors after which Redis may have run the command: its reply was lost.
        self._lost_reply = (redis.ConnectionError, redis.TimeoutError)
        self._prefix = f"{key_prefix()}:turn:"
        self._left = f"{self._prefix}left"
        self._take_script = client.register_script(_TAKE)
        self._discard_script = client.register_script(_DISCARD)
        self._settle_script = client.register_script(_SETTLE)
        self._unclaim_script = client.register_script(_UNCLAIM)
        # Claims a handler here is booking, until it settles or releases them,
        # and bookings whose settle Redis dropped (turn id -> monotonic expiry).
        self._in_flight: set[str] = set()
        self._booked: dict[str, float] = {}

    def put(self, turn_id: str, record: dict[str, Any], ttl_seconds: float) -> Any:
        """Store ``record``: ``True`` when stored, ``False`` when it is not
        JSON or Redis refused it, :data:`AMBIGUOUS` when the reply was lost."""
        return self._put(self._prefix + turn_id, record, ttl_seconds + GRACE_SECONDS)

    def take(self, turn_id: str) -> Any:
        """The turn's record: see :meth:`_claim`."""
        return self._claim(turn_id, int(TOMBSTONE_SECONDS * 1000), attempts=1)

    def _claim(self, turn_id: str, extra_ms: int, *, attempts: int) -> Any:
        """The record under ``turn_id`` (a turn id, or ``done:<turn id>`` for a
        tombstone), its taken marker living ``extra_ms`` past it, now claimed by this replica until :meth:`settle` or
        :meth:`release`; also when this replica's own earlier take lost its
        reply. :data:`CLAIMED` while a handler here is still booking it, or
        another replica's claim is within its lease; :data:`TAKEN` when another
        replica booked it (or its claim is past the lease); :data:`MINE` when
        this one did; ``None`` when absent (never stored, or expired);
        :data:`UNAVAILABLE` on a Redis error. An unreadable record is reported
        absent. A lost reply is retried here, up to ``attempts`` in all: a
        claim that committed is this replica's, so a retry recovers it."""
        now = time.monotonic()
        for held in [k for k, until in self._booked.items() if until <= now]:
            del self._booked[held]
        if turn_id in self._booked:
            if self._settle(turn_id):
                del self._booked[turn_id]
            return MINE
        if turn_id in self._in_flight:
            return CLAIMED
        key = self._prefix + turn_id
        args = [
            self._marker,
            extra_ms,
            _TAKEN_PREFIX,
            int(time.time() * 1000),
            int(CLAIM_LEASE_SECONDS * 1000),
        ]

        def take() -> Any:
            for attempt in range(1, attempts + 1):
                try:
                    return self._take_script(keys=[key], args=args)
                except self._lost_reply:
                    if attempt == attempts:
                        raise
                    time.sleep(DIG_UP_RETRY_SECONDS * attempt)
            return None  # unreachable: the last attempt returns or raises

        found: Any = self._guard.call("read", take, UNAVAILABLE)
        if found is None or found is UNAVAILABLE:
            return found
        kind, raw = int(found[0]), found[1]
        if kind == 3:
            return CLAIMED
        if kind == 2:
            return MINE if _text(raw) == self._marker else TAKEN
        record = self._decode(key, raw)
        if isinstance(record, dict):
            self._in_flight.add(turn_id)
        return record

    def release(self, turn_id: str) -> None:
        """The handler holding this replica's claim stopped without booking:
        a retry here may recover the claim."""
        self._in_flight.discard(turn_id)

    def unclaim(self, turn_id: str) -> bool:
        """Hand an unbooked claim back: the record is claimable by any replica
        again. ``False`` when Redis failed (a retry here still recovers it)."""
        return self._unclaim(turn_id, int(TOMBSTONE_SECONDS * 1000))

    def _unclaim(self, turn_id: str, extra_ms: int) -> bool:
        """``extra_ms`` is the marker life the claim added: see :meth:`_claim`."""
        self.release(turn_id)
        key = self._prefix + turn_id
        done = self._guard.call(
            "write",
            lambda: self._unclaim_script(keys=[key], args=[self._marker, extra_ms]),
            None,
        )
        return done is not None

    def settle(self, turn_id: str) -> bool:
        """Mark this replica's claim booked, dropping the record it kept for
        recovery. ``False`` when Redis failed: this replica then remembers the
        booking, answering :data:`MINE` and retrying the settle on a later take,
        and other replicas read the claim as taken once its lease passes."""
        self._in_flight.discard(turn_id)
        if self._settle(turn_id):
            self._booked.pop(turn_id, None)
            return True
        # Longer than any marker it could still find unsettled.
        self._booked[turn_id] = time.monotonic() + LEFT_SECONDS + TOMBSTONE_SECONDS
        logger.warning(
            "gateway turns: could not settle the booked claim on turn %s; "
            "this replica keeps it as booked",
            turn_id,
        )
        return False

    def _settle(self, turn_id: str) -> bool:
        key = self._prefix + turn_id
        done = self._guard.call(
            "write", lambda: self._settle_script(keys=[key], args=[self._marker]), None
        )
        return done is not None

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
        return self._put(f"{self._prefix}done:{turn_id}", tombstone, TOMBSTONE_SECONDS) is True

    def dig_up(self, turn_id: str, round_no: int | None) -> tuple[Any, bool]:
        """``(tombstone, consumed)`` for a relay naming ``round_no``. Consumed
        (claimed by this replica until :meth:`settle_dug_up`) only when the
        relay answers the tombstone's round; a stale round leaves it as it was.
        Otherwise the first item is what :meth:`_claim` answers: ``None``, :data:`CLAIMED`,
        :data:`TAKEN`, :data:`MINE` or :data:`UNAVAILABLE`."""
        name = f"done:{turn_id}"
        key = self._prefix + name
        raw = self._guard.call("read", lambda: self._client.get(key), UNAVAILABLE)
        if raw is None or raw is UNAVAILABLE:
            return raw, False
        if not _text(raw).startswith(_TAKEN_PREFIX):
            tombstone = self._decode(key, raw)
            if isinstance(tombstone, dict) and not answers_tombstone(tombstone, round_no):
                return tombstone, False
        found = self._claim(name, int(CLAIM_LEASE_SECONDS * 1000), attempts=DIG_UP_ATTEMPTS)
        if isinstance(found, dict) and not answers_tombstone(found, round_no):
            # This replica's own claim, recovered for another round's relay:
            # it stays claimed, unbooked, for the relay of the right round.
            self.release(name)
            return found, False
        return found, isinstance(found, dict)

    def settle_dug_up(self, turn_id: str) -> None:
        """The late relay's correction is booked: settle this replica's claim
        on the tombstone, if it holds one (see :meth:`settle`)."""
        if f"done:{turn_id}" in self._in_flight:
            self.settle(f"done:{turn_id}")

    def release_dug_up(self, turn_id: str) -> None:
        """The late relay stopped before booking: hand its claim on the
        tombstone back, if it holds one, to a retry on any replica."""
        if f"done:{turn_id}" in self._in_flight:
            self._unclaim(f"done:{turn_id}", int(CLAIM_LEASE_SECONDS * 1000))

    def leave(
        self, turn_id: str, rows: list[dict[str, Any]], labels: dict[str, Any] | None = None
    ) -> bool:
        """Keep ``rows`` this replica did not write for another to book, with
        the ``labels`` of the request they belong to."""
        name = f"left:{turn_id}:{uuid.uuid4().hex}"
        record = {**(labels or {}), "turn_id": turn_id, "rows": rows}
        if self._put(self._prefix + name, record, LEFT_SECONDS) is not True:
            return False
        return (
            self._guard.call("write", lambda: self._client.sadd(self._left, name), None) is not None
        )

    def left_over(self, turn_id: str | None = None) -> list[str]:
        """Names of the records :meth:`leave` kept, for ``turn_id`` or for all."""
        found: Any = self._guard.call("read", lambda: self._client.smembers(self._left), None)
        prefix = "left:" if turn_id is None else f"left:{turn_id}:"
        return sorted(name for name in map(_text, found or ()) if name.startswith(prefix))

    def take_left(self, name: str) -> Any:
        """The record under ``name``, claimed: see :meth:`_claim`."""
        found = self._claim(name, int(CLAIM_LEASE_SECONDS * 1000), attempts=1)
        # TAKEN keeps the name until the record expires: a claimant that lost
        # the claim's reply reads so past its lease, and must find it again.
        if found is None or found is MINE:
            self._forget_left(name)
        return found

    def settle_left(self, name: str) -> None:
        self.settle(name)
        self._forget_left(name)

    def release_left(self, name: str) -> None:
        self._unclaim(name, int(CLAIM_LEASE_SECONDS * 1000))

    def _forget_left(self, name: str) -> None:
        self._guard.call("write", lambda: self._client.srem(self._left, name), None)

    def _put(self, key: str, record: dict[str, Any], ttl_seconds: float) -> Any:
        try:
            value = json.dumps(record, default=str)
        except (TypeError, ValueError) as exc:
            logger.debug("gateway turns: %s not shareable (%s)", key, exc)
            return False
        ttl_ms = max(1000, int(ttl_seconds * 1000))
        lost = False

        def write() -> Any:
            nonlocal lost
            try:
                return self._client.set(key, value, px=ttl_ms)
            except self._lost_reply:
                lost = True
                raise

        if self._guard.call("write", write, False):
            return True
        return AMBIGUOUS if lost else False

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


def answers_tombstone(tombstone: dict[str, Any], round_no: int | None) -> bool:
    """Whether a relay naming ``round_no`` answers the round the turn expired
    waiting for (a relay naming no round, or a tombstone naming none, does)."""
    expected = tombstone.get("round")
    return round_no is None or not isinstance(expected, int) or expected == round_no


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
