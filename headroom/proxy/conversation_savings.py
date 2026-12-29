"""Novel-vs-repeat attribution for per-request compression savings.

Providers disagree about what a request's ``tokens_saved`` means, and the
disagreement only shows up once something sums it.

A path whose request carries only the turn's new content reports a
``tokens_saved`` that is new to the conversation. Summing across turns counts
each removed token once.

OpenAI's ``/v1/responses`` and Anthropic's ``/v1/messages`` carry the whole raw
transcript in every request. The router recompresses it (Responses) or replays
the compressed form of its frozen prefix (Messages), so a turn's
``tokens_saved`` is the running total of everything removed from that
conversation so far. Summing across turns counts the same removed token once
per remaining turn: roughly twenty times on a twenty-turn conversation.

So do OpenAI chat completions and Gemini. Those handlers and the Anthropic one
key their total on the conversation's prefix-tracker lineage
(``PrefixCacheTracker.savings_key``), because a Claude Code session and its
subagents share one session id.

Every one of those requests really is that much smaller, so the token totals
keep the per-request figure. What changes is the price: the funnel splits each
request's removal into the part new to the conversation, priced as fresh
input, and the part an earlier turn already removed
(``replayed_tokens_saved``), priced as cached prefix against the request's own
cache mix (a read while warm, a re-write when cold). Rates against new input
count the novel part only.

On Anthropic, growth over the previous request is not enough to draw that line:
a retry or an edited message continues an earlier turn, not the last one, and a
matured Read can reach a request whose parent never held it. Where the handler
can name the turn a request extends (``PrefixCacheTracker.savings_turn``),
``ConversationSavings.novel_from_parent`` measures the novel part from that
parent and credits each matured Read once. It only moves tokens between the
novel and replayed parts; a request's token total is the same either way. A
request on a shared tracker, or whose parent turn is unknown, keeps the split
described above.
"""

from __future__ import annotations

import hashlib
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any

from headroom.proxy.output_savings_policy import _unwrap_response_create_body

__all__ = [
    "ConversationSavings",
    "get_conversation_savings",
    "reset_conversation_savings",
    "savings_conversation_key",
    "turn_conversation_key",
]

_ID_KEYS = ("id", "conversation_id", "session_id", "thread_id")


def _explicit_id(value: Any) -> str:
    if isinstance(value, str):
        return value if value and value.lower() != "auto" else ""
    if isinstance(value, dict):
        for key in _ID_KEYS:
            nested = value.get(key)
            if isinstance(nested, str) and nested:
                return nested
    return ""


def savings_conversation_key(body: Any, *, session_id: str | None = None) -> str | None:
    """Identity under which a Responses request's ``tokens_saved`` is a running total.

    Returns ``None`` unless BOTH premises of the cumulative accounting hold, in
    which case the funnel keeps ordinary per-request accounting:

    1. The request names one conversation. Only an explicit id counts: a
       top-level ``conversation_id``/``session_id``/``thread_id``, one of
       those inside ``metadata``/``client_metadata``, or a transport-scoped
       ``session_id`` the caller vouches for (a WebSocket, a session header).
       A ``thread_id`` wins over a ``session_id`` beside it: Codex sends both,
       and its ``session_id`` is the root thread's on every request of the
       session, so a guardian or subagent request would otherwise reset the
       root's running total and make its next turn re-book its history.
       Two things are deliberately NOT accepted. The holdout key's fallbacks
       (the instructions prefix, the literal ``responses``): two independent
       conversations with the same instructions would share a running total
       and suppress each other's savings. And ``prompt_cache_key``: it groups
       prompt-cache routing, and OpenAI documents one key shared across a
       user's sessions and forks, or across independent single-turn judging
       requests, so it aliases conversations the same way. An adapter that
       establishes a client sets it uniquely per conversation may pass it as
       ``session_id``; nothing here does.
    2. The request carries the whole transcript. With ``previous_response_id``
       or a server-side ``conversation`` the provider holds prior context and
       the payload is this turn's increment, so ``tokens_saved`` is already
       per-request and must not be differenced.

    Chat-completions bodies (no ``input``) return ``None``: that handler keys
    its running total on the prefix-tracker lineage instead.
    """
    if not isinstance(body, dict):
        return None
    body = _unwrap_response_create_body(body)
    if "input" not in body:
        return None
    if body.get("previous_response_id") or body.get("conversation"):
        return None
    return turn_conversation_key(body, session_id=session_id)


def turn_conversation_key(body: Any, *, session_id: str | None = None) -> str | None:
    """The conversation a Responses request names, or ``None`` when it names none.

    Premise 1 of :func:`savings_conversation_key` only, with the same ids and
    the same digest: an incremental body (``previous_response_id``) still
    belongs to its conversation, so this is the key turn hooks see as
    ``TurnContext.conversation`` on every turn. So does a body that names a
    server-side ``conversation`` (an id, or an object with one), which
    :func:`savings_conversation_key` excludes before calling this.
    """
    if not isinstance(body, dict):
        return None
    body = _unwrap_response_create_body(body)
    identity = ""
    for key in ("conversation_id", "thread_id", "session_id", "conversation"):
        value = _explicit_id(body.get(key))
        if value:
            identity = f"{key}:{value}"
            break
    if not identity:
        for container_key in ("client_metadata", "metadata"):
            container = body.get(container_key)
            if not isinstance(container, dict):
                continue
            for key in (
                "conversation_id",
                "conversation_key",
                "thread_id",
                "session_id",
                "codex_session_id",
            ):
                value = _explicit_id(container.get(key))
                if value:
                    identity = f"{container_key}.{key}:{value}"
                    break
            if identity:
                break
    if not identity and session_id:
        identity = f"session:{session_id}"
    if not identity:
        return None
    return hashlib.sha256(("savings\x00" + identity).encode("utf-8", "ignore")).hexdigest()


# Conversations tracked before the oldest is forgotten. A forgotten
# conversation that is still live restarts from zero and re-counts its
# transcript once, so the cap trades a bounded, one-off overcount for bounded
# memory. 512 is far above the number of conversations one client keeps warm.
DEFAULT_MAX_CONVERSATIONS = 512
# Turn totals kept for requests that name a parent turn, apart from the running
# series above so they cannot push those out. A forgotten parent leaves the
# series' split in place. A matured Read's credit goes with the last remembered
# turn listing it, so this bounds the credits too; a later turn that lists the
# Read again, measured from a parent without it, counts it as novel once more.
DEFAULT_MAX_TURNS = 4096


@dataclass(frozen=True)
class TurnLineage:
    """Where one request sits in its conversation, for ``novel_from_parent``.

    ``total`` is the removal the lineage's replayed prefix holds as of this
    request: the request's net saving after every charge it books, the
    verbosity steering block included, plus what proactive expansion text
    (sent once, never kept) offsets on the wire. ``matured`` lists
    ``(read_id, tokens)`` for the matured Reads in it.
    """

    turn: int
    parent_turn: int | None
    total: int
    matured: tuple[tuple[str, int], ...] = ()


class ConversationSavings:
    """Cumulative-per-turn savings to novel-this-turn savings, bounded."""

    def __init__(
        self,
        max_conversations: int = DEFAULT_MAX_CONVERSATIONS,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> None:
        self._max = max(1, int(max_conversations))
        self._seen: OrderedDict[str, int] = OrderedDict()
        self._max_turns = max(1, int(max_turns))
        # (conversation, turn) -> (total, {matured Read: tokens of its removal
        # that total holds})
        self._turns: OrderedDict[tuple[str, int], tuple[int, dict[str, int]]] = OrderedDict()
        # (conversation, matured Read) -> tokens of its removal counted novel so
        # far, and how many of the turns above list it
        self._credits: dict[tuple[str, str], int] = {}
        self._listings: Counter[tuple[str, str]] = Counter()
        self._lock = threading.Lock()

    def novel(
        self,
        conversation_key: str | None,
        cumulative: int | None,
        baseline: int | None = None,
        floor: int = 0,
    ) -> int | None:
        """Tokens this request removed for the first time in its conversation.

        ``cumulative`` is the conversation's running removed-token total as of
        this request. Returns ``None`` when the caller cannot supply both a
        conversation key and a total, which means "this path does not
        distinguish" -- the funnel then falls back to ``tokens_saved``, which
        is already novel-only on providers that freeze their cached prefix.

        ``baseline`` is the total the conversation is left at, when that is not
        ``cumulative``: a response that ends out of send order counts its own
        removals against the old baseline but must not move it away from a
        newer transcript's total.

        ``floor`` is the credit the request was sent against
        (:meth:`credit` when it went out), for a response that ends after a
        newer, shorter one lowered the baseline: its removals are counted
        against that credit, not the lowered baseline. It is the request's
        own, so it never reaches a request sent later.
        """
        if not conversation_key or cumulative is None:
            return None

        total = max(0, int(cumulative))
        with self._lock:
            previous = max(self._seen.get(conversation_key, 0), int(floor))
            left = total if baseline is None else max(0, int(baseline))
            self._seen[conversation_key] = left
            self._seen.move_to_end(conversation_key)
            while len(self._seen) > self._max:
                self._seen.popitem(last=False)

        # A total that went DOWN means the transcript shrank under it: a
        # compaction, or a client that dropped history. Nothing was removed
        # for the first time, and the next turn counts from the lower base
        # rather than waiting for the old high-water mark to be re-reached.
        return max(0, total - previous)

    def novel_from_parent(
        self,
        conversation_key: str,
        lineage: TurnLineage,
        *,
        limit: int,
        otherwise: int,
    ) -> int | None:
        """The part of this request's removal that is new since its parent turn.

        The total is remembered for this turn and measured from the parent's. A
        turn with no parent (a first turn, or a resend of one) is measured from
        zero. ``None`` means the parent's total was never recorded (unknown
        parent, in flight, failed, forgotten), so continuity is not
        established and the caller keeps ``otherwise`` as the novel figure.
        The answer never exceeds ``limit``, the request's token total.

        Growth over the parent is taken to be the part of a matured Read's
        removal the parent's total does not hold, before anything else: what is
        already counted novel for that part comes off, and what this call
        counts is credited to the Read, up to its tokens. Reads the parent did
        not list go first, and their removal no turn has counted is not taken
        for an older Read's part coming back.
        """
        total = max(0, int(lineage.total))
        parent = lineage.parent_turn
        with self._lock:
            base: tuple[int, dict[str, int]] | None = (0, {})
            if parent is not None:
                base = self._turns.get((conversation_key, parent))
                if base is not None:
                    self._turns.move_to_end((conversation_key, parent))
            base_total, base_holds = base if base is not None else (0, {})
            reads = sorted(lineage.matured, key=lambda read: read[0] in base_holds)
            growth = max(0, total - base_total)
            # Removal nobody has counted, in Reads the parent did not list. It
            # explains growth before an older Read's counted part coming back.
            unbooked_new = sum(
                max(0, n - self._credits.get((conversation_key, read_id), 0))
                for read_id, n in reads
                if read_id not in base_holds
            )
            covered: dict[str, int] = {}
            for read_id, n in reads:
                booked = self._credits.get((conversation_key, read_id), 0)
                owed = min(n, booked) - base_holds.get(read_id, 0)
                reserved = unbooked_new if read_id in base_holds else 0
                covered[read_id] = max(0, min(owed, growth - reserved))
                growth -= covered[read_id]
            novel = None if base is None else min(growth, max(0, limit))
            # A net figure can fall short of the removals in it (text added to
            # the same request offsets them), so a Read is credited, and this
            # turn's total holds, only what is accounted for here.
            unallocated = max(0, otherwise) if novel is None else novel
            room = total
            holds: dict[str, int] = {}
            for read_id, n in reads:
                booked = self._credits.get((conversation_key, read_id), 0)
                share = max(0, min(n - booked, unallocated))
                self._credits[(conversation_key, read_id)] = booked + share
                unallocated -= share
                held = base_holds.get(read_id, 0) + covered[read_id] + share
                holds[read_id] = min(n, held, room)
                room -= holds[read_id]
            self._listings.update((conversation_key, read_id) for read_id in holds)
            replaced = self._turns.get((conversation_key, lineage.turn))
            self._turns[(conversation_key, lineage.turn)] = (total, holds)
            if replaced is not None:
                self._release(conversation_key, replaced[1])
            while len(self._turns) > self._max_turns:
                (evicted, _), (_, evicted_holds) = self._turns.popitem(last=False)
                self._release(evicted, evicted_holds)
        return novel

    def _release(self, conversation_key: str, holds: dict[str, int]) -> None:
        """Drop a forgotten turn's listings, and any credit left unlisted."""
        for read_id in holds:
            key = (conversation_key, read_id)
            self._listings[key] -= 1
            if not self._listings[key]:
                del self._listings[key]
                self._credits.pop(key, None)

    def credit(self, conversation_key: str | None) -> int:
        """The conversation's baseline now: what a request sent now is compared with."""
        with self._lock:
            return self._seen.get(conversation_key, 0) if conversation_key else 0


_default = ConversationSavings()


def get_conversation_savings() -> ConversationSavings:
    """Process-wide ledger. One conversation spans many requests."""
    return _default


def reset_conversation_savings() -> None:
    """Forget every conversation. Test helper only."""
    global _default
    _default = ConversationSavings()
