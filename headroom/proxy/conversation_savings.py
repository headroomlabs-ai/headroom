"""Novel-vs-repeat attribution for per-request compression savings.

Providers disagree about what a request's ``tokens_saved`` means, and the
disagreement only shows up once something sums it.

Anthropic's cached prefix is frozen -- the router leaves it alone so the
provider's prefix cache keeps hitting -- but it is frozen in its COMPRESSED
form: every turn replays the bytes forwarded last turn, while ``tok_before``
counts the client's original bytes. A turn's ``tokens_saved`` therefore
includes every earlier turn's removal again, and a noop turn of a long session
repeats the last figure (#5069). The handler names each request's turn and the
turn whose history it extends (``PrefixCacheTracker.savings_identity``), and the
ledger books the growth over that parent turn, and a first turn's whole total.
The total does not subtract the proactive expansion text a request sends, so a
booking can exceed its ``tokens_saved``. A turn can be measured from a total
that holds none of a matured Read's removal, or only part of it: a resend or
sibling of the turn that matured it, or a turn whose parent's added text offset
the removal. The ledger takes what the conversation has already booked for the
rest of that Read off the growth, after leaving room for the Reads the parent did
not list, and credits a Read only with what is booked. A credit lasts while a
remembered turn lists its Read.
A request on a shared tracker, or whose parent turn is unknown, keeps ordinary
per-request accounting.

OpenAI's ``/v1/responses`` carries the whole transcript in every request and
the router recompresses all of it, so a turn's ``tokens_saved`` is the running
total of everything removed from that conversation so far. Summing across
turns counts the same removed token once per remaining turn: roughly twenty
times on a twenty-turn conversation.

Measured 2026-09-08 across one machine's retained proxy logs: gpt/codex models
reported 8.10M tokens saved against 3.90M tokens of new input (2.1x, which no
share of new content can be), where Claude reported 4.18M against 43.3M. Two
requests from the same machine and the same minute::

    gpt-6-astra   tok_before=156260 tok_after=80240 tok_saved=76020 cache_read=66304
    claude-opus-5 tok_before=114024 tok_after=113566 tok_saved=458   cache_read=98503

Every cumulative consumer inherits the inflation: lifetime savings totals, the
per-model savings percent, the dollar figure (repeat removals priced at the
full uncached input rate when the alternative was a cache read at ~0.1x), and
any rate dividing savings by new input, which then has no 100% ceiling.

This module converts the cumulative series into the incremental one. Per
request descriptions keep the wire truth -- ``tok_before``/``tok_after``, the
request log and the transformations feed all still say what left this process
-- because those tokens really were removed from this request's payload. Only
the running totals switch to the novel figure, so a removed token is counted
once per conversation instead of once per turn.
"""

from __future__ import annotations

import hashlib
import threading
from collections import Counter, OrderedDict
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

    Chat-completions bodies (no ``input``) return ``None``: their handlers
    freeze the cached prefix, so their ``tokens_saved`` is novel-only already.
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
# Turn totals kept for paths that name a parent turn, apart from the running
# series above so they cannot push those out. A forgotten parent falls back to
# per-request accounting. A matured Read's credit goes with the last remembered
# turn listing it, so this bounds the credits too; a later turn that lists the
# Read again, measured from a parent without it, books it once more.
DEFAULT_MAX_TURNS = 4096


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
        # (conversation, matured Read) -> tokens of its removal booked so far,
        # and how many of the turns above list it
        self._credits: dict[tuple[str, str], int] = {}
        self._listings: Counter[tuple[str, str]] = Counter()
        self._lock = threading.Lock()

    def novel(
        self,
        conversation_key: str | None,
        cumulative: int | None,
        turn: tuple[int, int | None] | None = None,
        matured: tuple[tuple[str, int], ...] = (),
        tokens_saved: int = 0,
    ) -> int | None:
        """Tokens this request removed for the first time in its conversation.

        ``cumulative`` is the conversation's running removed-token total as of
        this request. Returns ``None`` when the caller cannot supply both a
        conversation key and a total, which means "this path does not
        distinguish" -- the funnel then falls back to ``tokens_saved``, the
        ordinary per-request figure.

        Without ``turn`` the conversation is one running series. With
        ``turn=(this_turn, parent_turn)`` the total is remembered for this turn
        and measured from the parent's. A turn with no parent
        (``parent_turn=None``: a first turn, or a resend of one) is measured
        from zero. ``None`` is also returned when the parent's total was never
        recorded (unknown parent, in flight, failed, forgotten), because
        continuity is then not established.

        ``matured`` lists ``(read_id, tokens)`` for the matured Reads in this
        turn's total. Growth over the parent is taken to be the part of a
        Read's removal the parent's total does not hold, before anything else:
        what is already booked for that part comes off, and what this call
        books is credited to the Read, up to its ``tokens``. Reads the parent
        did not list go first, and their removal no turn has booked is not
        taken for an older Read's part coming back. ``tokens_saved`` is what
        the request books when the answer is ``None``. The total is remembered
        whole either way.
        """
        if not conversation_key or cumulative is None:
            return None

        total = max(0, int(cumulative))
        if turn is not None:
            current, parent = turn
            with self._lock:
                base: tuple[int, dict[str, int]] | None = (0, {})
                if parent is not None:
                    base = self._turns.get((conversation_key, parent))
                    if base is not None:
                        self._turns.move_to_end((conversation_key, parent))
                base_total, base_holds = base if base is not None else (0, {})
                reads = sorted(matured, key=lambda read: read[0] in base_holds)
                growth = max(0, total - base_total)
                # Removal nobody has booked, in Reads the parent did not list. It
                # explains growth before an older Read's booked part coming back.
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
                novel = None if base is None else growth
                # A net booking can fall short of the removals in it (text added
                # to the same request offsets them), so a Read is credited, and
                # this turn's total holds, only what is accounted for here.
                unallocated = max(0, tokens_saved) if novel is None else novel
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
                replaced = self._turns.get((conversation_key, current))
                self._turns[(conversation_key, current)] = (total, holds)
                if replaced is not None:
                    self._release(conversation_key, replaced[1])
                while len(self._turns) > self._max_turns:
                    (evicted, _), (_, evicted_holds) = self._turns.popitem(last=False)
                    self._release(evicted, evicted_holds)
            return novel

        with self._lock:
            previous = self._seen.get(conversation_key, 0)
            self._seen[conversation_key] = total
            self._seen.move_to_end(conversation_key)
            while len(self._seen) > self._max:
                self._seen.popitem(last=False)

        # A total that went DOWN means the transcript shrank under it: a
        # compaction, or a client that dropped history. Nothing was removed
        # for the first time, and the next turn counts from the lower base
        # rather than waiting for the old high-water mark to be re-reached.
        return max(0, total - previous)

    def _release(self, conversation_key: str, holds: dict[str, int]) -> None:
        """Drop a forgotten turn's listings, and any credit left unlisted."""
        for read_id in holds:
            key = (conversation_key, read_id)
            self._listings[key] -= 1
            if not self._listings[key]:
                del self._listings[key]
                self._credits.pop(key, None)


_default = ConversationSavings()


def get_conversation_savings() -> ConversationSavings:
    """Process-wide ledger. One conversation spans many requests."""
    return _default


def reset_conversation_savings() -> None:
    """Forget every conversation. Test helper only."""
    global _default
    _default = ConversationSavings()
