"""Per-turn telemetry for the anonymous beacon.

A turn is one model API call through the proxy. The session summary in
:mod:`headroom.telemetry.session` reports how much a session moved and saved;
this module adds what each call looked like, so compression can be judged
against what a turn actually costs:

* what fills the context (system prompt, tool definitions, prose, tool calls,
  tool results, thinking);
* how many tool calls the agent makes per turn, and of what kind;
* what happened to each new tool result (forwarded as it arrived, reformatted,
  or folded behind a retrieval marker), in tokens;
* how often a fold is retrieved, how many turns later, and whether the
  retrieval rode along with other tool calls;
* how long the conversation was idle before the turn, and whether the prompt
  cache survived.

# Shape

Two things are reported, both inside one ``turns`` section of the session
event:

* **Aggregates**, always: sums and fixed-bucket histograms over every turn of
  the session. Their size is bounded by the closed lists below, not by what a
  session happened to do.
* **Rows**, capped: a uniform reservoir sample of turns, plus a second small
  sample of turns that carried a retrieval. A row is what makes a joint
  question answerable (retrieval lag by fold class by context size) without a
  table for every combination.

A row is a string of dot-separated integers and nothing else. Each integer is
a small count, ``bit_length`` of a token or millisecond figure (so sizes are
known to a factor of two), or an index into one of the closed lists below. A
row has no identifier, no timestamp and no position in the session: the sample
is sent sorted, and what it says about time is one bucketed gap.

# What never leaves the process

The proxy hands this module a :class:`TurnObservation`: counts, token
estimates and closed slugs. The only content-derived values in it are
retrieval-marker hashes, which are digests of tool output. They are used here
as dictionary keys, to match a retrieval to the turn that emitted its marker,
and are never written to the payload. Tool names are reduced to
:data:`TOOL_CATEGORIES` before they reach this module.

# Conversations

Lag in turns and idle time are properties of one conversation, while a beacon
session is every conversation an install ran in one burst. State is therefore
kept per conversation key, in a bounded least-recently-used table. The key is
whatever the proxy uses to tell conversations apart; it is only ever a
dictionary key here.
"""

from __future__ import annotations

import random
import threading
from array import array
from bisect import bisect_right, insort
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from headroom.utils import remember_bounded

# The key under which the proxy hangs a turn's capture on the request's tags,
# the one dict that reaches the outcome funnel from every handler. The capture
# has one method the beacon calls: ``observation(transforms_applied)``.
TURN_TAG = "_headroom_turn"

# Row layout version. Bump it when ROW_FIELDS changes meaning, not when a field
# is appended: a reader keys on the `fields` string shipped with the rows.
LAYOUT = 1

# ------------------------------------------------------------ vocabularies --
#
# Closed, and APPEND-ONLY: rows carry the index, so reordering or removing an
# entry would silently change what stored rows mean.

MODEL_FAMILIES = ("other", "opus", "sonnet", "haiku", "fable", "mythos", "gpt", "gemini")
# Every harness name the beacon may carry: the session's `client_usage` and
# `client_versions` rows by name, a turn row here by position. A new harness
# goes at the end.
KNOWN_HARNESSES = (
    "aider",
    "anthropic_cli",
    "antigravity",
    "claude",
    "claude_code",
    "claude_vscode",
    "codex",
    "copilot",
    "cursor",
    "droid",
    "grok_build",
    "omp",
    "openclaw",
    "opencode",
    "strands",
    "zed",
)
# A row's `harness`: 0 a harness outside the list, 1 a turn none claimed.
HARNESSES = ("other", "unidentified", *KNOWN_HARNESSES)
STOP_REASONS = (
    "unknown",
    "end_turn",
    "tool_use",
    "max_tokens",
    "stop_sequence",
    "pause_turn",
    "refusal",
    "other",
)
# Mirrors `ToolCategory` in crates/headroom-core/src/turn_features.rs.
TOOL_CATEGORIES = (
    "other",
    "mcp",
    "retrieve",
    "read",
    "bash",
    "grep",
    "glob",
    "edit",
    "write",
    "web_fetch",
    "web_search",
    "task",
    "todo",
)
# What happened to one new tool result on its way through the proxy.
#   passthrough        forwarded as it arrived
#   lossless           reformatted, recoverable from the forwarded text
#   terminal_cleanup   control codes removed, not recoverable
#   lossy_retrievable  cut, with a marker to retrieve the original
#   ccr_backed         reformatted with the remainder held for retrieval
#   lossy              cut, no marker
#   rewritten          changed, and the labels do not say which of the above
FOLD_CLASSES = (
    "unknown",
    "passthrough",
    "lossless",
    "terminal_cleanup",
    "lossy_retrievable",
    "ccr_backed",
    "lossy",
    "rewritten",
)
CACHE_MISS_REASONS = ("none", "ttl_expiry", "prefix_change", "unknown")
# How long a request asked the provider to keep its prompt cache: the longest
# lifetime on any `cache_control` breakpoint, or `implicit` where the provider
# caches without being asked.
TTL_CLASSES = ("none", "5m", "1h", "other", "implicit")
# Why a turn could not have found a warm cache, most decisive first.
COLD_EVENTS = (
    "none",
    "first_turn",
    "model_switch",
    "tools_changed",
    "system_changed",
    "history_rewritten",
    "endpoint_changed",
)
# The kind of provider endpoint a request was forwarded to.
ENDPOINTS = ("other", "anthropic", "bedrock", "vertex", "openai", "azure")
# Turn kinds, as `_turn_kind` in session.py assigns them and in its priority
# order: response cache, upstream 5xx, upstream 4xx, passthrough, compressed
# to no effect, compressed, none of these.
TURN_KINDS = "cfepzso"
# The kinds of a request the provider refused or failed. A tuple, not a
# slice of the string: an unknown kind is "", which is `in` any string.
_FAILED_KINDS = tuple(TURN_KINDS[1:3])
_RETRIEVE = TOOL_CATEGORIES.index("retrieve")
# `tool` row value for a turn whose calls span more than one category. Fixed,
# and out of the list's reach: the list can grow without changing its meaning.
_MIXED_TOOLS = 99

# Provider spellings of the same stop reasons.
_STOP_ALIASES = {
    "stop": "end_turn",
    "completed": "end_turn",
    "length": "max_tokens",
    "incomplete": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}

CONTEXT_FIELDS = (
    "system",
    "tool_defs",
    "text",
    "tool_use",
    "tool_result",
    "thinking",
    "opaque",
    "media_blocks",
)

# One row, in order. `b:` fields are bit_length buckets, `e:` fields index a
# list above, the rest are counts clipped to the stated ceiling.
ROW_FIELDS = (
    "family",  # e: MODEL_FAMILIES
    "harness",  # e: HARNESSES
    "stop",  # e: STOP_REASONS
    "kind",  # e: TURN_KINDS
    "gap",  # 0 no earlier turn known, else 1 + index into TURN_GAP_EDGES_S
    "miss",  # e: CACHE_MISS_REASONS
    "uncached",  # b: provider-reported uncached input tokens
    "cache_read",  # b
    "cache_write",  # b
    "output",  # b
    "system",  # b: estimated tokens, as are the next six
    "tool_defs",  # b
    "text",  # b
    "tool_use",  # b
    "tool_result",  # b
    "thinking",  # b
    "opaque",  # b
    "msgs",  # b: messages in the request
    "tool_calls",  # tool calls in the assistant turn this request answers, max 31
    "tool",  # e: TOOL_CATEGORIES when every call shares one, else 99
    "new_results",  # tool results that arrived with this request, max 31
    "results_in",  # b: their estimated tokens as the client sent them
    "results_out",  # b: and as forwarded
    "lossy_folds",  # new results cut (lossy_retrievable, ccr_backed, lossy), max 31
    "markers",  # retrieval markers emitted on this turn, max 31
    "retrievals",  # retrievals seen on this turn, max 15
    "others",  # tool calls riding with the first retrieval, max 31
    "lag",  # turns between the first retrieval and its marker, max 62
    "fold",  # e: FOLD_CLASSES of the fold the first retrieval reversed
    "overhead",  # b: compression milliseconds
    "ttfb",  # b: milliseconds to the first upstream byte, 0 when unmeasured
    "total",  # b: total request milliseconds
    "flags",  # 1 forwarded body compared, 2 retrieval served by the proxy, 4 lag known
    "ttl",  # e: TTL_CLASSES
    "gap_ratio",  # 0 unknown, else 1 + index into GAP_RATIO_EDGES of gap / cache lifetime
    "shared_gap",  # 0 none, else 1 + index into TURN_GAP_EDGES_S, see `shared_gap`
    "read_ratio",  # 0 nothing expected, 1 none read, else 2 + index into READ_RATIO_EDGES
    "cold_event",  # e: COLD_EVENTS
    "endpoint",  # e: ENDPOINTS
    "prefix_size",  # b: tokens the proxy expected the provider to have cached
)
FLAG_COMPARED = 1
FLAG_SERVER_RETRIEVAL = 2
FLAG_LAG_KNOWN = 4

# Gap since the previous turn, in seconds, for the cache-survival curve. The
# provider's real prompt-cache TTL is an empirical question (nobody documents
# it accurately and it drifts), and (gap -> hit rate) across a fleet is the
# measurement. Edges bracket the two published Anthropic TTLs (5m, 1h). The
# session reports it over all its turns, this module per conversation.
GAP_EDGES_S: tuple[float, ...] = (30.0, 60.0, 120.0, 300.0, 600.0, 1_800.0)
# The same for turns, with edges either side of the one-hour lifetime, where
# the session-level histogram has a single open bucket.
TURN_GAP_EDGES_S: tuple[float, ...] = (*GAP_EDGES_S, 3_300.0, 3_900.0, 7_200.0)
# Idle gap over the cache lifetime the request asked for. Under 1 the cache
# should still be warm; the edges are tight around 1, where it is decided.
GAP_RATIO_EDGES: tuple[float, ...] = (0.5, 0.9, 1.0, 1.1, 2.0)
# Cached tokens read over the tokens the proxy expected to be cached. Tells a
# partial hit (the system prompt warm, the history cold) from a full miss.
READ_RATIO_EDGES: tuple[float, ...] = (0.5, 0.95)
_TTL_SECONDS = {"5m": 300, "1h": 3_600}
_COUNT_EDGES: tuple[float, ...] = (1, 2, 3, 4, 6, 8, 16)
_HIST_EDGES: dict[str, tuple[float, ...]] = {
    # Tool calls in the assistant turn a request answers. Bucket 0 is the turns
    # that answer none: a new prompt, or a client that does not re-send the turn.
    "tool_calls": _COUNT_EDGES,
    # Tool results that arrived with the request.
    "new_results": _COUNT_EDGES,
    # `cache_control` breakpoints in the forwarded request.
    "breakpoints": (1, 2, 3, 4),
    # Tokens the proxy expected to be cached, over the turns it expected any.
    "prefix_size": (1_024, 4_096, 16_384, 65_536, 262_144),
}
# Turns between a marker and its retrieval. Bucket 0 is a retrieval asked for
# by the response to the very request that carried the marker.
LAG_EDGES: tuple[float, ...] = (1, 2, 3, 5, 9, 17, 33)

# Rows kept per session. Every heartbeat re-sends them, so this is paid for on
# each report; at ~75 bytes a row the two samples cost about 4KB before gzip.
MAX_ROWS = 32
MAX_RETRIEVAL_ROWS = 16

MAX_CONVERSATIONS = 256
MAX_MARKERS = 512
MAX_COUNTED_RETRIEVALS = 64
MAX_SEGMENTS = 512
# Cache refreshes remembered per conversation and per segment. More than one,
# because a request that others overtook is timed from the one before it.
MAX_REFRESHES = 32
# Histories remembered per conversation key.
MAX_BRANCHES = 8

_BITS_CAP = 40
_LAG_CAP = 62
_OTHERS_CAP = 31


# A strategy that follows the naming convention starts with its class, which
# is how a strategy this version has never heard of is still classed right.
# No strategy is named `ccr_backed` or `terminal_cleanup` yet; the classes are
# here so the ones being written are counted from their first release.
_CLASS_PREFIXES = ("ccr_backed", "terminal_cleanup", "lossless")


def retrievable_class(strategy: Any) -> str:
    """Class of a fold that left a retrieval marker, from its stored strategy.

    The store keeps the strategy an entry was written under: ``ccr_backed:table``,
    ``lossless:table``, or a compressor's own name such as ``log``. A reformat
    whose remainder is held for retrieval is ``ccr_backed``; anything else that
    left a marker is a cut, which is what a compressor does unless its name
    says otherwise. ``unknown`` when the store has no strategy for it.
    """
    head = str(strategy or "").strip().lower().split(":", 1)[0]
    if not head:
        return "unknown"
    return "ccr_backed" if head.startswith(("ccr_backed", "lossless")) else "lossy_retrievable"


def rewritten_class(transforms: Any) -> str:
    """Class of a tool result that changed without gaining a marker.

    The proxy knows that such a result changed, not which fold changed it; the
    turn's transform labels may say. A label reads ``router:<where>:<strategy>``,
    the strategy a ``+``-joined chain when more than one ran, and a strategy
    that follows the convention starts with its class (``lossless_json``,
    ``terminal_cleanup``). The class is reported only when the labels leave no
    doubt: every fold among them names the same class. One fold whose label
    names none (a compressor by its own name) could equally be the one that
    changed this result, so the answer is then ``rewritten``. Labels for
    content the router left alone (``router:protected:...``,
    ``router:excluded:...``) and labels of other pipeline stages say nothing
    either way.
    """
    classes: set[str] = set()
    for label in transforms or ():
        parts = str(label).lower().split(":")
        named: set[str] = set()
        for chain in parts:
            segments = chain.split("+")
            found = [
                prefix
                for segment in segments
                for prefix in _CLASS_PREFIXES
                if segment.startswith(prefix)
            ]
            # A lossless fold followed by a compressor is a cut.
            named.update(["lossy"] if found and len(found) < len(segments) else found)
        if named:
            classes |= named
        elif parts[0] == "router" and parts[1:2] not in (["protected"], ["excluded"]):
            return "rewritten"
    return classes.pop() if len(classes) == 1 else "rewritten"


@dataclass
class TurnObservation:
    """What the proxy saw of one turn's request.

    Counts, token estimates and slugs from the closed lists above. The marker
    hashes are digests of tool output: match on them, never export them.
    """

    family: str = "other"
    messages: int = 0
    # Estimated tokens by CONTEXT_FIELDS.
    context: tuple[int, ...] = (0,) * len(CONTEXT_FIELDS)
    # Position of the assistant turn this request answers, if it was re-sent.
    assistant_index: int | None = None
    tool_calls: int = 0
    # Calls by TOOL_CATEGORIES.
    tool_categories: tuple[int, ...] = (0,) * len(TOOL_CATEGORIES)
    new_results: int = 0
    # (tokens_in, tokens_out, fold class, hashes of markers emitted) per new
    # tool result, for at most the first 256 of them, or None when the
    # forwarded body could not be compared.
    folds: list[tuple[int, int, str, list[str]]] | None = None
    # (marker hash, fold class if the proxy could name it) per retrieval the
    # client ran for the assistant turn this request answers.
    retrievals: list[tuple[str, str]] = field(default_factory=list)
    # (marker hash, fold class if known, client tool calls the model made
    # alongside) per retrieval the proxy served while answering this request.
    server_retrievals: list[tuple[str, str, int]] = field(default_factory=list)
    cache_miss: str = "none"
    # `cache_control` breakpoints in the forwarded request, and TTL_CLASSES.
    breakpoints: int = 0
    ttl: str = "none"
    # ENDPOINTS.
    endpoint: str = "other"
    # Tokens the proxy expected the provider to have cached, and the cache
    # lifetime in seconds it assumed; None and 0 when it had no expectation.
    expected_cached: int | None = None
    cache_ttl_s: int = 0
    # A running digest of the forwarded history after each of its messages,
    # cache breakpoints left out; empty when the request carried no history.
    # Compared with the turn before to tell a rewritten history from one that
    # only grew. Never exported.
    history: Sequence[int] = ()
    # The model, and digests of the system prompt and of the tool definitions
    # (0 for none). They tell one turn's segment from another's: match on
    # them, never export them. `tenant` is the proxy's own name for whose
    # credentials the request ran under, when it has one: a provider's cache
    # is not shared between organisations.
    model: str = ""
    tenant: str = ""
    system_digest: int = 0
    tools_digest: int = 0
    # False when the proxy did not talk to the provider (`/v1/compress`): it
    # cannot tell when the prompt cache was used, nor whether it hit.
    cache_seen: bool = True


@dataclass(frozen=True)
class _Refresh:
    """One time the provider processed a request, and so refreshed its cache:
    the request's arrival plus its time to first byte, or its completion when
    no first byte was timed."""

    at: float
    # What the request was sent with, to tell what the next one changed.
    # `described` is False for a skipped turn, of which nothing is known.
    described: bool = False
    model: str = ""
    endpoint: str = ""
    system_digest: int = 0
    tools_digest: int = 0


@dataclass
class _Conversation:
    turn: int = 0
    # Oldest first, the newest MAX_REFRESHES of them.
    refreshes: list[_Refresh] = field(default_factory=list)
    # marker hash -> (turn that emitted it, FOLD_CLASSES index), oldest first
    markers: dict[str, tuple[int, int]] = field(default_factory=dict)
    # (assistant position, marker hash) of retrievals already counted, so a
    # request the client sends twice does not count its retrieval twice.
    counted: dict[tuple[int, str], None] = field(default_factory=dict)
    # (cache refresh time, history digests) of each recent turn, oldest
    # refresh first. More than one, because conversations that open with the
    # same prompt (parallel subagents) share a key and each has its own
    # history. Whole and timed, so a turn that completes late can tell whether
    # a turn refreshed after it already extended its history.
    tails: list[tuple[float, array[int]]] = field(default_factory=list)


# Conversation key -> state, least recently used first.
_conversations: dict[str, _Conversation] = {}
# (endpoint, tenant, model, system digest, tools digest) -> when requests
# last carried that segment, in any conversation: the newest MAX_REFRESHES
# times, oldest first. Least recently used segment first. In memory only.
_segments: dict[tuple[str, str, str, int, int], list[float]] = {}
_conversations_lock = threading.Lock()


def reset_conversations() -> None:
    """Forget every conversation and segment. For tests."""
    with _conversations_lock:
        _conversations.clear()
        _segments.clear()


def _remember_refresh(state: _Conversation, refresh: _Refresh) -> None:
    """Outcomes arrive in completion order, not refresh order: sort them in."""
    insort(state.refreshes, refresh, key=lambda kept: kept.at)
    del state.refreshes[:-MAX_REFRESHES]


def _refresh_before(state: _Conversation, arrived: float) -> _Refresh | None:
    """The newest refresh a request that arrived then could have used."""
    count = bisect_right(state.refreshes, arrived, key=lambda kept: kept.at)
    return state.refreshes[count - 1] if count else None


def _touch_segment(observation: TurnObservation, arrived: float, refreshed: float) -> float | None:
    """Seconds this turn's segment sat idle before it, or None when no
    refresh of it before this turn arrived is known.

    `arrived` is when the request reached the proxy and `refreshed` when the
    provider had processed it, which is what the next request is timed from.

    The segment is the system prompt and tools under one model, whichever
    conversation sent them: a provider's cache is shared the same way, within
    one organisation on one endpoint.
    """
    if not (observation.system_digest or observation.tools_digest):
        return None
    key = (
        observation.endpoint,
        observation.tenant,
        observation.model,
        observation.system_digest,
        observation.tools_digest,
    )
    with _conversations_lock:
        times = _segments.get(key, [])
        count = bisect_right(times, arrived)
        gap = arrived - times[count - 1] if count else None
        # Outcomes arrive in completion order, not refresh order: sort it in.
        insort(times, refreshed)
        remember_bounded(_segments, key, times[-MAX_REFRESHES:], MAX_SEGMENTS)
    return gap


def _cold_event(
    state: _Conversation, observation: TurnObservation, arrived: float, previous: _Refresh | None
) -> str | None:
    """Why this turn could not have found the conversation's cache warm.

    `previous` is the refresh it is compared with. None when what came before
    it is not known, so nothing can be said to have changed or not to have.
    """
    if previous is None:
        # Nothing of this conversation had reached the provider's cache yet,
        # unless what had is no longer remembered.
        return "first_turn" if len(state.refreshes) < MAX_REFRESHES else None
    if not previous.described:
        return None
    if observation.endpoint != previous.endpoint:
        return "endpoint_changed"
    if observation.model != previous.model:
        return "model_switch"
    if observation.tools_digest != previous.tools_digest:
        return "tools_changed"
    if observation.system_digest != previous.system_digest:
        return "system_changed"
    rewritten = _history_rewritten(state, observation, arrived)
    if rewritten is None:
        return None
    return "history_rewritten" if rewritten else "none"


def _history_tail(observation: TurnObservation) -> array[int]:
    """The digests of the history the next turn must start with.

    A trailing assistant message is left out: it is a prefill, which the next
    request replaces with the reply it began.
    """
    count = len(observation.history)
    if observation.assistant_index is not None and observation.assistant_index == count - 1:
        count -= 1
    return array("Q", observation.history[:count])


def _starts_with(history: Sequence[int], tail: Sequence[int]) -> bool:
    count = len(tail)
    return len(history) >= count and history[count - 1] == tail[-1]


def _extends(observation: TurnObservation, tail: Sequence[int]) -> bool:
    return _starts_with(observation.history, tail)


def _supersedes(newer: tuple[float, Sequence[int]], older: tuple[float, Sequence[int]]) -> bool:
    """`newer` refreshed the cache no earlier than `older` and carried its history."""
    return newer[0] >= older[0] and _starts_with(newer[1], older[1])


def _history_rewritten(
    state: _Conversation, observation: TurnObservation, arrived: float
) -> bool | None:
    """The request starts with none of the histories recent turns carried.

    A request with no assistant turn opens a conversation rather than
    continuing one, so it rewrites nothing. None when it cannot be told: a
    history refreshed after this request arrived may have replaced the one it
    continues.
    """
    if not observation.history or not state.tails or observation.assistant_index is None:
        return False  # nothing to compare, so not known to have changed
    if any(at <= arrived and _extends(observation, tail) for at, tail in state.tails):
        return False
    return None if state.tails[-1][0] > arrived else True


def _remember_history(state: _Conversation, observation: TurnObservation, refreshed: float) -> None:
    """Replace the histories this turn extends with its own, or add a branch.

    Turns complete out of order, so only refresh times decide: a history is
    dropped when a turn refreshed no earlier carried it and more, whichever
    of the two completed first. A late completion may add an older branch
    but never removes one refreshed after it.
    """
    tail = _history_tail(observation)
    if not tail:
        return
    new = (refreshed, tail)
    if any(_supersedes(kept, new) for kept in state.tails):
        return
    state.tails = [kept for kept in state.tails if not _supersedes(new, kept)]
    state.tails.append(new)
    state.tails.sort(key=lambda kept: kept[0])
    del state.tails[:-MAX_BRANCHES]


def _conversation(key: str | None) -> _Conversation:
    """The state for `key`, most recently used last. No key, no memory."""
    if not key:
        return _Conversation()
    with _conversations_lock:
        state = _conversations.get(key) or _Conversation()
        remember_bounded(_conversations, key, state, MAX_CONVERSATIONS)
        return state


def _bits(value: Any) -> int:
    """`bit_length` bucket: 0 for nothing, k for [2**(k-1), 2**k)."""
    try:
        number = int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0
    return min(max(number, 0).bit_length(), _BITS_CAP)


def _index(vocabulary: tuple[str, ...] | str, value: Any) -> int:
    try:
        return vocabulary.index(value)
    except ValueError:
        return 0


def bucket(edges: tuple[float, ...], value: float) -> int:
    """Index of the first edge `value` falls under, else the open-ended tail."""
    for index, edge in enumerate(edges):
        if value < edge:
            return index
    return len(edges)


def _stop_slug(reason: Any) -> str:
    text = str(reason or "").strip().lower()
    if not text:
        return "unknown"
    text = _STOP_ALIASES.get(text, text)
    return text if text in STOP_REASONS else "other"


class _Reservoir:
    """A uniform sample of at most `size` rows, in no order (Algorithm R)."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.seen = 0
        self.rows: list[str] = []

    def offer(self, row: str) -> None:
        self.seen += 1
        if len(self.rows) < self.size:
            self.rows.append(row)
            return
        # Which turns land in the sample is not a secret: no need for more
        # than the default generator.
        slot = random.randrange(self.seen)
        if slot < self.size:
            self.rows[slot] = row


@dataclass
class TurnStats:
    """One beacon session's turn aggregates and row samples."""

    n: int = 0
    dropped: int = 0
    skipped: int = 0
    context: list[int] = field(default_factory=lambda: [0] * len(CONTEXT_FIELDS))
    hists: dict[str, list[int]] = field(
        default_factory=lambda: {
            name: [0] * (len(edges) + 1) for name, edges in _HIST_EDGES.items()
        }
    )
    tools: list[int] = field(default_factory=lambda: [0] * len(TOOL_CATEGORIES))
    # FOLD_CLASSES index -> [results, tokens_in, tokens_out]
    folds: dict[int, list[int]] = field(default_factory=dict)
    compared: int = 0
    markers_emitted: int = 0
    retrievals: int = 0
    client_retrievals: int = 0
    server_retrievals: int = 0
    # FOLD_CLASSES index -> [retrievals, rode along, lag unknown, *lag buckets]
    retrieved: dict[int, list[int]] = field(default_factory=dict)
    gap_hits: list[int] = field(default_factory=lambda: [0] * (len(TURN_GAP_EDGES_S) + 1))
    gap_misses: list[int] = field(default_factory=lambda: [0] * (len(TURN_GAP_EDGES_S) + 1))
    shared_hits: list[int] = field(default_factory=lambda: [0] * (len(TURN_GAP_EDGES_S) + 1))
    shared_misses: list[int] = field(default_factory=lambda: [0] * (len(TURN_GAP_EDGES_S) + 1))
    # By GAP_RATIO_EDGES bucket: [hits, misses, early evictions].
    gap_ratio: list[list[int]] = field(
        default_factory=lambda: [[0] * (len(GAP_RATIO_EDGES) + 1) for _ in range(3)]
    )
    # [none read, then by READ_RATIO_EDGES bucket]
    read_ratio: list[int] = field(default_factory=lambda: [0] * (len(READ_RATIO_EDGES) + 2))
    ttl: list[int] = field(default_factory=lambda: [0] * len(TTL_CLASSES))
    cold: list[int] = field(default_factory=lambda: [0] * len(COLD_EVENTS))
    endpoint: list[int] = field(default_factory=lambda: [0] * len(ENDPOINTS))
    miss: list[int] = field(default_factory=lambda: [0] * len(CACHE_MISS_REASONS))
    stop: list[int] = field(default_factory=lambda: [0] * len(STOP_REASONS))
    rows: _Reservoir = field(default_factory=lambda: _Reservoir(MAX_ROWS))
    retrieval_rows: _Reservoir = field(default_factory=lambda: _Reservoir(MAX_RETRIEVAL_ROWS))

    def payload(self) -> dict[str, Any]:
        """The `turns` section of the session event. Content-free.

        Lists of records wherever the keys would otherwise be data, for the
        reason spelled out on `by_strategy` in session.py: an object keyed by
        whatever a session happened to see changes column type between rows.
        """
        return {
            "layout": LAYOUT,
            # Turns described below. `session.turns` also counts turns no
            # request was captured for (MCP calls, unwired paths).
            "n": self.n,
            # Turns a request was captured for and nothing could be reported:
            # the body was not read in time, or could not be read.
            "dropped": self.dropped,
            # Turns the proxy did not set out to describe: nothing went
            # upstream through its HTTP forwarder (a response-cache hit, a
            # translated backend).
            "skipped": self.skipped,
            # Estimated tokens over every turn, by what they were. Shares of
            # the context, not bills: the estimator is characters-per-token.
            "context": dict(zip(CONTEXT_FIELDS, self.context, strict=True)),
            "hist": {
                name: {"edges": list(_HIST_EDGES[name]), "counts": list(counts)}
                for name, counts in sorted(self.hists.items())
            },
            # Tool calls by category, over the assistant turns the requests
            # answered. Sums to the calls counted in `hist.tool_calls`.
            "tools": [
                {"tool": TOOL_CATEGORIES[index], "n": count}
                for index, count in enumerate(self.tools)
                if count
            ],
            # New tool results by what happened to them, with their estimated
            # tokens before and after. Only turns in `compared`.
            "folds": [
                {
                    "class": FOLD_CLASSES[index],
                    "n": counts[0],
                    "tokens_in": counts[1],
                    "tokens_out": counts[2],
                }
                for index, counts in sorted(self.folds.items())
            ],
            # Turns whose forwarded body was compared with the client's.
            "compared": self.compared,
            "markers_emitted": self.markers_emitted,
            "retrieval": {
                "n": self.retrievals,
                # Run by the client and seen in the assistant turn it re-sent.
                "client": self.client_retrievals,
                # Served by the proxy inside one request: a model round trip
                # the client never saw.
                "server": self.server_retrievals,
                "lag_edges": list(LAG_EDGES),
                # By the class of the fold that was reversed. `rode_along` is
                # the retrievals that shared their assistant turn with other
                # tool calls; `lag_unknown` those whose marker this process did
                # not see emitted; `lag` the rest, by turns since the marker.
                "by": [
                    {
                        "class": FOLD_CLASSES[index],
                        "n": counts[0],
                        "rode_along": counts[1],
                        "lag_unknown": counts[2],
                        "lag": counts[3:],
                    }
                    for index, counts in sorted(self.retrieved.items())
                ],
            },
            # Prompt-cache hits by idle time, like the session-level `cache`
            # but per conversation: a session interleaves conversations, so
            # its gaps are shorter than any one conversation's.
            "gap": {
                "edges_s": list(TURN_GAP_EDGES_S),
                "hits": list(self.gap_hits),
                "misses": list(self.gap_misses),
            },
            # What follows is for estimating whether a provider's prompt cache
            # is still warm. Turns by the cache lifetime the request asked for.
            "ttl": [
                {"ttl": TTL_CLASSES[index], "n": count}
                for index, count in enumerate(self.ttl)
                if count
            ],
            # Idle gap over that lifetime. `early` is the misses with nothing
            # changed and the request's own lifetime not yet over.
            "gap_ratio": {
                "edges": list(GAP_RATIO_EDGES),
                "hits": list(self.gap_ratio[0]),
                "misses": list(self.gap_ratio[1]),
                "early": list(self.gap_ratio[2]),
            },
            # Like `gap`, over the same edges, but since ANY conversation
            # through this proxy last sent the same system prompt and tools.
            "shared_gap": {"hits": list(self.shared_hits), "misses": list(self.shared_misses)},
            # Cached tokens read over the tokens expected to be cached, for
            # turns with an expectation: none, then by `edges`.
            "read_ratio": {"edges": list(READ_RATIO_EDGES), "counts": list(self.read_ratio)},
            "cold": [
                {"event": COLD_EVENTS[index], "n": count}
                for index, count in enumerate(self.cold)
                if count and index
            ],
            "endpoint": [
                {"endpoint": ENDPOINTS[index], "n": count}
                for index, count in enumerate(self.endpoint)
                if count
            ],
            "miss": [
                {"reason": CACHE_MISS_REASONS[index], "n": count}
                for index, count in enumerate(self.miss)
                if count and index
            ],
            "stop": [
                {"reason": STOP_REASONS[index], "n": count}
                for index, count in enumerate(self.stop)
                if count
            ],
            "rows": {
                "fields": ".".join(ROW_FIELDS),
                # Turns the sample was drawn from, so a row weighs seen / len(data).
                "seen": self.rows.seen,
                # Sorted: the sample is kept in arrival order, and sent in an
                # order that says nothing about when a turn happened.
                "data": sorted(self.rows.rows),
                "retrieval_seen": self.retrieval_rows.seen,
                "retrieval_data": sorted(self.retrieval_rows.rows),
                # Set when the rows were shed to fit the wire. Always present.
                "truncated": False,
            },
        }


def _provider_times(now: float, get: Callable[..., Any]) -> tuple[float, float]:
    """When the provider looked its cache up and when it refreshed it.

    `now` is when the response completed. The provider looked its cache up
    when the request arrived, and refreshed it when it had processed the
    request, about when the first byte came back: a long stream after that
    is idle time for the cache. A buffered reply has no measured first byte
    (`ttfb_ms` is 0): its completion is the nearest time known.
    """
    took = max(float(get("total_latency_ms", 0.0) or 0.0), 0.0) / 1000.0
    first_byte = float(get("ttfb_ms", 0.0) or 0.0) / 1000.0
    arrived = now - took
    return arrived, arrived + first_byte if 0.0 < first_byte < took else now


def _no_timings(name: str, default: Any = None) -> Any:
    return default


def skip_turn(
    stats: TurnStats,
    *,
    conversation: str | None,
    now: float,
    by_design: bool = False,
    kind: str = "",
    get: Callable[..., Any] = _no_timings,
) -> None:
    """Account for a captured turn that produced no observation.

    `by_design` tells a turn the proxy never set out to describe from one it
    failed to. Either way the turn happened, so the conversation's turn count
    moves: otherwise the next retrieval's lag would be measured one turn
    short. Its idle clock moves too, and what the turn before was sent with
    stops being known, unless `kind` says the provider's cache was not
    touched: the proxy answered from its own response cache, or the provider
    refused or failed the request. The clock moves exactly as a described
    turn's would: to when the provider refreshed the cache, read from the
    outcome's timings through `get`, and only forward.
    """
    if by_design:
        stats.skipped += 1
    else:
        stats.dropped += 1
    state = _conversation(conversation)
    state.turn += 1
    if kind != TURN_KINDS[0] and kind not in _FAILED_KINDS:
        _, refreshed = _provider_times(now, get)
        _remember_refresh(state, _Refresh(refreshed))


def fold_turn(
    stats: TurnStats,
    observation: TurnObservation,
    *,
    conversation: str | None,
    now: float,
    kind: str,
    harness: str,
    get: Callable[..., Any],
) -> None:
    """Fold one turn into `stats`.

    `get` reads a field of the request outcome by name, `kind` is the turn's
    letter from the session trajectory's alphabet, and `harness` the label the
    session's `client_usage` counts the turn under.
    """
    state = _conversation(conversation)
    turn = state.turn + 1
    arrived, refreshed = _provider_times(now, get)
    # Requests overlap and complete out of order: a turn is timed from, and
    # compared with, what had reached the provider when it arrived, not what
    # was folded last.
    previous = _refresh_before(state, arrived)
    gap = None if previous is None else arrived - previous.at
    event = _cold_event(state, observation, arrived, previous)
    if not observation.cache_seen:
        gap = event = None
    cold = _index(COLD_EVENTS, event or "none")
    state.turn = turn
    # A request the provider refused or failed read and wrote no cache: it
    # leaves the clock and what the conversation was last sent with alone.
    shared = None
    if observation.cache_seen and kind not in _FAILED_KINDS:
        shared = _touch_segment(observation, arrived, refreshed)
        _remember_refresh(
            state,
            _Refresh(
                refreshed,
                described=True,
                model=observation.model,
                endpoint=observation.endpoint,
                system_digest=observation.system_digest,
                tools_digest=observation.tools_digest,
            ),
        )
        _remember_history(state, observation, refreshed)

    stats.n += 1
    for index, tokens in enumerate(observation.context[: len(CONTEXT_FIELDS)]):
        stats.context[index] += max(int(tokens), 0)
    stats.hists["tool_calls"][bucket(_HIST_EDGES["tool_calls"], observation.tool_calls)] += 1
    stats.hists["new_results"][bucket(_HIST_EDGES["new_results"], observation.new_results)] += 1
    used = [
        (index, count)
        for index, count in enumerate(observation.tool_categories[: len(TOOL_CATEGORIES)])
        if count > 0
    ]
    for index, count in used:
        stats.tools[index] += count

    # -- retrievals the client ran -------------------------------------------
    # Asked for by the PREVIOUS turn's response and seen now, in the assistant
    # turn the client re-sent. Resolved before this turn's folds are recorded:
    # identical content folds to the same hash, so a turn can retrieve an old
    # marker and write it again, and the retrieval answers the old one.
    position = -1 if observation.assistant_index is None else observation.assistant_index
    # Every retrieval call, not only the ones read: the reader stops at a cap.
    retrieve_calls = sum(observation.tool_categories[_RETRIEVE : _RETRIEVE + 1])
    riding = max(observation.tool_calls - max(retrieve_calls, len(observation.retrievals)), 0)
    seen: list[tuple[int, int, int, bool]] = []  # (class, lag or -1, riding calls, served here)
    for marker, hint in observation.retrievals:
        if marker and (position, marker) in state.counted:
            continue
        if marker:
            remember_bounded(state.counted, (position, marker), None, MAX_COUNTED_RETRIEVALS)
        seen.append((*_resolve(state, marker, hint, turn - 1), riding, False))

    # -- folds --------------------------------------------------------------
    results_in = results_out = lossy_folds = markers = 0
    if observation.folds is not None:
        stats.compared += 1
        for tokens_in, tokens_out, cls, hashes in observation.folds:
            cls_index = _index(FOLD_CLASSES, cls)
            counts = stats.folds.setdefault(cls_index, [0, 0, 0])
            counts[0] += 1
            counts[1] += max(int(tokens_in), 0)
            counts[2] += max(int(tokens_out), 0)
            results_in += max(int(tokens_in), 0)
            results_out += max(int(tokens_out), 0)
            if cls in ("lossy_retrievable", "ccr_backed", "lossy"):
                lossy_folds += 1
            for marker in hashes:
                if marker not in state.markers:
                    markers += 1
                remember_bounded(state.markers, marker, (turn, cls_index), MAX_MARKERS)
        stats.markers_emitted += markers

    # -- retrievals the proxy served -----------------------------------------
    # These happened during this turn, so a marker written by it has lag 0.
    for marker, hint, client_calls in observation.server_retrievals:
        seen.append((*_resolve(state, marker, hint, turn), max(client_calls, 0), True))
    for cls_index, lag, others, served in seen:
        stats.retrievals += 1
        if served:
            stats.server_retrievals += 1
        else:
            stats.client_retrievals += 1
        counts = stats.retrieved.setdefault(cls_index, [0] * (4 + len(LAG_EDGES)))
        counts[0] += 1
        if others:
            counts[1] += 1
        if lag < 0:
            counts[2] += 1
        else:
            counts[3 + bucket(LAG_EDGES, lag)] += 1

    # -- cache and stop -----------------------------------------------------
    cache_read = int(get("cache_read_tokens") or 0)
    hit = cache_read > 0
    # A failed request read no cache because none was looked up, not because
    # it had expired: it is no evidence either way of what survived the gap.
    if gap is not None and kind not in _FAILED_KINDS:
        idle = bucket(TURN_GAP_EDGES_S, gap)
        (stats.gap_hits if hit else stats.gap_misses)[idle] += 1
    if shared is not None:
        idle = bucket(TURN_GAP_EDGES_S, shared)
        (stats.shared_hits if hit else stats.shared_misses)[idle] += 1
    ttl = _index(TTL_CLASSES, observation.ttl)
    stats.ttl[ttl] += 1
    stats.hists["breakpoints"][bucket(_HIST_EDGES["breakpoints"], observation.breakpoints)] += 1
    # The lifetime the request asked for; where the provider decides, the one
    # the proxy's own tracker assumes. A request that asked for no cache has
    # none.
    if observation.ttl == "none":
        lifetime = 0
    else:
        lifetime = _TTL_SECONDS.get(observation.ttl) or max(observation.cache_ttl_s, 0)
    gap_ratio = 0
    if gap is not None and lifetime and kind not in _FAILED_KINDS:
        gap_ratio = 1 + bucket(GAP_RATIO_EDGES, gap / lifetime)
        stats.gap_ratio[0 if hit else 1][gap_ratio - 1] += 1
        # An early eviction: nothing read, nothing changed since a turn the
        # proxy described, and the request's OWN lifetime not yet over.
        # Decided here and not from `cache_miss`, whose tracker times every
        # request against one configured lifetime.
        if not hit and gap < lifetime and event == "none":
            stats.gap_ratio[2][gap_ratio - 1] += 1
    expected = max(observation.expected_cached or 0, 0)
    read_ratio = 0
    if expected:
        read_ratio = 2 + bucket(READ_RATIO_EDGES, cache_read / expected) if hit else 1
        stats.read_ratio[read_ratio - 1] += 1
        stats.hists["prefix_size"][bucket(_HIST_EDGES["prefix_size"], expected)] += 1
    stats.cold[cold] += 1
    endpoint = _index(ENDPOINTS, observation.endpoint)
    stats.endpoint[endpoint] += 1
    miss = _index(CACHE_MISS_REASONS, observation.cache_miss)
    stats.miss[miss] += 1
    stop = _index(STOP_REASONS, _stop_slug(get("stop_reason", None)))
    stats.stop[stop] += 1

    # -- row ----------------------------------------------------------------
    first = seen[0] if seen else (0, -1, 0, False)
    flags = (
        (FLAG_COMPARED if observation.folds is not None else 0)
        | (FLAG_SERVER_RETRIEVAL if any(served for *_, served in seen) else 0)
        | (FLAG_LAG_KNOWN if first[1] >= 0 else 0)
    )
    context = [_bits(tokens) for tokens in observation.context[:7]]
    row = ".".join(
        str(value)
        for value in (
            _index(MODEL_FAMILIES, observation.family),
            _index(HARNESSES, harness),
            stop,
            _index(TURN_KINDS, kind),
            0 if gap is None else 1 + bucket(TURN_GAP_EDGES_S, gap),
            miss,
            _bits(get("uncached_input_tokens")),
            _bits(cache_read),
            _bits(get("cache_write_tokens")),
            _bits(get("output_tokens")),
            *context,
            _bits(observation.messages),
            min(max(observation.tool_calls, 0), 31),
            used[0][0] if len(used) == 1 else (_MIXED_TOOLS if used else 0),
            min(max(observation.new_results, 0), 31),
            _bits(results_in),
            _bits(results_out),
            min(lossy_folds, 31),
            min(markers, 31),
            min(len(seen), 15),
            min(first[2], _OTHERS_CAP),
            min(max(first[1], 0), _LAG_CAP),
            first[0],
            _bits(get("overhead_ms", 0.0)),
            _bits(get("ttfb_ms", 0.0)),
            _bits(get("total_latency_ms", 0.0)),
            flags,
            ttl,
            gap_ratio,
            0 if shared is None else 1 + bucket(TURN_GAP_EDGES_S, shared),
            read_ratio,
            cold,
            endpoint,
            _bits(expected),
        )
    )
    stats.rows.offer(row)
    if seen:
        stats.retrieval_rows.offer(row)


def _resolve(state: _Conversation, marker: str, hint: str, asked_on: int) -> tuple[int, int]:
    """(fold class index, lag in turns or -1) for one retrieval.

    The conversation's own record of the marker wins: it has the turn. A marker
    this conversation has no record of (written before the process started, in
    another conversation, or long enough ago to have left the table) has no
    lag, and takes its class from the proxy's hint.
    """
    known = state.markers.get(marker) if marker else None
    if known is None:
        return _index(FOLD_CLASSES, hint), -1
    emitted_on, cls_index = known
    return cls_index, max(asked_on - emitted_on, 0)
