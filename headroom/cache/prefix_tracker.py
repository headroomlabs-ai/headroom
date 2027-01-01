"""Prefix Cache Tracker — session-scoped state for cache-aware compression.

Tracks provider prefix cache state between turns so the transform pipeline
can freeze already-cached messages and only compress new content.

Problem: Clients like Claude Code already manage prefix caching (up to 4
cache_control breakpoints, growing-prefix strategy). If Headroom compresses
or modifies messages in the cached prefix, it invalidates the cache —
replacing a 90% read discount (Anthropic) or 50% (OpenAI) with a 25%
write penalty.

Solution: After each API response, record how many tokens the provider
cached. On the next turn, freeze that many messages so the transform
pipeline skips them entirely.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from headroom.cache.memory_budget import approx_bytes, budget_bytes, count_limit

if TYPE_CHECKING:
    from headroom.cache.miss_forensics import RequestKeyFingerprint
    from headroom.memory.tracker import ComponentStats

from .prefix_replay import prefix_replay_enabled

logger = logging.getLogger(__name__)

# Provider cache economics for cost comparisons
_PROVIDER_READ_DISCOUNT = {
    "anthropic": 0.9,  # 90% discount on reads
    "openai": 0.5,  # 50% discount on reads
    "gemini": 0.9,
    "bedrock": 0.9,
}

_PROVIDER_WRITE_PENALTY = {
    "anthropic": 0.25,  # 25% surcharge on writes
    "openai": 0.0,  # No write penalty
    "gemini": 0.0,
    "bedrock": 0.25,
}

# Default prompt-cache lifetime per provider, in seconds. Used by
# `classify_cache_miss` to decide whether a miss is most likely a TTL
# lapse (idle longer than this) versus a prefix-content change. Anthropic's
# default ephemeral cache is 5 minutes (matches
# headroom.cache.anthropic.ANTHROPIC_CACHE_TTL_SECONDS); the others are best-
# effort defaults and only matter once those providers are wired in. A
# session that opts into Anthropic's 1h cache breakpoint can override this
# via the tracker config (see PrefixFreezeConfig.cache_ttl_seconds).
_PROVIDER_CACHE_TTL_SECONDS = {
    "anthropic": 300,  # 5 minutes (default ephemeral cache)
    "openai": 300,  # automatic prefix cache, ~5-10 min; conservative floor
    "gemini": 300,
    "bedrock": 300,
}

# Keep tracker state through the same post-TTL confidence margin used by
# cold-prefix detection, but never below the configured session cleanup floor.
_CACHE_TTL_CLEANUP_MARGIN_SECONDS = 60

# Recent request snapshots kept per lineage. A Claude Code fork (the subagent
# progress summary, the parent's side query) re-sends the history plus one
# prompt, so the next real turn extends the snapshot BEFORE the fork. A
# request that resumes an older snapshot keeps it next-newest, so any number
# of forks off one turn leaves that turn resumable.
_LINEAGE_HISTORY = 3
# Lifetime of the prompt-cache TTLs a ``cache_control`` marker can ask for.
_TTL_LABEL_SECONDS = {"5m": 300, "1h": 3600}

# Opt-in file for SessionTrackerStore state across a graceful restart. It holds
# conversation content, so nothing is written unless an operator sets it.
PREFIX_STATE_FILE_ENV = "HEADROOM_PREFIX_STATE_FILE"
_PREFIX_STATE_VERSION = 1
# Newest trackers first; whatever does not fit starts cold, as all did before.
_PREFIX_STATE_MAX_TRACKERS = 256
_PREFIX_STATE_MAX_BYTES = 64 * 1024 * 1024
# In-memory budget for live trackers: approximate bytes of each tracker's last
# original + forwarded messages, and a session count. Over either, the least
# recently used trackers are dropped (their next request starts cold: a cache
# re-write upstream, never a wrong answer).
SESSION_TRACKER_MAX_MB_ENV = "HEADROOM_SESSION_TRACKER_MAX_MB"
SESSION_TRACKER_MAX_SESSIONS_ENV = "HEADROOM_SESSION_TRACKER_MAX_SESSIONS"
DEFAULT_SESSION_TRACKER_MAX_MB = 1024
DEFAULT_SESSION_TRACKER_MAX_SESSIONS = 2048
# Any CCR reference in saved messages: ``hash=<hex>`` markers (Retrieve
# more/original, compressed-item counts) and SmartCrusher's ``<<ccr:<hex>``.
# Keep the whole reference: explicit producer hashes can exceed the store's
# default 24 hex characters, and exporting a prefix loses the real original.
_CCR_HASH_RE = re.compile(r"(?:hash=|<<ccr:)([0-9a-f]{12,64})(?![0-9a-f])")


def prefix_state_file() -> str | None:
    """The configured tracker state file, or None when persistence is off."""
    return os.environ.get(PREFIX_STATE_FILE_ENV, "").strip() or None


# (tracker, turn, resumed state) the current request resolved to. Each proxied
# request runs in its own asyncio task, so it reads the state it resumed and
# ``update_from_response`` records its response against its own turn, even
# while a fork of the same conversation is in flight on the same tracker. Same
# pattern as the request-scoped tenant key and CCR store.
_resolved_turn: ContextVar[tuple[Any, int, tuple[Any, ...] | None] | None] = ContextVar(
    "headroom_resolved_lineage_turn", default=None
)
# (tracker, turn, cache-key fingerprint of the turn it resumed): the previous
# request's key for this request's miss diagnosis, read like ``_resolved_turn``
# so a sibling's response cannot swap it in between.
_resolved_key_fingerprint: ContextVar[tuple[Any, int, Any] | None] = ContextVar(
    "headroom_resolved_key_fingerprint", default=None
)


@dataclass
class _RequestedCacheTtl:
    """The provider TTL one request asked for, on one tracker."""

    # The tracker's ``savings_key``, not the tracker: a pending gateway turn keeps
    # this object, and must not keep an evicted tracker's transcript alive with it.
    tracker_key: str
    seconds: int | None
    # Whether the cache use recorded so far for this request included a write;
    # None before any was recorded.
    recorded_write: bool | None = None


# The current request's own, so a concurrent request on the same tracker cannot
# swap in its TTL before this one's response.
_requested_cache_ttl: ContextVar[_RequestedCacheTtl | None] = ContextVar(
    "headroom_requested_cache_ttl", default=None
)


@dataclass
class PrefixFreezeConfig:
    """Configuration for cache-aware prefix freezing."""

    enabled: bool = True
    min_cached_tokens: int = 1024  # Min cached tokens to activate freeze
    session_ttl_seconds: int = 600  # Session tracker cleanup TTL
    force_compress_threshold: float = 0.5  # Bust cache if compression saves > this fraction
    # Provider prompt-cache lifetime used by `classify_cache_miss` to tell a
    # TTL lapse from a prefix change. `None` falls back to the per-provider
    # default in `_PROVIDER_CACHE_TTL_SECONDS`. Set to 3600 for a session that
    # uses Anthropic's 1h cache breakpoint so idle-gap attribution stays honest.
    cache_ttl_seconds: int | None = None
    # Cap on concurrent conversation lineages tracked per session id (#2085).
    # A fan-out storm (many parallel subagents sharing one fallback id) evicts
    # the shortest-chain lineage instead of growing without bound. Raise it
    # for workspaces that genuinely run more concurrent conversations on one
    # model + system prompt.
    max_lineages_per_session: int = 32


@dataclass
class FreezeStats:
    """Statistics from prefix freezing for metrics/dashboard."""

    busts_avoided: int = 0
    tokens_preserved: int = 0
    compression_foregone_tokens: int = 0
    net_benefit_tokens: int = 0  # tokens_preserved - compression_foregone
    frozen_message_count: int = 0
    turn_number: int = 0


# Cache-miss attribution verdicts. `reason` is one of these literals so
# metrics/dashboard can bucket without re-deriving the logic. See
# PrefixCacheTracker.classify_cache_miss.
MISS_TTL_EXPIRY = "ttl_expiry"
MISS_PREFIX_CHANGE = "prefix_change"
MISS_COLD_START = "cold_start"  # no prior cached prefix to miss against
MISS_UNKNOWN = "unknown"  # expected a hit, content stable, idle within TTL


@dataclass
class CacheMissAttribution:
    """Why a turn that expected a prompt-cache hit missed instead.

    Produced by :meth:`PrefixCacheTracker.classify_cache_miss`. ``is_miss``
    is False when the turn actually hit cache (or there was nothing to hit),
    in which case ``reason`` is informational only.
    """

    is_miss: bool
    reason: str  # one of the MISS_* literals
    idle_seconds: float = 0.0
    cache_ttl_seconds: int = 0
    expected_cached_tokens: int = 0
    cache_read_tokens: int = 0
    prefix_changed: bool = False
    ttl_exceeded: bool = False
    # Whole-cache-key forensics (headroom.cache.miss_forensics), set on a miss:
    # which segment of model -> system -> tools -> thinking -> messages changed
    # first, named without content, and what this turn's cache write cost.
    cause: str | None = None
    cause_detail: str | None = None
    rewrite_tokens: int = 0
    rewrite_usd: float = 0.0
    # Measured against the lineage this one split off when its cache key
    # changed: the idle time says nothing about the provider's cache TTL.
    split: bool = False

    def describe(self) -> str:
        """One-line ``key=value`` form for the CACHE-MISS-ATTRIBUTION log."""
        parts = [
            f"reason={self.reason}",
            f"idle={self.idle_seconds:.0f}s",
            f"ttl={self.cache_ttl_seconds}s",
            f"expected_cached={self.expected_cached_tokens:,}",
            f"prefix_changed={self.prefix_changed}",
            f"ttl_exceeded={self.ttl_exceeded}",
        ]
        if self.cause is not None:
            parts.append(f"cause={self.cause}")
            if self.cause_detail:
                parts.append(f"detail={self.cause_detail}")
        if self.rewrite_tokens:
            parts.append(f"rewrite_tokens={self.rewrite_tokens:,}")
            parts.append(f"rewrite_usd={self.rewrite_usd:.4f}")
        return " ".join(parts)


def _strip_cache_control(obj: Any) -> Any:
    """Recursively drop ``cache_control`` for content-only equality checks.

    Clients (notably Claude Code) move the cache_control breakpoint to the newest
    message on every call, so the exact same message carries cache_control on one
    turn and not the next. That per-call annotation must be ignored when deciding
    whether this turn append-only-extends the previous one — otherwise a moved
    marker spuriously fails the check and we skip the byte-identical replay,
    busting the cache."""
    if isinstance(obj, dict):
        return {k: _strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_cache_control(v) for v in obj]
    return obj


# Keys that carry NO semantic payload for the model — transport / caching-directive
# / telemetry / client-routing annotations that clients attach and vary turn-to-turn.
# Grounded in provider API docs (Anthropic Messages, OpenAI Chat+Responses, Bedrock
# Converse) + client-library field inventories (litellm, Vercel AI SDK, opencode,
# Claude Code, Cline). Dropped from the cross-turn prefix-equality key ONLY.
#
# NOTE ON SAFETY: this projection is a COMPARISON KEY, never a source to rebuild
# forwarded bytes — the cache-stable-delta path always forwards the previously
# forwarded bytes + the raw appended delta. So dropping these can't deprive the
# model. What we must NOT do is drop a *semantic* field (that would mask a real
# divergence and replay a stale prefix), which is why: (1) reasoning SIGNATURES are
# NOT in this set (Anthropic 400s if a thinking block is altered/missing, and a
# present/absent flip is a real divergence we want to detect); (2) tool inputs /
# arguments / json payloads are treated as OPAQUE and compared verbatim (see
# _OPAQUE_PAYLOAD_KEYS) so a user key that happens to be named "index"/"state" is
# never stripped from inside a tool call.
_NON_SEMANTIC_KEYS = frozenset(
    {
        # cache-breakpoint markers (moved to the newest block every turn)
        "cache_control",  # Anthropic (per-block)
        "cachePoint",  # Bedrock (per-block content block)
        # litellm unified-message / tool annotations
        "caller",  # litellm programmatic-tool tag on tool_use
        "provider_specific_fields",
        "reasoning_content",  # litellm display echo (the paired signature is separate)
        "reasoning_items",
        "annotations",  # citation/display metadata
        # OpenAI response echoes that can ride on assistant messages
        "system_fingerprint",
        "service_tier",
        # Vercel AI SDK / opencode part transport
        "providerMetadata",
        "providerOptions",
        "callProviderMetadata",
        "state",
        "providerExecuted",
        "synthetic",
        "ignored",
        # streaming-assembly artifact
        "index",
    }
)

# Values under these keys are opaque semantic payloads (tool-call input, OpenAI
# stringified arguments, Bedrock tool_result json). They are compared VERBATIM — we
# never recurse into them to strip "noise" keys, because arbitrary user data there
# may legitimately contain keys that collide with _NON_SEMANTIC_KEYS (e.g. an
# `input` of {"state": "CA", "index": 3}). Recursing would corrupt the comparison.
_OPAQUE_PAYLOAD_KEYS = frozenset({"input", "arguments", "json"})


def _canonicalize_for_prefix_compare(obj: Any) -> Any:
    """Representation-agnostic canonical form for cross-turn prefix equality.

    Providers accept several *equivalent* encodings for the same message, and real
    clients vary them turn-to-turn; a raw-dict prefix compare then fails spuriously
    and drops cache mode to raw (uncompressed) forwarding. This normalizes ONLY
    representation:
      * drops non-semantic annotation / cache-directive / telemetry keys
        (_NON_SEMANTIC_KEYS) at any message/block level;
      * wraps a bare string ``content`` into ``[{"type": "text", "text": ...}]``
        (Anthropic's string sugar, which litellm flips per turn);
      * leaves tool ``input`` / ``arguments`` / ``json`` payloads verbatim
        (_OPAQUE_PAYLOAD_KEYS) so user data is never corrupted;
      * KEEPS all real content (text, tool name/input, tool_result content, reasoning
        signatures, ids) so two messages canonicalize-equal iff they are semantically
        identical.

    Used ONLY as a comparison key for the cache-stable delta path; the original,
    unmodified messages are always what gets forwarded.
    """
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            if key in _NON_SEMANTIC_KEYS:
                continue
            if key in _OPAQUE_PAYLOAD_KEYS:
                out[key] = value  # verbatim — do not recurse into user payloads
            elif key == "content" and isinstance(value, str):
                out[key] = [{"type": "text", "text": value}]
            else:
                out[key] = _canonicalize_for_prefix_compare(value)
        return out
    if isinstance(obj, list):
        canon = [_canonicalize_for_prefix_compare(value) for value in obj]
        # Drop blocks that projected to {} — a pure cache-directive content block
        # (e.g. Bedrock {"cachePoint": {...}}) whose only key was non-semantic. Left
        # in place it would be an empty-dict entry, so a directive block moving
        # position across turns would spuriously fail the length/order compare.
        return [value for value in canon if value != {}]
    return obj


# Canonical relationships between consecutive histories.  These constants are
# strings (rather than an Enum) so they remain cheap to log on the request hot
# path and easy to assert in tests.
RELATION_EXACT = "exact"
RELATION_MESSAGE_APPEND = "message_append"
RELATION_BLOCK_APPEND = "block_append"
RELATION_BLOCK_REWRITE_TAIL = "block_rewrite_tail"
RELATION_DIVERGED = "diverged"


@dataclass(frozen=True)
class HistoryRelation:
    """How a current message history relates to one recorded last turn.

    ``block_append`` and ``block_rewrite_tail`` are deliberately distinct:
    Anthropic should keep the breakpoint on the newest block for a pure append,
    but anchor it to ``stable_prefix_blocks - 1`` when the previous tail was
    rewritten and therefore can never match a prior cache write (#2671).
    """

    kind: str
    message_index: int | None = None
    stable_prefix_blocks: int = 0
    stable_suffix_blocks: int = 0
    previous_block_count: int = 0
    current_block_count: int = 0


# A rewritten-tail match is intentionally conservative.  The production shape
# behind #2671 has a hundred-plus-block stable prefix and a fixed two-block
# suffix.  Requiring both avoids merging sibling sub-calls which merely share a
# short injected preamble or a single generic reminder at the end.
_MIN_REWRITE_PREFIX_BLOCKS = 8
_MIN_REWRITE_SUFFIX_BLOCKS = 2


def _message_fields_outside_content(message: dict[str, Any]) -> dict[str, Any]:
    """Return message identity fields, excluding the block list itself."""
    return {key: value for key, value in message.items() if key != "content"}


def _stable_leading_block_run(current: list[Any], previous: list[Any]) -> int:
    """Number of canonical-equal blocks at the start of both lists."""
    limit = min(len(current), len(previous))
    run = 0
    while run < limit and current[run] == previous[run]:
        run += 1
    return run


def _stable_trailing_block_run(current: list[Any], previous: list[Any], *, leading_run: int) -> int:
    """Non-overlapping canonical-equal suffix length."""
    limit = min(len(current), len(previous)) - leading_run
    run = 0
    while run < limit and current[-(run + 1)] == previous[-(run + 1)]:
        run += 1
    return run


def _classify_history_canonical(
    current_messages: list[Any], previous_messages: list[Any]
) -> HistoryRelation:
    """Classify two already-canonical, structurally snapshotted histories."""
    if not previous_messages or len(current_messages) < len(previous_messages):
        return HistoryRelation(RELATION_DIVERGED)

    changed: HistoryRelation | None = None
    for index, previous_message in enumerate(previous_messages):
        current_message = current_messages[index]
        if current_message == previous_message:
            continue
        if changed is not None:
            return HistoryRelation(RELATION_DIVERGED)
        if not isinstance(previous_message, dict) or not isinstance(current_message, dict):
            return HistoryRelation(RELATION_DIVERGED)
        if _message_fields_outside_content(previous_message) != _message_fields_outside_content(
            current_message
        ):
            return HistoryRelation(RELATION_DIVERGED)

        previous_blocks = previous_message.get("content")
        current_blocks = current_message.get("content")
        if not isinstance(previous_blocks, list) or not isinstance(current_blocks, list):
            return HistoryRelation(RELATION_DIVERGED)

        previous_count = len(previous_blocks)
        current_count = len(current_blocks)
        leading = _stable_leading_block_run(current_blocks, previous_blocks)

        # Pure block append.  The previous write remains intact and Anthropic's
        # lookback can find it, so the breakpoint must advance to the newest
        # block and cover the newly appended tail.
        if current_count > previous_count and leading == previous_count:
            changed = HistoryRelation(
                RELATION_BLOCK_APPEND,
                message_index=index,
                stable_prefix_blocks=leading,
                previous_block_count=previous_count,
                current_block_count=current_count,
            )
            continue

        # Rewritten-tail growth.  This is narrower than a fuzzy prefix match:
        # message count may not change, content may not shrink, most of the old
        # prefix must survive, and a substantial fixed suffix must identify the
        # sub-call.  Crucially ``leading < previous_count`` proves this is NOT a
        # pure append (the bug in the original #2702 discriminator).
        trailing = _stable_trailing_block_run(current_blocks, previous_blocks, leading_run=leading)
        if (
            len(current_messages) == len(previous_messages)
            and current_count >= previous_count
            and _MIN_REWRITE_PREFIX_BLOCKS <= leading < previous_count
            and leading * 2 >= previous_count
            and leading * 2 >= current_count
            and trailing >= _MIN_REWRITE_SUFFIX_BLOCKS
        ):
            changed = HistoryRelation(
                RELATION_BLOCK_REWRITE_TAIL,
                message_index=index,
                stable_prefix_blocks=leading,
                stable_suffix_blocks=trailing,
                previous_block_count=previous_count,
                current_block_count=current_count,
            )
            continue

        return HistoryRelation(RELATION_DIVERGED)

    if changed is not None:
        return changed
    return HistoryRelation(
        RELATION_EXACT
        if len(current_messages) == len(previous_messages)
        else RELATION_MESSAGE_APPEND
    )


_TRANSIENT_SYSTEM_LINEAGE_ENV = "HEADROOM_TRANSIENT_SYSTEM_LINEAGE"


def _transient_system_lineage_enabled() -> bool:
    return os.environ.get(_TRANSIENT_SYSTEM_LINEAGE_ENV, "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _extends_past_system_tail(current_messages: list[Any], previous_messages: list[Any]) -> bool:
    """Whether ``current`` continues ``previous`` once its trailing system turn is set aside.

    Claude Code ends some requests with a ``role:"system"`` reminder and
    replaces it on the next turn, so the recorded history is never a prefix of
    the new one.  Only that last message is excluded: everything before it
    must survive unchanged and include real user/assistant history, so a
    changed leading or historical system instruction still diverges, and the
    new history must be longer, so a sibling that only swaps the final
    instruction is not a continuation.
    """
    if len(previous_messages) < 2 or len(current_messages) <= len(previous_messages):
        return False
    tail = previous_messages[-1]
    if not isinstance(tail, dict) or tail.get("role") != "system":
        return False
    stable = previous_messages[:-1]
    return current_messages[: len(stable)] == stable and any(
        isinstance(message, dict) and message.get("role") in ("user", "assistant")
        for message in stable
    )


def _replaced_system_tail_delta(
    current_messages: list[dict[str, Any]],
    previous_original_messages: list[dict[str, Any]],
    previous_forwarded_messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Cache-stable split for a request that replaced the previous trailing system turn.

    The handlers record the model's reply after the request it answered, so the
    replaced reminder is the last recorded message or sits right before that
    reply.  It is left out of the replayed prefix (it is not in this request);
    every other recorded message must match ``current`` position for position.
    """
    if not _transient_system_lineage_enabled() or len(previous_forwarded_messages) != len(
        previous_original_messages
    ):
        return None
    current = _lineage_snapshot(_canonicalize_for_prefix_compare(current_messages))
    previous = _lineage_snapshot(_canonicalize_for_prefix_compare(previous_original_messages))
    if len(current) != len(current_messages) or len(previous) != len(previous_original_messages):
        # The projection dropped a directive-only message; raw indices would shift.
        return None
    for request_len in (len(previous), len(previous) - 1):
        reply = previous[request_len:]
        if reply and not (isinstance(reply[0], dict) and reply[0].get("role") == "assistant"):
            continue
        reminder = request_len - 1
        if (
            _extends_past_system_tail(current, previous[:request_len])
            and current[reminder : reminder + len(reply)] == reply
        ):
            return (
                copy.deepcopy(
                    previous_forwarded_messages[:reminder]
                    + previous_forwarded_messages[request_len:]
                ),
                copy.deepcopy(current_messages[reminder + len(reply) :]),
            )
    return None


def _block_identity(block: Any) -> tuple[Any, ...]:
    """What identifies a reply block across a client's own re-serialization."""
    if not isinstance(block, dict):
        return ("raw", block)
    kind = block.get("type")
    if kind in ("tool_use", "server_tool_use"):
        return (kind, block.get("id"), block.get("name"))
    return (kind,)


def _client_rewrote_reply_delta(
    current_messages: list[dict[str, Any]],
    previous_original_messages: list[dict[str, Any]],
    previous_forwarded_messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Cache-stable split when the client re-serialized the model's last reply.

    The handlers record the model's raw reply as the last message of the previous
    turn, but a client may send that reply back edited: Claude Code strips a leading
    ``cd <cwd> &&`` from Bash commands and drops the ``caller`` annotation. Every
    earlier message still matches, and the reply itself was model output, never part
    of a cached prefix, so the forwarded history up to the reply is still exactly what
    the provider cached. Replay it, take the client's version of the reply, and
    treat what follows as the delta. Falling back to raw forwarding here instead
    replaces every earlier compressed message with its original and re-writes the
    whole conversation to cache.

    The reply must be the same turn: an assistant message with the same block kinds
    in the same order and the same tool_use ids.
    """
    n = len(previous_original_messages)
    if n < 2 or len(previous_forwarded_messages) != n or len(current_messages) < n:
        return None
    prev_reply, cur_reply = previous_original_messages[-1], current_messages[n - 1]
    if not (
        isinstance(prev_reply, dict)
        and isinstance(cur_reply, dict)
        and prev_reply.get("role") == "assistant"
        and cur_reply.get("role") == "assistant"
    ):
        return None
    if _canonicalize_for_prefix_compare(
        current_messages[: n - 1]
    ) != _canonicalize_for_prefix_compare(previous_original_messages[: n - 1]):
        return None
    prev_blocks = _canonicalize_for_prefix_compare(prev_reply).get("content")
    cur_blocks = _canonicalize_for_prefix_compare(cur_reply).get("content")
    if not isinstance(prev_blocks, list) or not isinstance(cur_blocks, list):
        return None
    if [_block_identity(b) for b in prev_blocks] != [_block_identity(b) for b in cur_blocks]:
        return None
    return (
        copy.deepcopy(previous_forwarded_messages[: n - 1] + [cur_reply]),
        copy.deepcopy(current_messages[n:]),
    )


def classify_history_relation(
    current_messages: list[dict[str, Any]],
    previous_messages: list[dict[str, Any]],
) -> HistoryRelation:
    """Return the canonical cross-turn relationship for two raw histories.

    The canonical projection may drop a whole directive-only message.  Refuse
    classification when that would shift raw message indices: block replay
    always slices the raw lists and must never consume a canonical index as a
    raw one.
    """
    if not current_messages or not previous_messages:
        return HistoryRelation(RELATION_DIVERGED)
    current = _lineage_snapshot(_canonicalize_for_prefix_compare(current_messages))
    previous = _lineage_snapshot(_canonicalize_for_prefix_compare(previous_messages))
    prefix_len = len(previous_messages)
    if len(previous) != prefix_len:
        return HistoryRelation(RELATION_DIVERGED)
    if len(_canonicalize_for_prefix_compare(current_messages[:prefix_len])) != prefix_len:
        return HistoryRelation(RELATION_DIVERGED)
    return _classify_history_canonical(current, previous)


def cache_key_tools(tools: Any) -> Any:
    """The Anthropic ``tools`` that count toward the prompt-cache key.

    A ``defer_loading`` tool is kept out of the prompt until the model loads
    it, so adding one to ``tools`` leaves the cached prefix readable. Claude
    Code appends every tool its ToolSearch loads to ``tools``, still marked
    deferred; counting those would start a new lineage at frozen=0 after each
    load and re-run the whole history. Every other tool, and a tool whose
    ``defer_loading`` is cleared, still counts. The Anthropic handler decides
    when to apply this (first-party upstream, ``HEADROOM_DEFERRED_TOOL_AFFINITY``).
    """
    if not isinstance(tools, list):
        return tools
    return [t for t in tools if not (isinstance(t, dict) and t.get("defer_loading"))]


# Claude Code's per-request attribution block, sent as the first ``system`` text block.
_CLAUDE_CODE_ATTRIBUTION_PREFIX = "x-anthropic-billing-header:"
# The line is about a hundred characters; a longer one is not read past this.
_CLAUDE_CODE_ATTRIBUTION_CHARS = 512


def _claude_code_attribution(system: Any) -> str | None:
    """The fields of Claude Code's attribution block, or None when there is none.

    Only the leading ``system`` block counts, and only when it is a text block
    that starts with the header: a later block with the same text is part of
    the prompt itself.
    """
    if not isinstance(system, list) or not system:
        return None
    first = system[0]
    if (
        isinstance(first, dict)
        and first.get("type") == "text"
        and isinstance(first.get("text"), str)
        and first["text"].startswith(_CLAUDE_CODE_ATTRIBUTION_PREFIX)
    ):
        start = len(_CLAUDE_CODE_ATTRIBUTION_PREFIX)
        return str(first["text"][start : start + _CLAUDE_CODE_ATTRIBUTION_CHARS])
    return None


def session_key_system(system: Any) -> Any:
    """The Anthropic ``system`` prompt as it identifies a conversation.

    Claude Code sends a per-request attribution block as the first ``system``
    text block (``x-anthropic-billing-header: cc_version=...; cc_entrypoint=...;``).
    Its fields change between turns of one conversation: a turn started by a
    scheduled task carries ``cc_workload=cron;``, the next one does not. Those
    turns still read the conversation's cached prefix, so the block is request
    metadata, not conversation identity. Counting it would give such a turn a new
    session id and a fresh lineage at frozen=0, recompress the already-cached
    history and re-write the prompt cache, and the next normal turn flips back
    the same way. Only the leading block is dropped, and only when it is a text
    block that starts with that header: a later block with the same text is
    part of the prompt itself, and a string ``system`` and every other block still count.
    """
    return system[1:] if _claude_code_attribution(system) is not None else system


def claude_code_launch(system: Any) -> tuple[str | None, str | None]:
    """How Claude Code says it was started, from its attribution block.

    Returns the block's ``cc_entrypoint`` and ``cc_workload`` values as sent
    (``cli`` for an interactive session, ``sdk-cli`` for a headless one,
    ``cron`` on a turn a scheduled task started), each None when the field or
    the whole block is absent. Nothing else on the line is returned. The values
    are the caller's own text: validate them before storing or sending.
    """
    line = _claude_code_attribution(system)
    if line is None:
        return None, None
    fields: dict[str, str] = {}
    for part in line.split(";"):
        name, sep, value = part.partition("=")
        if sep:
            fields.setdefault(name.strip(), value.strip())
    return fields.get("cc_entrypoint"), fields.get("cc_workload")


def segment_fingerprint(value: Any) -> str:
    """Stable hash for non-message provider cache-key segments.

    Cache-control placement and transport annotations are deliberately ignored;
    semantic tool/model/thinking changes remain visible.  It hashes what it is
    given, so callers pass only what the provider keys its cache on (for
    Anthropic tools, :func:`cache_key_tools`).  The hash is affinity metadata
    only and is never used to reconstruct or forward request content.
    """
    canonical = _lineage_snapshot(_canonicalize_for_prefix_compare(value))
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()[:24]


def extract_cache_stable_delta(
    current_messages: list[dict[str, Any]],
    previous_original_messages: list[dict[str, Any]] | None,
    previous_forwarded_messages: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Return ``(stable_forwarded_prefix, appended_delta_messages)`` when the current
    request append-only-extends the previous one, else ``None``.

    Provider-agnostic delta engine for cache mode. "Append-only" is decided by comparing
    the *canonicalized* prefix (:func:`_canonicalize_for_prefix_compare`, which ignores
    per-turn transport / cache-directive / client-annotation noise across
    Anthropic / OpenAI / Bedrock and the common clients), so a moved cache marker or
    shape churn does not spuriously collapse cache mode to raw forwarding. On a match the
    caller replays the byte-identical previously-forwarded prefix and compresses ONLY the
    appended delta.

    This is a COMPARISON + slice only: the returned prefix is the previously-forwarded
    bytes verbatim and the delta is the raw appended messages — never a rebuild from the
    canonical projection — so the projection dropping non-semantic fields is safe.

    A previous request that ended in a ``role:"system"`` reminder the client has since
    replaced also qualifies: its forwarded bytes are replayed without that reminder
    (``HEADROOM_TRANSIENT_SYSTEM_LINEAGE=0`` disables this).
    """
    if not previous_original_messages or previous_forwarded_messages is None:
        return None
    relation = classify_history_relation(current_messages, previous_original_messages)
    if relation.kind == RELATION_DIVERGED:
        return _replaced_system_tail_delta(
            current_messages, previous_original_messages, previous_forwarded_messages
        ) or _client_rewrote_reply_delta(
            current_messages, previous_original_messages, previous_forwarded_messages
        )
    if relation.kind not in (RELATION_EXACT, RELATION_MESSAGE_APPEND):
        # A same-message block append needs a block-level splice in
        # ``overlay_cached_prefix``; slicing only whole messages would silently
        # discard its new blocks.  Rewritten tails are not append-only deltas.
        return None
    prefix_len = len(previous_original_messages)
    return (
        copy.deepcopy(previous_forwarded_messages),
        copy.deepcopy(current_messages[prefix_len:]),
    )


def restore_frozen_prefix(
    original_messages: list[dict[str, Any]],
    candidate_messages: list[dict[str, Any]],
    *,
    frozen_message_count: int,
) -> tuple[list[dict[str, Any]], int]:
    """Force the frozen prefix of ``candidate_messages`` to match the original bytes.

    Returns ``(restored_messages, restored_count)``. Messages a transform dropped
    from the prefix are put back; any frozen message it changed is replaced by
    the original. ``restored_count`` is how many prefix messages were restored.
    """
    if frozen_message_count <= 0 or not original_messages:
        return candidate_messages, 0

    frozen = min(frozen_message_count, len(original_messages))
    restored = list(candidate_messages)

    # Defensive: if a transform dropped prefix messages, restore them.
    if len(restored) < frozen:
        return list(original_messages[:frozen]) + restored, frozen

    changed = 0
    for idx in range(frozen):
        if restored[idx] != original_messages[idx]:
            restored[idx] = original_messages[idx]
            changed += 1
    return restored, changed


def overlay_cached_prefix(
    optimized_messages: list[dict[str, Any]],
    current_original_messages: list[dict[str, Any]],
    previous_original_messages: list[dict[str, Any]] | None,
    previous_forwarded_messages: list[dict[str, Any]] | None,
    *,
    confirmed_frozen_count: int | None = None,
) -> list[dict[str, Any]]:
    """Replay a positional, non-inflating cached prefix when it is safe.

    Provider-agnostic cache-safety guard for the freeze path. When a message is
    "frozen", the compression pipeline may emit the agent's ORIGINAL bytes for
    it — but the provider cached whatever we FORWARDED last turn (the compressed
    form). Forwarding the original then mismatches the cached prefix and busts
    the prompt cache from that point (100% of observed misses were this
    ``prefix_change``). This overlays the exact previously-forwarded prefix onto
    the corresponding leading messages so the forwarded prefix stays byte-for-byte
    what the provider hashed for its cache key.

    Safe only when this turn extends the previous turn in a proven positional
    shape: either whole-message append or pure block append inside one message.
    There must be exactly one previous forwarded message per original. Otherwise
    the previous bytes may not correspond to the same positions, so we return
    ``optimized_messages`` unchanged (accept a possible bust rather than forward
    wrong content).

    The optimized and current-original lists must be positionally aligned, and
    compact UTF-8 JSON for the replayed result must not exceed the optimized
    candidate. These bounds prefer a cache miss to corrupting or inflating a
    client's live history.

    ``confirmed_frozen_count`` bounds UNCONDITIONAL replay. Leading positions
    the provider has already confirmed cached (a message count derived from
    ``cache_read_input_tokens``) are always replayed byte-identical: the
    replay source there is exactly what the provider hashed, so changing
    those bytes can only bust the cache. Beyond the floor the size bound
    still arbitrates each turn: a shrinking replay (the pipeline emitted
    original bytes for a frozen message) is repaired, while an inflating one
    (fresh compression improved on the forwarded form) is declined so the
    improvement reaches the wire. When the provider count collapses (cold
    cache, TTL lapse) the floor collapses with it and every accumulated
    improvement lands at once - the natural re-baselining that keeps
    long-session growth bounded (#3026). Callers with no provider-confirmed
    count pass None and keep the fully size-bounded behavior.
    """
    prev_orig = previous_original_messages
    prev_fwd = previous_forwarded_messages
    if not prev_orig or not prev_fwd:
        return optimized_messages
    if len(optimized_messages) != len(current_original_messages):
        logger.debug(
            "overlay: optimized/current-original length mismatch (optimized=%d, current=%d) "
            "— skipping positional cached-prefix replay",
            len(optimized_messages),
            len(current_original_messages),
        )
        return optimized_messages
    n = len(prev_orig)
    # Positional 1:1 correspondence between prev_orig[i] and prev_fwd[i] holds
    # only when last turn forwarded exactly one message per original (the
    # append-only, no-injection shape update_from_response records). If the
    # counts differ, an injected / dropped / merged message shifted the
    # mapping, so replaying prev_fwd[i] at position i could forward the wrong
    # content — bail (leave this turn's output untouched) rather than risk it.
    if len(prev_fwd) != n:
        logger.debug(
            "overlay: forwarded/original count mismatch (prev_fwd=%d, prev_orig=%d) "
            "— skipping cached-prefix replay (possible bust)",
            len(prev_fwd),
            n,
        )
        return optimized_messages

    relation = classify_history_relation(current_original_messages, prev_orig)
    if relation.kind == RELATION_BLOCK_APPEND and relation.message_index is not None:
        message_index = relation.message_index
        if message_index < len(optimized_messages):
            previous_message = prev_fwd[message_index]
            previous_original_message = prev_orig[message_index]
            current_message = optimized_messages[message_index]
            previous_content = (
                previous_message.get("content") if isinstance(previous_message, dict) else None
            )
            previous_original_content = (
                previous_original_message.get("content")
                if isinstance(previous_original_message, dict)
                else None
            )
            current_content = (
                current_message.get("content") if isinstance(current_message, dict) else None
            )
            split = (
                len(previous_original_content)
                if isinstance(previous_original_content, list)
                else -1
            )
            if (
                isinstance(previous_content, list)
                and isinstance(previous_original_content, list)
                and isinstance(current_content, list)
                and len(previous_content) == split
                and len(current_content) >= split
                and _canonicalize_for_prefix_compare(current_content[:split])
                == _canonicalize_for_prefix_compare(previous_original_content)
            ):
                merged = copy.deepcopy(previous_message)
                merged["content"] = copy.deepcopy(previous_content) + copy.deepcopy(
                    current_content[split:]
                )
                logger.debug(
                    "overlay: replayed %d forwarded blocks and appended %d new blocks "
                    "inside message %d",
                    split,
                    len(current_content) - split,
                    message_index,
                )
                replayed = (
                    list(prev_fwd[:message_index])
                    + [merged]
                    + list(optimized_messages[message_index + 1 :])
                )
                if message_index >= max(confirmed_frozen_count or 0, 0):
                    replayed_bytes = _compact_json_bytes(replayed)
                    optimized_bytes = _compact_json_bytes(optimized_messages)
                    if (
                        replayed_bytes is None
                        or optimized_bytes is None
                        or len(replayed_bytes) > len(optimized_bytes)
                    ):
                        logger.debug("overlay: block replay inflated compact JSON — skipping")
                        return optimized_messages
                return replayed
    # Append-only guard on CONTENT ONLY, message-by-message. Replay the
    # previously-forwarded (cached, compressed) bytes for the longest LEADING
    # run of messages that is byte-for-byte (content-canonical) identical to
    # what we forwarded last turn, and stop at the first divergence.
    #
    # This is the cache-safety centerpiece for token mode (which relies solely
    # on this replay; cache mode is already byte-stable by construction). The
    # prior all-or-nothing guard busted the ENTIRE cached prefix the moment any
    # single leading message failed to canonicalize-equal last turn — most
    # commonly the just-added assistant turn, whose client-resent form can
    # differ trivially from the copy we reconstructed and recorded. Stopping at
    # the first divergence instead keeps the (much larger) cache-hit region
    # up to that point and only re-forwards from the changed message onward.
    #
    # Comparison uses the shared canonicalizer (not just cache_control
    # stripping) so it is robust to ALL per-turn transport / annotation churn —
    # cache_control movement (Anthropic), litellm `caller`,
    # provider_specific_fields, streaming `index`, string<->block content shape,
    # etc. Content stability is what the provider's prefix cache actually keys
    # on. Safe by construction: we only replay prev_fwd[k] where
    # current_original[k] canonicalize-equals prev_orig[k], and prev_fwd[k]
    # positionally corresponds to prev_orig[k] (guaranteed by the count check
    # above), so no wrong bytes are ever forwarded.
    limit = min(n, len(current_original_messages))
    k = 0
    while k < limit and _canonicalize_for_prefix_compare(
        current_original_messages[k]
    ) == _canonicalize_for_prefix_compare(prev_orig[k]):
        k += 1
    if k == 0:
        logger.debug(
            "overlay: prefix diverged at message 0 — no cached-prefix replay "
            "(cold prefix or client rewrote history head)"
        )
        return optimized_messages
    if k < n:
        logger.debug(
            "overlay: cached-prefix replay for %d/%d leading messages "
            "(diverged at %d — re-forwarding tail fresh)",
            k,
            n,
            k,
        )
    # Replay the cached (compressed) prefix byte-identical up to the first
    # divergence; keep this turn's freshly-produced output for the rest.
    replayed = list(prev_fwd[:k]) + list(optimized_messages[k:])
    replayed_bytes = _compact_json_bytes(replayed)
    optimized_bytes = _compact_json_bytes(optimized_messages)
    if (
        replayed_bytes is None
        or optimized_bytes is None
        or len(replayed_bytes) > len(optimized_bytes)
    ):
        # Something in the replay is byte-larger than this turn's fresh form:
        # fresh compression improved on already-forwarded bytes. Landing the
        # improvement is only safe OUTSIDE the provider-confirmed prefix -
        # inside it, the improvement would change bytes the provider has
        # already cached and bust the whole suffix. Split at the confirmed
        # floor: replay the confirmed region unconditionally, forward
        # everything beyond it fresh so the improvement reaches the wire.
        floor = min(k, max(confirmed_frozen_count or 0, 0))
        if floor <= 0:
            logger.debug("overlay: replay inflated compact JSON — skipping cached-prefix replay")
            return optimized_messages
        logger.debug(
            "overlay: replay inflated beyond the confirmed floor — replaying %d/%d "
            "confirmed messages, forwarding the rest fresh",
            floor,
            k,
        )
        return list(prev_fwd[:floor]) + list(optimized_messages[floor:])
    return replayed


def _compact_json_bytes(value: Any) -> bytes | None:
    """Return compact JSON bytes, or ``None`` when sizing cannot be proved."""
    try:
        return json.dumps(
            value,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, UnicodeError):
        return None


_STABLE_BOUNDARY_ENV = "HEADROOM_STABLE_BOUNDARY_BREAKPOINT"
_MIN_BLOCKS_FOR_RELOCATION = 20


def _stable_boundary_enabled() -> bool:
    return os.environ.get(_STABLE_BOUNDARY_ENV, "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _breakpoint_index(
    content: list[Any],
    message: dict[str, Any],
    message_index: int,
    previous_forwarded_messages: list[dict[str, Any]] | None,
) -> int:
    """Choose newest for appends, stable-prefix end for rewritten tails."""
    newest = len(content) - 1
    if (
        not previous_forwarded_messages
        or not _stable_boundary_enabled()
        or len(content) < _MIN_BLOCKS_FOR_RELOCATION
        or message_index >= len(previous_forwarded_messages)
    ):
        return newest
    previous = previous_forwarded_messages[message_index]
    if not isinstance(previous, dict):
        return newest
    relation = classify_history_relation([message], [previous])
    if relation.kind != RELATION_BLOCK_REWRITE_TAIL:
        return newest
    logger.debug(
        "cache breakpoint anchored to stable run %d/%d blocks in message %d "
        "(previous=%d, stable_suffix=%d)",
        relation.stable_prefix_blocks,
        relation.current_block_count,
        message_index,
        relation.previous_block_count,
        relation.stable_suffix_blocks,
    )
    return relation.stable_prefix_blocks - 1


def _client_marker_positions(
    client_messages: list[dict[str, Any]],
) -> list[tuple[int, int, dict[str, Any]]]:
    """(message index, block index, marker) for every CLIENT cache_control.

    Block-level, not one-per-message: clients mark multiple blocks within a
    single long message (Claude Code does this on 1-2-message requests with a
    large first message), and the ~20-block lookback applies within a message
    just as it does across messages. Only block-style content carries markers.
    """
    positions: list[tuple[int, int, dict[str, Any]]] = []
    for i, msg in enumerate(client_messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for bi, b in enumerate(content):
            if isinstance(b, dict) and isinstance(b.get("cache_control"), dict):
                positions.append((i, bi, b["cache_control"]))
    return positions


def _nested_sub_blocks(
    messages: list[dict[str, Any]],
) -> list[tuple[int, int, Any, list[Any]]]:
    """(message, block, tool_use_id, sub-blocks) of every block with list content."""
    found = []
    for mi, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for bi, b in enumerate(content):
            inner = b.get("content") if isinstance(b, dict) else None
            if isinstance(inner, list):
                found.append((mi, bi, b.get("tool_use_id"), inner))
    return found


def _client_nested_checkpoint_survives(
    client_messages: list[dict[str, Any]], out: list[dict[str, Any]]
) -> bool:
    """True when a client marker inside a tool result is still on its sub-block outbound.

    A sub-block that compression merged away maps to the last surviving one,
    where the merge and ``prefix_replay._restore_cache_control`` both put its
    marker. A marker the prefix replay restored on another sub-block of the
    same result is an earlier turn's, not the client's current checkpoint.
    """
    # Keyed by position only: a malformed tool_use_id may be an unhashable list.
    outbound = {(mi, bi): (tid, inner) for mi, bi, tid, inner in _nested_sub_blocks(out)}
    for mi, bi, tid, inner in _nested_sub_blocks(client_messages):
        o_tid, o_inner = outbound.get((mi, bi), (None, None))
        if tid != o_tid or not o_inner:
            continue
        for si, sub in enumerate(inner):
            if isinstance(sub, dict) and isinstance(sub.get("cache_control"), dict):
                target = o_inner[min(si, len(o_inner) - 1)]
                if isinstance(target, dict) and isinstance(target.get("cache_control"), dict):
                    return True
    return False


def normalize_message_cache_control(
    messages: list[dict[str, Any]],
    previous_forwarded_messages: list[dict[str, Any]] | None = None,
    client_messages: list[dict[str, Any]] | None = None,
    *,
    place_unmarked: bool = True,
) -> list[dict[str, Any]]:
    """Own message-level cache_control placement so breakpoints stay bounded.

    Two forces pile up cache_control markers turn over turn: clients move the
    breakpoint to the newest message each call, and ``overlay_cached_prefix``
    replays the markers that rode on each turn's then-newest message. Anthropic
    hard-errors at **>4 cache_control blocks total** (system + tools + messages),
    so on a long conversation the accumulation eventually 400s.

    Fix: strip EVERY message-level cache_control, then re-place markers at the
    positions the CLIENT's current request marks (``client_messages``). The
    client's positions are load-bearing, not redundant: Anthropic resolves each
    breakpoint by walking back **at most ~20 content blocks** for a prior cache
    entry, and agentic clients (Claude Code) keep a marker on the previous
    turn's newest message precisely so the new turn's write can chain to the
    old entry. Collapsing to a single newest-block marker breaks that chain
    whenever one turn adds >20 blocks (typical for tool-heavy turns): the
    lookback misses, the entire message history silently re-bills as cache
    creation, and a marker anchored short of the final block leaves the tail
    billing as fully uncached input. Mirroring the client's positions bounds
    accumulation identically (the client manages its own 4-marker budget) while
    preserving its read/write chaining.

    The provider's cache key is message CONTENT, not marker presence (moving
    the breakpoint forward is the documented client pattern and it hits), so
    stripping replay leftovers and re-placing markers never busts. system/tools
    breakpoints live outside ``messages`` and are left untouched.

    Headroom owns WHICH BLOCK carries each marker; the client owns the message
    positions and the marker values, so an explicit ``ttl`` (e.g. ``"1h"``)
    survives per position instead of silently downgrading (#2375). The newest
    position uses stable-run anchoring for proven rewritten tails; earlier
    positions go on their message's last block.

    Without ``client_messages`` (or when the transformed list no longer aligns
    with it), falls back to the legacy single-marker consolidation. Only
    block-style (list) content can carry cache_control; string content is left
    as-is. Returns the input unchanged when there is nothing to normalize.

    ``place_unmarked=False`` is for callers that hand the body back to someone
    else's client (``/v1/compress``): when that client marked no message, its
    caching choice stands and every message marker is stripped, none added.
    """
    changed = False
    out: list[dict[str, Any]] = []
    last_block_idx = -1
    last_marker: dict[str, Any] | None = None
    for i, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            had = False
            for b in content:
                if isinstance(b, dict) and "cache_control" in b:
                    had = True
                    # The newest marker in message order is the client's current
                    # intent (older ones are replay leftovers) — keep it.
                    if isinstance(b["cache_control"], dict):
                        last_marker = b["cache_control"]
            stripped = [
                {k: v for k, v in b.items() if k != "cache_control"} if isinstance(b, dict) else b
                for b in content
            ]
            out.append({**msg, "content": stripped} if had else msg)
            changed = changed or had
            if stripped and isinstance(stripped[-1], dict):
                last_block_idx = i
        else:
            out.append(msg)

    def _place(
        target_idx: int,
        marker: dict[str, Any],
        *,
        anchor: bool,
        block_idx: int | None = None,
        anchor_floor: int = -1,
    ) -> bool:
        msg = out[target_idx]
        content = msg.get("content")
        if not isinstance(content, list) or not content:
            return False
        content = list(content)
        if block_idx is not None and 0 <= block_idx < len(content):
            # Transforms can shift block indices (e.g. a dropped thinking
            # block); a slightly-off placement still lands on a stable block
            # in the same message, which is harmless — markers are not part
            # of the provider's cache key.
            breakpoint_index = block_idx
        elif anchor:
            breakpoint_index = _breakpoint_index(
                content, msg, target_idx, previous_forwarded_messages
            )
            if breakpoint_index <= anchor_floor:
                # Re-anchoring would land on or before an earlier client
                # checkpoint in this message, overwriting its TTL and leaving
                # the final block unmarked: keep the client's final block.
                breakpoint_index = len(content) - 1
        else:
            breakpoint_index = len(content) - 1
        # Anthropic content blocks are dictionaries, but callers can still
        # supply mixed list content. Fall back to the newest block rather than
        # attempting ``**`` on a scalar stable-boundary element, and skip the
        # message entirely when even that is not a dict.
        if not isinstance(content[breakpoint_index], dict):
            breakpoint_index = len(content) - 1
        if not isinstance(content[breakpoint_index], dict):
            return False
        if "cache_control" in content[breakpoint_index]:
            # A client checkpoint was already placed on this block this pass
            # (markers were stripped above); a re-anchored breakpoint landing
            # on it must not overwrite that checkpoint or its TTL.
            return True
        content[breakpoint_index] = {**content[breakpoint_index], "cache_control": dict(marker)}
        out[target_idx] = {**msg, "content": content}
        return True

    # Preferred: mirror the client's marker positions 1:1, block-level. The
    # transform pipeline preserves message count, so index alignment is the
    # invariant; fall back to legacy consolidation if it ever does not hold,
    # or when the client marked nothing (legacy still places one so the
    # prefix caches). The newest client marker keeps stable-run anchoring
    # when the client placed it on its message's final block (intent: "cache
    # through the end"); an explicit mid-message marker is honored verbatim.
    positions = _client_marker_positions(client_messages) if client_messages is not None else []
    if client_messages is not None and len(client_messages) == len(messages):
        if positions:
            placed_any = False
            newest_mi, newest_bi, _ = positions[-1]
            newest_client_content = client_messages[newest_mi].get("content")
            newest_on_final_block = (
                isinstance(newest_client_content, list)
                and newest_bi == len(newest_client_content) - 1
            )
            for mi, bi, marker in positions:
                is_newest = (mi, bi) == (newest_mi, newest_bi)
                if is_newest and newest_on_final_block:
                    earlier_in_message = [b for m, b, _ in positions[:-1] if m == mi]
                    placed = _place(
                        mi, marker, anchor=True, anchor_floor=max(earlier_in_message, default=-1)
                    )
                else:
                    placed = _place(mi, marker, anchor=False, block_idx=bi)
                placed_any = placed or placed_any
            if placed_any or changed:
                return out
            return messages

    if (
        client_messages is not None
        and not positions
        and (not place_unmarked or _client_nested_checkpoint_survives(client_messages, out))
    ):
        # A checkpoint the client put inside a tool_result is still the
        # client's message breakpoint: adding a generated one on top can push
        # the request past the four-breakpoint budget, and the budget guard
        # would then drop the client's nested checkpoint instead. Only while
        # it survives on the same sub-block outbound: a path that
        # stripped it (the cache-mode delta) still needs the generated
        # breakpoint, and a nested marker replayed from an earlier turn's
        # prefix is not the client's current checkpoint.
        return out if changed else messages

    # Legacy: re-place exactly one breakpoint on the last block-style message.
    if last_block_idx >= 0:
        marker = dict(last_marker) if last_marker else {"type": "ephemeral"}
        _place(last_block_idx, marker, anchor=True)
        changed = True
    return out if changed else messages


def messages_can_hit_prompt_cache(messages: Any, *, top_level_marker: bool = False) -> bool:
    """Whether an Anthropic request can read or write a cache entry ending in ``messages``.

    Anthropic writes a cache entry only at a ``cache_control`` breakpoint, for
    the prefix ``tools``, ``system``, ``messages`` up to and including that
    block, and a read walks backward from a breakpoint looking for an entry an
    earlier request wrote. A request with no breakpoint in ``messages`` can
    therefore neither read nor write any entry that covers a message; a
    breakpoint on ``tools`` or ``system`` only caches what comes before every
    message, which no message edit can invalidate.

    A request has a message breakpoint when:

    - the body has a top-level ``cache_control`` (automatic caching marks the
      last cacheable block);
    - a message, or anything inside it, carries ``cache_control``;
    - a message has list content: when the client marks no message,
      :func:`normalize_message_cache_control` places one marker on the last
      block-style message itself.

    So the answer is False only for string-content messages without markers.
    """
    if top_level_marker:
        return True
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if "cache_control" in msg or isinstance(msg.get("content"), list):
            return True
    return False


def mirror_client_message_cache_control(
    messages: list[dict[str, Any]],
    client_messages: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Keep Chat Completions ``cache_control`` exactly where the client put it.

    OpenAI-compatible clients that talk to Anthropic models through a gateway
    (OpenCode via ``@ai-sdk/openai-compatible``, then LiteLLM) mark three kinds
    of holder: the MESSAGE dict — ``{"role": "tool", "content": "...",
    "cache_control": {...}}`` —, the entries of an assistant's ``tool_calls``
    list, which the gateway turns into ``tool_use`` blocks, and the content
    blocks of list-form content (OpenCode V2 sends system, user and tool
    content as text blocks). After ``overlay_cached_prefix`` /
    ``finalize_turn`` replay an earlier turn's forwarded messages, last turn's
    markers ride along with the replayed bytes. A client that moves its
    breakpoint forward each step then forwards one marker more per step, and
    the gateway's translation to Anthropic blocks crosses the limit of four
    (``A maximum of 4 blocks with cache_control may be provided. Found 5``).

    The client's current request is the authority for these markers: on each
    message, each of its ``tool_calls`` and each of its content blocks, drop the
    marker unless the client put one there in this request, in which case copy
    the client's own value (an explicit ``ttl`` survives per position). Only the
    ``cache_control`` keys move; every other byte of the replayed content stays
    what the provider cached.

    Unlike ``normalize_message_cache_control`` this never creates a marker and
    never moves one to a different block: in Chat the system prompt is part of
    ``messages``, so a consolidating fallback would also strip the client's
    system breakpoints. Index alignment is the invariant (the pipeline preserves
    message count and each message's tool calls); where it does not hold, that
    message or list is left unchanged rather than guessing. A replay may also
    bring back an earlier turn's block-form content where the client now sends
    a string (OpenCode does this for older user turns): the client marks no
    block there, so the replayed block markers are dropped.
    """
    if not isinstance(client_messages, list) or len(client_messages) != len(messages):
        return messages
    changed = False
    out: list[dict[str, Any]] = []
    for msg, client in zip(messages, client_messages):
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        new_msg, msg_changed = _mirror_marker(msg, client)
        calls = new_msg.get("tool_calls")
        client_calls = client.get("tool_calls") if isinstance(client, dict) else None
        if (
            isinstance(calls, list)
            and isinstance(client_calls, list)
            and len(calls) == len(client_calls)
        ):
            mirrored = [_mirror_marker(c, cc) for c, cc in zip(calls, client_calls)]
            if any(c for _, c in mirrored):
                new_msg = {**new_msg, "tool_calls": [c for c, _ in mirrored]}
                msg_changed = True
        blocks = new_msg.get("content")
        client_blocks = client.get("content") if isinstance(client, dict) else None
        if isinstance(blocks, list):
            mirrored = _mirror_block_markers(blocks, client_blocks)
            if mirrored is not blocks:
                new_msg = {**new_msg, "content": mirrored}
                msg_changed = True
        out.append(new_msg)
        changed = changed or msg_changed
    return out if changed else messages


def _mirror_block_markers(blocks: list[Any], client_content: Any) -> list[Any]:
    """Give each forwarded content block the client's block marker (or none).

    A client message that marks no block (string content, which a replay may
    bring back in an earlier turn's block form, or unmarked blocks) leaves no
    block marker to keep, so every one is dropped. When the client does mark
    blocks, positions map 1:1 only if the block counts match; otherwise the
    blocks are returned unchanged rather than guessing.
    """
    client_blocks = client_content if isinstance(client_content, list) else []
    client_marks = any(
        isinstance(b, dict) and isinstance(b.get("cache_control"), dict) for b in client_blocks
    )
    if not client_marks:
        client_blocks = [None] * len(blocks)
    elif len(client_blocks) != len(blocks):
        return blocks
    mirrored = [_mirror_marker(b, cb) for b, cb in zip(blocks, client_blocks)]
    if not any(c for _, c in mirrored):
        return blocks
    return [b for b, _ in mirrored]


def _mirror_marker(holder: Any, client_holder: Any) -> tuple[Any, bool]:
    """Give ``holder`` the client's own ``cache_control`` (or none); report change."""
    if not isinstance(holder, dict):
        return holder, False
    client_marker = client_holder.get("cache_control") if isinstance(client_holder, dict) else None
    if isinstance(client_marker, dict):
        if holder.get("cache_control") == client_marker:
            return holder, False
        return {**holder, "cache_control": dict(client_marker)}, True
    if "cache_control" in holder:
        return {k: v for k, v in holder.items() if k != "cache_control"}, True
    return holder, False


class PrefixCacheTracker:
    """Tracks provider prefix cache state across turns in a session.

    Usage:
        tracker = PrefixCacheTracker("anthropic")

        # Before compression (turn 2+):
        frozen = tracker.get_frozen_message_count()
        result = pipeline.apply(messages, model, frozen_message_count=frozen)

        # After API response:
        tracker.update_from_response(
            cache_read_tokens=usage["cache_read_input_tokens"],
            cache_write_tokens=usage["cache_creation_input_tokens"],
            messages=optimized_messages,
            tokenizer=tokenizer,
        )
    """

    def __init__(self, provider: str, config: PrefixFreezeConfig | None = None):
        self.provider = provider
        self.config = config or PrefixFreezeConfig()
        self._cache_ttl_seconds: int | None = None
        # The provider TTL of the latest turn upstream confirmed, and that TTL
        # as of the request being served (snapshotted at fetch). The cached
        # prefix lives on the previous turn's clock: a read restarts the
        # entry's own lifetime. The request's own TTL waits in the pending slot
        # until its response shows it wrote the cache.
        self._last_turn_cache_ttl_seconds: int | None = None
        self._pending_turn_cache_ttl_seconds: int | None = None
        self._prev_cache_ttl_at_fetch: int | None = None
        self._cached_token_count: int = 0
        self._cached_message_count: int = 0
        self._turn_number: int = 0
        self._last_activity: float = time.time()
        # When upstream last confirmed a cache read or write; None until it has.
        # Unlike _last_activity, a rejected request does not move it.
        self._last_cache_activity: float | None = None
        self._last_original_messages: list[dict[str, Any]] = []
        self._last_forwarded_messages: list[dict[str, Any]] = []
        # Non-message cache-key segments (model, system, tools, thinking, TTL)
        # of the last forwarded request, so a miss can be attributed to a
        # change the forwarded messages alone cannot show.
        self._last_key_fingerprint: RequestKeyFingerprint | None = None
        # Set by SessionTrackerStore.resolve_tracker when this lineage was
        # started because the non-message cache key changed under a
        # continuing conversation: the predecessor's (cached tokens, forwarded
        # messages, fingerprint, last activity). Consumed by the first
        # classify_cache_miss, which would otherwise see a silent cold start.
        self._split_predecessor: (
            tuple[int, list[dict[str, Any]], RequestKeyFingerprint | None, float] | None
        ) = None
        # The fingerprint each kept turn's request had, beside _turn_states,
        # so a request that resumes an older turn is diagnosed against that
        # turn's key and not the last sibling's. Digests only, but one per
        # system block and tool (about 14 KB for 80 tools), so equal ones are
        # shared (_shared_fingerprint) and counted in the store's byte budget.
        self._turn_fingerprints: dict[int, RequestKeyFingerprint | None] = {}
        # When each kept turn's response arrived, so a lineage split off an
        # older turn measures idle time from that turn (not persisted; a
        # restored tracker falls back to _last_activity).
        self._turn_activity: dict[int, float] = {}
        # Identity of this conversation lineage for savings accounting (see
        # ``headroom.proxy.conversation_savings``). Random per tracker, so a
        # restored or re-created tracker counts its transcript once more
        # rather than aliasing another conversation.
        self.savings_key: str = os.urandom(8).hex()
        # When a compress session last renewed the CCR entries its transcript
        # points at (see ``CompressionStore.renew``); per replica, not shared.
        self.ccr_renewed_at: float = 0.0
        # The retention that check renewed for; a longer one re-checks at once.
        self.ccr_renewed_for: float = 0.0
        # Idle gap (seconds) of the cached prefix: since the last confirmed cache
        # activity, or the previous turn when there is none. Captured by
        # SessionTrackerStore.get_or_create at fetch time — BEFORE it refreshes
        # _last_activity. Without this snapshot, seconds_since_activity() reads
        # ~0 on every request (the fetch itself bumps the clock), so the
        # net-cost/TTL P_alive gate could never see idle time. The handler reads
        # this and forwards it to the pipeline as `idle_seconds`.
        self._idle_seconds_at_fetch: float = 0.0
        # The latest response reported cache usage and cached nothing (see
        # cache_known_cold). Carried in each turn's state, so a sibling fork
        # that reuses the same turn number cannot overwrite it.
        self._cache_cold: bool = False
        # Turn state after each recent request's response, keyed by the turn
        # SessionTrackerStore issued it. Until a response is recorded, or when
        # none ever is (a rejected request), it is the state the request
        # resumed. A request resumes the state of the turn it extends, so a
        # fork's response never becomes the main line's frozen prefix or replay
        # source.
        self._turn_states: dict[int, tuple[Any, ...]] = {}

        # Session-scoped ReadMaturationManager (Mechanism B), created
        # lazily by the handler when read maturation is enabled. Rides
        # here so it shares the session's affinity and TTL cleanup.
        self.read_maturation_manager: Any = None
        # Set by SessionTrackerStore.load_state: this process has no
        # CompressionCache entries behind the restored prefix yet, and the
        # handler adopts the saved maturation state (validated at load) when it
        # builds the manager.
        self.restored_from_disk = False
        self.restored_maturation_state: dict[str, Any] | None = None
        # Shared-store state (headroom.cache.shared_sessions): the write token
        # this tracker matches ("" when never shared) and the digests of the
        # messages known to be stored with it.
        self.shared_token = ""
        self.shared_digests: frozenset[str] = frozenset()

        # Stats
        self._busts_avoided: int = 0
        self._tokens_preserved: int = 0
        self._compression_foregone_tokens: int = 0

        # Sticky reasoning-drop floor (#4548): on a cold turn the OpenAI reasoning
        # compactor drops non-kept prior turns outright (safe — the cold turn
        # re-caches from scratch). The next warm turn must DROP those same turns
        # again instead of re-Kompressing them, or the forwarded prefix no longer
        # matches the cached cold-turn prefix and the cache misses. This is the
        # highest assistant ordinal dropped + 1, i.e. the count of leading
        # non-kept turns to keep dropped on subsequent warm turns.
        self.reasoning_drop_upto: int = 0

    def cache_known_cold(self) -> bool:
        """True when the turn this request resumed was observed to cache nothing.

        That turn's response reported its prompt-cache usage and both counters
        were zero, so the provider holds no prefix for this conversation. A
        fresh tracker (a new conversation, or one this proxy instance has not
        seen since a restart or behind another instance) and a response
        without cache fields are not evidence either way: False. (The
        Anthropic handler prices a lineage with no record on its own; see
        ``cache_has_record``.)
        """
        state = self._request_turn_state()
        return bool(state[1] <= 0 and len(state) > 6 and state[6])

    def cache_has_record(self) -> bool:
        """True when the turn this request resumed has a recorded response.

        False for a lineage this proxy instance has not seen answered: a new
        conversation, or one whose tracker was lost (a restart without
        ``HEADROOM_PREFIX_STATE_FILE``, another instance, an evicted tracker).
        """
        return bool(self._request_turn_state()[0] > 0)

    def get_frozen_message_count(self) -> int:
        """How many leading messages to skip compression on the next turn.

        Returns 0 on turn 0 (cold start) or if caching is disabled/below threshold.
        """
        turn_number, cached_tokens, cached_messages, *_ = self._request_turn_state()
        if not self.config.enabled:
            return 0
        if turn_number == 0:
            return 0
        if cached_tokens < self.config.min_cached_tokens:
            return 0
        return int(cached_messages)

    def record_cache_activity(
        self, cache_read_tokens: int, cache_write_tokens: int, *, at: float | None = None
    ) -> None:
        """Record cache use as a reply reports it, whether or not its turn completes.

        Zero counts mean use nobody reported, by a stream that started ``at``
        that time and broke: that moves the clock, never the TTL.
        """
        self._last_activity = time.time()
        seen = self._last_activity if at is None else at
        # A concurrent turn may have confirmed later use already.
        self._last_cache_activity = max(seen, self._last_cache_activity or seen)
        if cache_read_tokens + cache_write_tokens > 0:
            self._record_cache_ttl(cache_read_tokens, cache_write_tokens)
            if (requested := self._own_requested_ttl()) is not None:
                requested.recorded_write = bool(requested.recorded_write) or cache_write_tokens > 0
        # Nor is this turn known cold any more, should no response be recorded.
        self._cache_cold = False
        resolved = _resolved_turn.get()
        if resolved is not None and resolved[0] is self:
            state = self._turn_states.get(resolved[1])
            if state is not None:
                self._turn_states[resolved[1]] = (*state[:6], False)

    def _own_requested_ttl(self) -> _RequestedCacheTtl | None:
        """What the current request asked of this tracker, if it did."""
        requested = _requested_cache_ttl.get()
        if requested is not None and requested.tracker_key == self.savings_key:
            return requested
        return None

    def _record_cache_ttl(self, cache_read_tokens: int, cache_write_tokens: int) -> None:
        """Record the TTL of the entry this request read or wrote."""
        touched = cache_read_tokens + cache_write_tokens > 0
        # The request's own TTL, not that of a concurrent request on this tracker.
        requested = self._own_requested_ttl()
        ttl = requested.seconds if requested else self._pending_turn_cache_ttl_seconds
        # A read restarts the entry's own lifetime, so a read-only turn keeps
        # the confirmed TTL; a write adds an entry on this request's TTL.
        prev = self._last_turn_cache_ttl_seconds
        if ttl is None:
            self._last_turn_cache_ttl_seconds = None
        elif prev is None or cache_read_tokens == 0:
            if cache_write_tokens > 0 or (prev is None and touched):
                self._last_turn_cache_ttl_seconds = ttl
        elif cache_write_tokens > 0:
            self._last_turn_cache_ttl_seconds = max(prev, ttl)

    def update_from_response(
        self,
        cache_read_tokens: int,
        cache_write_tokens: int,
        messages: list[dict[str, Any]],
        message_token_counts: list[int] | None = None,
        original_messages: list[dict[str, Any]] | None = None,
        key_fingerprint: RequestKeyFingerprint | None = None,
        max_frozen_messages: int | None = None,
        cache_usage_reported: bool = False,
        rejected: bool = False,
    ) -> None:
        """Update tracker with cache metrics from the API response.

        Called after every API call. Computes how many messages to freeze
        on the next turn based on the cache_read_tokens reported.

        Args:
            cache_read_tokens: Tokens read from cache (cache hit portion).
            cache_write_tokens: Tokens written to cache (new cache entries).
            messages: The messages that were sent to the API.
            message_token_counts: Pre-computed token counts per message.
                If None, estimates from content length.
            key_fingerprint: Cache-key segments of the forwarded request
                (``RequestKeyFingerprint.from_request``), kept for the next
                turn's :meth:`classify_cache_miss`.
            max_frozen_messages: Optional upper bound on frozen leading
                messages. Memory-injected turns pass the injected message's
                index so a stripped memory suffix cannot freeze the live user
                message and suppress re-injection on a repeated prompt.
            cache_usage_reported: The response carried the prompt-cache
                counters (zeros included), so zero/zero means nothing was
                cached rather than that the counters are missing.
            rejected: Upstream refused the request, so it touched no entry,
                whatever the counts (missing, or inferred from the prompt) say.
        """
        self._last_activity = time.time()
        # Missing counters say nothing about the cache: count the turn as use,
        # erring toward warm. Reported zeros touched no entry.
        if not rejected:
            if cache_read_tokens + cache_write_tokens > 0 or not cache_usage_reported:
                self._last_cache_activity = self._last_activity
            requested = self._own_requested_ttl()
            recorded_write = requested.recorded_write if requested else None
            # Use recorded when it was reported keeps its place in time: a
            # concurrent turn may have confirmed a newer TTL since.
            if recorded_write is None or (cache_write_tokens > 0 and not recorded_write):
                self._record_cache_ttl(cache_read_tokens, cache_write_tokens)
        self._turn_number += 1
        self._cache_cold = bool(
            cache_usage_reported and cache_read_tokens + cache_write_tokens == 0
        )
        self._remember_messages(original_messages or messages, messages)
        self._last_key_fingerprint = self._shared_fingerprint(key_fingerprint)
        self._split_predecessor = None

        # Compute total cached tokens (read + write = what's in cache now)
        total_cached = cache_read_tokens + cache_write_tokens

        if total_cached == 0:
            self._cached_token_count = 0
            self._cached_message_count = 0
            self._record_turn_state()
            return

        # Estimate per-message token counts if not provided
        if message_token_counts is None:
            message_token_counts = self._estimate_message_tokens(messages)

        # Walk messages from the start, accumulating tokens until we exceed
        # the cached amount. All messages within the cached prefix are frozen.
        accumulated = 0
        frozen_count = 0
        for i, tok_count in enumerate(message_token_counts):
            accumulated += tok_count
            if accumulated <= total_cached:
                frozen_count = i + 1
            else:
                break
        if max_frozen_messages is not None:
            frozen_count = min(frozen_count, max(int(max_frozen_messages), 0))

        self._cached_token_count = total_cached
        self._cached_message_count = frozen_count
        self._record_turn_state()

        logger.debug(
            "PrefixCacheTracker[%s]: turn=%d, cached=%d tokens, "
            "frozen=%d/%d messages (read=%d, write=%d)",
            self.provider,
            self._turn_number,
            total_cached,
            frozen_count,
            len(messages),
            cache_read_tokens,
            cache_write_tokens,
        )

    def note_unrecorded_cache_use(
        self, cache_tokens: int, cache_usage_reported: bool = False
    ) -> None:
        """Record the cache outcome of a turn whose snapshot is skipped.

        The handlers skip ``update_from_response`` when injected memory cannot
        be stripped from the forwarded messages. The turn keeps the state it
        resumed, messages included, and takes only its cold mark from the
        response: cold when both counters were reported and are zero
        (``cache_usage_reported``), otherwise not cold, whether the cache was
        used or the counters are missing. A cold turn also drops the resumed
        cached counts, since the provider holds no prefix any more.

        The state is recorded even when nothing changed. Otherwise the next
        request would continue from the live state, which may be a sibling's.
        """
        cold = bool(cache_usage_reported and cache_tokens <= 0)
        if not cold and cache_tokens <= 0:
            # Missing counters count as use, as in ``update_from_response``.
            self.record_cache_activity(0, 0)
        turn, cached_tokens, cached_messages, *rest = self._request_turn_state()[:6]
        if cold:
            cached_tokens = cached_messages = 0
            self._cached_token_count = self._cached_message_count = 0
        self._cache_cold = cold
        state = (turn, cached_tokens, cached_messages, *rest, cold)
        resolved = _resolved_turn.get()
        if resolved is not None and resolved[0] is self and resolved[1] in self._turn_states:
            self._turn_states[resolved[1]] = state

    def note_unrecorded_key(self, key_fingerprint: RequestKeyFingerprint | None) -> None:
        """Keep the cache key of a response whose snapshot is not recorded.

        The handlers skip ``update_from_response`` when injected memory cannot
        be stripped from the forwarded messages. Without this, the next miss
        would be blamed on the same key change again.
        """
        self._last_key_fingerprint = self._shared_fingerprint(key_fingerprint)
        self._split_predecessor = None
        # The turn's state is kept too (``note_unrecorded_cache_use``), and a
        # request that resumes it takes the key recorded with it.
        resolved = _resolved_turn.get()
        if resolved is not None and resolved[0] is self and resolved[1] in self._turn_states:
            self._turn_fingerprints[resolved[1]] = self._last_key_fingerprint
            self._turn_activity[resolved[1]] = time.time()

    def get_last_original_messages(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._request_turn_state()[3])

    def get_last_forwarded_messages(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._request_turn_state()[4])

    def _turn_state(self) -> tuple[Any, ...]:
        return (
            self._turn_number,
            self._cached_token_count,
            self._cached_message_count,
            self._last_original_messages,
            self._last_forwarded_messages,
            self.reasoning_drop_upto,
            self._cache_cold,
        )

    def _request_turn_state(self) -> tuple[Any, ...]:
        """The state this request resumed at resolve time, else the current one.

        A handler may read after an ``await`` (OpenAI's overlay runs after
        compression), by which time a sibling request on this lineage may have
        resumed a different turn.
        """
        resolved = _resolved_turn.get()
        if resolved is not None and resolved[0] is self and resolved[2] is not None:
            return resolved[2]
        return self._turn_state()

    def _record_turn_state(self) -> None:
        """Remember this response's state under the turn that sent it."""
        resolved = _resolved_turn.get()
        if resolved is not None and resolved[0] is self:
            if resolved[1] in self._turn_states:
                state = self._turn_state()
                # Keep writes associated with the resolved request's floor,
                # not a sibling fork that mutated the live value (#4548).
                if resolved[2] is not None and len(resolved[2]) > 5:
                    mutable_state = list(state)
                    mutable_state[5] = resolved[2][5]
                    state = tuple(mutable_state)
                self._turn_states[resolved[1]] = state
                self._turn_fingerprints[resolved[1]] = self._last_key_fingerprint
                self._turn_activity[resolved[1]] = time.time()
            # The request has its response; later reads see the current state.
            _resolved_turn.set((self, resolved[1], None))

    def _resume_turn(self, turn: int | None) -> None:
        """Continue from ``turn``'s response, not whichever response came last.

        A turn with no response recorded resumes the state it started from. One
        with no state at all (restored from an older state file) leaves the
        current state standing.
        """
        if turn is None:
            return
        state = self._turn_states.get(turn)
        if state is not None:
            (
                self._turn_number,
                self._cached_token_count,
                self._cached_message_count,
                self._last_original_messages,
                self._last_forwarded_messages,
                self.reasoning_drop_upto,
            ) = state[:6]
            self._cache_cold = bool(state[6]) if len(state) > 6 else False
            self._last_key_fingerprint = self._turn_fingerprints.get(turn)

    def _shared_fingerprint(
        self, fingerprint: RequestKeyFingerprint | None
    ) -> RequestKeyFingerprint | None:
        """An equal fingerprint this tracker already keeps, else ``fingerprint``.

        Consecutive turns of a conversation usually share every segment, so
        the kept turns point at one object instead of a copy each.
        """
        if fingerprint is None:
            return None
        for kept in (self._last_key_fingerprint, *self._turn_fingerprints.values()):
            if kept is not None and kept is not fingerprint and kept == fingerprint:
                return kept
        return fingerprint

    def _predecessor_state(
        self, turn: int | None
    ) -> tuple[int, list[dict[str, Any]], RequestKeyFingerprint | None, float]:
        """(cached tokens, forwarded messages, fingerprint, last activity) of ``turn``.

        What ``turn`` resumed when it has no recorded response. The live state
        when it has none at all (restored from an older state file).
        """
        state = self._turn_states.get(turn) if turn is not None else None
        if state is None:
            return (
                self._cached_token_count,
                self._last_forwarded_messages,
                self._last_key_fingerprint,
                self._last_activity,
            )
        return (
            state[1],
            state[4],
            self._turn_fingerprints.get(turn),  # type: ignore[arg-type]
            self._turn_activity.get(turn, self._last_activity),  # type: ignore[arg-type]
        )

    def _request_key_fingerprint(self) -> RequestKeyFingerprint | None:
        """The cache-key fingerprint of the turn this request resumed."""
        resolved = _resolved_turn.get()
        snapshot = _resolved_key_fingerprint.get()
        if (
            resolved is not None
            and resolved[0] is self
            and snapshot is not None
            and snapshot[0] is self
            and snapshot[1] == resolved[1]
        ):
            fingerprint: RequestKeyFingerprint | None = snapshot[2]
            return fingerprint
        return self._last_key_fingerprint

    def request_reasoning_drop_floor(self) -> int:
        """Return the sticky reasoning-drop floor for this request's resolved turn."""
        return int(self._request_turn_state()[5])

    def raise_reasoning_drop_floor(self, floor: int) -> None:
        """Raise the sticky reasoning-drop floor for this request.

        A cold turn's drop must survive into the response recorded for this
        request, without letting a sibling fork's live mutation leak in.
        Updates the live floor (never shrinking it) and the resolved request's
        turn snapshot so response recording persists the deliberate increase.
        """
        floor = int(floor)
        self.reasoning_drop_upto = max(self.reasoning_drop_upto, floor)
        resolved = _resolved_turn.get()
        if resolved is not None and resolved[0] is self and resolved[2] is not None:
            state = list(resolved[2])
            if len(state) > 5:
                state[5] = max(int(state[5]), floor)
                _resolved_turn.set((self, resolved[1], tuple(state)))
                # So a retry drops the same turns if this request is never answered.
                if resolved[1] in self._turn_states:
                    self._turn_states[resolved[1]] = tuple(state)

    def record_returned(
        self,
        original_messages: list[dict[str, Any]],
        returned_messages: list[dict[str, Any]],
    ) -> None:
        """Record the compressed form handed back to a compress-only caller.

        Sidecar mode (session-aware ``/v1/compress``): Headroom does not
        forward upstream, but whatever it RETURNS is what the caller forwards
        — the same fact ``update_from_response`` records in proxy mode, just
        captured at return time instead of send time. Only the transcript
        snapshots and the activity clock move here; frozen-prefix counts are
        left untouched because no provider response has confirmed anything
        yet — they advance when the caller relays usage via ``/v1/usage``
        (``update_from_response``), or stay at their conservative local value.
        """
        self._last_activity = time.time()
        self._remember_messages(original_messages, returned_messages)

    def _remember_messages(
        self, original: list[dict[str, Any]], forwarded: list[dict[str, Any]]
    ) -> None:
        """Keep this turn's messages for next turn's replay; no copy is kept in
        replay mode (``HEADROOM_PREFIX_MODE=replay``), which recomputes them, or
        in ``HEADROOM_STATE=none``."""
        from headroom.paths import retains_content

        if prefix_replay_enabled() or not retains_content():
            self._last_original_messages = []
            self._last_forwarded_messages = []
            return
        self._last_original_messages = copy.deepcopy(original)
        self._last_forwarded_messages = copy.deepcopy(forwarded)

    def resolved_cache_ttl_seconds(self) -> int:
        """Effective prompt-cache lifetime for this session's provider."""
        if self.config.cache_ttl_seconds is not None:
            return self.config.cache_ttl_seconds
        return _PROVIDER_CACHE_TTL_SECONDS.get(self.provider, 300)

    def classify_cache_miss(
        self,
        cache_read_tokens: int,
        current_forwarded_messages: list[dict[str, Any]],
        idle_seconds: float | None = None,
        *,
        key_fingerprint: RequestKeyFingerprint | None = None,
        cache_write_tokens: int = 0,
        model: str | None = None,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
    ) -> CacheMissAttribution:
        """Attribute *this turn's* cache outcome: hit, TTL lapse, or prefix change.

        Call this BEFORE :meth:`update_from_response` — it reads the state
        captured from the *previous* turn (``_cached_token_count``,
        ``_last_forwarded_messages``, ``_last_activity``), all of which
        ``update_from_response`` overwrites.

        ``key_fingerprint`` is this request's
        :class:`~headroom.cache.miss_forensics.RequestKeyFingerprint`. With it,
        a miss is also diagnosed across the whole cache key (model, tools,
        speed, system, tool_choice, thinking, output_config, TTL), not only the
        forwarded messages, and a changed system prompt or tool list counts as
        ``prefix_change`` with the segment named in ``cause`` /
        ``cause_detail`` (#1309). ``cache_write_tokens`` is priced at
        ``model``'s cache-write rates (per TTL when the response split it into
        ``cache_write_5m_tokens`` / ``cache_write_1h_tokens``) as what the miss
        cost to rewrite.

        Attribution only fires when the previous turn left a cacheable prefix
        (``_cached_token_count > 0``); with nothing to miss against the turn
        is reported as ``cold_start`` with ``is_miss=False``. One exception: a
        lineage :class:`SessionTrackerStore` split off because the cache key
        changed under a continuing conversation (tools, model, tool_choice,
        thinking, output_config, or the system prompt within one session id)
        has no turn of its own yet, and its first turn is measured against the
        predecessor's cached prefix. A zero read there is a miss, where it used
        to be a ``cold_start``; it is counted in the miss totals.

        When a hit was expected but ``cache_read_tokens == 0``:

        * If the idle gap since the last turn exceeded the provider cache TTL,
          the cache entry had already lapsed — ``ttl_expiry``. **TTL wins ties:**
          once the entry expired, a coincident prefix change is moot (the issue
          asks "should I move 5m → 1h?", which only the TTL signal answers).
        * Otherwise, if the forwarded prefix changed versus last turn, the new
          bytes couldn't match the cached prefix — ``prefix_change``.
        * If neither signal fires (stable prefix, within TTL) we can't explain
          it from local state — ``unknown`` (e.g. provider-side eviction).

        A partial read (``0 < cache_read_tokens``) counts as a hit here; the
        existing model-aware bust detection in PrometheusMetrics already covers
        partial-invalidation accounting, and double-counting it as a "miss"
        would muddy the 5m-vs-1h signal this method exists to provide.

        Returns a :class:`CacheMissAttribution`; ``is_miss`` is False for hits
        and cold starts.
        """
        ttl = self.resolved_cache_ttl_seconds()
        # The turn this request resumed, not whichever sibling answered last.
        resumed = self._request_turn_state()
        expected = resumed[1]
        previous_messages: list[dict[str, Any]] = resumed[4]
        previous_fingerprint = self._request_key_fingerprint()

        # A lineage the store split off because the cache key changed (tools,
        # model, thinking, system prompt) has no turn of its own yet, but its
        # predecessor's prefix is what the provider had cached: a miss here is
        # that key change, not a cold start (#1309).
        split = self._split_predecessor
        after_split = False
        if expected <= 0 and split is not None and split[0] > 0 and cache_read_tokens <= 0:
            after_split = True
            expected, previous_messages, previous_fingerprint, last_activity = split
            if idle_seconds is None:
                idle_seconds = max(0.0, time.time() - last_activity)
        if idle_seconds is None:
            idle_seconds = self.seconds_since_activity()
        # The prefix lives as long as the longest TTL its checkpoints asked
        # for: a 1h breakpoint keeps it past the 5m default (#1309 review).
        from headroom.cache.miss_forensics import RequestKeyFingerprint as _Fingerprint

        asked = (previous_fingerprint or _Fingerprint())._max_ttl_with(previous_messages)
        ttl = max(ttl, _TTL_LABEL_SECONDS.get(asked or "", 0))

        # Nothing was cached last turn → cold start, not a miss.
        if expected <= 0:
            return CacheMissAttribution(
                is_miss=False,
                reason=MISS_COLD_START,
                idle_seconds=idle_seconds,
                cache_ttl_seconds=ttl,
                expected_cached_tokens=expected,
                cache_read_tokens=cache_read_tokens,
            )

        # We expected a hit. A non-zero read means the prefix cache worked.
        if cache_read_tokens > 0:
            return CacheMissAttribution(
                is_miss=False,
                reason="hit",
                idle_seconds=idle_seconds,
                cache_ttl_seconds=ttl,
                expected_cached_tokens=expected,
                cache_read_tokens=cache_read_tokens,
            )

        # Full miss on a prefix we expected cached. Attribute it.
        ttl_exceeded = idle_seconds > ttl
        messages_changed = not self._forwarded_prefix_stable(
            current_forwarded_messages, previous_messages
        )

        from headroom.cache.miss_forensics import MissCause, diagnose

        try:
            cause = diagnose(
                previous_fingerprint,
                key_fingerprint,
                previous_messages=previous_messages,
                current_messages=current_forwarded_messages,
                rewrite_tokens=cache_write_tokens,
                model=model,
                rewrite_5m_tokens=cache_write_5m_tokens,
                rewrite_1h_tokens=cache_write_1h_tokens,
            )
        except Exception:
            # A diagnostic must never break the turn's accounting.
            logger.debug("PrefixCacheTracker: miss diagnosis failed", exc_info=True)
            cause = MissCause(rewrite_tokens=max(0, int(cache_write_tokens or 0)))
        prefix_changed = messages_changed or cause.prefix_changed
        if messages_changed and cause.cause == MISS_UNKNOWN:
            # The kept messages differ, but not in content: a cache_control
            # marker or transport annotation moved. The provider may still have
            # seen other content, since injected memory is stripped from them.
            cause.detail = "messages:no_visible_content_change"

        if ttl_exceeded:
            reason = MISS_TTL_EXPIRY  # TTL wins ties (see docstring)
        elif prefix_changed:
            reason = MISS_PREFIX_CHANGE
        else:
            reason = MISS_UNKNOWN

        return CacheMissAttribution(
            is_miss=True,
            reason=reason,
            idle_seconds=idle_seconds,
            cache_ttl_seconds=ttl,
            expected_cached_tokens=expected,
            cache_read_tokens=cache_read_tokens,
            prefix_changed=prefix_changed,
            ttl_exceeded=ttl_exceeded,
            cause=cause.cause,
            cause_detail=cause.detail or None,
            rewrite_tokens=cause.rewrite_tokens,
            rewrite_usd=cause.rewrite_usd,
            split=after_split,
        )

    def _forwarded_prefix_stable(
        self,
        current_forwarded_messages: list[dict[str, Any]],
        previous_forwarded_messages: list[dict[str, Any]] | None = None,
    ) -> bool:
        """True if last turn's forwarded prefix is still an exact prefix of this turn's.

        The cached prefix is whatever we forwarded last turn. If those exact
        messages still lead the current forwarded list, the bytes the provider
        hashed for its cache key are unchanged, so a miss can't be blamed on
        content. Anything else (a frozen message rewritten, the prefix
        reordered, the list now shorter) counts as a prefix change.
        """
        prev: list[dict[str, Any]] = (
            previous_forwarded_messages
            if previous_forwarded_messages is not None
            else self._request_turn_state()[4]
        )
        if not prev:
            # No recorded prefix to compare — can't claim it changed.
            return True
        if len(current_forwarded_messages) < len(prev):
            return False
        return current_forwarded_messages[: len(prev)] == prev

    def record_bust_avoided(self, tokens_preserved: int, compression_foregone: int) -> None:
        """Record when we chose to preserve cache over compressing."""
        self._busts_avoided += 1
        self._tokens_preserved += tokens_preserved
        self._compression_foregone_tokens += compression_foregone

    def should_force_compress(
        self,
        message_index: int,
        message_tokens: int,
        estimated_compressed_tokens: int,
    ) -> bool:
        """Check if compression savings outweigh cache preservation.

        Returns True if we should bust the cache and compress anyway.
        This happens when compression would save a large fraction of tokens
        AND the savings exceed the cache read discount.
        """
        if message_index >= self._cached_message_count:
            return True  # Not in frozen prefix, always compress

        if message_tokens == 0:
            return False

        savings_fraction = (message_tokens - estimated_compressed_tokens) / message_tokens

        # Would compression savings exceed the cache read discount?
        read_discount = _PROVIDER_READ_DISCOUNT.get(self.provider, 0.5)
        return savings_fraction > read_discount

    @property
    def is_expired(self) -> bool:
        """Check if this tracker has been idle beyond its effective retention."""
        return self.is_expired_for_cache_ttl(None)

    def is_expired_for_cache_ttl(self, cache_ttl_seconds: int | None) -> bool:
        """Check expiry including the longest configured or observed cache lifetime."""
        return (time.time() - self._last_activity) > self.retention_seconds(cache_ttl_seconds)

    def retention_seconds(self, cache_ttl_seconds: int | None = None) -> float:
        """How long this tracker is kept after its last activity: the session
        TTL, or the longest configured or observed cache lifetime plus a margin."""
        observed_ttl = max(
            self._cache_ttl_seconds or 0,
            self.config.cache_ttl_seconds or 0,
            cache_ttl_seconds or 0,
        )
        return max(
            self.config.session_ttl_seconds,
            observed_ttl + _CACHE_TTL_CLEANUP_MARGIN_SECONDS if observed_ttl else 0,
        )

    def observe_cache_ttl(self, cache_ttl_seconds: int | None) -> None:
        """Remember the longest provider cache lifetime observed for this lineage."""
        if cache_ttl_seconds is not None:
            self._cache_ttl_seconds = max(self._cache_ttl_seconds or 0, cache_ttl_seconds)

    def seconds_since_activity(self) -> float:
        """Wall-clock seconds since this tracker last saw activity.

        #856 P3b feeds this to the net-cost gate as an idle signal: as it
        approaches the provider's prompt-cache TTL, P_alive decays toward 0.
        Unlike provider cache freshness, tracker cleanup uses the configured
        session floor or the observed cache lifetime plus its cleanup margin.

        Wiring caveat: ``SessionTrackerStore.get_or_create`` refreshes
        ``_last_activity`` on access, so a caller that wants the idle gap
        since the *previous turn's response* must read this before fetching
        the tracker for the current request (or the store must capture it at
        fetch time). ``update_from_response`` is the per-turn activity stamp.
        """
        return max(0.0, time.time() - self._last_activity)

    @property
    def stats(self) -> FreezeStats:
        """Return stats for dashboard/metrics."""
        return FreezeStats(
            busts_avoided=self._busts_avoided,
            tokens_preserved=self._tokens_preserved,
            compression_foregone_tokens=self._compression_foregone_tokens,
            net_benefit_tokens=self._tokens_preserved - self._compression_foregone_tokens,
            frozen_message_count=self._cached_message_count,
            turn_number=self._turn_number,
        )

    @staticmethod
    def _estimate_message_tokens(messages: list[dict[str, Any]]) -> list[int]:
        """Rough token count per message (chars / 3.5).

        Counts text, tool_result content, and tool_use input fields
        for accurate Anthropic-format estimation.
        """
        counts = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                chars = len(content)
            elif isinstance(content, list):
                chars = 0
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    block_type = block.get("type", "")
                    if block_type == "text":
                        chars += len(block.get("text", ""))
                    elif block_type == "tool_result":
                        inner = block.get("content", "")
                        if isinstance(inner, str):
                            chars += len(inner)
                        elif isinstance(inner, list):
                            chars += sum(
                                len(b.get("text", "")) for b in inner if isinstance(b, dict)
                            )
                    elif block_type == "tool_use":
                        inp = block.get("input")
                        if isinstance(inp, str):
                            chars += len(inp)
                        elif isinstance(inp, dict):
                            chars += len(json.dumps(inp, separators=(",", ":")))
                    else:
                        text = block.get("text", "")
                        if text:
                            chars += len(text)
            else:
                chars = 0
            # OpenAI function-calling: the assistant's command lives in the
            # top-level `tool_calls` (or legacy `function_call`) field, NOT in
            # `content` (which is empty/None on a tool-call turn). Anthropic puts
            # the equivalent in a `tool_use` content BLOCK (counted above), but
            # the OpenAI shape was never counted here. That under-counted every
            # tool-based assistant turn to ~0, so the frozen-prefix estimate
            # overshot the real cache boundary and froze the NEWEST delta — which
            # is why OpenAI/Kimi (fireworks) tool harnesses got ~zero compression
            # while text/back-tick harnesses (command in `content`) compressed.
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    chars += len(str(fn.get("name", ""))) + len(str(fn.get("arguments", "")))
            fc = msg.get("function_call")
            if isinstance(fc, dict):
                chars += len(str(fc.get("name", ""))) + len(str(fc.get("arguments", "")))
            # Add overhead for role, block structure, etc.
            chars += 20
            counts.append(max(1, int(chars / 3.5)))
        return counts


def _without_leading_system(chain: list[Any]) -> list[Any]:
    """``chain`` past its leading run of ``role:"system"`` entries."""
    start = 0
    while (
        start < len(chain)
        and isinstance(chain[start], dict)
        and chain[start].get("role") == "system"
    ):
        start += 1
    return chain[start:] if start else chain


def _fingerprints_bytes(fingerprints: Any, skip: Any = ()) -> int:
    """Bytes held by request-key fingerprints, each shared object once.

    Fingerprints and their digests are slotted dataclasses of strings and
    tuples, so ``sys.getsizeof`` over that graph is the real footprint.
    Objects whose ids are in ``skip`` (and what only they reach) are left out.
    """
    seen: set[int] = set(skip)
    stack: list[Any] = list(fingerprints)
    total = 0
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        if isinstance(obj, tuple):
            stack.extend(obj)
        else:
            slots = getattr(type(obj), "__slots__", None)
            if slots and not isinstance(obj, str):
                stack.extend(getattr(obj, name, None) for name in slots)
    return total


def _shared_fingerprint_parts(fingerprint: RequestKeyFingerprint) -> tuple[Any, ...]:
    """Parts of a fingerprint that other trackers' fingerprints may share.

    ``digest_tools`` and the system digests are memoised across requests, so
    every session sending the same catalogue holds one tools tuple and the
    same digest strings.
    """
    return (
        fingerprint.tools,
        *(text for block in fingerprint.system for text in (block.digest, block.stable_digest)),
    )


def _appends_reply(history: list[Any], previous: list[Any]) -> bool:
    """True when ``history``, which extends ``previous``, adds an assistant turn.

    A conversation that continues a recorded request resends it and appends
    the assistant's answer before the next user turn. A request that only
    repeats the recorded history (a fan-out worker with its own system
    prompt and the same opening, a side query over the same messages) or
    appends user turns alone is not that conversation's next turn.
    """
    return any(
        isinstance(entry, dict) and entry.get("role") == "assistant"
        for entry in history[len(previous) :]
    )


def _lineage_snapshot(obj: Any) -> Any:
    """Structural copy of a canonical projection for lineage-chain storage.

    Copies dict/list structure (immutable leaves are shared, so this costs
    structure, not bytes) to isolate the stored chain from downstream in-place
    mutation of the request, and normalizes NaN to a sentinel — ``json.loads``
    accepts bare ``NaN`` and ``NaN != NaN``, so a byte-identical resend would
    otherwise read as a rewritten history on every turn. Values inside opaque
    tool payloads are walked for copying only; no keys are dropped (see
    ``_OPAQUE_PAYLOAD_KEYS``).
    """
    if isinstance(obj, dict):
        return {k: _lineage_snapshot(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_lineage_snapshot(v) for v in obj]
    if isinstance(obj, float) and obj != obj:
        return "\x00nan"
    return obj


def _deref(table: list[Any], refs: list[int]) -> list[Any]:
    """Rebuild a saved message list. Restored lists share message objects,
    which is safe: tracker and lineage lists are never mutated in place."""
    if not all(type(i) is int and 0 <= i < len(table) for i in refs):
        raise ValueError("message reference out of range")
    return [table[i] for i in refs]


def _cold_keys(tracker: PrefixCacheTracker) -> list[int]:
    """The ``_turn_states`` keys whose state observed a cold cache.

    Keyed per state, not per turn number: sibling forks share a turn number,
    and each keeps its own mark. The keys are the turn ids the store issued,
    which a restart keeps.
    """
    return [t for t, s in tracker._turn_states.items() if len(s) > 6 and s[6]]


def _load_cold_marks(meta: dict[str, Any]) -> tuple[bool, set[int]]:
    """The live state's cold mark and the cold ``_turn_states`` keys; a file
    written before they were saved has none cold."""
    keys = meta.get("cold_keys", [])
    state = meta.get("cold_state", False)
    if not isinstance(keys, list) or not isinstance(state, bool):
        raise ValueError("cold marks are malformed")
    return state, {int(t) for t in keys}


def _decode_turn_state(table: list[Any], state: list[Any]) -> tuple[Any, ...]:
    if len(state) >= 6:
        turn, cached_tokens, cached_messages, original, forwarded, drop_upto = state
    else:
        turn, cached_tokens, cached_messages, original, forwarded = state
        drop_upto = 0
    return (
        int(turn),
        int(cached_tokens),
        int(cached_messages),
        _deref(table, original),
        _deref(table, forwarded),
        int(drop_upto),
    )


def seed_restored_compression_cache(tracker: Any, comp_cache: Any) -> None:
    """Seed a token-mode CompressionCache on a tracker's first request after
    :meth:`SessionTrackerStore.load_state`.

    The new process has no cache entries behind the restored prefix, so the
    freeze computed from that cache freezes nothing: the pipeline recompresses
    (and read maturation rewrites) messages the provider cached, and beyond the
    provider-confirmed floor the overlay declines a larger replay. Seeding with
    what was forwarded gives the freeze the pre-restart count.
    """
    if getattr(tracker, "restored_from_disk", False):
        tracker.restored_from_disk = False
        comp_cache.update_from_result(
            tracker.get_last_original_messages(), tracker.get_last_forwarded_messages()
        )


class SessionTrackerStore:
    """Manages PrefixCacheTracker instances across sessions.

    Keyed by session ID (from x-headroom-session-id header or computed hash).
    Within one session id, ``resolve_tracker`` keys trackers by conversation
    lineage so concurrent conversations sharing a fallback id do not thrash
    one tracker's frozen-prefix state (#2085).
    Automatically cleans up expired sessions.
    """

    def __init__(self, default_config: PrefixFreezeConfig | None = None):
        self._trackers: dict[str, PrefixCacheTracker] = {}
        self._default_config = default_config or PrefixFreezeConfig()
        self._last_cleanup: float = time.time()
        self._cleanup_interval: float = 60.0  # Cleanup every 60s
        # Conversation lineages per session id: tracker key -> snapshot of the
        # canonicalized messages of the last request that lineage served. The
        # first lineage lives under the bare session id (single-conversation
        # sessions behave exactly as before); later lineages get unique
        # "<session_id>\x00<n>" keys — NUL cannot appear in an HTTP header
        # value, so a synthetic key can never collide with a client-supplied
        # x-headroom-session-id.
        self._lineages: dict[str, OrderedDict[str, list[Any]]] = {}
        # Exact non-message cache-key affinity per tracker.  Anthropic renders
        # tools before system/messages, so two sub-calls with identical history
        # but different tool profiles must never share frozen-prefix state.
        self._lineage_affinities: dict[str, str | None] = {}
        self._lineage_counter = itertools.count(1)
        # Recent (snapshot, turn) per tracker key, newest first; the newest
        # snapshot is the one in ``_lineages``.
        self._lineage_history: dict[str, deque[tuple[list[Any], int]]] = {}
        self._turn_counter = itertools.count(1)
        # Orders :meth:`replace` (a worker thread) with removals (the loop),
        # so a tracker swapped in never revives one evicted meanwhile.
        self._removal_lock = threading.Lock()
        self._max_bytes = budget_bytes(SESSION_TRACKER_MAX_MB_ENV, DEFAULT_SESSION_TRACKER_MAX_MB)
        self._max_sessions = count_limit(
            SESSION_TRACKER_MAX_SESSIONS_ENV, DEFAULT_SESSION_TRACKER_MAX_SESSIONS
        )
        # tracker key -> (ids of the message lists it holds, approx bytes,
        # parts it may share with other trackers): a tracker is
        # re-measured only after those lists change. Its bytes leave the
        # shared parts out; ``_shared`` counts each of those once.
        self._sizes: dict[str, tuple[tuple[int, ...], int, tuple[Any, ...]]] = {}
        # id of a shared part -> [bytes, trackers holding it].
        self._shared: dict[int, list[int]] = {}
        self._budget_evictions = 0

    def peek(self, session_id: str) -> PrefixCacheTracker | None:
        """Return the live tracker for ``session_id``, else None.

        Never creates: lookup paths that must not leave a footprint (e.g. the
        ``/v1/usage`` unknown-session check, where ``get_or_create`` would let
        a flood of novel ids grow the store unboundedly within each TTL
        window) use this instead of :meth:`get_or_create`.

        A TTL-expired-but-unswept tracker answers None too: the sweep runs
        lazily from get_or_create at 60s granularity, so without this check an
        expired session would keep answering with stale pre-expiry state — and
        a caller that then touched it (``update_from_response`` stamps
        ``_last_activity``) would resurrect the dead tracker indefinitely,
        making the documented 404-on-expired contract nondeterministic.
        """
        tracker = self._trackers.get(session_id)
        if tracker is None or tracker.is_expired:
            return None
        return tracker

    def get_or_create(
        self, session_id: str, provider: str, cache_ttl_seconds: int | None = None
    ) -> PrefixCacheTracker:
        """Get existing tracker or create a new one for this session."""
        tracker = self._trackers.get(session_id)
        if tracker is not None and tracker.is_expired:
            self._discard_tracker(session_id)
            tracker = None
        if tracker is not None:
            # Extend retention before the request-time cleanup sweep.
            tracker.observe_cache_ttl(cache_ttl_seconds)
        self._maybe_cleanup()

        if tracker is not None and session_id in self._trackers:
            # Snapshot the cached prefix's idle gap BEFORE bumping the access clock.
            cached_at = tracker._last_cache_activity
            if cached_at is None:
                cached_at = tracker._last_activity
            tracker._idle_seconds_at_fetch = max(0.0, time.time() - cached_at)
            tracker._last_activity = time.time()
            tracker._prev_cache_ttl_at_fetch = tracker._last_turn_cache_ttl_seconds
            tracker._pending_turn_cache_ttl_seconds = cache_ttl_seconds
            _requested_cache_ttl.set(_RequestedCacheTtl(tracker.savings_key, cache_ttl_seconds))
            self._enforce_budget(keep=session_id)
            return tracker

        self._enforce_budget(keep=session_id)
        tracker = PrefixCacheTracker(provider, self._default_config)
        tracker.observe_cache_ttl(cache_ttl_seconds)
        tracker._idle_seconds_at_fetch = 0.0
        tracker._pending_turn_cache_ttl_seconds = cache_ttl_seconds
        _requested_cache_ttl.set(_RequestedCacheTtl(tracker.savings_key, cache_ttl_seconds))
        self._trackers[session_id] = tracker
        return tracker

    def _tracked_bytes(self) -> int:
        """Approximate bytes the live trackers hold; refreshes ``_sizes``.

        Counts each tracker's latest original/forwarded messages, the older
        turns it keeps for forks (``_turn_states``) and its lineage snapshots,
        each list once. The messages of a split predecessor are shared with the
        tracker they came from while it lives.
        """
        splits = {
            key: tracker._split_predecessor
            for key, tracker in self._trackers.items()
            if tracker._split_predecessor is not None
        }
        split_lists = {id(split[1]) for split in splits.values()}
        sizes: dict[str, tuple[tuple[int, ...], int, tuple[Any, ...]]] = {}
        for key, tracker in self._trackers.items():
            lists = {
                id(messages): messages
                for state in (tracker._turn_state(), *tracker._turn_states.values())
                for messages in (state[3], state[4])
            }
            for snapshot, _ in self._lineage_history.get(key, ()):
                lists[id(snapshot)] = snapshot
            split = splits.get(key)
            if split is not None:
                lists[id(split[1])] = split[1]
            fingerprints = {
                id(fp): fp
                for fp in (
                    tracker._last_key_fingerprint,
                    *tracker._turn_fingerprints.values(),
                    split[2] if split is not None else None,
                )
                if fp is not None
            }
            shared_lists = {i: lists.pop(i) for i in list(lists) if i in split_lists}
            # 0 is no object's id: it separates the shared lists from the rest.
            ids = (*lists, *fingerprints, 0, *shared_lists)
            cached = self._sizes.get(key)
            if cached is None or cached[0] != ids:
                parts = {
                    id(part): part
                    for fp in fingerprints.values()
                    for part in _shared_fingerprint_parts(fp)
                }
                parts.update(shared_lists)
                cached = (
                    ids,
                    sum(approx_bytes(messages) for messages in lists.values())
                    + _fingerprints_bytes(fingerprints.values(), skip=parts),
                    tuple(parts.values()),
                )
            sizes[key] = cached
        shared: dict[int, list[int]] = {}
        for _, _, held in sizes.values():
            for part in held:
                entry = shared.get(id(part))
                if entry is None:
                    known = self._shared.get(id(part))
                    if known is not None:
                        size = known[0]
                    elif isinstance(part, list):
                        size = approx_bytes(part)
                    else:
                        size = _fingerprints_bytes((part,))
                    shared[id(part)] = [size, 1]
                else:
                    entry[1] += 1
        self._sizes = sizes
        self._shared = shared
        return sum(size for _, size, _ in sizes.values()) + sum(size for size, _ in shared.values())

    def _held_bytes(self, key: str) -> int:
        """Bytes dropping tracker ``key`` would free, per the last ``_tracked_bytes``."""
        _, size, parts = self._sizes.get(key, ((), 0, ()))
        return size + sum(
            entry[0]
            for entry in map(self._shared.get, map(id, parts))
            if entry is not None and entry[1] == 1
        )

    def _exempt(self, key: str) -> int:
        """Stop counting tracker ``key``; return the bytes that leaves out.

        A part it shares stays counted while another tracker holds it. Its
        measured size is kept, so the next call does not measure it again.
        """
        left_out = self._held_bytes(key)
        for part in self._sizes[key][2]:
            self._shared[id(part)][1] -= 1
        return left_out

    def _release(self, key: str) -> int:
        """Forget tracker ``key``'s measured size; return the bytes freed."""
        freed = self._held_bytes(key)
        _, _, parts = self._sizes.pop(key, ((), 0, ()))
        for part in parts:
            entry = self._shared.get(id(part))
            if entry is not None:
                entry[1] -= 1
                if entry[1] <= 0:
                    del self._shared[id(part)]
        return freed

    def _enforce_budget(self, keep: str | None) -> None:
        """Drop least recently used trackers until within the byte and session budget.

        ``keep`` (the tracker this request uses) is never dropped. A ``keep``
        that alone exceeds the byte budget, the parts it shares included, is
        left out of the byte count, so it does not empty the store, while the
        other trackers and the parts they hold must still fit the budget.
        Losing a tracker costs cache stability only: that conversation's next
        request starts a fresh tracker, exactly as a new or idle-expired
        session does.
        """
        total = self._tracked_bytes()
        byte_limit = self._max_bytes
        if keep in self._sizes and byte_limit > 0:
            _, private, parts = self._sizes[keep]
            if private + sum(self._shared[id(part)][0] for part in parts) > byte_limit:
                total -= self._exempt(keep)
        admitting = keep is not None and keep not in self._trackers
        over_sessions = len(self._trackers) + admitting - self._max_sessions
        if over_sessions <= 0 and not (byte_limit > 0 and total > byte_limit):
            return
        victims = sorted(
            (tracker._last_activity, key) for key, tracker in self._trackers.items() if key != keep
        )
        evicted = 0
        for _, key in victims:
            if over_sessions <= 0 and not (byte_limit > 0 and total > byte_limit):
                break
            total -= self._release(key)
            self._discard_tracker(key)
            over_sessions -= 1
            evicted += 1
        self._budget_evictions += evicted
        logger.debug(
            "SessionTrackerStore: evicted %d trackers to stay within %d sessions / %d bytes "
            "(%d trackers, ~%d bytes left)",
            evicted,
            self._max_sessions,
            self._max_bytes,
            len(self._trackers),
            total,
        )

    def memory_stats(self) -> ComponentStats:
        """Entry count and approximate bytes for ``/debug/memory``."""
        from headroom.memory.tracker import ComponentStats

        return ComponentStats(
            name="session_tracker",
            entry_count=len(self._trackers),
            size_bytes=self._tracked_bytes(),
            budget_bytes=self._max_bytes or None,
            evictions=self._budget_evictions,
        )

    def _discard_tracker(self, tracker_key: str) -> None:
        """Remove a tracker and any lineage indexes that point to it."""
        with self._removal_lock:
            self._trackers.pop(tracker_key, None)
        self._lineage_history.pop(tracker_key, None)
        for session_id, family in list(self._lineages.items()):
            family.pop(tracker_key, None)
            self._lineage_affinities.pop(tracker_key, None)
            if not family:
                del self._lineages[session_id]

    def resolve_tracker(
        self,
        session_id: str,
        provider: str,
        messages: list[dict[str, Any]] | None = None,
        cache_affinity: str | None = None,
        cache_ttl_seconds: int | None = None,
        partition: str | None = None,
    ) -> PrefixCacheTracker:
        """Resolve the tracker for THIS conversation within a session id (#2085).

        Concurrent conversations often share a fallback session id — same
        model + system prompt covers a Claude Code session together with its
        parallel subagents, or several sessions in one workspace. On a shared
        tracker their interleaved histories cross-contaminate the
        frozen-prefix state: freeze never stabilizes and the provider prompt
        cache is re-written on nearly every call.

        Lineage resolution keys trackers by conversation content instead:
        reuse the tracker whose previous request messages are a prefix of the
        incoming history. It also recognizes a conservative block-level shape
        where a large leading run and two-block identity suffix survive while
        the middle tail is regenerated; all other rewrites start a fresh
        lineage. This keeps #2671's stable cache boundary attached without
        merging unrelated parallel sub-calls. When nothing else matches, an
        Anthropic chain whose trailing ``role:"system"`` reminder the client
        replaced is matched on the history before that reminder
        (``HEADROOM_TRANSIENT_SYSTEM_LINEAGE=0`` disables this).
        Byte-identical histories (templated fan-outs before they diverge)
        intentionally share a tracker: their provider cache line is identical
        too, so sharing is harmless.

        The session id itself is never altered, so session-sticky state keyed
        on it elsewhere (beta headers, CCR/memory registries, the compression
        cache) is unaffected.

        Args:
            session_id: Session identity from :meth:`compute_session_id`.
            provider: Provider name for a newly created tracker.
            messages: The request's original client messages, as captured
                right after the INPUT_RECEIVED pipeline extension and before
                security-scan/hook/image-compression mutation — the same
                snapshot ``update_from_response`` records, so the chain
                compares like against like across turns. ``None``/empty
                (legacy callers, stub stores in tests) falls back to plain
                :meth:`get_or_create`.
            cache_affinity: Stable fingerprint of the provider's non-message
                cache-key segments (model/tools/tool choice/thinking). Lineages
                with different affinity never share a tracker.
            cache_ttl_seconds: Resolved provider cache lifetime for this
                request. It extends this lineage's cleanup retention before
                the periodic sweep.
            partition: Optional per-request scope (e.g. a memory scope digest)
                that the forwarded bytes depend on. Trackers and lineages are
                namespaced by it so two scopes never share replay state; the
                caller's session id stays untouched for session-sticky state.

        Returns:
            The ``PrefixCacheTracker`` for this conversation's lineage.
        """
        from headroom.paths import retains_content

        if partition:
            # NUL cannot appear in an HTTP header, so the synthetic namespace
            # cannot collide with a client-supplied session id.
            session_id = f"{session_id}\x00p:{partition}"

        if (
            not messages
            or not self._default_config.enabled
            or prefix_replay_enabled()
            or not retains_content()
        ):
            # No lineage signal, freeze disabled, replay mode (which keeps no
            # message snapshots) or HEADROOM_STATE=none (a lineage snapshot is
            # the transcript): use the session tracker.
            return self.get_or_create(session_id, provider, cache_ttl_seconds)

        # Defer the sweep until the request has matched its lineage, allowing
        # that tracker to record the provider TTL before cleanup evaluates it.

        # The repo's canonical cross-turn equivalence, shared with the
        # cache-stable delta path: a moved cache breakpoint, string<->block
        # content sugar, or per-turn transport annotations must not read as
        # a rewritten history. Object comparison plus one structural snapshot
        # per request (~1ms on a 2MB history — same order as the handler's
        # existing request deepcopy; no serialization or hashing).
        canon = _canonicalize_for_prefix_compare(messages)
        if not canon:
            # Degenerate: every message projected away (pure directive
            # content) — no lineage signal to match on.
            return self.get_or_create(session_id, provider, cache_ttl_seconds)
        snap = _lineage_snapshot(canon)

        family = self._lineages.setdefault(session_id, OrderedDict())

        # Strict whole-message continuations win first, then pure block appends.
        # Rewritten-tail matches are deliberately last and require a unique best
        # structural score; ambiguity starts a fresh lineage instead of making
        # sibling sub-calls ping-pong one tracker.
        expired_keys = [
            key for key in family if key not in self._trackers or self._trackers[key].is_expired
        ]
        for key in expired_keys:
            family.pop(key, None)
            self._lineage_affinities.pop(key, None)
            self._lineage_history.pop(key, None)
            self._trackers.pop(key, None)
        by_length = sorted(family.items(), key=lambda item: len(item[1]), reverse=True)

        def continuation(
            candidates: list[tuple[str, list[Any], int | None]],
        ) -> tuple[str | None, int | None]:
            for accepted in (
                (RELATION_EXACT, RELATION_MESSAGE_APPEND),
                (RELATION_BLOCK_APPEND,),
            ):
                for key, chain, turn in candidates:
                    if self._lineage_affinities.get(key) != cache_affinity:
                        continue
                    if _classify_history_canonical(snap, chain).kind in accepted:
                        return key, turn
            return None, None

        def latest_turn(key: str) -> int | None:
            history = self._lineage_history.get(key)
            return history[0][1] if history else None

        best_key, best_turn = continuation(
            [(key, chain, latest_turn(key)) for key, chain in by_length]
        )
        if best_key is None:
            # A fork (Claude Code's subagent summary or side query: the
            # history plus one prompt) became a lineage's latest snapshot, so
            # this turn extends the snapshot before it. Resume that turn
            # instead of starting a cold lineage that recompresses history the
            # provider already cached.
            best_key, best_turn = continuation(
                sorted(
                    (
                        (key, chain, turn)
                        for key in family
                        for chain, turn in list(self._lineage_history.get(key, ()))[1:]
                    ),
                    key=lambda item: len(item[1]),
                    reverse=True,
                )
            )

        if best_key is None:
            rewrite_candidates: list[tuple[tuple[int, int, int], str]] = []
            for key, chain in by_length:
                if self._lineage_affinities.get(key) != cache_affinity:
                    continue
                relation = _classify_history_canonical(snap, chain)
                if relation.kind == RELATION_BLOCK_REWRITE_TAIL:
                    rewrite_candidates.append(
                        (
                            (
                                relation.stable_prefix_blocks,
                                relation.stable_suffix_blocks,
                                relation.previous_block_count,
                            ),
                            key,
                        )
                    )
            rewrite_candidates.sort(reverse=True)
            if rewrite_candidates and (
                len(rewrite_candidates) == 1 or rewrite_candidates[0][0] != rewrite_candidates[1][0]
            ):
                best_key = rewrite_candidates[0][1]
            elif (
                not rewrite_candidates
                and provider == "anthropic"
                and _transient_system_lineage_enabled()
            ):
                # Nothing matched as recorded.  A chain whose only change is
                # its replaced trailing system reminder is still this
                # conversation; without it every such turn starts a cold
                # tracker, the confirmed prefix is not replayed, and any
                # recompressed history re-writes the provider cache.  Only a
                # unique longest chain qualifies, so equal-length siblings
                # that differ in their reminder stay separate.
                tail_candidates = [
                    (len(chain), key)
                    for key, chain in by_length
                    if self._lineage_affinities.get(key) == cache_affinity
                    and _extends_past_system_tail(snap, chain)
                ]
                if tail_candidates and (
                    len(tail_candidates) == 1 or tail_candidates[0][0] != tail_candidates[1][0]
                ):
                    best_key = tail_candidates[0][1]

        split_from: tuple[PrefixCacheTracker, int | None] | None = None
        if best_key is None:
            # The conversation continues a lineage whose cache key differs:
            # the non-message key (tools, model, thinking), or the system
            # prompt, which leads ``messages`` here as a role:"system" entry.
            # The provider will miss on the prefix that lineage had cached,
            # and the fresh tracker below would report it as a cold start.
            # Remember the predecessor so the first classify_cache_miss can
            # name the change instead (#1309). The predecessor is the longest
            # recorded history this request extends, and only if the request
            # appends a reply to it (_appends_reply): fan-out workers and side
            # queries that share an opening are not linked, and neither is a
            # shorter, older branch. Only lineages of this session id are
            # searched: without x-headroom-session-id the id hashes model +
            # system, so a change there starts a new session. Older retained
            # turns are searched too: after a fork (a progress summary) became
            # a lineage's latest snapshot, the main conversation extends the
            # turn before it.
            history_only = _without_leading_system(snap)
            retained: list[tuple[str, list[Any], int | None]] = []
            cap = self._default_config.max_lineages_per_session
            # A full family starts no lineage below, so nothing can split.
            for key, latest in by_length if len(family) < cap else ():
                kept = self._lineage_history.get(key)
                if kept:
                    retained.extend((key, chain, turn) for chain, turn in kept)
                else:
                    retained.append((key, latest, None))
            retained.sort(key=lambda item: len(item[1]), reverse=True)
            for key, chain, turn in retained:
                previous = _without_leading_system(chain)
                if _classify_history_canonical(history_only, previous).kind not in (
                    RELATION_EXACT,
                    RELATION_MESSAGE_APPEND,
                ):
                    continue
                candidate = self._trackers.get(key)
                if isinstance(candidate, PrefixCacheTracker) and _appends_reply(
                    history_only, previous
                ):
                    split_from = (candidate, turn)
                break
            if len(family) >= cap:
                # Family is full: over-cap conversations share one overflow
                # tracker instead of evicting an established lineage. Any
                # eviction policy degrades EVERY conversation once the
                # working set exceeds the cap (under round-robin the victim
                # is always the conversation about to arrive), while overflow
                # sharing degrades only the over-cap tail — to exactly the
                # pre-lineage shared-tracker behavior — and established
                # lineages keep their state. A cap <= 0 therefore disables
                # lineage splitting entirely.
                overflow_key = f"{session_id}\x00overflow"
                if overflow_key not in self._trackers:
                    logger.info(
                        "SessionTrackerStore: lineage cap %d reached for session %s; "
                        "over-cap conversations share an overflow tracker (raise "
                        "PrefixFreezeConfig.max_lineages_per_session if this "
                        "workspace genuinely runs more concurrent conversations)",
                        cap,
                        session_id,
                    )
                return self.get_or_create(overflow_key, provider, cache_ttl_seconds)
            if not family:
                # First lineage rides the bare session id; this also adopts a
                # tracker created earlier via plain get_or_create.
                best_key = session_id
            else:
                best_key = f"{session_id}\x00{next(self._lineage_counter)}"

        # Fetch through the public method so test stubs can intercept tracker
        # creation. The selected lineage's TTL is applied before its cleanup
        # sweep, then its snapshot is stamped after the family has been pruned.
        tracker = self.get_or_create(best_key, provider, cache_ttl_seconds)
        # Lookup can evict an expired bare tracker and detach an empty family.
        # Stamp the replacement into the live index, not that detached mapping.
        family = self._lineages.setdefault(session_id, family)
        family[best_key] = snap
        self._lineage_affinities[best_key] = cache_affinity
        if isinstance(tracker, PrefixCacheTracker):  # test stubs keep no turns
            if split_from is not None and tracker._turn_number == 0:
                # Shared, not copied: the predecessor replaces its lists on
                # update and never mutates them in place.
                tracker._split_predecessor = split_from[0]._predecessor_state(split_from[1])
            resumed = best_turn if best_turn is not None else latest_turn(best_key)
            tracker._resume_turn(resumed)
            resumed_at = tracker._turn_activity.get(resumed) if resumed is not None else None
            turn = next(self._turn_counter)
            history = self._lineage_history.setdefault(best_key, deque(maxlen=_LINEAGE_HISTORY))
            branch = next((entry for entry in history if entry[1] == best_turn), None)
            if branch is not None and branch is not history[0]:
                # A fork off an older turn: that turn stays the branch point the
                # next main turn extends, so keep it behind this request rather
                # than let successive forks push it out.
                history.remove(branch)
                history.appendleft(branch)
            history.appendleft((snap, turn))
            live = {t for _, t in history}
            tracker._turn_states = {t: s for t, s in tracker._turn_states.items() if t in live}
            # Kept if no response is recorded, so a retry after a rejection
            # continues from here and not from a sibling that answered since.
            inherited = tracker._turn_state()
            tracker._turn_states[turn] = inherited
            tracker._turn_fingerprints = {
                t: f for t, f in tracker._turn_fingerprints.items() if t in live
            }
            tracker._turn_fingerprints[turn] = tracker._last_key_fingerprint
            tracker._turn_activity = {t: a for t, a in tracker._turn_activity.items() if t in live}
            if resumed_at is not None:
                tracker._turn_activity[turn] = resumed_at
            _resolved_turn.set((tracker, turn, inherited))
            _resolved_key_fingerprint.set((tracker, turn, tracker._last_key_fingerprint))
        return tracker

    def compute_session_id(
        self,
        request: Any,
        model: str,
        messages: list[dict[str, Any]],
    ) -> str:
        """Compute a session ID from the request.

        Priority:
        1. x-headroom-session-id header (explicit)
        2. Hash of (model + system prompt) — stable per conversation

        The system prompt is harvested from the LEADING run of ``role:"system"``
        entries in ``messages`` (everything before the first non-system turn).
        Anthropic carries the system prompt as a top-level ``body["system"]``
        field instead, so its handler prepends that as a synthetic
        ``role:"system"`` message before calling this — otherwise every
        Anthropic conversation on the same model would collapse to one session id
        and their session-sticky state (CCR/memory tools, beta headers, frozen
        prefix) would cross-contaminate.

        Only the leading run counts: agentic clients (Claude Code) interleave
        ``role:"system"`` reminder turns INTO the history as it grows (hook
        output, skills lists, truncation notices). Hashing those would rotate
        the session id mid-conversation, orphaning the prefix tracker and every
        other session-sticky subsystem each time a reminder lands (#2085).
        """
        # Check for explicit session header
        if hasattr(request, "headers"):
            session_header = request.headers.get("x-headroom-session-id")
            if session_header:
                return str(session_header)

        # Fall back to hashing model + the leading system-text run.
        system_parts: list[str] = []
        for msg in messages:
            if msg.get("role") != "system":
                break
            content = msg.get("content", "")
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        system_parts.append(block.get("text", ""))

        system_content = json.dumps(system_parts, ensure_ascii=False, separators=(",", ":"))
        key = f"{model}:{system_content}"
        return hashlib.md5(key.encode()).hexdigest()[:16]  # nosec B324

    def _maybe_cleanup(self) -> None:
        """Remove expired trackers periodically."""
        now = time.time()
        if now - self._last_cleanup < self._cleanup_interval:
            return

        with self._removal_lock:
            expired = [sid for sid, tracker in self._trackers.items() if tracker.is_expired]
            for sid in expired:
                del self._trackers[sid]

        if expired:
            # Keep the lineage index in step with the tracker map.
            for base in list(self._lineages):
                family = self._lineages[base]
                for key in [k for k in family if k not in self._trackers]:
                    del family[key]
                    self._lineage_affinities.pop(key, None)
                    self._lineage_history.pop(key, None)
                if not family:
                    del self._lineages[base]
            logger.debug("SessionTrackerStore: cleaned up %d expired sessions", len(expired))

        self._last_cleanup = now

    @property
    def active_sessions(self) -> int:
        """Number of active session trackers (one per conversation lineage)."""
        return len(self._trackers)

    def save_state(self, path: str) -> int:
        """Write the live trackers to ``path`` for the next process to resume.

        Called on graceful shutdown when ``HEADROOM_PREFIX_STATE_FILE`` is set.
        Without it, a restart leaves every warm conversation with no tracker:
        its next request recompresses the whole history into bytes that differ
        from the prefix the provider cached, and the cache is re-written from
        the first changed message. Newest trackers first, capped at
        ``_PREFIX_STATE_MAX_TRACKERS`` and ``_PREFIX_STATE_MAX_BYTES``; a
        tracker whose messages are not JSON is skipped. Each tracker carries
        the CCR entries its messages reference, so its replayed markers still
        resolve when the CCR backend does not survive the restart (memory).
        Never raises; returns the number of trackers written.
        """
        from headroom.cache.compression_store import get_compression_store
        from headroom.fsutil import write_text
        from headroom.paths import persistence_allowed

        if not persistence_allowed("prefix-cache tracker state"):
            return 0
        sessions = {key: sid for sid, family in self._lineages.items() for key in family}
        live = sorted(
            (item for item in self._trackers.items() if not item[1].is_expired),
            key=lambda item: item[1]._last_activity,
            reverse=True,
        )
        entries: list[str] = []
        ccr: dict[str, str] = {}
        size = 0
        for key, tracker in live[:_PREFIX_STATE_MAX_TRACKERS]:
            try:
                entry = self._encode_tracker(key, tracker, sessions.get(key))
                refs = [h for h in dict.fromkeys(_CCR_HASH_RE.findall(entry)) if h not in ccr]
                records = get_compression_store().export_entries(refs) if refs else []
                payloads = {r["hash"]: json.dumps(r) for r in records}
            except Exception:  # an unsaveable tracker starts cold, as all did before
                continue
            grow = len(entry) + sum(len(p) + 1 for p in payloads.values())
            if size + grow > _PREFIX_STATE_MAX_BYTES:
                continue
            size += grow + 1
            entries.append(entry)
            ccr.update(payloads)
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            # write_text keeps the target's mode, so tighten it in place rather
            # than unlinking: a failed write must leave the last snapshot.
            with contextlib.suppress(FileNotFoundError):
                target.chmod(0o600)
            write_text(
                target,
                f'{{"version":{_PREFIX_STATE_VERSION},"trackers":[{",".join(entries)}],'
                f'"ccr":[{",".join(ccr.values())}]}}',
            )
        except OSError as exc:
            logger.warning("SessionTrackerStore: prefix state not saved to %s: %s", path, exc)
            return 0
        logger.info(
            "SessionTrackerStore: saved %d of %d prefix trackers (%d bytes) to %s",
            len(entries),
            len(self._trackers),
            size,
            path,
        )
        return len(entries)

    def _encode_tracker(self, key: str, tracker: PrefixCacheTracker, session_id: str | None) -> str:
        """One tracker as JSON, each distinct message stored once.

        Successive turns, the lineage snapshots and the original/forwarded
        pairs mostly repeat the same messages, so this keeps the file near one
        copy of each conversation instead of up to eleven.
        """
        meta, table = self._tracker_parts(key, tracker, session_id)
        return f'{{"meta":{json.dumps(meta)},"messages":[{",".join(table)}]}}'

    def _tracker_parts(
        self, key: str, tracker: PrefixCacheTracker, session_id: str | None
    ) -> tuple[dict[str, Any], list[str]]:
        """A tracker as its metadata, whose message lists are indexes into the
        table, and the table: each distinct message once, as JSON."""
        index: dict[str, int] = {}
        memo: dict[int, list[int]] = {}

        def ref(messages: list[Any]) -> list[int]:
            if id(messages) not in memo:
                refs = []
                for message in messages:
                    blob = json.dumps(message)
                    refs.append(index.setdefault(blob, len(index)))
                memo[id(messages)] = refs
            return memo[id(messages)]

        def state(s: tuple[Any, ...]) -> list[Any]:
            return [s[0], s[1], s[2], ref(s[3]), ref(s[4]), s[5]]

        maturation = tracker.read_maturation_manager
        meta = {
            "key": key,
            "session": session_id,
            "affinity": self._lineage_affinities.get(key),
            "provider": tracker.provider,
            "last_activity": tracker._last_activity,
            "last_cache_activity": tracker._last_cache_activity,
            "cache_ttl": tracker._cache_ttl_seconds,
            "last_turn_ttl": tracker._last_turn_cache_ttl_seconds,
            "state": state(tracker._turn_state()),
            "turns": [[t, state(s)] for t, s in tracker._turn_states.items()],
            "history": [[ref(snap), t] for snap, t in self._lineage_history.get(key, ())],
            "maturation": None if maturation is None else maturation.export_state(),
            # Per-state cold marks; the six-field states stay as older
            # readers parse them, and files written before load none cold.
            "cold_keys": _cold_keys(tracker),
            "cold_state": tracker._cache_cold,
        }
        return meta, list(index)

    def load_state(self, path: str) -> int:
        """Resume the trackers :meth:`save_state` wrote, before serving.

        Trackers past their retention are dropped. The file is removed once
        loaded, so a later crash cannot bring back state older than what it
        lost. A missing file is normal; an unreadable or invalid one is logged
        and leaves the store empty. Never raises; returns trackers restored.
        """
        from headroom.paths import persistence_allowed

        # Loading deletes the file, so stateless mode leaves it for a later run.
        if not persistence_allowed("prefix-cache tracker state"):
            return 0
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            restored = self._decode_state(data)
        except FileNotFoundError:
            return 0
        except Exception as exc:  # any bad file must leave boot unaffected
            logger.warning(
                "SessionTrackerStore: ignoring prefix state %s (%s: %s)",
                path,
                type(exc).__name__,
                exc,
            )
            return 0
        try:
            os.remove(path)
        except OSError as exc:
            logger.warning("SessionTrackerStore: could not remove %s: %s", path, exc)
        self._enforce_budget(keep=None)  # a smaller budget than the saving run had
        logger.info(
            "SessionTrackerStore: restored %d of %d prefix trackers from %s",
            restored,
            len(data["trackers"]),
            path,
        )
        return restored

    def _decode_tracker(self, entry: Any, now: float) -> PrefixCacheTracker | None:
        """One :meth:`_encode_tracker` entry as a tracker marked restored, or
        ``None`` when it has expired. Raises on a malformed entry."""
        meta, table = entry["meta"], entry["messages"]
        tracker = PrefixCacheTracker(str(meta["provider"]), self._default_config)
        tracker._last_activity = float(meta["last_activity"])
        tracker.observe_cache_ttl(meta["cache_ttl"])
        last_turn_ttl = meta.get("last_turn_ttl")  # absent in older state files
        if isinstance(last_turn_ttl, int) and not isinstance(last_turn_ttl, bool):
            tracker._last_turn_cache_ttl_seconds = last_turn_ttl
        # Absent in older state files. Those, and an unusable stamp, count from
        # the last request, fixed here so that later requests do not move it.
        cached_at = meta.get("last_cache_activity")
        if (
            isinstance(cached_at, bool)
            or not isinstance(cached_at, (int, float))
            or not 0 <= cached_at <= tracker._last_activity
        ):
            cached_at = tracker._last_activity
        tracker._last_cache_activity = float(cached_at)
        # NaN or a future stamp would never expire.
        if tracker.is_expired or not tracker._last_activity <= now:
            return None
        (
            tracker._turn_number,
            tracker._cached_token_count,
            tracker._cached_message_count,
            tracker._last_original_messages,
            tracker._last_forwarded_messages,
            tracker.reasoning_drop_upto,
        ) = _decode_turn_state(table, meta["state"])
        tracker._cache_cold, cold_turns = _load_cold_marks(meta)
        tracker._turn_states = {
            int(t): (*_decode_turn_state(table, s), int(t) in cold_turns) for t, s in meta["turns"]
        }
        tracker.restored_from_disk = True
        if meta["maturation"] is not None:
            from headroom.transforms.read_maturation import ReadMaturationManager

            tracker.restored_maturation_state = ReadMaturationManager.validate_state(
                meta["maturation"]
            )
        return tracker

    def encode_shared(
        self, key: str, tracker: PrefixCacheTracker
    ) -> tuple[dict[str, Any], list[str]]:
        """``tracker`` for another process (headroom.cache.shared_sessions): its
        metadata and its message table, each distinct message once, as JSON.
        Raises when its messages are not JSON."""
        return self._tracker_parts(key, tracker, None)

    def decode_shared(self, meta: Any, messages: list[Any]) -> PrefixCacheTracker | None:
        """The tracker :meth:`encode_shared` described, marked restored so its
        next turn seeds the compression cache from it; ``None`` when it has
        expired. Raises on malformed input. Does not install it."""
        if not isinstance(meta, dict):
            raise ValueError("tracker metadata is not an object")
        now = time.time()
        # Written on another host: a clock ahead of ours is not a future stamp.
        meta = {**meta, "last_activity": min(float(meta["last_activity"]), now)}
        return self._decode_tracker({"meta": meta, "messages": messages}, now)

    def install(self, key: str, tracker: PrefixCacheTracker) -> None:
        """Make ``tracker`` the one under ``key``. Call on the event loop, which
        owns admission and eviction (see :meth:`install_if_current`). A new key is
        admitted with its own messages counted, so an incoming tracker that
        tips the store over budget evicts older ones, never itself."""
        admitting = key not in self._trackers
        self._trackers[key] = tracker
        if admitting:
            self._enforce_budget(keep=key)

    def install_if_current(
        self, key: str, expected: PrefixCacheTracker, tracker: PrefixCacheTracker
    ) -> bool:
        """Replace ``expected`` under ``key`` with ``tracker``; on the event loop.

        Does nothing, and returns False, when ``key`` no longer maps to
        ``expected``: the session was evicted or replaced since the caller
        read it, and a stale publication must neither re-admit it nor evict
        the trackers admitted since.
        """
        if self._trackers.get(key) is not expected:
            return False
        self._trackers[key] = tracker
        return True

    def replace(self, key: str, current: PrefixCacheTracker, tracker: PrefixCacheTracker) -> bool:
        """Put ``tracker`` under ``key`` only while ``current`` is still the one
        there; ``False`` when it was evicted, expired or replaced meanwhile, so
        a turn that fetched a newer copy never brings an evicted session back
        past the tracker cap. Safe from a worker thread."""
        with self._removal_lock:
            if self._trackers.get(key) is not current:
                return False
            self._trackers[key] = tracker
            return True

    def _decode_state(self, data: Any) -> int:
        """Validate the whole file first, then install it; a bad file installs nothing."""
        from headroom.cache.compression_store import CompressionEntry, get_compression_store

        if data.get("version") != _PREFIX_STATE_VERSION:
            raise ValueError(f"unsupported version {data.get('version')!r}")
        ccr = [CompressionEntry(**record) for record in data["ccr"]]
        trackers: dict[str, PrefixCacheTracker] = {}
        families: dict[str, OrderedDict[str, list[Any]]] = {}
        affinities: dict[str, str | None] = {}
        histories: dict[str, deque[tuple[list[Any], int]]] = {}
        now = time.time()
        # Oldest first, so each family keeps its lineages in creation order.
        for entry in reversed(data["trackers"]):
            meta, table = entry["meta"], entry["messages"]
            tracker = self._decode_tracker(entry, now)
            if tracker is None:
                continue
            key = str(meta["key"])
            trackers[key] = tracker
            history = deque(
                ((_deref(table, snap), int(t)) for snap, t in meta["history"]),
                maxlen=_LINEAGE_HISTORY,
            )
            if not history:
                continue
            histories[key] = history
            if meta["session"] is not None:
                families.setdefault(str(meta["session"]), OrderedDict())[key] = history[0][0]
                affinity = meta["affinity"]
                affinities[key] = None if affinity is None else str(affinity)

        if ccr and trackers:
            # First, so a marker a restored tracker replays resolves from its
            # first request; a failure here still installs no tracker.
            get_compression_store().import_entries(ccr)

        # New turns and lineages must not reuse a restored id.
        turns = [t for h in histories.values() for _, t in h]
        turns += [t for tracker in trackers.values() for t in tracker._turn_states]
        lineage_ns = [
            int(n)
            for _, sep, n in (key.rpartition("\x00") for key in trackers)
            if sep and n.isdecimal()
        ]
        self._turn_counter = itertools.count(max([next(self._turn_counter), *turns]) + 1)
        self._lineage_counter = itertools.count(max([next(self._lineage_counter), *lineage_ns]) + 1)
        self._trackers.update(trackers)
        self._lineage_history.update(histories)
        self._lineage_affinities.update(affinities)
        for session_id, family in families.items():
            self._lineages.setdefault(session_id, OrderedDict()).update(family)
        return len(trackers)
