"""Compression Store for CCR (Compress-Cache-Retrieve) architecture.

This module implements reversible compression: when SmartCrusher compresses
tool outputs, the original data is cached here for on-demand retrieval.

Key insight from research: REVERSIBLE compression beats irreversible compression.
If the LLM needs data that was compressed away, it can retrieve it instantly.

Features:
- Thread-safe in-memory storage with TTL expiration
- BM25-based search within cached content
- Retrieval event tracking for feedback loop
- Automatic eviction when capacity is reached

Usage:
    store = get_compression_store()

    # Store compressed content
    hash_key = store.store(
        original=original_json,
        compressed=compressed_json,
        original_tokens=1000,
        compressed_tokens=100,
        tool_name="search_api",
    )

    # Retrieve later (by hash; always returns the full original content)
    entry = store.retrieve(hash_key)
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ..exceptions import StorageError
from ..log_safety import describe_exception, safe_id
from .backends.memory import entry_bytes
from .memory_budget import budget_bytes

if TYPE_CHECKING:
    from ..memory.tracker import ComponentStats
    from .backends import CompressionStoreBackend

logger = logging.getLogger(__name__)

DEFAULT_CCR_TTL_SECONDS = 1800  # session-scale; override via HEADROOM_CCR_TTL_SECONDS
CCR_TTL_SECONDS_ENV = "HEADROOM_CCR_TTL_SECONDS"
# Byte budget for an in-process backend: original + compressed text held.
CCR_MEMORY_MAX_MB_ENV = "HEADROOM_CCR_MEMORY_MAX_MB"
DEFAULT_CCR_MEMORY_MAX_MB = 256

_RETRIEVAL_LOG_PREVIEW_CHARS = 4096
# How long after a refused write the held-back imported entries wait before
# the next read or write offers them to the backend again.
DEFERRED_RETRY_SECONDS = 5.0
# Previews carry verbatim tool-result content (post-redaction) — source code,
# credentials the redactor does not recognize, customer data. That is not
# something the always-on runtime log should hold, so previews are OFF unless
# an operator turns them on with 1/true/yes/on; the log then records byte
# counts only. (The log file is created owner-only either way — see
# ``headroom/proxy/helpers.py:_OwnerOnlyRotatingFileHandler`` — because other
# switches put request content in the same file. That is a second line of
# defence, not a reason to log the payload.)
PAYLOAD_PREVIEW_ENV = "HEADROOM_LOG_PAYLOAD_PREVIEW"
_SECRET_KEY_VALUE_RE = re.compile(
    r"(?i)\b([A-Z0-9_-]*(?:API[_-]?KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH)[A-Z0-9_-]*)"
    r"(\s*[:=]\s*)([\"']?)([^\"'\s,}]+)"
)
_AUTH_VALUE_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{12,}")
_API_KEY_VALUE_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
# Exactly one CCR marker and nothing else (see ``store`` and #2694, #4266).
_BARE_CCR_MARKER_RE = re.compile(r"<<ccr:[^>\n]+>>")


def _get_env_default_ttl_seconds() -> int:
    raw_value = os.environ.get(CCR_TTL_SECONDS_ENV)
    if raw_value is None or not raw_value.strip():
        return DEFAULT_CCR_TTL_SECONDS

    try:
        ttl_seconds = int(raw_value)
    except ValueError:
        logger.warning(
            "%s must be a positive integer number of seconds, got %r; using %s",
            CCR_TTL_SECONDS_ENV,
            raw_value,
            DEFAULT_CCR_TTL_SECONDS,
        )
        return DEFAULT_CCR_TTL_SECONDS

    if ttl_seconds <= 0:
        logger.warning(
            "%s must be greater than 0, got %s; using %s",
            CCR_TTL_SECONDS_ENV,
            ttl_seconds,
            DEFAULT_CCR_TTL_SECONDS,
        )
        return DEFAULT_CCR_TTL_SECONDS

    return ttl_seconds


def format_retrieval_miss_detail(status: dict[str, Any]) -> str:
    """Return an operator-facing miss reason for CCR retrieval failures."""
    default_ttl = status.get("default_ttl_seconds", DEFAULT_CCR_TTL_SECONDS)
    ttl_seconds = status.get("ttl_seconds", default_ttl)

    if status.get("status") == "expired":
        age_seconds = status.get("age_seconds")
        if isinstance(age_seconds, (int, float)):
            return f"Entry expired (CCR TTL: {ttl_seconds} seconds; age: {age_seconds:.0f} seconds)"
        return f"Entry expired (CCR TTL: {ttl_seconds} seconds)"

    return f"Entry not found (CCR TTL: {default_ttl} seconds)"


def _redact_retrieval_log_payload(payload: str) -> str:
    redacted = _SECRET_KEY_VALUE_RE.sub(r"\1\2\3[REDACTED]", payload)
    redacted = _AUTH_VALUE_RE.sub(r"\1 [REDACTED]", redacted)
    return _API_KEY_VALUE_RE.sub("sk-[REDACTED]", redacted)


def payload_preview_enabled() -> bool:
    """True only when an operator has explicitly opted in. Default: off."""
    raw = os.environ.get(PAYLOAD_PREVIEW_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _payload_for_retrieval_log(payload: str) -> dict[str, Any]:
    if not payload_preview_enabled():
        return {
            "payload_chars": len(payload),
            "payload_preview_chars": 0,
            "payload_truncated": len(payload) > 0,
            "payload_preview": "",
        }
    redacted = _redact_retrieval_log_payload(payload)
    preview = redacted[:_RETRIEVAL_LOG_PREVIEW_CHARS]
    truncated = len(redacted) > len(preview)
    return {
        "payload_chars": len(payload),
        "payload_preview_chars": len(preview),
        "payload_truncated": truncated,
        "payload_preview": preview,
    }


# Single source of truth for the retrieval-miss message. Actionable by
# design: the model still has the marker in context (Read markers carry
# the file path), so tell it how to recover instead of just reporting
# the miss.
CCR_MISS_MESSAGE = (
    "Entry not found or expired. To recover: if the compression marker "
    "references a file Read, re-read that file (the path is in the "
    "marker; disk is the source of truth). If it was command output, "
    "re-run the command. Entries expire after the store TTL "
    "(default 30 minutes; configurable via HEADROOM_CCR_TTL_SECONDS)."
)


@dataclass
class CompressionEntry:
    """A cached compression entry with metadata for retrieval and feedback."""

    hash: str
    original_content: str
    compressed_content: str
    original_tokens: int
    compressed_tokens: int
    original_item_count: int
    compressed_item_count: int
    tool_name: str | None
    tool_call_id: str | None
    query_context: str | None
    created_at: float
    ttl: int = DEFAULT_CCR_TTL_SECONDS

    # TOIN integration: Store the tool signature hash for retrieval correlation
    # This MUST match the hash used by SmartCrusher when recording compression
    tool_signature_hash: str | None = None
    compression_strategy: str | None = None  # Strategy used for compression

    # Feedback tracking
    retrieval_count: int = 0
    search_queries: list[str] = field(default_factory=list)
    last_accessed: float | None = None

    def is_expired(self) -> bool:
        """Check if this entry has expired."""
        return time.time() - self.created_at > self.ttl

    def record_access(self, query: str | None = None) -> None:
        """Record an access to this entry for feedback tracking."""
        self.retrieval_count += 1
        self.last_accessed = time.time()
        if query and query not in self.search_queries:
            self.search_queries.append(query)
            # Keep only last 10 queries
            if len(self.search_queries) > 10:
                self.search_queries = self.search_queries[-10:]


@dataclass
class RetrievalEvent:
    """Event logged when content is retrieved from cache."""

    hash: str
    query: str | None
    items_retrieved: int
    total_items: int
    tool_name: str | None
    timestamp: float
    retrieval_type: str  # always "full" (retrieval is by hash)
    tool_signature_hash: str | None = None  # For TOIN correlation


class CompressionStore:
    """Thread-safe store for compressed content with retrieval support.

    This is the core of the CCR architecture. When SmartCrusher compresses
    an array, the original content is stored here. If the LLM needs more
    data, it can retrieve from this cache instantly.

    Design principles:
    - Zero external dependencies (pure Python)
    - Thread-safe for concurrent access
    - TTL-based expiration (default 300 seconds, env-configurable)
    - LRU-style eviction when capacity is reached
    - Hash-keyed retrieval that always returns the full original content
    """

    def __init__(
        self,
        max_entries: int = 1000,
        default_ttl: int = DEFAULT_CCR_TTL_SECONDS,
        enable_feedback: bool = True,
        backend: CompressionStoreBackend | None = None,
        max_bytes: int | None = None,
    ):
        """Initialize the compression store.

        Args:
            max_entries: Maximum number of entries to store.
            default_ttl: Default TTL in seconds (default 30 minutes — session scale).
            enable_feedback: Whether to track retrieval events.
            backend: Storage backend to use. Defaults to InMemoryBackend
                     when constructed directly; `get_compression_store()`
                     defaults to SQLiteBackend for restart/multi-worker
                     safety. Custom backends can be passed for
                     persistence (MongoDB, Redis).
            max_bytes: Byte budget for an in-process backend (one that
                     reports ``content_bytes``); 0 = none. Default
                     ``HEADROOM_CCR_MEMORY_MAX_MB`` (256 MB).
        """
        # Import here to avoid circular imports
        from .backends import InMemoryBackend

        self._backend: CompressionStoreBackend = backend or InMemoryBackend()
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._max_bytes = (
            budget_bytes(CCR_MEMORY_MAX_MB_ENV, DEFAULT_CCR_MEMORY_MAX_MB)
            if max_bytes is None
            else max_bytes
        )
        content_bytes = getattr(self._backend, "content_bytes", None)
        self._content_bytes = content_bytes if callable(content_bytes) else None
        self._evictions = 0
        # Entries stored while larger than the whole byte budget: evicted
        # first, so one never pushes out the regular entries stored after it.
        self._oversized: set[str] = set()
        self._default_ttl = default_ttl
        self._enable_feedback = enable_feedback

        # Feedback tracking. maxlen caps the display history, replacing an
        # append-then-reslice that re-copied 1000 pointers on every retrieval.
        self._max_events = 1000  # Keep last 1000 events
        self._retrieval_events: deque[RetrievalEvent] = deque(maxlen=self._max_events)
        # Deliberately NOT bounded: this is a drain-by-swap queue, and every
        # event in it still owes a feedback notification.
        self._pending_feedback_events: list[RetrievalEvent] = []

        # MEDIUM FIX #16: Use a min-heap for O(log n) eviction instead of O(n)
        # Heap entries are (created_at, hash_key) tuples
        self._eviction_heap: list[tuple[float, str]] = []
        # Expiration ordering is separate so live eviction stays oldest-first.
        self._expiration_heap: list[tuple[float, float, str]] = []
        # CRITICAL FIX: Track stale entries count to know when heap cleanup is needed
        self._stale_heap_entries = 0
        self._stale_expiration_heap_entries = 0
        # Threshold for triggering heap rebuild (when 50% are stale)
        self._heap_rebuild_threshold = 0.5
        external_revision = getattr(self._backend, "external_revision", None)
        self._backend_revision_reader = external_revision if callable(external_revision) else None
        # A backend that expires entries itself and is shared by replicas
        # (Redis) is bounded by TTL, not by this process's max_entries: counting
        # it on every store would scan the shared keyspace, and evicting would
        # remove other replicas' live entries.
        self._backend_expires_entries = bool(getattr(self._backend, "expires_entries", False))
        # A shared store's totals, as this process contributed them since it
        # started: [original tokens stored, compressed tokens stored, retrievals].
        self._own_totals = [0, 0, 0]
        self._backend_revision = self._read_backend_revision()
        self._write_seq: int = 0
        # Imported entries a local backend refused (a SQLite file another
        # process holds): served from here, exported with the rest, and written
        # back once the backend accepts writes again. Never used for a shared
        # store (Redis): another replica could not see them, so its import fails.
        # Dict ops are atomic under the GIL.
        self._deferred: dict[str, CompressionEntry] = {}
        # Held while a batch is imported or replayed: store() calls made by that
        # batch then skip their own replay, so an outage costs one write attempt
        # per entry instead of one per entry per held entry.
        self._deferred_retry = threading.Lock()
        self._deferred_next_try = 0.0  # time.monotonic() before which no replay starts

    @property
    def write_seq(self) -> int:
        """Monotonic counter incremented on store/clear mutations."""
        with self._lock:
            return self._write_seq

    @property
    def default_ttl_seconds(self) -> int:
        """Default TTL applied to new entries when callers do not override it."""
        return self._default_ttl

    def store(
        self,
        original: str,
        compressed: str,
        *,
        original_tokens: int = 0,
        compressed_tokens: int = 0,
        original_item_count: int = 0,
        compressed_item_count: int = 0,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        query_context: str | None = None,
        tool_signature_hash: str | None = None,
        compression_strategy: str | None = None,
        ttl: int | None = None,
        explicit_hash: str | None = None,
    ) -> str:
        """Store compressed content and return hash for retrieval.

        Args:
            original: Original JSON content before compression.
            compressed: Compressed JSON content.
            original_tokens: Token count of original content.
            compressed_tokens: Token count of compressed content.
            original_item_count: Number of items in original array.
            compressed_item_count: Number of items after compression.
            tool_name: Name of the tool that produced this output.
            tool_call_id: ID of the tool call.
            query_context: User query context for relevance matching.
            tool_signature_hash: Hash from ToolSignature for TOIN correlation.
            compression_strategy: Strategy used for compression.
            ttl: Custom TTL in seconds (uses default if not specified).
            explicit_hash: Use this exact hex hash as the storage key
                instead of computing SHA-256(original)[:24]. Required when
                the marker that points at this entry was emitted by a
                producer with its own hash function (e.g. SmartCrusher's
                Rust row-drop path uses SHA-256[:12]). If not a hex
                string, raises ``ValueError``. The marker hash and the
                store key MUST match — otherwise ``/v1/retrieve/{hash}``
                returns 404 even though the data is present.

        Returns:
            Hash key for retrieving this content.

        Raises:
            StorageError: The backend did not keep the entry (a shared store
                refused the write or was unreachable). No hash is issued for
                it: the caller must keep the original rather than emit a marker.
        """
        # Generate hash from original content. Default: SHA-256[:24] of the
        # original. When the caller provides `explicit_hash`, use it
        # verbatim — required when the hash that ends up in the prompt
        # marker is produced by another component (e.g. the Rust
        # SmartCrusher row-drop path emits SHA-256[:12], which the
        # Python store has to mirror so /v1/retrieve resolves it).
        # 24 chars (96 bits) was chosen for collision resistance under the
        # birthday bound: 50% collision probability at ~280 trillion entries
        # (2^48), versus ~4 billion (2^32) for the previous 16-char default.
        if explicit_hash is not None:
            # Validate as hex. Bail loudly per `feedback_no_silent_fallbacks`
            # — silently falling back to the default hash when the caller
            # asked for a specific key would defeat the marker/store
            # consistency we're trying to preserve.
            if not explicit_hash or not all(c in "0123456789abcdefABCDEF" for c in explicit_hash):
                raise ValueError(
                    f"explicit_hash must be a non-empty hex string, got {explicit_hash!r}"
                )
            hash_key = explicit_hash.lower()
        else:
            # SHA-256 truncated to 24 hex chars (96 bits) — same collision
            # space as the MD5[:24] this replaced. Switched from MD5 in
            # PR #395 to silence CodeQL's `py/weak-sensitive-data-hashing`
            # rule (the `usedforsecurity=False` parameter and the `lgtm`
            # comment marker both failed to suppress it). The cache is
            # in-memory, so changing the hash function on upgrade has no
            # persistence-side effect — the same content always hashes
            # deterministically under whichever function is in use.
            hash_key = hashlib.sha256(original.encode()).hexdigest()[:24]

        # Refuse to persist a bare CCR marker as an entry's "original"
        # (#2694). A marker is a *pointer* to content, never content: an
        # entry like `hash=abc123 -> "<<ccr:abc123,base64,2.0KB>>"` answers a
        # retrieve with the very placeholder the caller is trying to resolve,
        # and (worse) can overwrite a good entry with a useless one. Any
        # producer that gets here has lost the source bytes upstream, so fail
        # loudly rather than silently converting "retrievable" into "gone".
        # Narrow by design: only a *bare* marker is rejected. Legitimate
        # originals may legally CONTAIN markers (nested offloads, a tool that
        # echoed one), and refusing those would drop recoverable data. That
        # includes an original that starts with one marker and ends with
        # another (#4266), so the check is a full match of a single marker.
        #
        # The rejected value is never echoed into the log. It is provably a
        # bare marker here, but `original` is the store's credential-bearing
        # payload in the general case (this issue was reported against an
        # OAuth token), and an error path is exactly where that sort of leak
        # survives review. `hash_key` already identifies the entry.
        stripped = original.strip()
        if _BARE_CCR_MARKER_RE.fullmatch(stripped):
            logger.error(
                "CCR store: refusing to persist a bare retrieval marker as "
                "original_content (hash=%s tool=%s strategy=%s len=%d) — the "
                "producer lost the source bytes; retrieval for this hash will "
                "miss instead of returning a placeholder",
                hash_key,
                tool_name,
                compression_strategy,
                len(stripped),
            )
            return hash_key

        entry = CompressionEntry(
            hash=hash_key,
            original_content=original,
            compressed_content=compressed,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            original_item_count=original_item_count,
            compressed_item_count=compressed_item_count,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            query_context=query_context,
            created_at=time.time(),
            ttl=max(ttl if ttl is not None else self._default_ttl, _ttl_floor.get()),
            tool_signature_hash=tool_signature_hash,
            compression_strategy=compression_strategy,
        )
        deferred = _deferred_writes.get()
        if deferred is not None:
            deferred.append((self, entry))
            return hash_key
        return self._admit(entry)

    def _admit(self, entry: CompressionEntry, *, evict_live: bool = True) -> str:
        """Make room for ``entry`` and keep it; ``StorageError`` when there is none.

        ``evict_live=False`` only clears expired entries: a full store refuses
        instead of dropping a live one (a replayed original never displaces one).
        """
        hash_key = entry.hash
        original = entry.original_content
        compressed = entry.compressed_content
        tool_name = entry.tool_name
        expires_at = self._expiration_time(entry)

        # Process pending feedback BEFORE acquiring lock for eviction.
        # This ensures feedback from entries about to be evicted is captured.
        if self._enable_feedback:
            self.process_pending_feedback()
        self._retry_deferred()

        with self._lock:
            # Decide whether this is a NEW key before evicting. Evicting to make
            # room only applies to a genuinely new entry; a re-store of an
            # existing key overwrites in place (no room needed). Evicting first
            # for a duplicate would needlessly destroy a live, unrelated entry
            # and drop the store below capacity, making that entry's <<ccr:...>>
            # marker (still sitting in the conversation) unredeemable — a 404.
            # The CCR mirror bridge re-stores the same explicit_hash on every
            # turn a marker is re-encountered, so duplicate stores are common.
            existing = self._backend.get(hash_key)
            size = len(original) + len(compressed)
            pass_pins = _request_pins.get()
            pins = pass_pins.hashes if pass_pins is not None else None
            oversized = self._content_bytes is not None and 0 < self._max_bytes < size
            needs_room = existing is None or size > entry_bytes(existing)
            if pass_pins is not None and pins and needs_room:
                # Keeping only the newest entry larger than the budget would
                # drop one this pass already returned a marker for; and when
                # this pass's entries alone leave no room, evicting the rest
                # would lose their originals without making this one fit.
                if (
                    oversized
                    and any(
                        k in pins and self._backend.exists(k) for k in self._oversized - {hash_key}
                    )
                ) or (
                    not self._backend_expires_entries
                    and self._pins_leave_no_room(size, hash_key, pins)
                ):
                    pass_pins.refused = True
                    raise StorageError(
                        f"CCR store has no room for hash={hash_key} beside the entries "
                        "this pass points at; keep the original content"
                    )
            kept_pinned = False
            if (
                existing is not None
                and size > entry_bytes(existing)
                and self._over_bytes(size, replacing=hash_key)
            ):
                # A longer re-store needs byte room, not a new slot. The expiry
                # sweep may delete the old entry, so look it up again.
                kept_pinned = self._evict_if_needed(size, replacing=hash_key, evict_live=evict_live)
                existing = self._backend.get(hash_key)
            if existing is None and not self._backend_expires_entries:
                kept_pinned = self._evict_if_needed(size, evict_live=evict_live) or kept_pinned
            if not evict_live and (existing is None or size > entry_bytes(existing)):
                if self._over_capacity(size, replacing=hash_key):
                    raise StorageError(f"CCR store is full; not restoring hash={hash_key}")
            if (
                kept_pinned
                and (existing is None or size > entry_bytes(existing))
                and self._over_capacity(size, replacing=hash_key)
            ):
                # The only room left is held by entries this request already
                # returned markers for. Evicting one would leave its marker
                # unredeemable, so this output stays verbatim instead.
                if pass_pins is not None:
                    pass_pins.refused = True
                raise StorageError(
                    f"CCR store is full of entries this request points at; not "
                    f"storing hash={hash_key}, keep the original content"
                )
            if existing is not None:
                # Hash already present. Different content means a true (extremely
                # rare with SHA256[:24]) collision; same content is a duplicate
                # re-store. Either way we overwrite in place.
                if existing.original_content != original:
                    logger.warning(
                        "Hash collision detected: hash=%s tool=%s (existing_len=%d, new_len=%d)",
                        hash_key,
                        tool_name,
                        len(existing.original_content),
                        len(original),
                    )
                else:
                    logger.debug(
                        "Duplicate store for hash=%s, updating entry",
                        hash_key,
                    )
                # Mark old heap entry as stale since we're replacing it.
                self._mark_heap_entries_stale()
            if oversized:
                # Rare. Keep one entry larger than the budget: the newest.
                for other in self._oversized - {hash_key}:
                    if self._backend.delete(other):
                        self._mark_heap_entries_stale()
                        self._evictions += 1
                self._oversized = {hash_key}
            else:
                self._oversized.discard(hash_key)  # a re-store that shrank

            if self._backend.set(hash_key, entry) is False:
                # Only a backend that absorbs its errors (Redis) returns False;
                # it has logged why. A hash here would be a marker that never
                # resolves, and producers drop the original once they hold one.
                raise StorageError(
                    f"CCR store did not keep hash={hash_key}; keep the original content"
                )
            if pins is not None:
                pins.add(hash_key)
            self._write_seq += 1
            if self._backend_expires_entries:
                if existing is None:
                    self._own_totals[0] += entry.original_tokens
                    self._own_totals[1] += entry.compressed_tokens
                return hash_key  # no local index: Redis expires it
            # MEDIUM FIX #16: Add to eviction heap for O(log n) eviction
            heapq.heappush(self._eviction_heap, (entry.created_at, hash_key))
            heapq.heappush(
                self._expiration_heap,
                (expires_at, entry.created_at, hash_key),
            )
            if existing is not None:
                self._rebuild_heap_if_needed()

        return hash_key

    def renew(self, hash_keys: Iterable[str], seconds: float) -> int:
        """Keep every live entry in ``hash_keys`` for at least ``seconds`` more.

        A compress session replays its CCR markers on every turn, but an entry's
        TTL is set once, when it is stored: without this a long, active session
        would outlive the originals behind its own markers. An entry already
        good for ``seconds`` is left alone; a missing or expired one is skipped
        (it cannot be brought back). A renewed entry starts its feedback
        counters (retrievals, queries) afresh. Returns how many were renewed.
        """
        deadline = time.time() + seconds
        renewed = 0
        for hash_key in dict.fromkeys(hash_keys):
            if hash_key in self._deferred:
                # Held in memory until the backend takes it. The replay lock keeps
                # a write-back from persisting the old expiry after this one.
                with self._deferred_retry:
                    held = self._deferred.get(hash_key)
                    if held is not None:
                        if not held.is_expired() and self._expiration_time(held) < deadline:
                            self._deferred[hash_key] = replace(
                                held,
                                created_at=time.time(),
                                ttl=max(held.ttl, math.ceil(seconds)),
                                retrieval_count=0,
                                search_queries=[],
                                last_accessed=None,
                            )
                            renewed += 1
                        continue
            with self._lock:
                entry = self._backend.get(hash_key)
            if entry is None or entry.is_expired() or self._expiration_time(entry) >= deadline:
                continue
            # A re-store is the one write path that keeps the expiry index right.
            self.store(
                entry.original_content,
                entry.compressed_content,
                original_tokens=entry.original_tokens,
                compressed_tokens=entry.compressed_tokens,
                original_item_count=entry.original_item_count,
                compressed_item_count=entry.compressed_item_count,
                tool_name=entry.tool_name,
                tool_call_id=entry.tool_call_id,
                query_context=entry.query_context,
                tool_signature_hash=entry.tool_signature_hash,
                compression_strategy=entry.compression_strategy,
                ttl=max(entry.ttl, math.ceil(seconds)),
                explicit_hash=hash_key,
            )
            renewed += 1
        return renewed

    def retrieve(
        self,
        hash_key: str,
        query: str | None = None,
        *,
        record: bool = True,
    ) -> CompressionEntry | None:
        """Retrieve original content by hash.

        Args:
            hash_key: Hash key returned by store().
            query: Optional query for feedback tracking.
            record: False for a read nobody asked for. It is not counted or
                logged as a retrieval, and the compression feedback does not
                learn from it.

        Returns:
            CompressionEntry if found and not expired, None otherwise.
        """
        self._retry_deferred()
        with self._lock:
            entry = self._lookup(hash_key)

            if entry is None:
                return None

            if entry.is_expired():
                self._delete_expired(hash_key)
                # CRITICAL FIX: Track stale heap entry
                self._mark_heap_entries_stale()
                return None

            if not record:
                return replace(entry, search_queries=list(entry.search_queries))

            # Track access for feedback
            entry.record_access(query)
            # Update the backend with the modified entry. Not a shared store:
            # writing the whole entry back per read races other replicas and
            # resends the original; retrieval events below stay per process.
            if self._backend_expires_entries:
                self._own_totals[2] += 1
            elif self._deferred.get(hash_key) is not entry:
                # A held original is written back by the replay, which checks for room.
                self._backend.set(hash_key, entry)

            # Log retrieval event
            if self._enable_feedback:
                self._log_retrieval(
                    hash_key=hash_key,
                    query=query,
                    items_retrieved=entry.original_item_count,
                    total_items=entry.original_item_count,
                    tool_name=entry.tool_name,
                    retrieval_type="full",
                    tool_signature_hash=entry.tool_signature_hash,
                )
            self._log_retrieval_payload(
                hash_key=hash_key,
                query=query,
                retrieval_type="full",
                payload=entry.original_content,
                items_retrieved=entry.original_item_count,
                total_items=entry.original_item_count,
                entry=entry,
            )

            # CRITICAL: Make a deep copy to return
            # (entry could be modified/evicted after lock release)
            # The entry contains mutable fields (search_queries list) that must be copied
            result_entry = replace(entry, search_queries=list(entry.search_queries))

        # Process feedback immediately to ensure TOIN learns in real-time
        if self._enable_feedback:
            self.process_pending_feedback()

        return result_entry

    def get_metadata(
        self,
        hash_key: str,
    ) -> dict[str, Any] | None:
        """Get metadata about a stored entry without retrieving full content.

        Useful for context tracking to know what was compressed without
        fetching the entire original content.

        Args:
            hash_key: Hash key returned by store().

        Returns:
            Dict with metadata if found and not expired, None otherwise.
        """
        self._retry_deferred()
        with self._lock:
            entry = self._lookup(hash_key)

            if entry is None:
                return None

            if entry.is_expired():
                self._delete_expired(hash_key)
                self._mark_heap_entries_stale()
                return None

            return {
                "hash": entry.hash,
                "tool_name": entry.tool_name,
                "original_item_count": entry.original_item_count,
                "compressed_item_count": entry.compressed_item_count,
                "query_context": entry.query_context,
                "compressed_content": entry.compressed_content,
                "original_content_preview": entry.original_content[:2000],
                "created_at": entry.created_at,
                "ttl": entry.ttl,
            }

    def strategy_of(self, hash_key: str) -> str | None:
        """The strategy an entry was stored under, or None when there is none.

        A pure read, for measurement: it answers for an expired entry too and
        never deletes one, so asking cannot change what a later retrieval of
        the same hash reports. It does not take the store's lock either. The
        backend guards its own read, and this is called from the telemetry
        thread, where a slow backend must not hold up a request that is
        storing or retrieving.
        """
        entry = self._backend.get(hash_key)
        return None if entry is None else entry.compression_strategy

    def _log_retrieval_payload(
        self,
        *,
        hash_key: str,
        query: str | None,
        retrieval_type: str,
        payload: str,
        items_retrieved: int,
        total_items: int,
        entry: CompressionEntry,
    ) -> None:
        event = {
            "event": "headroom_retrieve",
            "hash": hash_key,
            "retrieval_type": retrieval_type,
            "query": query,
            "items_retrieved": items_retrieved,
            "total_items": total_items,
            "tool_name": entry.tool_name,
            "tool_call_id": entry.tool_call_id,
            "compression_strategy": entry.compression_strategy,
            "tool_signature_hash": entry.tool_signature_hash,
            "original_tokens": entry.original_tokens,
            "compressed_tokens": entry.compressed_tokens,
            "original_item_count": entry.original_item_count,
            "compressed_item_count": entry.compressed_item_count,
            **_payload_for_retrieval_log(payload),
        }
        logger.info(
            "event=headroom_retrieve %s",
            json.dumps(event, ensure_ascii=False, separators=(",", ":")),
        )

    def exists(self, hash_key: str, clean_expired: bool = False) -> bool:
        """Check if a hash key exists and is not expired.

        Args:
            hash_key: The hash key to check.
            clean_expired: If True, delete the entry if expired.
                          LOW FIX #20: Default False to make this a pure check.

        Returns:
            True if the entry exists and is not expired.
        """
        self._retry_deferred()
        with self._lock:
            entry = self._lookup(hash_key)
            if entry is None:
                return False
            if entry.is_expired():
                # LOW FIX #20: Only delete if explicitly requested
                # This makes exists() a pure check by default
                if clean_expired:
                    self._delete_expired(hash_key)
                    # CRITICAL FIX: Track stale heap entry
                    self._mark_heap_entries_stale()
                return False
            return True

    def all_live(self, hash_keys: Iterable[str]) -> bool | None:
        """Whether every one of ``hash_keys`` is present and unexpired.

        ``None`` when the backend could not answer. That case has to be told
        apart from a miss by a caller that would otherwise discard its own
        data: a Redis or SQLite read failure degrades to "entry not found", so
        an outage is indistinguishable from an eviction by the return value
        alone. A key-only ``live`` probe reports that itself; the
        ``get`` fallback asks ``available`` after the lookups, so its state
        reflects whether they actually reached the store.

        An original that :meth:`import_entries` is holding back counts as live
        until the backend has accepted it: it is still served by ``retrieve``,
        so a probe that reopens the backend and finds no row must not report
        it missing.

        Inside a compression pass, keys found live are pinned
        (:func:`pin_request_entries`): the caller is about to reuse their
        markers, so later writes in the pass must not evict them.
        """
        hash_keys = list(hash_keys)
        self._retry_deferred()
        with self._lock:
            for hash_key in hash_keys:
                held = self._deferred.get(hash_key)
                if held is not None and not held.is_expired():
                    continue
                # ``live`` is the key-only probe: the entry's original can be
                # megabytes, and only its presence and TTL matter here. The
                # probe answers ``None`` when it could not run, which is
                # carried out as-is: a failed probe must not read as a miss.
                probe = getattr(self._backend, "live", None)
                if probe is not None:
                    try:
                        live = probe(hash_key)
                    except Exception as exc:  # noqa: BLE001 - a broken probe is no answer
                        logger.debug(
                            "CCR liveness probe raised (%s); treating as unknown",
                            describe_exception(exc),
                        )
                        return None
                    if live is None:
                        return None
                    if not live:
                        # The probe succeeded, so this is a definite miss even
                        # if some other call (a write) is failing.
                        return False
                    continue
                entry = self._backend.get(hash_key)
                if entry is None or entry.is_expired():
                    break
            else:
                self._pin_locked(hash_keys)
                return True
        # Only the ``get`` fallback is ambiguous: both backends report a failed
        # read as "not found", so ask whether the backend could answer at all.
        available = getattr(self._backend, "available", None)
        if available is not None and available() is False:
            return None
        return False

    def get_entry_status(
        self,
        hash_key: str,
        *,
        clean_expired: bool = False,
    ) -> dict[str, Any]:
        """Return availability and TTL metadata for a stored entry."""
        now = time.time()
        self._retry_deferred()
        with self._lock:
            entry = self._lookup(hash_key)
            if entry is None:
                return {
                    "hash": hash_key,
                    "status": "missing",
                    "default_ttl_seconds": self._default_ttl,
                }

            age_seconds = now - entry.created_at
            expires_at = entry.created_at + entry.ttl
            expired = age_seconds > entry.ttl
            status = {
                "hash": hash_key,
                "status": "expired" if expired else "available",
                "ttl_seconds": entry.ttl,
                "default_ttl_seconds": self._default_ttl,
                "created_at": entry.created_at,
                "expires_at": expires_at,
                "age_seconds": age_seconds,
            }

            if expired and clean_expired:
                self._delete_expired(hash_key)
                self._mark_heap_entries_stale()

            return status

    def get_stats(self) -> dict[str, Any]:
        """Get store statistics for monitoring."""
        if self._backend_expires_entries:
            # Totals over the store would read every replica's entries (a GET
            # each) under the lock retrievals take: a shared store reports the
            # entry count across replicas, and the totals this replica added
            # since it started ("totals_scope").
            backend_stats = self._backend.get_stats()
            with self._lock:
                original, compressed, retrievals = self._own_totals
            return {
                "entry_count": backend_stats["entry_count"],
                "max_entries": self._max_entries,
                "default_ttl_seconds": self._default_ttl,
                "total_original_tokens": original,
                "total_compressed_tokens": compressed,
                "total_retrievals": retrievals,
                "totals_scope": "this_replica",
                "event_count": len(self._retrieval_events),
                "backend": backend_stats,
            }
        with self._lock:
            # Clean expired entries
            self._clean_expired()

            # Get all entries for statistics
            entries = [entry for _, entry in self._backend.items()]
            total_original_tokens = sum(e.original_tokens for e in entries)
            total_compressed_tokens = sum(e.compressed_tokens for e in entries)
            total_retrievals = sum(e.retrieval_count for e in entries)

            # Include backend stats
            backend_stats = self._backend.get_stats()

            return {
                "entry_count": self._backend.count(),
                "max_entries": self._max_entries,
                "default_ttl_seconds": self._default_ttl,
                "total_original_tokens": total_original_tokens,
                "total_compressed_tokens": total_compressed_tokens,
                "total_retrievals": total_retrievals,
                "event_count": len(self._retrieval_events),
                "backend": backend_stats,
            }

    def get_memory_stats(self) -> ComponentStats:
        """Get memory statistics for the MemoryTracker.

        Returns:
            ComponentStats with current memory usage.
        """
        from ..memory.tracker import ComponentStats

        with self._lock:
            # Get backend stats which include bytes_used
            backend_stats = self._backend.get_stats()
            bytes_used = backend_stats.get("bytes_used", 0)

            # Add retrieval events memory
            import sys

            bytes_used += sys.getsizeof(self._retrieval_events)
            for event in self._retrieval_events:
                bytes_used += sys.getsizeof(event)

            # Add eviction heap memory
            bytes_used += sys.getsizeof(self._eviction_heap)
            bytes_used += sys.getsizeof(self._expiration_heap)

            return ComponentStats(
                name="compression_store",
                entry_count=backend_stats.get("entry_count", 0)
                if self._backend_expires_entries
                else self._backend.count(),
                size_bytes=bytes_used,
                budget_bytes=(self._max_bytes or None) if self._content_bytes else None,
                # A shared store would be read whole to count these.
                hits=0
                if self._backend_expires_entries
                else sum(1 for _, e in self._backend.items() if e.retrieval_count > 0),
                misses=0,  # CompressionStore doesn't track misses directly
                evictions=self._evictions,
            )

    def get_retrieval_events(
        self,
        limit: int = 100,
        tool_name: str | None = None,
    ) -> list[RetrievalEvent]:
        """Get recent retrieval events for feedback analysis.

        Args:
            limit: Maximum number of events to return.
            tool_name: Filter by tool name if specified.

        Returns:
            List of recent retrieval events (copies to prevent mutation).
        """
        with self._lock:
            # MEDIUM FIX #17: Take a slice copy immediately to avoid race conditions
            # if another thread modifies _retrieval_events after we release the lock
            events_copy = list(self._retrieval_events)

        # Filter and slice outside lock (safe since we have a copy)
        if tool_name:
            events_copy = [e for e in events_copy if e.tool_name == tool_name]

        return list(reversed(events_copy[-limit:]))

    def _lookup(self, hash_key: str) -> CompressionEntry | None:
        """The backend's entry, else one :meth:`import_entries` is holding back."""
        entry = self._backend.get(hash_key)
        return entry if entry is not None else self._deferred.get(hash_key)

    def _retry_deferred(self) -> None:
        """Offer the held-back entries to the backend again, on a schedule.

        An entry stays readable until the backend has taken it. The first
        refusal ends the pass: the backend is still down and every further
        attempt would serialize a whole original for nothing.
        """
        if (
            not self._deferred
            or time.monotonic() < self._deferred_next_try
            or not self._deferred_retry.acquire(blocking=False)
        ):
            return  # nothing held, too soon, or another thread is already replaying
        try:
            now = time.time()
            # The request that found the replay due is not its owner: its pass
            # must not pin what is restored, nor count a refusal for it.
            with without_pins():
                for hash_key, entry in list(self._deferred.items()):
                    try:
                        self._import_one(entry, now, replay=True)
                    except StorageError:
                        self._deferred_next_try = time.monotonic() + DEFERRED_RETRY_SECONDS
                        break
                    self._deferred.pop(hash_key, None)
        except Exception:  # a replay must never break the read or write that triggered it
            logger.debug("CCR deferred entries retry failed", exc_info=True)
            self._deferred_next_try = time.monotonic() + DEFERRED_RETRY_SECONDS
        finally:
            self._deferred_retry.release()

    def export_entries(self, hashes: list[str]) -> list[dict[str, Any]]:
        """The live entries for ``hashes`` as JSON-safe dicts, without counting
        a retrieval. ``SessionTrackerStore.save_state`` carries them across a
        restart so the markers it replays still resolve (:meth:`import_entries`)."""
        with self._lock:
            found = [self._lookup(hash_key) for hash_key in hashes]
        return [asdict(e) for e in found if e is not None and not e.is_expired()]

    def import_entries(self, entries: list[CompressionEntry]) -> int:
        """Re-store :meth:`export_entries` output, each with its original expiry.

        An entry the backend still holds (a persistent backend kept it) is left
        as it is. One a local backend refuses (:class:`StorageError`, a store
        that is down) is held in memory, served and exported from there, and
        written once the backend accepts writes again; it is not counted as
        stored. A shared backend's refusal raises, as does a malformed entry.
        Returns the entries stored.
        """
        now = time.time()
        stored = 0
        with self._deferred_retry:
            for e in entries:
                try:
                    stored += self._import_one(e, now)
                except StorageError:
                    if self._backend_expires_entries:
                        raise
                    self._deferred[e.hash] = e
                    self._deferred_next_try = time.monotonic() + DEFERRED_RETRY_SECONDS
        return stored

    def _import_one(self, e: CompressionEntry, now: float, *, replay: bool = False) -> int:
        """Store one imported entry: 1 if written, 0 if expired or already held.

        A replay writes the held entry as it is, with its own creation time and
        expiry: it is not new, so it gets neither the session TTL floor nor the
        room a new entry may take from live ones.
        """
        if not all(isinstance(v, str) for v in (e.hash, e.original_content, e.compressed_content)):
            raise ValueError(f"malformed CCR entry {e.hash!r}")
        ttl = int(e.created_at + e.ttl - now)
        held = self._backend.get(e.hash)
        if ttl <= 0 or (held is not None and not held.is_expired()):
            return 0
        if replay:
            self._admit(e, evict_live=False)
            return 1
        self.store(
            e.original_content,
            e.compressed_content,
            original_tokens=e.original_tokens,
            compressed_tokens=e.compressed_tokens,
            original_item_count=e.original_item_count,
            compressed_item_count=e.compressed_item_count,
            tool_name=e.tool_name,
            tool_call_id=e.tool_call_id,
            query_context=e.query_context,
            tool_signature_hash=e.tool_signature_hash,
            compression_strategy=e.compression_strategy,
            ttl=ttl,
            explicit_hash=e.hash,
        )
        return 1

    def clear(self) -> None:
        """Clear all entries. Mainly for testing.

        Held-back imports are dropped too, and the clear waits for any import
        or replay in flight, so none of them writes an original back afterwards.
        """
        with self._deferred_retry, self._lock:
            self._deferred.clear()
            self._backend.clear()
            self._retrieval_events.clear()
            self._pending_feedback_events.clear()
            self._eviction_heap.clear()  # MEDIUM FIX #16: Clear heap too
            self._oversized.clear()
            self._expiration_heap.clear()
            self._stale_heap_entries = 0  # CRITICAL FIX: Reset stale counter
            self._stale_expiration_heap_entries = 0
            self._write_seq += 1

    def close(self) -> None:
        """Close the storage backend and release its resources.

        A shared backend (Redis) registers its guard in the module-level
        registry; closing the store unregisters it so availability reports
        reflect the live store lifecycle instead of a detached one.
        """
        with self._lock:
            backend = getattr(self, "_backend", None)
            if backend is not None and hasattr(backend, "close"):
                try:
                    backend.close()
                except Exception:
                    pass

    def _over_capacity(self, incoming_bytes: int, replacing: str | None = None) -> bool:
        """No room for an entry of ``incoming_bytes`` (stored under ``replacing``, if live)."""
        need_slot = replacing is None or not self._backend.exists(replacing)
        return (need_slot and self._backend.count() >= self._max_entries) or self._over_bytes(
            incoming_bytes, replacing
        )

    def _over_bytes(self, incoming_bytes: int, replacing: str | None = None) -> bool:
        """An in-process backend would pass its byte budget with an entry of ``incoming_bytes``.

        The live entry under ``replacing`` is about to be overwritten, so its
        bytes do not count. An entry larger than the whole budget is stored
        without evicting the rest: emptying the store for it would 404 every
        live marker.
        """
        if (
            self._content_bytes is None
            or not 0 < self._max_bytes
            or incoming_bytes > self._max_bytes
        ):
            return False
        old = self._backend.get(replacing) if replacing is not None else None
        held: int = self._content_bytes() - (entry_bytes(old) if old is not None else 0)
        return held + incoming_bytes > self._max_bytes

    def _pin_locked(self, hash_keys: Iterable[str]) -> None:
        """Pin ``hash_keys`` for the current compression pass, if one is running."""
        pass_pins = _request_pins.get()
        if pass_pins is not None:
            pass_pins.hashes.update(k.lower() for k in hash_keys)

    def _pins_leave_no_room(self, size: int, hash_key: str, pins: set[str]) -> bool:
        """The pass's other live entries alone leave no room for ``size`` bytes under ``hash_key``."""
        if not self._over_capacity(size, replacing=hash_key):
            return False
        live = [
            entry
            for key in pins
            if key != hash_key
            and (entry := self._backend.get(key)) is not None
            and not entry.is_expired()
        ]
        if not self._backend.exists(hash_key) and len(live) >= self._max_entries:
            return True
        if self._content_bytes is None or not 0 < self._max_bytes or size > self._max_bytes:
            return False  # no byte budget, or an oversized entry (admitted on its own)
        return sum(entry_bytes(entry) for entry in live) + size > self._max_bytes

    def _evict_if_needed(
        self, incoming_bytes: int = 0, replacing: str | None = None, evict_live: bool = True
    ) -> bool:
        """Evict expired, then oversized, then oldest live entries until there is room.

        ``replacing`` is a key being re-stored larger: while it is live it
        needs byte room only, and it is never evicted to make it. Nor is an
        entry pinned by :func:`pin_request_entries`: its marker is in the
        output being built. Returns whether a pinned entry was kept.

        MEDIUM FIX #16: Use heap for O(log n) eviction instead of O(n) scan.
        CRITICAL FIX: Track and clean stale heap entries to prevent memory leak.
        """
        pass_pins = _request_pins.get()
        pins: set[str] | frozenset[str] = pass_pins.hashes if pass_pins else frozenset()
        kept_pinned = False
        # Avoid the old full backend items() scan per new-key store().
        # The expiration heap keeps cleanup proportional to expired roots.

        backend_count = self._backend.count()
        indexed_count = max(0, len(self._eviction_heap) - self._stale_heap_entries)
        need_slot = replacing is None or not self._backend.exists(replacing)
        at_capacity = (need_slot and backend_count >= self._max_entries) or self._over_bytes(
            incoming_bytes, replacing
        )
        if at_capacity:
            backend_revision = self._read_backend_revision()
            backend_changed = self._backend_revision_reader is not None and (
                backend_revision is None or backend_revision != self._backend_revision
            )
            if indexed_count != backend_count or backend_changed:
                self._rebuild_heap()
            else:
                self._rebuild_heap_if_needed()
            if backend_revision is not None:
                self._backend_revision = backend_revision
        else:
            self._rebuild_heap_if_needed()

        # Remove expired entries first without reporting successful compression.
        while self._expiration_heap:
            expires_at, created_at, hash_key = self._expiration_heap[0]
            if expires_at >= time.time():
                break

            entry = self._backend.get(hash_key)
            if entry is None and at_capacity:
                # Retry once: a backend may miss transiently. Stop only while
                # it still reports the key; a key evicted for room is gone.
                entry = self._backend.get(hash_key)
                if entry is None and self._backend.exists(hash_key):
                    return False
            if (
                entry is not None
                and entry.created_at == created_at
                and self._expiration_time(entry) == expires_at
            ):
                self._delete_expired(hash_key)
                if at_capacity and self._expired_row_left(hash_key):
                    # The file did not take the delete, so the row still holds its
                    # slot. Keep it queued for the next sweep. Evicting a live entry
                    # for room the expired row will free later would lose an
                    # original for nothing, so a full store refuses the new one.
                    raise StorageError(
                        f"CCR store could not remove an expired entry; not storing "
                        f"over capacity, keep the original content (hash={hash_key})"
                    )
                heapq.heappop(self._expiration_heap)
                self._stale_heap_entries += 1
            else:
                heapq.heappop(self._expiration_heap)
                if self._stale_expiration_heap_entries > 0:
                    self._stale_expiration_heap_entries -= 1
                else:
                    # Backend-side TTL purges leave the matching eviction tuple stale.
                    self._stale_heap_entries += 1

            if not at_capacity or not self._over_capacity(incoming_bytes, replacing):
                return False

        if not at_capacity or not evict_live:
            return False

        evicted = 0
        for hash_key in list(self._oversized):
            if not self._over_capacity(incoming_bytes, replacing):
                break
            if hash_key in pins and self._backend.exists(hash_key):
                kept_pinned = True
                continue
            self._oversized.discard(hash_key)
            if hash_key != replacing and self._backend.delete(hash_key):
                self._mark_heap_entries_stale()
                evicted += 1

        # If still at capacity, remove oldest entries using heap
        skipped: list[tuple[float, str]] = []
        while self._over_capacity(incoming_bytes, replacing) and self._eviction_heap:
            # Pop oldest from heap (O(log n))
            created_at, hash_key = heapq.heappop(self._eviction_heap)
            if hash_key == replacing:
                skipped.append((created_at, hash_key))
                continue

            # Check if entry still exists and matches timestamp
            # (entry might have been deleted or replaced)
            entry = self._backend.get(hash_key)
            if entry is not None and entry.created_at == created_at:
                if hash_key in pins:
                    skipped.append((created_at, hash_key))
                    kept_pinned = True
                    continue
                if not entry.is_expired() and self._enable_feedback and entry.retrieval_count == 0:
                    self._record_eviction_success(entry)
                self._backend.delete(hash_key)
                self._stale_expiration_heap_entries += 1
                evicted += 1
            else:
                # CRITICAL FIX: This was a stale entry, decrement counter
                # (we already popped it, so the stale entry is now gone)
                if self._stale_heap_entries > 0:
                    self._stale_heap_entries -= 1
        for item in skipped:
            heapq.heappush(self._eviction_heap, item)
        self._evictions += evicted
        if evicted:
            logger.debug(
                "CCR store: evicted %d entries to stay within %d entries / %d bytes",
                evicted,
                self._max_entries,
                self._max_bytes,
            )
        return kept_pinned

    def _mark_heap_entries_stale(self) -> None:
        """Record lazy tuples invalidated by deleting or replacing an entry."""
        if self._backend_expires_entries:
            return  # no index kept for a self-expiring backend
        self._stale_heap_entries += 1
        self._stale_expiration_heap_entries += 1

    @staticmethod
    def _expiration_time(entry: CompressionEntry) -> float:
        """Return the entry expiration time, saturating numeric overflow."""
        try:
            return entry.created_at + float(entry.ttl)
        except OverflowError:
            return float("inf") if entry.ttl > 0 else float("-inf")

    def _read_backend_revision(self) -> object | None:
        """Read optional backend revision metadata without breaking stores."""
        if self._backend_revision_reader is None:
            return None
        try:
            revision: object | None = self._backend_revision_reader()
            return revision
        except Exception:
            logger.debug("CCR backend revision lookup failed", exc_info=True)
            return None

    def _rebuild_heap_if_needed(self) -> None:
        """Rebuild both indexes when either stale ratio reaches the threshold."""
        if self._backend_expires_entries:
            return  # rebuilding would scan the shared store
        heap_size = len(self._eviction_heap)
        expiration_heap_size = len(self._expiration_heap)
        stale_ratio = self._stale_heap_entries / heap_size if heap_size else 0
        stale_expiration_ratio = (
            self._stale_expiration_heap_entries / expiration_heap_size
            if expiration_heap_size
            else 0
        )
        if (
            stale_ratio >= self._heap_rebuild_threshold
            or stale_expiration_ratio >= self._heap_rebuild_threshold
        ):
            self._rebuild_heap()

    def _delete_expired(self, hash_key: str) -> None:
        """Delete an entry the caller saw expired. A backend that can (SQLite)
        deletes only if the row is still expired when the delete runs: another
        worker may have stored the same original, with the same hash, since."""
        delete_expired = getattr(self._backend, "delete_expired", None)
        if callable(delete_expired):
            delete_expired(hash_key)
        else:
            self._backend.delete(hash_key)

    def _expired_row_left(self, hash_key: str) -> bool:
        """The row is still there and expired: the backend did not take the delete
        (a write lock on a file that reads fine)."""
        left = self._backend.get(hash_key)
        return left is not None and left.is_expired()

    def _clean_expired(self) -> None:
        """Remove expired entries. Must be called with lock held.

        CRITICAL FIX: Track stale heap entries when deleting to prevent memory leak.
        """
        purge_expired = getattr(self._backend, "purge_expired", None)
        if callable(purge_expired):
            self._stale_heap_entries += purge_expired()
            return

        expired_keys = [key for key, entry in self._backend.items() if entry.is_expired()]
        for key in expired_keys:
            self._backend.delete(key)
            self._mark_heap_entries_stale()

    def _rebuild_heap(self) -> None:
        """Rebuild heap from current store entries. Must be called with lock held.

        CRITICAL FIX: This removes stale heap entries that accumulate when entries
        are deleted or replaced. Without this, the heap grows unboundedly.
        """
        # Reuse one snapshot so rebuilding never doubles backend enumeration.
        entries = self._backend.items()
        self._eviction_heap = [(entry.created_at, hash_key) for hash_key, entry in entries]
        self._expiration_heap = [
            (self._expiration_time(entry), entry.created_at, hash_key)
            for hash_key, entry in entries
        ]
        heapq.heapify(self._eviction_heap)
        heapq.heapify(self._expiration_heap)
        # Reset stale counter - heap is now clean
        self._stale_heap_entries = 0
        self._stale_expiration_heap_entries = 0
        logger.debug(
            "Rebuilt eviction heaps: %d entries",
            len(self._eviction_heap),
        )

    def _record_eviction_success(self, entry: CompressionEntry) -> None:
        """Record successful compression when an entry is evicted without retrieval.

        HIGH FIX: State divergence on eviction
        When an entry is evicted and was NEVER retrieved, this indicates the
        compression was fully successful - the LLM never needed the original data.
        We notify the feedback system so it can learn from this success.

        Must be called with lock held (entry data access).
        Actual feedback notification happens outside lock.

        Args:
            entry: The entry being evicted.
        """
        # Capture entry data while we have the lock
        tool_name = entry.tool_name
        sig_hash = entry.tool_signature_hash
        strategy = entry.compression_strategy

        # We can't call feedback while holding the lock (would cause deadlock)
        # Instead, queue this for deferred processing
        if sig_hash is not None and strategy is not None:
            # Create a synthetic "success" event that we'll process later
            # Use a special retrieval type to indicate this was an eviction success
            success_event = RetrievalEvent(
                hash=entry.hash,
                query=None,
                items_retrieved=0,  # No retrieval happened
                total_items=entry.original_item_count,
                tool_name=tool_name,
                timestamp=time.time(),
                retrieval_type="eviction_success",  # Special marker
                tool_signature_hash=sig_hash,
            )
            self._pending_feedback_events.append(success_event)
            logger.debug(
                "Recorded eviction success: hash=%s strategy=%s",
                entry.hash[:8],
                strategy,
            )

    def _log_retrieval(
        self,
        hash_key: str,
        query: str | None,
        items_retrieved: int,
        total_items: int,
        tool_name: str | None,
        retrieval_type: str,
        tool_signature_hash: str | None = None,
    ) -> None:
        """Log a retrieval event. Must be called with lock held."""
        event = RetrievalEvent(
            hash=hash_key,
            query=query,
            items_retrieved=items_retrieved,
            total_items=total_items,
            tool_name=tool_name,
            timestamp=time.time(),
            retrieval_type=retrieval_type,
            tool_signature_hash=tool_signature_hash,
        )

        # maxlen keeps this bounded; no trim needed here.
        self._retrieval_events.append(event)

        # Queue event for feedback processing (will be processed after lock release)
        # This is safe because process_pending_feedback() uses the lock to atomically
        # swap out the pending list before processing
        self._pending_feedback_events.append(event)

    def process_pending_feedback(self) -> None:
        """Process pending feedback events.

        Forwards events to:
        1. CompressionFeedback - for learning compression hints
        2. TelemetryCollector - for the data flywheel
        3. TOIN - for cross-user intelligence network

        This is called automatically on each retrieval to ensure the
        feedback loop operates in real-time.
        """
        from ..telemetry import get_telemetry_collector
        from ..telemetry.toin import get_toin
        from .compression_feedback import get_compression_feedback

        # Get pending events and related entry data atomically
        with self._lock:
            events = self._pending_feedback_events
            self._pending_feedback_events = []

            # Gather entry data while holding lock to avoid race conditions
            # Tuple: (event, tool_name, sig_hash, strategy, compressed_content)
            event_data: list[
                tuple[RetrievalEvent, str | None, str | None, str | None, str | None]
            ] = []
            for event in events:
                entry = self._backend.get(event.hash)
                if entry:
                    # Use the ACTUAL tool_signature_hash stored during compression
                    # This MUST match the hash used by SmartCrusher
                    event_data.append(
                        (
                            event,
                            entry.tool_name,
                            entry.tool_signature_hash,  # The correct hash!
                            entry.compression_strategy,
                            entry.compressed_content,  # For TOIN field-level learning
                        )
                    )
                else:
                    event_data.append((event, None, None, None, None))

        # Process outside lock
        if event_data:
            feedback = get_compression_feedback()
            telemetry = get_telemetry_collector()
            toin = get_toin()

            for event, _tool_name, sig_hash, strategy, compressed_content in event_data:
                # Notify feedback system (pass strategy for success rate tracking)
                feedback.record_retrieval(event, strategy=strategy)

                # Extract query fields if present
                query_fields = None
                if event.query:
                    # Extract field:value patterns
                    query_fields = re.findall(r"(\w+)[=:]", event.query)

                # Notify telemetry for data flywheel
                try:
                    if sig_hash is not None:
                        telemetry.record_retrieval(
                            tool_signature_hash=sig_hash,
                            retrieval_type=event.retrieval_type,
                            query_fields=query_fields,
                        )
                except Exception:
                    # Telemetry should never break the feedback loop
                    logger.debug("Telemetry record_retrieval failed", exc_info=True)

                # Parse compressed content to extract items for TOIN field-level learning
                retrieved_items: list[dict[str, Any]] | None = None
                if compressed_content:
                    try:
                        parsed = json.loads(compressed_content)
                        # Handle both direct arrays and wrapped arrays
                        if isinstance(parsed, list):
                            # Filter to dicts only (field learning needs dict items)
                            retrieved_items = [item for item in parsed if isinstance(item, dict)]
                        elif isinstance(parsed, dict):
                            # Check for common wrapper patterns: {"items": [...], "results": [...]}
                            for key in ("items", "results", "data", "records"):
                                if key in parsed and isinstance(parsed[key], list):
                                    retrieved_items = [
                                        item for item in parsed[key] if isinstance(item, dict)
                                    ]
                                    break
                    except (json.JSONDecodeError, TypeError):
                        # Invalid JSON - skip field learning for this retrieval
                        pass

                # Notify TOIN for cross-user learning
                try:
                    if sig_hash is not None:
                        toin.record_retrieval(
                            tool_signature_hash=sig_hash,
                            retrieval_type=event.retrieval_type,
                            query=event.query,
                            query_fields=query_fields,
                            strategy=strategy,  # Pass strategy for success rate tracking
                            retrieved_items=retrieved_items,  # For field-level learning
                        )
                except Exception:
                    # TOIN should never break the feedback loop
                    logger.debug("TOIN record_retrieval failed", exc_info=True)


# Request-scoped store (for multi-tenant SaaS: one store per request/tenant)
_request_ccr_store: ContextVar[CompressionStore | None] = ContextVar(
    "headroom_request_ccr_store", default=None
)

# Lifetime floor for entries stored in this context (see ccr_ttl_at_least).
_ttl_floor: ContextVar[int] = ContextVar("headroom_ccr_ttl_floor", default=0)


@contextmanager
def ccr_ttl_at_least(seconds: float) -> Iterator[None]:
    """Entries stored inside this block live at least ``seconds``.

    A compress session's transcript carries CCR markers for as long as the
    session is kept, so the originals behind them must not expire first."""
    token = _ttl_floor.set(int(seconds))
    try:
        yield
    finally:
        _ttl_floor.reset(token)


@dataclass
class _PassPins:
    """Hashes stored during one compression pass, and whether a store was refused."""

    hashes: set[str] = field(default_factory=set)
    refused: bool = False


# The current compression pass's pins (``None`` outside one). A holder, not a
# value: worker threads run in copies of the context and must update the same one.
_request_pins: ContextVar[_PassPins | None] = ContextVar("headroom_ccr_request_pins", default=None)


def store_refused_this_pass() -> bool:
    """Whether this pass had a CCR write refused for lack of room beside its own entries.

    An output kept verbatim for that reason is not incompressible: the next
    pass may have room, so it must not be cached as a skip.
    """
    pass_pins = _request_pins.get()
    return pass_pins is not None and pass_pins.refused


@contextmanager
def pin_request_entries() -> Iterator[None]:
    """Keep every CCR entry stored in this block from being evicted by a later store in it.

    One compression pass returns a marker for each entry it stores, so making
    room by evicting an earlier one would hand the model a marker that is
    already dead. A store that finds no other room raises ``StorageError``
    and its producer keeps that output verbatim. Nested blocks share the
    outermost pass's pins.
    """
    if _request_pins.get() is not None:
        yield
        return
    token = _request_pins.set(_PassPins())
    try:
        yield
    finally:
        _request_pins.reset(token)


@contextmanager
def without_pins() -> Iterator[None]:
    """Look entries up in this block without pinning them to the current pass."""
    token = _request_pins.set(None)
    try:
        yield
    finally:
        _request_pins.reset(token)


# Writes held back by :func:`defer_writes` (``None`` when writes go straight in).
_deferred_writes: ContextVar[list[tuple[CompressionStore, CompressionEntry]] | None] = ContextVar(
    "headroom_ccr_deferred_writes", default=None
)


@contextmanager
def defer_writes(enabled: bool = True) -> Iterator[list[tuple[CompressionStore, CompressionEntry]]]:
    """Hold back every CCR write in this block; :func:`admit_deferred` makes them later.

    ``store`` still returns the hash, so a compression can run on a worker
    thread while the caller decides the order its entries compete for room in.
    With ``enabled`` false, writes go straight in and the list stays empty.
    """
    held: list[tuple[CompressionStore, CompressionEntry]] = []
    if not enabled:
        yield held
        return
    token = _deferred_writes.set(held)
    try:
        yield held
    finally:
        _deferred_writes.reset(token)


def admit_deferred(writes: list[tuple[CompressionStore, CompressionEntry]]) -> bool:
    """Make held-back writes in order; ``False`` at the first one refused.

    The producer never saw that refusal, so its output may point at an entry
    that was not kept: the caller must compute it again with writes going straight in.
    """
    for store, entry in writes:
        try:
            store._admit(entry)
        except StorageError:
            return False
    return True


def keep_deferred(writes: list[tuple[CompressionStore, CompressionEntry]]) -> bool:
    """Keep the writes of a candidate output that was chosen; ``False`` when refused.

    For a candidate made in a :func:`defer_writes` block of its own, so that a
    losing one stores nothing: call this only for the winner. Inside another
    :func:`defer_writes` block the writes join that block's, to be admitted
    with them; otherwise they are made now.
    """
    outer = _deferred_writes.get()
    if outer is None:
        return admit_deferred(writes)
    outer.extend(writes)
    return True


# Global store instance (lazy initialization)
_compression_store: CompressionStore | None = None
_store_lock = threading.Lock()


def set_request_compression_store(store: CompressionStore | None) -> None:
    """Set the compression store for the current request context.

    Used by middleware (e.g. SaaS) to provide a tenant-scoped store.
    When set, get_compression_store() returns this store instead of the global one.

    Args:
        store: CompressionStore to use for this request, or None to clear.
    """
    _request_ccr_store.set(store)


def clear_request_compression_store() -> None:
    """Clear the request-scoped compression store."""
    _request_ccr_store.set(None)


@contextmanager
def request_compression_store(store: CompressionStore | None) -> Iterator[None]:
    """Bind ``store`` as this context's CCR store, restoring the previous one.

    For code that receives the request's store as an argument while the
    helpers it calls resolve it through :func:`get_compression_store`: binding
    it for the duration keeps reads and writes on the same store, and the
    restore keeps it out of whatever runs next on the same context.
    """
    token = _request_ccr_store.set(store)
    try:
        yield
    finally:
        _request_ccr_store.reset(token)


def refuse_shared_store_when_stateless(
    stateless: bool, environ: Mapping[str, str] = os.environ
) -> None:
    """Stateless mode keeps retrieval content in this process only.

    A shared CCR backend (Redis or a plugin) or the shared ``/v1/compress``
    session store would send original content off the host, so either one
    with ``--stateless`` / ``HEADROOM_STATELESS`` is a startup error.
    ``environ`` lets a preset check validate settings before they are exported.

    Raises:
        ConfigurationError: ``stateless`` and a shared store is configured.
    """
    from ..exceptions import ConfigurationError

    if not stateless:
        return
    backend_type = (environ.get("HEADROOM_CCR_BACKEND") or "").strip().lower()
    if backend_type not in ("", "memory", "sqlite"):
        setting = f"HEADROOM_CCR_BACKEND={backend_type}"
    elif environ.get("HEADROOM_COMPRESS_SESSION_STORE", "").strip():
        setting = "HEADROOM_COMPRESS_SESSION_STORE"
    else:
        return
    raise ConfigurationError(
        f"{setting} keeps request content outside this process, which stateless mode "
        "(--stateless / HEADROOM_STATELESS) forbids; unset it or run without --stateless."
    )


def _create_default_ccr_backend() -> CompressionStoreBackend | None:
    """Create a CCR backend from env (e.g. HEADROOM_CCR_BACKEND=redis).

    Default (env unset or "sqlite"): SQLiteBackend at workspace_dir()/ccr_store.db
    — restart-safe and shared across worker processes, which the
    session-scale 30-minute TTL assumes.
    "memory" opts back into the in-process dict. "redis" shares one store
    across replicas (HEADROOM_REDIS_URL; headroom.cache.backends.redis) unless a
    plugin registers that name. Other values load adapters via setuptools entry
    point 'headroom.ccr_backend'.
    Returns None to use InMemoryBackend.

    Stateless mode (``--stateless`` / ``HEADROOM_STATELESS``) never opens the
    SQLite file: the entries it would hold are the verbatim tool outputs that
    stateless deployments run stateless to keep off disk. The default and an
    explicit ``sqlite`` both fall back to the in-process store (retrieval then
    does not survive a restart or cross workers, which is the documented
    stateless trade-off). A shared backend (redis, an entry point) or the
    shared session store is refused: see :func:`refuse_shared_store_when_stateless`.
    """
    from ..paths import persistence_allowed, process_is_stateless

    refuse_shared_store_when_stateless(process_is_stateless())

    from ..ccr.context_mode import ContextBackend, context_mode

    if context_mode():
        return ContextBackend()

    backend_type = (os.environ.get("HEADROOM_CCR_BACKEND") or "").strip().lower()
    session_store = os.environ.get("HEADROOM_COMPRESS_SESSION_STORE", "").strip()
    if not backend_type and session_store:
        # Replicas sharing compress sessions share the CCR store too: a marker
        # in a replayed transcript must resolve on whichever replica serves it.
        from .backends.redis import RedisBackend

        return RedisBackend(session_store)
    if backend_type == "memory":
        return None
    if not backend_type or backend_type == "sqlite":
        if not persistence_allowed("CCR retrieval store (ccr_store.db)"):
            return None
        try:
            from .backends.sqlite import SQLiteBackend

            return SQLiteBackend()
        except Exception as e:
            logger.warning(
                "Failed to initialize SQLite CCR backend (%s); "
                "falling back to in-memory store. Retrieval will not "
                "survive proxy restarts.",
                e,
            )
            return None
    try:
        from importlib.metadata import entry_points

        all_eps = entry_points(group="headroom.ccr_backend")
        ep = next((e for e in all_eps if e.name == backend_type), None)
        if ep is None and backend_type == "redis":
            # Built in: one store for every replica behind a gateway. A plugin
            # registered as "redis" still wins, above.
            from .backends.redis import RedisBackend

            url = os.environ.get("HEADROOM_REDIS_URL", "").strip() or session_store
            if not url:
                logger.error(
                    "HEADROOM_CCR_BACKEND=redis needs HEADROOM_REDIS_URL; using the "
                    "in-process store, so a marker resolves only on the replica that made it"
                )
                return None
            return RedisBackend(url)
        if ep is None:
            logger.warning(
                "HEADROOM_CCR_BACKEND=%s but no entry point headroom.ccr_backend[%s]",
                backend_type,
                backend_type,
            )
            return None
        fn = ep.load()
        kwargs = {
            "url": os.environ.get("HEADROOM_REDIS_URL", ""),
            "tenant_prefix": os.environ.get("HEADROOM_CCR_TENANT_PREFIX", ""),
        }
        backend: CompressionStoreBackend = fn(**kwargs)
        return backend
    except Exception as e:
        # The backend's exception can echo HEADROOM_REDIS_URL (credentials included),
        # so no level logs its message; DEBUG gets describe_exception (types and frames).
        logger.warning(
            "Failed to load CCR backend %s (%s); falling back to the in-process store. "
            "Retrieval will not survive proxy restarts or cross worker processes.",
            backend_type,
            safe_id(e),
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("CCR backend %s load failure: %s", backend_type, describe_exception(e))
        return None


def get_compression_store(
    max_entries: int = 1000,
    default_ttl: int | None = None,
    backend: CompressionStoreBackend | None = None,
) -> CompressionStore:
    """Get the compression store instance.

    If a request-scoped store was set (e.g. by SaaS middleware), returns it.
    Otherwise uses lazy-initialized global singleton. Backend can be supplied
    explicitly or created from env (HEADROOM_CCR_BACKEND) when building the global.

    Args:
        max_entries: Maximum entries (only used on first call for global store).
        default_ttl: Default TTL (only used on first call for global store).
            When omitted, HEADROOM_CCR_TTL_SECONDS overrides the 1800-second default.
        backend: Custom storage backend (only used on first call for global store).
                 Defaults to InMemoryBackend if not provided; env backend used if backend is None.

    Returns:
        Request-scoped CompressionStore if set, else global CompressionStore instance.
    """
    request_store = _request_ccr_store.get()
    if request_store is not None:
        return request_store

    global _compression_store
    if _compression_store is None:
        with _store_lock:
            if _compression_store is None:
                if backend is None:
                    backend = _create_default_ccr_backend()
                effective_default_ttl = (
                    default_ttl if default_ttl is not None else _get_env_default_ttl_seconds()
                )
                _compression_store = CompressionStore(
                    max_entries=max_entries,
                    default_ttl=effective_default_ttl,
                    backend=backend,
                )
    return _compression_store


def detach_compression_store() -> None:
    """Drop the global compression store without clearing it.

    The next :func:`get_compression_store` builds a fresh store from the
    current settings. Unlike :func:`reset_compression_store`, the old store's
    entries are left as they are: nothing is deleted from its backend, so a
    SQLite file is neither written nor emptied. Used when the proxy switches to
    stateless mode at runtime. The old backend is not closed, because code
    that already holds the old store may still be using it; only its Redis
    guard is unregistered, so /health and /metrics stop reporting it.
    """
    global _compression_store

    with _store_lock:
        guard = getattr(getattr(_compression_store, "_backend", None), "_guard", None)
        if guard is not None:
            guard.close()
        _compression_store = None


def reset_compression_store() -> None:
    """Reset the global compression store. Mainly for testing."""
    global _compression_store

    with _store_lock:
        if _compression_store is not None:
            _compression_store.clear()
            if hasattr(_compression_store, "close"):
                try:
                    _compression_store.close()
                except Exception:
                    pass
        _compression_store = None
