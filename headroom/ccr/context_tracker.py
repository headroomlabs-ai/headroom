"""Multi-turn context tracking for CCR (Compress-Cache-Retrieve).

This module tracks compressed content across conversation turns and
provides intelligent context expansion based on query relevance.

Key features:
1. Track all compression hashes across the conversation
2. Analyze new queries to detect if they need expanded context
3. Proactively expand relevant compressed content before LLM responds
4. Prevent "context amnesia" where earlier compressed data is forgotten

Example:
    Turn 1: Search returns 100 files → compressed to 10 (hash=abc123)
    Turn 5: User asks "What about auth middleware?"

    Without tracking: LLM doesn't know auth_middleware.py exists
    With tracking: Tracker detects "auth middleware" might be in abc123,
                   proactively expands it, LLM gets the full context
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from ..cache.compression_cache import _is_tool_result_message
from ..cache.compression_store import get_compression_store

logger = logging.getLogger(__name__)

# Wrapper around injected proactive-expansion text. The proxy places this
# block after the last cache breakpoint and strips it from the prefix-tracker
# snapshot so a later overlay/restart never has to replay it (#4287).
PROACTIVE_EXPANSION_OPEN_TAG = "<headroom_proactive_expansion>"
PROACTIVE_EXPANSION_CLOSE_TAG = "</headroom_proactive_expansion>"


def looks_like_claude_code_compact_summary(*texts: str | None) -> bool:
    """Return true for Claude Code `/compact` continuation summaries.

    Claude Code can carry a previous session forward by injecting a compact
    conversation summary into a fresh session. Those summaries are already
    context; tracking them for CCR proactive expansion makes Headroom re-add
    stale session state to later turns. Keep this detector deliberately narrow
    so ordinary tool output that happens to mention "summary" remains eligible.
    """
    combined = " ".join(text.strip() for text in texts if text and text.strip())
    if not combined:
        return False

    normalized = " ".join(combined.lower().split())
    has_summary = "summary" in normalized or "summarized" in normalized

    if "this session is being continued from a previous conversation" in normalized and has_summary:
        return True

    if "conversation is summarized below" in normalized and (
        "ran out of context" in normalized or "previous conversation" in normalized
    ):
        return True

    return (
        "/compact" in normalized
        and "claude" in normalized
        and has_summary
        and ("conversation" in normalized or "session" in normalized)
    )


@dataclass
class CompressedContext:
    """Represents a piece of compressed context from the conversation.

    The ``workspace_key`` field is **required**: it ties every tracked
    compression to a single project/CWD identity so cross-project
    proactive expansion cannot leak. The empty string is a valid value
    (used by unit tests that don't exercise scoping) but the production
    proxy NEVER passes empty — ``track_compression`` is gated on a
    resolved workspace before the call. Reverting this to optional
    re-opens the cross-project leak (incident reported by Jocelyn,
    2026-05-26): a tamag0 Python file surfaced inside a daphni-rails
    Ruby session because the shared in-memory tracker had no provenance
    key.
    """

    hash_key: str
    turn_number: int
    timestamp: float
    tool_name: str | None
    original_item_count: int
    compressed_item_count: int
    query_context: str  # The query/context when compression happened
    sample_content: str  # Preview of what was compressed (for relevance matching)
    workspace_key: str  # Stable per-project identity (see ProjectResolver in storage_router)


def _block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return ""


#: Occurrence of a marker outside a tool result when no turn anchors it (see marker_occurrences).
TEXT_OCCURRENCE = "text"


def _turn_anchor(message: dict[str, Any]) -> str | None:
    """Identity of the turn ``message`` starts, or None if it starts none.

    A turn starts at a user message that is not a tool-result continuation,
    the same boundary ``apply_keep_last_turns`` trims on, so trimming keeps or
    drops a turn whole and never changes the anchor of a turn it keeps. Only
    the text is hashed: ``cache_control`` breakpoints move between requests.
    """
    if message.get("role") != "user" or _is_tool_result_message(message):
        return None
    text = _block_text(message.get("content"))
    return "text:" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def marker_occurrences(
    messages: list[dict[str, Any]], hashes: Collection[str]
) -> dict[str, list[str]]:
    """Where each CCR hash's marker sits in ``messages``, as stable identities.

    A marker inside a ``tool_result`` is identified by its ``tool_use_id``,
    which is unique per tool call and unchanged every time the client replays
    the history. Used to age a tracked context by occurrence rather than by
    content hash (#709): identical output in another conversation is the same
    hash but a different occurrence.

    A marker anywhere else is identified by the user message that started its
    turn. Its message index would not do: the index moves when history is
    trimmed (``apply_keep_last_turns``), and a moved index looks like a new
    occurrence and revives an expired context. The turn's opening message
    survives trimming unchanged, while a new conversation that produces the
    same compressed text opens its turn with a different message, so it gets a
    fresh age. Markers before any turn start share :data:`TEXT_OCCURRENCE`.

    Only text that :meth:`CCRToolInjector.marker_hashes` recognises as a
    marker counts, never a bare ``hash=<id>`` mention.
    """
    from .tool_injection import CCRToolInjector

    scanner = CCRToolInjector()
    found: dict[str, list[str]] = {h: [] for h in hashes}
    text_occurrence = TEXT_OCCURRENCE
    for message in messages:
        if not isinstance(message, dict):
            continue
        text_occurrence = _turn_anchor(message) or text_occurrence
        content = message.get("content")
        pieces: list[tuple[str, str]] = []
        if isinstance(content, str):
            pieces.append((text_occurrence, content))
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result" and block.get("tool_use_id"):
                    # Each nested text block on its own, as scan_for_markers
                    # scans them: joining them would let one marker pattern
                    # rescan the whole tool output from every block.
                    occurrence = f"tool:{block['tool_use_id']}"
                    nested = block.get("content")
                    if isinstance(nested, str):
                        pieces.append((occurrence, nested))
                    elif isinstance(nested, list):
                        for item in nested:
                            if isinstance(item, dict) and item.get("type") == "text":
                                pieces.append((occurrence, str(item.get("text", ""))))
                elif block.get("type") == "text":
                    pieces.append((text_occurrence, str(block.get("text", ""))))
        for occurrence, text in pieces:
            # Only a recognised marker is an occurrence, the same test
            # scan_for_markers applies: a later message that merely mentions
            # `hash=<id>` must not look like a fresh compression of it.
            for hash_key in scanner.marker_hashes(text):
                if hash_key in found and occurrence not in found[hash_key]:
                    found[hash_key].append(occurrence)
    return found


@dataclass
class ExpansionRecommendation:
    """Recommendation to expand compressed context."""

    hash_key: str
    reason: str
    relevance_score: float


@dataclass
class ContextTrackerConfig:
    """Configuration for context tracking."""

    # Whether tracking is enabled
    enabled: bool = True

    # Maximum contexts to track (LRU eviction)
    max_tracked_contexts: int = 100

    # Relevance threshold for recommending expansion (0-1)
    relevance_threshold: float = 0.3

    # Maximum age for contexts (seconds) - older contexts less likely to expand
    max_context_age_seconds: float = 300.0  # 5 minutes

    # Whether to proactively expand based on query analysis
    proactive_expansion: bool = True

    # Maximum items to proactively expand per turn
    max_proactive_expansions: int = 2

    # Maximum distance, in compressing turns, between a context's first
    # tracking and the query (#709). Wall-clock age alone lets a fast agentic
    # session re-inject output from many turns back; this gates on how far the
    # conversation has moved instead. 0 disables the turn gate.
    max_turn_distance: int = 10


class ContextTracker:
    """Tracks compressed contexts across conversation turns.

    This tracker maintains awareness of what has been compressed
    and can recommend expansions when new queries might need that data.

    Usage:
        tracker = ContextTracker()

        # Track compression events
        tracker.track_compression(
            hash_key="abc123",
            turn_number=1,
            tool_name="Bash",
            original_count=100,
            compressed_count=10,
            query_context="find all python files",
            sample_content='["src/main.py", "src/auth.py", ...]',
        )

        # On new user message, check for expansion needs
        recommendations = tracker.analyze_query(
            query="What about the authentication code?",
            current_turn=5,
        )

        # recommendations might suggest expanding abc123 because
        # "authentication" matches "auth.py" in the sample content
    """

    def __init__(self, config: ContextTrackerConfig | None = None):
        self.config = config or ContextTrackerConfig()
        self._contexts: dict[str, CompressedContext] = {}
        self._turn_order: list[str] = []  # For LRU
        # (hash, workspace, occurrence) -> (turn, timestamp) of first tracking.
        # Age belongs to an occurrence of a marker, not to the content hash:
        # identical output compressed in another conversation shares the hash
        # but is a new occurrence and starts a fresh age (#709).
        self._first_seen: OrderedDict[tuple[str, str, str], tuple[int, float]] = OrderedDict()
        self._current_turn: int = 0

    def track_compression(
        self,
        hash_key: str,
        turn_number: int,
        tool_name: str | None,
        original_count: int,
        compressed_count: int,
        *,
        workspace_key: str,
        query_context: str = "",
        sample_content: str = "",
        occurrence_keys: Collection[str] | None = None,
    ) -> None:
        """Track a compression event.

        Args:
            hash_key: The CCR hash for this compression.
            turn_number: The conversation turn number.
            tool_name: Name of the tool whose output was compressed.
            original_count: Original item count.
            compressed_count: Compressed item count.
            workspace_key: Stable per-project identity (e.g. the
                ``ProjectResolver`` key for the request's CWD). REQUIRED:
                cross-workspace expansion is the bug class this guards
                against. Pass the empty string only from tests that
                explicitly exercise the no-scoping path.
            query_context: The user query when compression happened.
            sample_content: Sample of the content for relevance matching.
            occurrence_keys: Stable identities of where this hash's marker
                sits in the request (see :func:`marker_occurrences`). A
                replayed occurrence keeps the age of its first tracking; a
                new one starts fresh. ``None`` treats the workspace as the
                only occurrence.
        """
        if not self.config.enabled:
            return

        if looks_like_claude_code_compact_summary(query_context, sample_content):
            logger.debug(
                "CCR Tracker: skipped Claude Code compact summary %s for proactive expansion",
                hash_key,
            )
            return

        # Every request re-sends the history, so the same hash is tracked again
        # on each turn it stays in the conversation. Keep the turn and time it
        # was first tracked: refreshing them made a context that never left the
        # history look new forever, so neither the age gate nor the turn gate
        # in analyze_query could ever fire (#709).
        # The youngest occurrence in this request sets the age, so a fresh
        # compression is never aged by an older one of the same output.
        first_turn, first_time = self._first_seen_for(
            hash_key, workspace_key, occurrence_keys, turn_number
        )
        context = CompressedContext(
            hash_key=hash_key,
            turn_number=first_turn,
            timestamp=first_time,
            tool_name=tool_name,
            original_item_count=original_count,
            compressed_item_count=compressed_count,
            query_context=query_context,
            sample_content=sample_content[:2000],  # Limit sample size
            workspace_key=workspace_key,
        )

        # Add or update context
        if hash_key in self._contexts:
            self._turn_order.remove(hash_key)
        self._contexts[hash_key] = context
        self._turn_order.append(hash_key)

        # LRU eviction
        while len(self._contexts) > self.config.max_tracked_contexts:
            oldest = self._turn_order.pop(0)
            del self._contexts[oldest]
            for key in [key for key in self._first_seen if key[0] == oldest]:
                del self._first_seen[key]

        self._current_turn = max(self._current_turn, turn_number)

        logger.debug(
            f"CCR Tracker: Tracked compression {hash_key} "
            f"({original_count} -> {compressed_count} items)"
        )

    def _first_seen_for(
        self,
        hash_key: str,
        workspace_key: str,
        occurrence_keys: Collection[str] | None,
        turn_number: int,
    ) -> tuple[int, float]:
        now = time.time()
        occurrences = list(occurrence_keys) if occurrence_keys else [""]
        youngest: tuple[int, float] | None = None
        for occurrence in occurrences:
            key = (hash_key, workspace_key, occurrence)
            seen = self._first_seen.get(key)
            if seen is None:
                seen = (turn_number, now)
                self._first_seen[key] = seen
            else:
                self._first_seen.move_to_end(key)
            if youngest is None or seen[1] > youngest[1]:
                youngest = seen
        # Bounded like the contexts: one hash can recur many times.
        limit = self.config.max_tracked_contexts * 20
        while len(self._first_seen) > limit:
            self._first_seen.popitem(last=False)
        assert youngest is not None
        return youngest

    def analyze_query(
        self,
        query: str,
        current_turn: int | None = None,
        *,
        workspace_key: str,
        present_hashes: Collection[str] | None = None,
    ) -> list[ExpansionRecommendation]:
        """Analyze a query to find relevant compressed contexts.

        Args:
            query: The user's query/message.
            current_turn: Current turn number (for age calculation).
            workspace_key: Stable per-project identity. ONLY contexts
                whose ``workspace_key`` matches will be considered for
                expansion. This is the gate that prevents cross-project
                leaks (e.g. Project A's Python code surfacing in
                Project B's Ruby query). REQUIRED — callers MUST resolve
                a workspace before invoking; the empty string short-
                circuits to an empty result set rather than matching
                empty-keyed test contexts to avoid accidental crossover.
            present_hashes: CCR hashes whose markers appear in the request
                being answered. When given, only those contexts may expand.
                One workspace can serve several live conversations at once
                (a Claude Code lead and its teammates share a cwd), and a
                compression the requesting conversation never received is
                another conversation's tool output, not context it lost
                (#1174). ``None`` skips this filter.

        Returns:
            List of expansion recommendations, sorted by relevance.
        """
        if not self.config.enabled or not self.config.proactive_expansion:
            return []

        # Empty workspace = caller couldn't resolve project identity.
        # Fail closed: return nothing. The user loses the proactive
        # expansion optimization on this turn (which is fine — it's an
        # optimization, not correctness) and avoids any cross-workspace
        # match. See `feedback_no_silent_fallbacks`: an empty workspace
        # is the loud failure, not a license to match anything.
        if not workspace_key:
            logger.debug(
                "CCR Tracker: analyze_query called with empty workspace_key; "
                "returning no recommendations (fail-closed)"
            )
            return []

        if current_turn is not None:
            self._current_turn = current_turn

        recommendations: list[ExpansionRecommendation] = []
        now = time.time()

        for hash_key, context in self._contexts.items():
            # Workspace filter — the cross-project leak gate. Skip
            # entries that belong to a different project than the one
            # the current request resolved to.
            if context.workspace_key != workspace_key:
                continue
            if present_hashes is not None and hash_key not in present_hashes:
                continue

            # Check age
            age = now - context.timestamp
            if age > self.config.max_context_age_seconds:
                continue

            # Check conversational distance (#709): in a fast agentic session
            # many compressing turns fit inside the wall-clock window.
            turn_distance = max(0, self._current_turn - context.turn_number)
            max_turns = self.config.max_turn_distance
            if max_turns > 0 and turn_distance > max_turns:
                continue

            # Calculate relevance
            relevance = self._calculate_relevance(query, context)

            # Age discount: older contexts get lower scores
            age_factor = 1.0 - (age / self.config.max_context_age_seconds) * 0.5
            relevance *= age_factor

            # Turn discount, same shape: up to 50% off at the distance limit,
            # so a context near the limit needs a strong match to survive.
            if max_turns > 0:
                relevance *= 1.0 - (turn_distance / max_turns) * 0.5

            if relevance >= self.config.relevance_threshold:
                recommendations.append(
                    ExpansionRecommendation(
                        hash_key=hash_key,
                        reason=self._generate_reason(query, context, relevance),
                        relevance_score=relevance,
                    )
                )

        # Sort by relevance, limit count
        recommendations.sort(key=lambda r: r.relevance_score, reverse=True)
        return recommendations[: self.config.max_proactive_expansions]

    def _calculate_relevance(
        self,
        query: str,
        context: CompressedContext,
    ) -> float:
        """Calculate relevance score between query and compressed context.

        Uses simple but effective heuristics:
        1. Keyword overlap with sample content
        2. Keyword overlap with original query context
        3. Tool name relevance
        """
        query_lower = query.lower()
        query_words = set(self._extract_keywords(query_lower))

        if not query_words:
            return 0.0

        score = 0.0

        # Check sample content overlap
        sample_lower = context.sample_content.lower()
        sample_words = set(self._extract_keywords(sample_lower))

        if sample_words:
            overlap = query_words & sample_words
            score += len(overlap) / len(query_words) * 0.5

            # Bonus for exact substring matches
            for word in query_words:
                if len(word) >= 4 and word in sample_lower:
                    score += 0.2

        # Check original query context overlap
        if context.query_context:
            context_lower = context.query_context.lower()
            context_words = set(self._extract_keywords(context_lower))

            if context_words:
                overlap = query_words & context_words
                score += len(overlap) / len(query_words) * 0.3

        # Tool name relevance
        if context.tool_name:
            tool_lower = context.tool_name.lower()
            # File operations more likely to need expansion
            if any(w in tool_lower for w in ["find", "glob", "search", "grep", "ls"]):
                if any(w in query_lower for w in ["file", "where", "find", "show", "list"]):
                    score += 0.1

        return min(score, 1.0)

    def _extract_keywords(self, text: str) -> list[str]:
        """Extract meaningful keywords from text."""
        # Remove common punctuation, split into words
        words = re.findall(r"\b[a-z][a-z0-9_.-]*[a-z0-9]\b|\b[a-z]{2,}\b", text)

        # Filter stop words and very short words
        stop_words = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "shall",
            "can",
            "need",
            "dare",
            "ought",
            "used",
            "to",
            "of",
            "in",
            "for",
            "on",
            "with",
            "at",
            "by",
            "from",
            "as",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "under",
            "again",
            "further",
            "then",
            "once",
            "here",
            "there",
            "when",
            "where",
            "why",
            "how",
            "all",
            "each",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "no",
            "nor",
            "not",
            "only",
            "own",
            "same",
            "so",
            "than",
            "too",
            "very",
            "just",
            "and",
            "but",
            "if",
            "or",
            "because",
            "until",
            "while",
            "this",
            "that",
            "these",
            "those",
            "what",
            "which",
            "who",
            "whom",
            "it",
            "its",
            "me",
            "my",
            "i",
            "you",
        }

        return [w for w in words if w not in stop_words and len(w) >= 2]

    def _generate_reason(
        self,
        query: str,
        context: CompressedContext,
        relevance: float,
    ) -> str:
        """Generate human-readable reason for expansion recommendation."""
        parts = []

        if context.tool_name:
            parts.append(f"from {context.tool_name}")

        parts.append(
            f"{context.original_item_count} items compressed in turn {context.turn_number}"
        )

        if relevance > 0.5:
            parts.append("high relevance to current query")
        else:
            parts.append("possible relevance to current query")

        return ", ".join(parts)

    def execute_expansions(
        self,
        recommendations: list[ExpansionRecommendation],
    ) -> list[dict[str, Any]]:
        """Execute expansion recommendations and return the expanded content.

        Args:
            recommendations: List of expansion recommendations.

        Returns:
            List of expanded content dicts with hash, content, and metadata.
        """
        store = get_compression_store()
        results = []

        for rec in recommendations:
            try:
                # Retrieval is by hash: proactive expansion always restores the
                # full original content (no partial/search expansion).
                entry = store.retrieve(rec.hash_key)
                if entry:
                    results.append(
                        {
                            "hash": rec.hash_key,
                            "type": "full",
                            "content": entry.original_content,
                            "item_count": entry.original_item_count,
                            "reason": rec.reason,
                            "tokens": getattr(entry, "original_tokens", 0)
                            or (len(entry.original_content) // 4),
                        }
                    )
                    logger.info(
                        f"CCR Tracker: Proactively expanded {rec.hash_key} "
                        f"({entry.original_item_count} items)"
                    )
            except Exception as e:
                logger.warning(f"CCR Tracker: Failed to expand {rec.hash_key}: {e}")

        return results

    def format_expansions_for_context(
        self,
        expansions: list[dict[str, Any]],
        *,
        workspace_label: str | None = None,
    ) -> str:
        """Format expansions as additional context for the LLM.

        Args:
            expansions: Results from execute_expansions.
            workspace_label: Optional workspace name (e.g. project
                basename) printed in the block header. Symmetry with the
                memory injection block — both surfaces declare their
                provenance so the model can reason about applicability
                instead of treating the block as prompt injection.
                See GH #462 (Fix C).

        Returns:
            Formatted string to add to context.
        """
        if not expansions:
            return ""

        header = "[Proactive Context Expansion - relevant to your query"
        if workspace_label:
            header += f" | workspace: {workspace_label}"
        header += "]"
        parts = [header]

        for exp in expansions:
            # Expansions are always full (retrieval is by hash).
            parts.append(f"\n--- Expanded from earlier ({exp['reason']}) ---")
            parts.append(exp["content"])

        parts.append("[End Proactive Expansion]")
        body = "\n".join(parts)
        # Escape any stray close tag in payload to prevent wrapper boundary forgery
        body = body.replace(PROACTIVE_EXPANSION_CLOSE_TAG, "<\\/headroom_proactive_expansion>")
        return f"{PROACTIVE_EXPANSION_OPEN_TAG}\n{body}\n{PROACTIVE_EXPANSION_CLOSE_TAG}"

    def get_tracked_hashes(self) -> list[str]:
        """Get list of currently tracked hashes."""
        return list(self._contexts.keys())

    def get_stats(self) -> dict[str, Any]:
        """Get tracker statistics."""
        return {
            "tracked_contexts": len(self._contexts),
            "current_turn": self._current_turn,
            "config": {
                "enabled": self.config.enabled,
                "max_contexts": self.config.max_tracked_contexts,
                "relevance_threshold": self.config.relevance_threshold,
                "proactive_expansion": self.config.proactive_expansion,
            },
            "contexts": [
                {
                    "hash": ctx.hash_key,
                    "turn": ctx.turn_number,
                    "tool": ctx.tool_name,
                    "items": f"{ctx.compressed_item_count}/{ctx.original_item_count}",
                }
                for ctx in self._contexts.values()
            ],
        }

    def clear(self) -> None:
        """Clear all tracked contexts."""
        self._contexts.clear()
        self._turn_order.clear()
        self._first_seen.clear()
        self._current_turn = 0


# Process-wide singleton — kept only for the unit-test API surface.
# The production proxy holds its tracker as ``self.ccr_context_tracker``
# on the long-lived server object (see ``proxy/server.py:562``), NOT
# through this module-level handle. The old comment claiming this was
# "per-session" was wrong AND dangerous: it was the implicit license
# behind the cross-project leak Jocelyn reported (a single shared
# tracker has no way to keep Project A's compression sample out of
# Project B's analyze_query). Treat this handle as test-only.
_context_tracker: ContextTracker | None = None


def get_context_tracker() -> ContextTracker:
    """Get the process-wide context tracker (TEST-ONLY).

    Production code holds the tracker on the proxy server object so
    one process can scope multiple workspaces via the
    ``track_compression(..., workspace_key=...)`` /
    ``analyze_query(..., workspace_key=...)`` parameters. Code paths
    that reach here in a production-style flow should be considered
    broken — there is no caller-provided workspace identity at this
    layer.
    """
    global _context_tracker
    if _context_tracker is None:
        _context_tracker = ContextTracker()
    return _context_tracker


def reset_context_tracker() -> None:
    """Reset the global context tracker."""
    global _context_tracker
    if _context_tracker is not None:
        _context_tracker.clear()
    _context_tracker = None
