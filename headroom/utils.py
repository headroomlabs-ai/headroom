"""Shared utilities for Headroom SDK."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import uuid
import warnings
from datetime import datetime, timezone
from typing import Any, TypeVar

_K = TypeVar("_K")
_V = TypeVar("_V")

# Marker format for Headroom modifications
MARKER_PREFIX = "<headroom:"
MARKER_SUFFIX = ">"

_REMINDER_OPEN = re.compile(r"<system-reminder(?=[\s>])[^<>]*>", re.IGNORECASE)
_REMINDER_CLOSE = re.compile(r"</system-reminder\s*>", re.IGNORECASE)


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return str(uuid.uuid4())


def format_exception_message(exc: BaseException) -> str:
    """Return exception text with a useful fallback for empty messages."""
    message = str(exc)
    return message or f"{type(exc).__name__} (no message)"


def compute_hash(data: str | bytes) -> str:
    """Compute SHA256 hash, returning hex string."""
    if isinstance(data, str):
        data = data.encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(data).hexdigest()


def compute_short_hash(data: str | bytes, length: int = 16) -> str:
    """Compute truncated SHA256 hash."""
    return compute_hash(data)[:length]


def remember_bounded(cache: dict[_K, _V], key: _K, value: _V, maxsize: int) -> None:
    """Store ``key`` as the newest entry of ``cache``, keeping at most ``maxsize``.

    ``cache`` is a plain dict used as a least-recently-used cache: insertion
    order is recency order, so the first key is the stalest and is evicted
    first. Call this again on a cache hit to mark the key recently used.

    Meant for caches keyed by client-controlled strings, such as a proxied
    request's ``model`` field: the entry count stays bounded however many
    distinct keys arrive, and an evicted key is recomputed on its next use
    rather than answered wrongly.

    Safe to call from several threads without a lock: a race can evict a key
    early or leave the cache briefly one entry over ``maxsize``, never raise.

    Args:
        cache: The dict to update in place.
        key: Cache key.
        value: Value to store.
        maxsize: Maximum number of entries. ``<= 0`` stores nothing.
    """
    if maxsize <= 0:
        cache.clear()
        return
    cache.pop(key, None)
    while len(cache) >= maxsize:
        try:
            oldest = next(iter(cache))
        except (StopIteration, RuntimeError):
            # Emptied, or resized by another thread mid-iteration.
            break
        cache.pop(oldest, None)
    cache[key] = value


def fast_hash(data: str | bytes, length: int = 16) -> str:
    """Fast non-cryptographic content hash for caches and dedup.

    Uses MD5 (2-3x faster than SHA256).  Not used for security — only for
    content-addressable lookups in compression caches, prefix tracking, etc.

    .. deprecated::
        Use ``hashlib.md5(data).hexdigest()[:length]``, encoding ``str``
        input as UTF-8 first. For ``str`` input and the default length,
        :func:`headroom.parser.compute_hash` returns the same value.
    """
    warnings.warn(
        "fast_hash is deprecated and will be removed in a future release; "
        "use hashlib.md5(data).hexdigest()[:length], encoding str input as UTF-8 first.",
        DeprecationWarning,
        stacklevel=2,
    )
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.md5(data).hexdigest()[:length]  # nosec B324


def _strip_system_reminders(text: str) -> str:
    """Remove complete harness reminders while keeping surrounding user text."""
    parts: list[str] = []
    cursor = 0
    while opening := _REMINDER_OPEN.search(text, cursor):
        closing = _REMINDER_CLOSE.search(text, opening.end())
        if closing is None:
            break
        parts.append(text[cursor : opening.start()])
        end = closing.end()
        if opening.start() and end < len(text):
            if not text[opening.start() - 1].isspace() and not text[end].isspace():
                parts.append(" ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts).strip()


_TOOL_LOADED_NOTE = "Tool loaded."


def _is_tool_search_load(content: list[Any]) -> bool:
    """A tool_result turn answering Claude Code's ToolSearch: its
    ``tool_reference`` blocks come with a "Tool loaded." text block that is a
    harness note, not the user's question."""
    return any(
        isinstance(block, dict)
        and block.get("type") == "tool_result"
        and isinstance(block.get("content"), list)
        and any(
            isinstance(ref, dict) and ref.get("type") == "tool_reference"
            for ref in block["content"]
        )
        for block in content
    )


def typed_text_parts(content: list[Any]) -> list[str]:
    """What the user typed in each text part, without tool results and harness text."""
    # Drop only the ToolSearch note; other text in that turn still counts.
    load_note = _TOOL_LOADED_NOTE if _is_tool_search_load(content) else None
    return [
        text
        for block in content
        if isinstance(block, dict) and block.get("type") in ("text", "input_text")
        for text in (_strip_system_reminders(str(block.get("text", ""))),)
        if text and text != load_note
    ]


def extract_user_query(
    messages: list[dict[str, Any]], *, latest_user_turn_only: bool = False
) -> str:
    """Extract the most recent user question from messages.

    Used to pass context through the compression pipeline so transforms like
    SmartCrusher can score items by relevance to the user's actual question,
    not just by statistical properties (position, anomaly, boundary).

    Args:
        messages: Conversation messages, oldest first.
        latest_user_turn_only: Stop at the newest user message instead of
            walking back through earlier ones when it yields no text. Callers
            that treat the query as "what this turn is about" want this: on a
            tool_result continuation turn the newest user message carries no
            text, and resurrecting an older turn's question would make them
            act on a stale intent.
    """
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                user_text = _strip_system_reminders(content)
                if user_text:
                    return user_text
            if isinstance(content, list):
                user_text = "\n".join(typed_text_parts(content))
                if user_text:
                    return user_text
            if latest_user_turn_only:
                return ""
    return ""


def compute_messages_hash(messages: list[dict[str, Any]]) -> str:
    """Compute hash of messages list for deduplication."""
    # Serialize deterministically
    serialized = json.dumps(messages, sort_keys=True, separators=(",", ":"))
    return compute_short_hash(serialized)


def compute_prefix_hash(messages: list[dict[str, Any]], prefix_count: int | None = None) -> str:
    """
    Compute hash of message prefix for cache alignment.

    Args:
        messages: List of messages.
        prefix_count: Number of messages to include (default: all system messages + 1).

    Returns:
        Hash of the prefix content.
    """
    if not messages:
        return compute_short_hash("")

    if prefix_count is None:
        # Default: system messages + first non-system
        prefix_count = 1
        for i, msg in enumerate(messages):
            if msg.get("role") == "system":
                prefix_count = i + 2
            else:
                break

    prefix_messages = messages[:prefix_count]
    serialized = json.dumps(prefix_messages, sort_keys=True, separators=(",", ":"))
    return compute_short_hash(serialized)


def format_timestamp(dt: datetime | None = None) -> str:
    """Format a datetime as an ISO 8601 UTC string with a ``Z`` suffix.

    A timezone-aware ``dt`` is converted to UTC first; a naive ``dt`` is assumed
    to already be UTC. This keeps the output valid: appending ``Z`` to an aware
    datetime's ``isoformat()`` would emit ``...+00:00Z`` (which even
    ``datetime.fromisoformat`` rejects), and for a non-UTC offset it would label
    the wrong instant as UTC. Shipped integrations pass
    ``datetime.now(timezone.utc)`` (aware), so this path is live.
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.isoformat() + "Z"


def parse_timestamp(ts: str) -> datetime:
    """Parse an ISO 8601 timestamp string into a naive UTC datetime.

    This is the read-side counterpart of :func:`format_timestamp`, which writes
    naive UTC with a ``Z`` suffix. Rows written before that function normalised
    aware datetimes can carry an explicit offset (for example
    ``2026-01-01T00:00:00+00:00Z``); those are converted to UTC and returned
    naive, so callers can compare them with every other stored timestamp.
    """
    # Handle both with and without Z suffix
    ts = ts.rstrip("Z")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def create_marker(marker_type: str, **kwargs: Any) -> str:
    """
    Create a Headroom marker string.

    Args:
        marker_type: Type of marker (e.g., "tool_digest", "dropped_context").
        **kwargs: Attributes to include in the marker.

    Returns:
        Formatted marker string.
    """
    attrs = " ".join(f'{k}="{v}"' for k, v in kwargs.items())
    if attrs:
        return f"{MARKER_PREFIX}{marker_type} {attrs}{MARKER_SUFFIX}"
    return f"{MARKER_PREFIX}{marker_type}{MARKER_SUFFIX}"


def create_tool_digest_marker(original_hash: str) -> str:
    """Create marker for crushed tool output."""
    return create_marker("tool_digest", sha256=original_hash)


def create_dropped_context_marker(reason: str, count: int | None = None) -> str:
    """Create marker for dropped context.

    .. deprecated::
        Use :func:`create_marker` with ``"dropped_context"``.
    """
    warnings.warn(
        "create_dropped_context_marker is deprecated and will be removed in a future release; "
        "use create_marker('dropped_context', ...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if count is not None:
        return create_marker("dropped_context", reason=reason, count=str(count))
    return create_marker("dropped_context", reason=reason)


def create_truncated_marker(original_length: int, truncated_to: int) -> str:
    """Create marker for truncated content.

    .. deprecated::
        Use :func:`create_marker` with ``"truncated"``.
    """
    warnings.warn(
        "create_truncated_marker is deprecated and will be removed in a future release; "
        "use create_marker('truncated', ...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return create_marker(
        "truncated",
        original=str(original_length),
        truncated_to=str(truncated_to),
    )


def extract_markers(text: str) -> list[dict[str, Any]]:
    """
    Extract Headroom markers from text.

    Returns:
        List of dicts with marker_type and attributes.

    .. deprecated::
        It has no replacement.
    """
    warnings.warn(
        "extract_markers is deprecated and will be removed in a future release; "
        "it has no replacement.",
        DeprecationWarning,
        stacklevel=2,
    )
    pattern = re.compile(r"<headroom:(\w+)([^>]*)>")
    markers = []

    for match in pattern.finditer(text):
        marker_type = match.group(1)
        attrs_str = match.group(2).strip()

        # Parse attributes
        attrs: dict[str, str] = {}
        if attrs_str:
            attr_pattern = re.compile(r'(\w+)="([^"]*)"')
            for attr_match in attr_pattern.finditer(attrs_str):
                attrs[attr_match.group(1)] = attr_match.group(2)

        markers.append({"type": marker_type, "attributes": attrs})

    return markers


def safe_json_loads(text: str) -> tuple[Any | None, bool]:
    """
    Safely parse JSON, returning (result, success).

    Args:
        text: JSON string to parse.

    Returns:
        Tuple of (parsed_result or None, success_bool).

    .. deprecated::
        Call :func:`json.loads` and catch :class:`ValueError`.
    """
    warnings.warn(
        "safe_json_loads is deprecated and will be removed in a future release; "
        "call json.loads and catch ValueError instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        return json.loads(text), True
    except (json.JSONDecodeError, ValueError):
        return None, False


def safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """
    Safely serialize to JSON with defaults.

    Args:
        obj: Object to serialize.
        **kwargs: Additional json.dumps arguments.

    Returns:
        JSON string.

    .. deprecated::
        Call :func:`json.dumps` with ``ensure_ascii=False`` and
        ``separators=(",", ":")``.
    """
    warnings.warn(
        "safe_json_dumps is deprecated and will be removed in a future release; "
        "call json.dumps(obj, ensure_ascii=False, separators=(',', ':')) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    kwargs.setdefault("ensure_ascii", False)
    kwargs.setdefault("separators", (",", ":"))  # Compact by default
    return json.dumps(obj, **kwargs)


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str,
    cached_tokens: int = 0,
    provider: Any = None,
) -> float | None:
    """
    Estimate API cost in USD using provider.

    Args:
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        model: Model name.
        cached_tokens: Number of cached input tokens.
        provider: Provider instance for cost estimation.

    Returns:
        Estimated cost in USD, or None if not available.
    """
    if provider is None:
        return None
    result = provider.estimate_cost(input_tokens, output_tokens, model, cached_tokens)
    return float(result) if result is not None else None


def format_cost(cost: float) -> str:
    """Format cost as human-readable string."""
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def deep_copy_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create a deep copy of messages list.

    Uses copy.deepcopy instead of json roundtrip (2-5x faster, avoids
    serialisation overhead on large conversation histories).
    """
    return copy.deepcopy(messages)


def strip_streaming_only_content_fields_in_place(messages: Any) -> None:
    """Remove streaming-only ``index`` keys from request content blocks, in place.

    Shared in-place canonicalizer used right after the shared body readers
    parse a request (the Anthropic handler has a private copy of this walk).
    ``index`` is a field some providers emit on streaming RESPONSE content-block
    deltas; it is not part of the request-message schema, so forwarding it
    upstream triggers a 400 that aborts multi-turn sessions once a client
    echoes a reconstructed assistant turn back. Stripping it before any
    deepcopy / prefix recording keeps every derived copy identical. Nested
    tool_result content lists are walked too.
    """
    if not isinstance(messages, list):
        return
    for message in messages:
        if isinstance(message, dict):
            _strip_index_from_content_blocks_in_place(message.get("content"))


def _strip_index_from_content_blocks_in_place(content: Any) -> None:
    if not isinstance(content, list):
        return
    for block in content:
        if isinstance(block, dict):
            block.pop("index", None)
            # tool_result blocks nest their own content list of blocks.
            _strip_index_from_content_blocks_in_place(block.get("content"))
