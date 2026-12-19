"""Shared tool-schema compaction for Headroom proxy handlers.

Strips JSON Schema annotation keys ($schema, title, examples, etc.)
and normalises description whitespace to reduce the token cost of
tool definitions without changing their semantics.

Both the OpenAI and Anthropic handlers call the same compaction
logic from this module.

**Layer 2 — Tool Description Compaction**

Truncates tool and parameter ``description`` strings to a configurable
maximum length, preserving the first complete sentence so that the model
can still select the right tool.  Opt-in via
``HEADROOM_TOOL_DESC_MAX_CHARS`` (default ``0`` = disabled).

**Layer 3 — Semantic Parameter Description Removal**

When a parameter name is self-explanatory (e.g. ``query``, ``owner``,
``repo``), the ``description`` field adds little value — the model can
infer the meaning from the name alone.  Opt-in via
``HEADROOM_TOOL_DESC_STRIP_SEMANTIC=1`` (default disabled).

**Caching**

Compaction results are keyed by the JSON digest of the tools array and
the compaction config.  Within a session where tools don't change, the
cached result is reused — avoiding redundant recursive walks over 141+
tool schemas on every API call.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import threading
from typing import Any

logger = logging.getLogger(__name__)

# Keys that are JSON Schema annotations, not constraints.
# Removing them does not change the set of valid inputs. ``$id`` is not one:
# a ``$ref`` can point to it.
TOOL_SCHEMA_DROP_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "$comment",
        "deprecated",
        "examples",
        "example",
        "markdownDescription",
        "readOnly",
        "title",
        "writeOnly",
    }
)

# JSON Schema keywords whose direct children are *names* (property names,
# reusable-subschema names, dependency triggers), NOT schema annotations. A
# child key under one of these must never be dropped even when it happens to
# equal a name in TOOL_SCHEMA_DROP_KEYS: e.g. a `$defs` entry named "title" is a
# reusable subschema (referenced by `$ref: #/$defs/title`), and dropping it
# leaves a dangling reference that breaks the tool schema.
TOOL_SCHEMA_NAME_CONTAINERS: frozenset[str] = frozenset(
    {
        "properties",
        "$defs",
        "definitions",
        "patternProperties",
        "dependentSchemas",
    }
)

# Keywords whose value is literal data, not a schema, so it must not be rewritten.
_TOOL_SCHEMA_LITERAL_KEYS: frozenset[str] = frozenset({"const", "default", "enum"})

# Parameter names that are self-explanatory.  When ``description``
# matches the name (case-insensitive prefix), it can be stripped.
_SEMANTIC_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "query",
        "search",
        "filter",
        "sort",
        "order",
        "limit",
        "offset",
        "page",
        "per_page",
        "perpage",
        "cursor",
        "after",
        "before",
        "owner",
        "repo",
        "repository",
        "org",
        "organization",
        "user",
        "username",
        "email",
        "name",
        "title",
        "description",
        "id",
        "number",
        "count",
        "url",
        "path",
        "file",
        "filename",
        "branch",
        "tag",
        "sha",
        "commit",
        "ref",
        "key",
        "token",
        "type",
        "format",
        "state",
        "status",
        "action",
        "method",
        "body",
        "content",
        "message",
        "text",
        "comment",
        "note",
        "start",
        "end",
        "from",
        "to",
        "direction",
        "ascending",
        "dry_run",
        "verbose",
        "force",
        "recursive",
        "include",
        "exclude",
        "pattern",
        "regex",
        "since",
        "until",
    }
)

# ---------------------------------------------------------------------------
# Env-var helpers
# ---------------------------------------------------------------------------

_TOOL_DESC_MAX_CHARS: int | None = None
_STRIP_SEMANTIC: bool | None = None


def tool_desc_max_chars() -> int:
    """Return the configured max description length (cached per-process).

    ``HEADROOM_TOOL_DESC_MAX_CHARS=0`` (default) disables truncation.
    """
    global _TOOL_DESC_MAX_CHARS
    if _TOOL_DESC_MAX_CHARS is None:
        try:
            _TOOL_DESC_MAX_CHARS = int(os.environ.get("HEADROOM_TOOL_DESC_MAX_CHARS", "0"))
        except ValueError:
            _TOOL_DESC_MAX_CHARS = 0
    return _TOOL_DESC_MAX_CHARS


def strip_semantic_params() -> bool:
    """Return whether Layer 3 (semantic param removal) is enabled."""
    global _STRIP_SEMANTIC
    if _STRIP_SEMANTIC is None:
        _STRIP_SEMANTIC = os.environ.get("HEADROOM_TOOL_DESC_STRIP_SEMANTIC", "0") == "1"
    return _STRIP_SEMANTIC


# ---------------------------------------------------------------------------
# Compaction cache
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_compaction_cache: dict[str, tuple[dict[str, Any], int, int]] = {}
_CACHE_MAX_ENTRIES = 8


def _cache_key(tools: list[Any], *config_vals: Any) -> str:
    """Deterministic cache key from tools content + config values."""
    h = hashlib.sha256()
    h.update(json.dumps(tools, sort_keys=True, default=str, separators=(",", ":")).encode())
    for v in config_vals:
        h.update(str(v).encode())
    return h.hexdigest()[:16]


def _cache_get(key: str) -> tuple[dict[str, Any], int, int] | None:
    with _cache_lock:
        return _compaction_cache.get(key)


def _cache_put(key: str, compacted: dict[str, Any], before: int, after: int) -> None:
    from headroom.paths import retains_content

    if not retains_content():
        return  # HEADROOM_STATE=none: schemas are request content
    with _cache_lock:
        if len(_compaction_cache) >= _CACHE_MAX_ENTRIES:
            # Evict oldest entry (first key).
            _compaction_cache.pop(next(iter(_compaction_cache)))
        _compaction_cache[key] = (compacted, before, after)


# ---------------------------------------------------------------------------
# Layer 1: annotation-key compaction
# ---------------------------------------------------------------------------


def _json_byte_len(value: Any) -> int:
    """Byte length of compact JSON serialisation (for size comparisons)."""
    return len(json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":")))


def compact_tool_schema_value(
    value: Any,
    _parent_key: str | None = None,
) -> Any:
    """Recursively compact a tool-schema structure.

    - Drops annotation keys (``TOOL_SCHEMA_DROP_KEYS``) unless they appear as
      *names* inside a name-container keyword (``TOOL_SCHEMA_NAME_CONTAINERS``,
      e.g. ``properties`` or ``$defs``). A field literally named ``"title"`` or
      a ``$defs`` subschema named ``"title"`` must survive.
    - Copies literal values (``const``, ``default``, ``enum``) unchanged.
    - Normalises ``description`` strings by collapsing whitespace.
    """
    if isinstance(value, list):
        return [compact_tool_schema_value(item, _parent_key) for item in value]

    if not isinstance(value, dict):
        return value

    in_name_container = _parent_key in TOOL_SCHEMA_NAME_CONTAINERS
    compacted: dict[str, Any] = {}
    for key, child in value.items():
        # Don't drop keys that are *names* inside a JSON Schema name container
        # (`properties`, `$defs`, `definitions`, ...) — a `$defs` entry named
        # "title" is a reusable subschema referenced by `$ref`, not an
        # annotation. Only drop these keys when they are schema annotations.
        if not in_name_container and key in TOOL_SCHEMA_DROP_KEYS:
            continue

        if not in_name_container and key in _TOOL_SCHEMA_LITERAL_KEYS:
            # deepcopy: the result is cached and must not share objects with the request
            compacted[key] = copy.deepcopy(child)
            continue

        if key == "description" and isinstance(child, str):
            compacted[key] = " ".join(child.split())
            continue

        # A name is not a keyword: a field called "definitions" holds a plain schema.
        compacted[key] = compact_tool_schema_value(child, None if in_name_container else key)

    return compacted


def compact_tools(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], bool, int, int]:
    """Compact the ``tools`` array in *payload*.

    Returns ``(updated_payload, modified, before_bytes, after_bytes)``.
    If compaction did not reduce size, the original payload is returned
    unchanged and *modified* is ``False``.

    Results are cached by tools digest — repeated calls with the same
    tools array return the cached compacted version immediately.
    """
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return payload, False, 0, 0

    key = _cache_key(tools, "L1")
    cached = _cache_get(key)
    if cached is not None:
        compacted_tools, before, after = cached
        if after >= before:
            return payload, False, before, after
        updated = copy.deepcopy(payload)
        # deepcopy: the cached list is shared across requests; callers mutate tools in place
        updated["tools"] = copy.deepcopy(compacted_tools)
        return updated, True, before, after

    compacted_tools = compact_tool_schema_value(tools)
    before = _json_byte_len(tools)
    after = _json_byte_len(compacted_tools)
    _cache_put(key, compacted_tools, before, after)

    if after >= before:
        return payload, False, before, after

    updated = copy.deepcopy(payload)
    # deepcopy: the cached list is shared across requests; callers mutate tools in place
    updated["tools"] = copy.deepcopy(compacted_tools)
    return updated, True, before, after


# ---------------------------------------------------------------------------
# Layer 2: description truncation
# ---------------------------------------------------------------------------

_FIRST_SENTENCE_RE = re.compile(r"^(.*?[.!?])(?:\s|$)", re.DOTALL)


def _truncate_description(desc: str, max_chars: int) -> str:
    """Truncate *desc* to *max_chars*, preserving the first complete sentence.

    Strategy:
    - *max_chars* ≤ 0: return *desc* unchanged (feature disabled).
    - Short descriptions (≤ *max_chars*) pass through unchanged.
    - Normalise whitespace before any truncation.
    - If the first sentence fits in *max_chars*, keep it and optionally
      append the second sentence when the combined length ≤ 1.5× *max_chars*.
    - If the first sentence alone exceeds *max_chars*, hard-truncate
      and append ``…``.
    """
    if max_chars <= 0:
        return desc

    # Normalise whitespace first (mirrors Layer 1 behaviour).
    desc = " ".join(desc.split())

    if len(desc) <= max_chars:
        return desc

    m = _FIRST_SENTENCE_RE.match(desc)
    if m and len(m.group(1)) <= max_chars:
        first = m.group(1)
        rest = desc[len(first) :].strip()
        if rest:
            m2 = _FIRST_SENTENCE_RE.match(rest)
            if m2 and len(first) + 1 + len(m2.group(1)) <= int(max_chars * 1.5):
                return f"{first} {m2.group(1)}"
        return first

    # First sentence too long → hard truncation.
    return desc[:max_chars].rstrip() + "…"


def _is_semantic_param_name(name: str) -> bool:
    """Check if a parameter name is self-explanatory."""
    return name.lower().replace("-", "_") in _SEMANTIC_PARAM_NAMES


def _truncate_descriptions_in_schema(
    value: Any,
    max_chars: int,
    strip_semantic: bool = False,
    _parent_key: str | None = None,
    _grandparent_key: str | None = None,
) -> Any:
    """Recursively truncate ``description`` fields in a tool-schema structure.

    When *strip_semantic* is True and the field lives inside
    ``properties.<name>.description`` where *name* is self-explanatory,
    the description is dropped entirely instead of truncated.
    """
    if isinstance(value, list):
        return [_truncate_descriptions_in_schema(item, max_chars, strip_semantic) for item in value]

    if not isinstance(value, dict):
        return value

    compacted: dict[str, Any] = {}
    for key, child in value.items():
        if key == "description" and isinstance(child, str):
            # Layer 3: strip descriptions on self-explanatory params.
            if (
                strip_semantic
                and _grandparent_key == "properties"
                and _parent_key
                and _is_semantic_param_name(_parent_key)
            ):
                # ponytail: drop description on semantic params — the name alone is enough.
                continue
            compacted[key] = _truncate_description(child, max_chars)
        else:
            compacted[key] = _truncate_descriptions_in_schema(
                child,
                max_chars,
                strip_semantic,
                _parent_key=key,
                _grandparent_key=_parent_key,
            )

    return compacted


def compact_tool_descriptions(
    payload: dict[str, Any],
    max_chars: int = 0,
) -> tuple[dict[str, Any], bool, int, int]:
    """Truncate tool descriptions in *payload* to *max_chars*.

    Returns ``(updated_payload, modified, before_bytes, after_bytes)``.
    If *max_chars* is 0 (default) or compaction doesn't reduce size,
    the original payload is returned unchanged.

    When ``HEADROOM_TOOL_DESC_STRIP_SEMANTIC=1``, descriptions on
    self-explanatory parameters (e.g. ``query``, ``owner``) are
    removed entirely instead of truncated.

    Results are cached by tools digest + config.
    """
    if max_chars <= 0:
        return payload, False, 0, 0

    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return payload, False, 0, 0

    # NO cache_control guard here, deliberately. The obvious reasoning -- "a
    # marker means the provider hashed these bytes, so rewriting them busts the
    # prefix" -- does not survive contact with the API, because the provider
    # never saw the client's bytes. It only ever sees ours. Compaction is a pure
    # deterministic transform, so turn 2 sends exactly what turn 1 cached and
    # hits. Measured against the real API, 30 pinned tools over 6 turns:
    #
    #     always raw        write 12,536  then read 12,536 x5   billed 21,938
    #     always compacted  write  8,726  then read  8,726 x5   billed 15,270  (-30%)
    #
    # Skipping made the cached prefix 30% larger for the life of every session
    # that pins its tools, to avoid a bust that never happened.
    #
    # The one real hazard is INCONSISTENCY -- compacting on some turns and not
    # others, which ``_decision.should_compress`` can produce via a per-request
    # bypass header or a license gate flipping. That is bounded too: Anthropic
    # keeps both prefixes alive, so alternating turns each hit their own entry
    # and the cost is one extra write, once, not a bust per flip.
    #
    # This reasoning is specific to a pure byte transform over a fixed key set.
    # It does NOT extend to system-prompt compaction, whose compressor is
    # pluggable and not established to be deterministic -- that guard stays.

    strip_sem = strip_semantic_params()
    key = _cache_key(tools, "L2", max_chars, strip_sem)
    cached = _cache_get(key)
    if cached is not None:
        compacted_tools, before, after = cached
        if after >= before:
            return payload, False, before, after
        updated = copy.deepcopy(payload)
        # deepcopy: the cached list is shared across requests; callers mutate tools in place
        updated["tools"] = copy.deepcopy(compacted_tools)
        return updated, True, before, after

    compacted_tools = _truncate_descriptions_in_schema(tools, max_chars, strip_sem)
    before = _json_byte_len(tools)
    after = _json_byte_len(compacted_tools)
    _cache_put(key, compacted_tools, before, after)

    if after >= before:
        return payload, False, before, after

    updated = copy.deepcopy(payload)
    # deepcopy: the cached list is shared across requests; callers mutate tools in place
    updated["tools"] = copy.deepcopy(compacted_tools)
    return updated, True, before, after
