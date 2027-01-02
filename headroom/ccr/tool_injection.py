"""Tool injection for CCR (Compress-Cache-Retrieve).

This module provides the retrieval tool definition that gets injected into
LLM requests when compression occurs. The tool allows the LLM to retrieve
original uncompressed content if needed.

Two injection modes:
1. Tool Definition Injection: Adds a function tool to the tools array
2. System Message Injection: Adds instructions to the system message

The LLM can then call the tool or follow instructions to retrieve more data.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from . import context_mode
from .history_index import HistoryIndex
from .slicing import SLICE_DESCRIPTION, SLICE_PROPERTIES, slicing_enabled

logger = logging.getLogger(__name__)

# Tool name constant - used for matching tool calls
CCR_TOOL_NAME = "headroom_retrieve"

# A request body can carry thousands of marker-shaped strings in untrusted
# tool output. Real conversations hold at most a few dozen distinct markers.
# ``MAX_MARKER_CANDIDATES`` bounds the owned markers kept per request;
# ``MAX_MARKER_SCAN_CANDIDATES`` bounds the raw shape candidates scanned and
# looked up, and is deliberately larger so fake markers cannot fill the owned
# cap and hide a genuine marker behind them.
MAX_MARKER_CANDIDATES = 512
MAX_MARKER_SCAN_CANDIDATES = 4096

# Cache marker scans by (text digest, pattern set) so repeated probes in a turn
# and replayed history on later turns do not rescan the same large text. Small
# texts are cheaper to scan than to digest.
_MARKER_SCAN_CACHE_MIN_CHARS = 4096
_MARKER_SCAN_CACHE_MAX_ENTRIES = 32
_marker_scan_cache: OrderedDict[tuple[bytes, tuple[tuple[str, int], ...]], tuple[str, ...]] = (
    OrderedDict()
)
_marker_scan_cache_lock = threading.Lock()

# One description for every provider shape. It says what a marker means (content
# removed, not shown), when to call (before answering, instead of guessing) and
# that the call is cheap and is not a re-run or a file read: models told "run it
# once, read no file" otherwise treat retrieval as forbidden. Fixed text, so the
# tools array stays byte-stable across turns and processes.
CCR_TOOL_DESCRIPTION = (
    "Get back the exact original of content Headroom shortened. A marker such as "
    "[N lines compressed to M. Retrieve more: hash=...] or <<ccr:HASH ...>> means content "
    "was removed and is not shown. Text next to a marker may be shortened and is not "
    "exact; the original this returns is authoritative. If your answer could depend on "
    "it, call this with that hash before answering; do not guess. It returns output that "
    "was already produced (it does not re-run a command or read a file) and is cheap."
)


@runtime_checkable
class _HashOwnershipStore(Protocol):
    """Structural type for verify_ownership()'s store dependency.

    Only needs the existence check — matches CompressionStore.exists()
    without coupling this module to the concrete cache implementation
    (or requiring test doubles to subclass it).
    """

    def exists(self, hash_key: str, clean_expired: bool = False) -> bool: ...


def create_ccr_tool_definition(
    provider: str = "anthropic",
) -> dict[str, Any]:
    """:func:`_base_tool_definition` plus whatever is switched on.

    Fixed for the life of the process, so the tools array stays byte-stable.
    """
    definition = _base_tool_definition(provider)
    holder = definition.get("function", definition)
    if slicing_enabled():
        schema = holder.get("input_schema") or holder["parameters"]
        schema["properties"].update(copy.deepcopy(SLICE_PROPERTIES))
        holder["description"] += SLICE_DESCRIPTION
    return definition


def _base_tool_definition(
    provider: str = "anthropic",
) -> dict[str, Any]:
    """Create the CCR retrieval tool definition.

    This tool definition is injected into the request's tools array when
    compression occurs. The LLM can call this tool to retrieve original
    uncompressed content.

    Args:
        provider: The provider type ("anthropic", "openai", "google").
                  Affects the tool definition format.

    Returns:
        Tool definition dict in the appropriate format.
    """
    # Base tool definition (OpenAI format)
    openai_definition = {
        "type": "function",
        "function": {
            "name": CCR_TOOL_NAME,
            "description": CCR_TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": "Hash key from the compression marker (e.g., 'abc123' from hash=abc123)",
                    },
                },
                "required": ["hash"],
            },
        },
    }

    if provider == "openai":
        return openai_definition

    elif provider == "anthropic":
        # Anthropic uses a slightly different format
        return {
            "name": CCR_TOOL_NAME,
            "description": CCR_TOOL_DESCRIPTION,
            "input_schema": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": "Hash key from the compression marker (e.g., 'abc123' from hash=abc123)",
                    },
                },
                "required": ["hash"],
            },
        }

    elif provider == "openai_responses":
        # Responses API: the same function, declared flat. `name` and
        # `parameters` sit directly on the tool rather than nested under
        # "function" as chat completions wants, and the nested shape is
        # rejected -- so falling through to `openai_definition` here would
        # inject a tool the provider refuses, on exactly the turns where
        # compression markers made the tool necessary.
        return {
            "type": "function",
            "name": CCR_TOOL_NAME,
            "description": CCR_TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": (
                            "Hash key from the compression marker (e.g., 'abc123' from hash=abc123)"
                        ),
                    },
                },
                "required": ["hash"],
            },
        }

    elif provider == "google":
        # Google/Gemini format
        return {
            "name": CCR_TOOL_NAME,
            "description": CCR_TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": "Hash key from the compression marker",
                    },
                },
                "required": ["hash"],
            },
        }

    else:
        # Default to OpenAI format
        return openai_definition


def create_system_instructions(
    hashes: list[str],
    retrieval_endpoint: str = "/v1/retrieve",
    *,
    retrieval_tool_name: str = CCR_TOOL_NAME,
) -> str:
    """Create system message instructions for CCR retrieval.

    This is an alternative to tool injection - adds instructions to the
    system message telling the LLM how to retrieve compressed data.

    Args:
        hashes: List of hash keys for compressed content in this context.
        retrieval_endpoint: The endpoint path for retrieval.
        retrieval_tool_name: Executable tool name from the client's registry.

    Returns:
        Instruction text to append to system message.
    """
    hash_list = ", ".join(hashes) if len(hashes) <= 5 else f"{', '.join(hashes[:5])} ..."

    return f"""
## Compressed Context Available

Some tool outputs have been compressed to reduce context size. If you need
the full uncompressed data, you can retrieve it using the `{retrieval_tool_name}` tool.

**How to retrieve:**
- Call `{retrieval_tool_name}(hash="<hash>")` to get the full original content back

**Available hashes:** {hash_list}

Look for markers like `[N items compressed to M. Retrieve more: hash=abc123]`
in tool results to find the hash for each compressed output.
"""


@dataclass
class CCRToolInjector:
    """Manages CCR tool injection into LLM requests.

    This class handles:
    1. Detecting compression markers in messages
    2. Injecting the retrieval tool definition
    3. Adding system message instructions
    4. Tracking which hashes are available

    Usage:
        injector = CCRToolInjector(provider="anthropic")

        # Process messages to detect compression markers
        injector.scan_for_markers(messages)

        # Inject tool if compression was detected
        if injector.has_compressed_content:
            tools = injector.inject_tool(tools)
            messages = injector.inject_system_instructions(messages)
    """

    provider: str = "anthropic"
    inject_tool: bool = True
    inject_system_instructions: bool = True
    retrieval_endpoint: str = "/v1/retrieve"
    # Store used to verify a scanned marker's hash is actually ours before
    # advertising it (issue #2836). None resolves lazily to
    # get_compression_store() — request-scoped store if one is set, else the
    # global singleton — matching how every other CCR call site resolves it.
    compression_store: _HashOwnershipStore | None = None

    # Detected compression markers
    _detected_hashes: list[str] = field(default_factory=list)
    # Multiple marker patterns to match different compressors:
    # - SmartCrusher: [100 items compressed to 10. Retrieve more: hash=abc123]
    # - Kompress: [100 lines compressed to 10. Retrieve more: hash=abc123]
    # - LogCompressor: [200 lines compressed to 20. Retrieve more: hash=abc123]
    # - SearchCompressor: [50 matches compressed to 5. Retrieve more: hash=abc123]
    # - Generic: any [... compressed ... hash=xxx] pattern
    _marker_patterns: list[re.Pattern] = field(
        default_factory=lambda: [
            # Hash length is validated by the patterns themselves. Legacy
            # bracket markers carry a 24-hex-char hash (SHA-256[:24], 96 bits
            # for collision resistance); SmartCrusher's `<<ccr:>>` markers carry
            # a 12-hex-char hash (see transforms/smart_crusher.py and
            # cache/compression_store.py). Both real lengths are accepted.
            #
            # Standard format: [N <type> compressed to M. Retrieve more: hash=xxx]
            # Matches items, lines, matches, or any other type. The optional
            # parenthesised note (Kompress: "(from N source lines)") is
            # bounded and cannot cross `]` or a newline, so the scan stays
            # linear: an unbounded `[^)]+` rescanned to the end of the text
            # for every unmatched "(" after a compression prefix (quadratic).
            # The optional integrity clause is matched as literal text: the
            # current Kompress wording (#5387) and the earlier one (#3098),
            # which markers already in client histories still carry.
            re.compile(
                r"\[(\d+) \w+ compressed to (\d+)(?: \([^)\]\n]{0,200}\))?\."
                r"(?: Original content preserved\."
                r"| Lossy: words dropped, text above is not exact\. Original intact\.)?"
                r" Retrieve more: hash=([a-f0-9]{24})\]"
            ),
            # Legacy format without "to M" or "Retrieve more:" (old TextCompressor)
            re.compile(r"\[(\d+) \w+ compressed\. hash=([a-f0-9]{24})\]"),
            # Generic fallback: any bracket compression marker with hash (exactly 24 chars).
            # The gaps exclude `[`, `]` and newline and are bounded, so the scan is
            # linear: an unbounded `.*?compressed.*?hash=` is cubic on a line of
            # repeated "[compressed " with no hash (event-loop stall, tool_result text).
            # Trade-off: a marker with more than 200 chars between `[` and
            # "compressed" (or between "compressed" and "hash="), or with `[`/`]`
            # inside, no longer matches this fallback. No compressor emits one.
            re.compile(
                r"\[[^\[\]\n]{0,200}?compressed[^\[\]\n]{0,200}?hash=([a-f0-9]{24})\]",
                re.IGNORECASE,
            ),
            # SmartCrusher markers: the row-drop summary
            # `<<ccr:HASH N_rows_offloaded>>` and the opaque-blob form
            # `<<ccr:HASH,KIND,SIZE>>`. HASH is 12-24 hex chars, terminated by a
            # space, comma, or the closing `>>`.
            re.compile(r"<<ccr:([a-f0-9]{12,24})\b"),
            # read_lifecycle STALE/SUPERSEDED markers:
            # `[Read content stale/superseded: ... Retrieve original: hash=xxx]`.
            # These carry a retrievable CCR hash but never contain the word
            # "compressed", so the patterns above miss them -- and the retrieve
            # tool is then not injected, leaving the model a marker it cannot
            # redeem (silent data loss, #1006). Match the load-bearing
            # "Retrieve original: hash=" phrase directly.
            re.compile(r"Retrieve original: hash=([a-f0-9]{12,24})"),
            # CodeCompressor (and any marker that appends "Expires in Nm.]" or
            # uses "N tokens compressed." rather than "compressed to M"):
            # `[128 tokens compressed. ... Retrieve more: hash=xxx. Expires in
            # 30m.]`. The bracket patterns above anchor the hash on a trailing
            # `]`, so the hash=...`. Expires` suffix (and the missing "to M")
            # makes them all miss it -- the same silent-data-loss failure as
            # #1006. Match the load-bearing "Retrieve more: hash=" phrase
            # directly, matching how parser.py / session_probes detect it.
            re.compile(r"Retrieve more: hash=([a-f0-9]{12,24})"),
        ]
    )

    def __post_init__(self) -> None:
        # Reset detected hashes
        self._detected_hashes = []

    @property
    def has_compressed_content(self) -> bool:
        """Check if any compressed content was detected."""
        return len(self._detected_hashes) > 0

    @property
    def detected_hashes(self) -> list[str]:
        """Get list of detected compression hashes."""
        return self._detected_hashes.copy()

    def scan_for_markers(self, messages: list[dict[str, Any]]) -> list[str]:
        """Scan messages for compression markers and extract hashes.

        Shape-only candidates are capped at :data:`MAX_MARKER_SCAN_CANDIDATES`
        per call; :meth:`verify_ownership` then keeps up to
        :data:`MAX_MARKER_CANDIDATES` verified hashes, so a flood of fake
        markers does not hide genuine ones behind the owned cap.

        Args:
            messages: List of messages to scan.

        Returns:
            List of detected hash keys.
        """
        self._detected_hashes = []
        seen: set[str] = set()

        for message in messages:
            if len(self._detected_hashes) >= MAX_MARKER_SCAN_CANDIDATES:
                break
            content = message.get("content", "")

            # Handle string content
            if isinstance(content, str):
                self._scan_text(content, seen)

            # Handle list content (Anthropic format with content blocks)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        # Text blocks
                        if block.get("type") == "text":
                            self._scan_text(block.get("text", ""), seen)
                        # Tool result blocks
                        elif block.get("type") == "tool_result":
                            tool_content = block.get("content", "")
                            if isinstance(tool_content, str):
                                self._scan_text(tool_content, seen)
                            elif isinstance(tool_content, list):
                                for item in tool_content:
                                    if isinstance(item, dict) and item.get("type") == "text":
                                        self._scan_text(item.get("text", ""), seen)

            # Handle Google/Gemini format with parts
            parts = message.get("parts", [])
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict):
                        # Text parts
                        if "text" in part:
                            self._scan_text(part.get("text", ""), seen)
                        # Function response parts (tool results)
                        elif "functionResponse" in part:
                            response = part.get("functionResponse", {}).get("response", {})
                            if isinstance(response, str):
                                self._scan_text(response, seen)
                            elif isinstance(response, dict):
                                # Scan string values in response
                                for value in response.values():
                                    if isinstance(value, str):
                                        self._scan_text(value, seen)

        return self._detected_hashes

    def _scan_text(self, text: str, seen: set[str] | None = None) -> None:
        """Scan text for compression markers from any compressor.

        Shape-only: this matches the bracket format any compressor (or,
        as it turns out, any *other* context tool) can produce. Callers
        that need to know the hash is actually ours — i.e. before
        advertising it to the model via the retrieve tool — must call
        :meth:`verify_ownership` afterward. Kept separate so this method
        stays a pure, store-independent text scan (that's what the
        existing marker-format test suite exercises).
        """
        if seen is None:
            seen = set(self._detected_hashes)
        if len(self._detected_hashes) >= MAX_MARKER_SCAN_CANDIDATES:
            return
        for hash_key in self.marker_hashes(text):
            if hash_key not in seen:
                seen.add(hash_key)
                self._detected_hashes.append(hash_key)
                if len(self._detected_hashes) >= MAX_MARKER_SCAN_CANDIDATES:
                    break

    def marker_hashes(self, text: str) -> list[str]:
        """Hashes of the compression markers in ``text``, in order, without state.

        The one definition of a marker: :meth:`scan_for_markers` uses it, and
        so does CCR occurrence tracking, so a bare ``hash=<id>`` mention in
        ordinary text is never taken for a marker by one and not the other.
        Returns at most :data:`MAX_MARKER_SCAN_CANDIDATES` shape candidates;
        :meth:`verify_ownership` applies the owned-marker cap of
        :data:`MAX_MARKER_CANDIDATES`.
        """
        if not text:
            return []
        use_cache = len(text) >= _MARKER_SCAN_CACHE_MIN_CHARS
        if use_cache:
            key = self._marker_scan_cache_key(text)
            with _marker_scan_cache_lock:
                cached = _marker_scan_cache.get(key)
                if cached is not None:
                    _marker_scan_cache.move_to_end(key)
                    return list(cached)
        found = self._scan_marker_hashes(text)
        if use_cache:
            with _marker_scan_cache_lock:
                _marker_scan_cache[key] = tuple(found)
                _marker_scan_cache.move_to_end(key)
                while len(_marker_scan_cache) > _MARKER_SCAN_CACHE_MAX_ENTRIES:
                    _marker_scan_cache.popitem(last=False)
        return found

    def _marker_scan_cache_key(self, text: str) -> tuple[bytes, tuple[tuple[str, int], ...]]:
        digest = hashlib.sha256()
        chunk = 1 << 20
        for start in range(0, len(text), chunk):
            digest.update(text[start : start + chunk].encode("utf-8", "surrogatepass"))
        return digest.digest(), tuple(
            (pattern.pattern, pattern.flags) for pattern in self._marker_patterns
        )

    def _scan_marker_hashes(self, text: str) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for pattern in self._marker_patterns:
            for match in pattern.finditer(text):
                # The last capture group is always the hash.
                groups = match.groups()
                hash_key = groups[-1] if groups else match.group(0)
                if not hash_key or hash_key in seen:
                    continue
                seen.add(hash_key)
                found.append(hash_key)
                if len(found) >= MAX_MARKER_SCAN_CANDIDATES:
                    return found
        return found

    def verify_ownership(
        self, store: _HashOwnershipStore | None = None, *, history: HistoryIndex | None = None
    ) -> list[str]:
        """Drop any detected hash the compression store doesn't recognize.

        The bracket-marker shape (``[... hash=...]``) is not unique to
        Headroom — other context tools emit visually identical markers.
        Matching shape alone (what :meth:`scan_for_markers` does) adopts
        their hashes too: ``has_compressed_content`` goes true and the
        retrieve tool + "Available hashes" instruction get injected for a
        hash this proxy never stored. The model then calls
        ``headroom_retrieve``, gets a guaranteed miss, and re-does the work
        it already had (issue #2836).

        Call this after :meth:`scan_for_markers` and before checking
        ``has_compressed_content`` / injecting the tool. Uses the same
        ``store.exists()`` check the retrieve endpoint itself performs, so
        a hash that survives this filter is provably redeemable right now
        (or, if it expires between this check and the model's next call,
        fails the same way a genuinely-ours stale hash already would —
        this only removes hashes that were never ours to begin with).

        Args:
            store: Compression store to verify against. Defaults to
                ``get_compression_store()`` (request-scoped if set, else
                the global singleton) — the same resolution every other
                CCR call site uses.
            history: Index over the client's original request. A hash its
                text answers is redeemable too: retrieval falls back to it.

        Returns:
            The filtered ``detected_hashes`` list (also updates
            ``self.detected_hashes`` in place).
        """
        if not self._detected_hashes:
            return self._detected_hashes
        if store is None:
            store = self.compression_store
        if store is None:
            from headroom.cache.compression_store import get_compression_store

            store = get_compression_store()

        def _safe_exists(hash_key: str) -> bool:
            try:
                return store.exists(hash_key)
            except Exception:
                # A store lookup failure must not make CCR verification
                # blow up the request; treat as "not ours" (drop the
                # marker) — the safe direction, since a dropped real
                # marker just means the model can't use the retrieve tool
                # for it this turn, the same failure mode as CCR being off.
                return False

        def _in_history(hash_key: str) -> bool:
            if history is None:
                return False
            try:
                return history.contains(hash_key)
            except Exception as e:  # noqa: BLE001 - history is a fallback, never a request failure
                # Indexing hashes the request's text (MD5 is refused on FIPS
                # builds); a failure reads as unavailable history, so the
                # marker is judged by the store alone, as without history.
                logger.warning(
                    "CCR: history lookup failed for %s (%s); verifying against the store only",
                    hash_key,
                    type(e).__name__,
                )
                return False

        # Bound ownership lookups, and count only owned hashes toward the
        # kept-marker cap so a flood of fake markers cannot hide genuine ones
        # that appear after them.
        verified: list[str] = []
        for hash_key in self._detected_hashes[:MAX_MARKER_SCAN_CANDIDATES]:
            if len(verified) >= MAX_MARKER_CANDIDATES:
                break
            if _safe_exists(hash_key) or _in_history(hash_key):
                verified.append(hash_key)
        self._detected_hashes = verified
        context_mode.note_markers(verified)
        return self._detected_hashes

    def inject_tool_definition(
        self,
        tools: list[dict[str, Any]] | None,
        *,
        session_has_done_ccr: bool = False,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Inject CCR retrieval tool into tools list.

        PR-B7 (`REALIGNMENT/04-phase-B-live-zone.md`): callers may pass
        ``session_has_done_ccr=True`` so the tool is injected even when
        THIS request has no fresh compression markers. That is the
        sticky-on path: once a session has done CCR, the
        ``headroom_retrieve`` tool must stay in ``body["tools"]`` for
        every subsequent request, otherwise the tool list bytes flip
        on/off mid-session and bust the prompt cache.

        Most callers should prefer
        :func:`headroom.proxy.helpers.apply_session_sticky_ccr_tool`
        which threads the ``SessionCcrTracker`` directly. This method
        is the per-request fallback used when no session_id is available
        (e.g. Google handler, legacy code paths).

        Args:
            tools: Existing tools list (may be None or empty).
            session_has_done_ccr: When True, inject regardless of
                whether the current request contained compression
                markers. Default False preserves legacy per-request
                behaviour.

        Returns:
            Tuple of (updated_tools, was_injected).
            was_injected is False if tool was already present (e.g., from MCP).
        """
        if not self.inject_tool:
            return tools or [], False
        # PR-B7: sticky-on takes precedence. If the session has
        # previously done CCR, register the tool even when this turn
        # has no fresh markers. Otherwise fall back to the per-request
        # check for backwards compat.
        if not (session_has_done_ccr or self.has_compressed_content):
            return tools or [], False

        tools = tools or []

        from .tool_calls import client_retrieval_tool_name

        if client_retrieval_tool_name(tools):
            return tools, False  # Already present, skip injection

        # Add CCR tool
        ccr_tool = create_ccr_tool_definition(self.provider)
        return tools + [ccr_tool], True

    def inject_into_system_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Inject retrieval instructions into system message.

        Args:
            messages: List of messages.
            tools: Available tool definitions for selecting an executable retrieval name.

        Returns:
            Updated messages with instructions added to system message.
        """
        if not self.inject_system_instructions or not self.has_compressed_content:
            return messages

        from .tool_calls import client_retrieval_tool_name

        instructions = create_system_instructions(
            self._detected_hashes,
            self.retrieval_endpoint,
            retrieval_tool_name=client_retrieval_tool_name(tools) or CCR_TOOL_NAME,
        )

        # Find and update system message
        updated_messages = []
        system_found = False

        for message in messages:
            if message.get("role") == "system" and not system_found:
                system_found = True
                content = message.get("content", "")

                # Don't add if already present
                if "Compressed Context Available" in content:
                    updated_messages.append(message)
                else:
                    # Append instructions
                    if isinstance(content, str):
                        updated_messages.append(
                            {
                                **message,
                                "content": content + instructions,
                            }
                        )
                    else:
                        # Handle structured content
                        updated_messages.append(message)
            else:
                updated_messages.append(message)

        # If no system message, prepend one
        if not system_found:
            updated_messages.insert(
                0,
                {
                    "role": "system",
                    "content": instructions.strip(),
                },
            )

        return updated_messages

    def process_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        session_has_done_ccr: bool = False,
        history: HistoryIndex | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, bool]:
        """Process a request, scanning for markers and injecting as needed.

        This is a convenience method that does:
        1. Scan messages for compression markers
        2. Inject tool definition if enabled (skipped if already present from MCP)
        3. Inject system instructions if enabled

        PR-B7: when ``session_has_done_ccr`` is True the tool gets
        injected even when the current message stream has no fresh
        markers. System-instruction injection still keys off
        per-request markers (the system prompt is the cache hot zone —
        we never mutate it without a current-turn reason).

        Args:
            messages: Request messages.
            tools: Request tools (may be None).
            session_has_done_ccr: PR-B7 sticky-on flag — when True,
                register the tool regardless of this turn's marker scan.
            history: Index over the client's original request; see
                :meth:`verify_ownership`.

        Returns:
            Tuple of (updated_messages, updated_tools, tool_was_injected).
            tool_was_injected is False if tool was already present (e.g., from MCP).
        """
        self.scan_for_markers(messages)
        # Shape-only scanning also matches markers from other context tools;
        # drop hashes this proxy never actually stored before they can
        # drive tool injection (issue #2836).
        self.verify_ownership(history=history)

        if not (self.has_compressed_content or session_has_done_ccr):
            return messages, tools, False

        updated_tools, was_injected = self.inject_tool_definition(
            tools, session_has_done_ccr=session_has_done_ccr
        )
        updated_messages = self.inject_into_system_message(messages, tools=updated_tools)

        return updated_messages, updated_tools if updated_tools else None, was_injected


def _name_and_arguments(tool_call: dict[str, Any], provider: str) -> tuple[Any, Any]:
    # Get tool name and input data based on provider format
    if provider == "anthropic":
        name = tool_call.get("name")
        input_data = tool_call.get("input", {})
    elif provider == "openai":
        # `get("function", {})` returns None for an explicit {"function": null}
        # (the default only applies to a missing key), so `.get` below would
        # raise AttributeError on a malformed/partial tool call. Coalesce to {}.
        function = tool_call.get("function") or {}
        name = function.get("name")
        # OpenAI passes args as JSON string
        args_str = function.get("arguments", "{}")
        try:
            input_data = json.loads(args_str)
        except (json.JSONDecodeError, TypeError):
            # TypeError covers a null/None `arguments` value (json.loads(None)).
            input_data = {}
    elif provider == "google":
        # Google/Gemini format: {"functionCall": {"name": "...", "args": {...}}}
        # Coalesce to {} so an explicit {"functionCall": null} does not crash.
        function_call = tool_call.get("functionCall") or {}
        name = function_call.get("name")
        input_data = function_call.get("args", {})
    elif provider == "openai_responses":
        # Responses API: flat `function_call` item — name and arguments
        # live directly on it, not nested under "function" like chat
        # completions tool_calls.
        name = tool_call.get("name")
        args_str = tool_call.get("arguments", "{}")
        try:
            input_data = json.loads(args_str)
        except (json.JSONDecodeError, TypeError):
            # TypeError covers a null/None `arguments` value (json.loads(None)).
            input_data = {}
    else:
        # Generic fallback
        name = tool_call.get("name")
        input_data = tool_call.get("input", tool_call.get("args", {}))
    return name, input_data


def parse_tool_arguments(tool_call: dict[str, Any], provider: str) -> dict[str, Any]:
    """The decoded arguments of a tool call, or ``{}`` when they are no object."""
    arguments = _name_and_arguments(tool_call, provider)[1]
    return arguments if isinstance(arguments, dict) else {}


def parse_tool_call(
    tool_call: dict[str, Any],
    provider: str = "anthropic",
) -> str | None:
    """Parse a CCR tool call to extract the content hash.

    Args:
        tool_call: The tool call object from the LLM response.
        provider: The provider type for format detection.

    Returns:
        The hash key, or None if this is not a (valid) CCR tool call.
    """
    name, input_data = _name_and_arguments(tool_call, provider)

    if name != CCR_TOOL_NAME:
        return None

    # A CCR-named tool call whose decoded arguments/input are not an object
    # (a JSON array/string/number, or a non-dict Anthropic `input`) is simply
    # not a valid CCR call — return None instead of crashing on `.get`.
    if not isinstance(input_data, dict):
        return None

    hash_key = input_data.get("hash")
    if hash_key is None:
        return None

    # Validate hash format. SmartCrusher emits 12-hex-char hashes while legacy
    # bracket markers / the compression_store use 24-hex-char hashes; accept
    # either real length and reject anything else as malformed.
    if not isinstance(hash_key, str) or len(hash_key) not in (12, 24):
        return None
    # Validate hex characters only
    if not all(c in "0123456789abcdef" for c in hash_key.lower()):
        return None

    # Normalise to lowercase. The compression store always keys entries by a
    # lowercase hash (sha256 hexdigest, and `explicit_hash.lower()` on store),
    # and `retrieve` / `get_entry_status` look up the key verbatim. The hex
    # validation above is already case-insensitive, so a model that echoes the
    # marker hash uppercase passed validation but then missed the store lookup,
    # failing an otherwise-valid retrieval. Return the canonical lowercase form.
    return hash_key.lower()
