"""Top-level helper functions and constants for the Headroom proxy.

Contains lazy loaders, file logging setup, request body decompression,
and safety-limit constants.

Extracted from server.py for maintainability.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import json
import logging
import os
import random
import re
import ssl
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit

from headroom import fileperms as _fileperms
from headroom import paths as _paths
from headroom.cache.compression_cache import _is_tool_result_message
from headroom.log_safety import LOG_FORMAT, SingleLineFormatter
from headroom.memory.storage_router import ProjectKeyStrategy
from headroom.proxy import (
    diagnostic_decode_policy,
    memory_injection_mode_policy,
    query_log_policy,
    request_limit_policy,
    sse_byte_buffer_policy,
    wire_debug_format_policy,
    wire_debug_redaction_policy,
)
from headroom.proxy.beta_header_merge import (
    merge_anthropic_beta as merge_anthropic_beta,
)
from headroom.proxy.beta_header_merge import (
    merge_openai_beta as merge_openai_beta,
)
from headroom.proxy.beta_header_merge import (
    split_beta_tokens,
)
from headroom.proxy.beta_header_policy import (
    BETA_HEADER_STICKY_ENV,
    BETA_TRACKER_MAX_SESSIONS_ENV,
    BetaHeaderStickyMode,
    resolve_beta_header_sticky_mode,
    resolve_beta_tracker_max_sessions,
)
from headroom.proxy.body_forwarding import (
    BodyMutationTracker as BodyMutationTracker,  # noqa: F401 - compatibility export
)
from headroom.proxy.body_forwarding import (
    PythonForwarderMode as PythonForwarderMode,  # noqa: F401 - compatibility export
)
from headroom.proxy.body_forwarding import (
    get_python_forwarder_mode as get_python_forwarder_mode,  # noqa: F401 - compatibility export
)
from headroom.proxy.body_forwarding import (
    prepare_outbound_body_bytes as prepare_outbound_body_bytes,  # noqa: F401 - compatibility export
)
from headroom.proxy.body_forwarding import (
    serialize_body_canonical as serialize_body_canonical,  # noqa: F401 - compatibility export
)
from headroom.proxy.ccr_golden_policy import (
    create_fresh_ccr_tool_definition,
    replay_golden_ccr_tool_definition,
)
from headroom.proxy.ccr_marker_policy import (
    has_new_ccr_markers as _has_new_ccr_markers,
)
from headroom.proxy.ccr_session_tracker import SessionCcrTracker as _SessionCcrTracker
from headroom.proxy.internal_header_policy import (
    STRIP_INTERNAL_HEADERS_ENV,
    StripInternalHeadersMode,
    resolve_strip_internal_headers_mode,
    strip_internal_headers,
)
from headroom.proxy.loggable_headers import (
    loggable_headers,
)
from headroom.proxy.memory_golden_policy import (
    replay_golden_memory_tool_definition,
    serialize_memory_tool_definition_canonical,
)
from headroom.proxy.tool_definition_serialization import (
    serialize_tool_definition_canonical as _serialize_tool_definition_canonical,
)
from headroom.proxy.tool_injection_config import (
    CcrToolInjectionMode,
    ToolInjectionStickyMode,
)
from headroom.proxy.tool_injection_config import (
    get_ccr_tool_injection_mode as _get_ccr_tool_injection_mode,
)
from headroom.proxy.tool_injection_config import (
    get_tool_injection_sticky_mode as _get_tool_injection_sticky_mode,
)
from headroom.proxy.tool_injection_config import (
    get_tool_tracker_max_sessions as _get_tool_tracker_max_sessions,
)
from headroom.proxy.tool_injection_logging import (
    ToolInjectionDecision,
)
from headroom.proxy.tool_injection_logging import (
    log_tool_injection_decision as _log_tool_injection_decision,
)
from headroom.proxy.tool_injection_tracker import SessionToolTracker as _SessionToolTracker
from headroom.proxy.tool_name_policy import extract_tool_name
from headroom.proxy.turn_hooks import registered_turn_hooks

if TYPE_CHECKING:
    import httpx
    from fastapi import Request

logger = logging.getLogger("headroom.proxy")

_CODEX_WIRE_DEBUG_ENV = "HEADROOM_CODEX_WIRE_DEBUG"
_CODEX_WIRE_DEBUG_DIR_ENV = "HEADROOM_CODEX_WIRE_DEBUG_DIR"


GATEWAY_KOMPRESS_ENV = "HEADROOM_GATEWAY_KOMPRESS"


def gateway_kompress_setting() -> bool | None:
    """``HEADROOM_GATEWAY_KOMPRESS`` as on (True), off (False) or unset (None)."""

    raw = os.environ.get(GATEWAY_KOMPRESS_ENV, "").strip().lower()
    if not raw:
        return None
    return raw in ("1", "true", "yes", "on")


def codex_wire_debug_enabled() -> bool:
    """Return whether opt-in Codex wire capture is enabled."""

    return os.environ.get(_CODEX_WIRE_DEBUG_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _codex_wire_debug_dir() -> Path:
    explicit = os.environ.get(_CODEX_WIRE_DEBUG_DIR_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return _paths.codex_wire_debug_dir()


def redact_for_wire_debug(value: Any) -> Any:
    """Redact obvious secrets while preserving request/response shape."""
    return wire_debug_redaction_policy.redact_for_wire_debug(value)


def _safe_event_name(event: str) -> str:
    return wire_debug_format_policy.safe_wire_debug_name(event)


def _wire_debug_preview(value: Any, *, max_chars: int | None = None) -> str:
    """Return the redacted wire payload for proxy.log.

    This is intentionally not truncated. During Codex WS debugging we need the
    proxy log itself to show the complete frame so we can decide later where a
    deliberate trim boundary belongs.
    """

    return wire_debug_format_policy.wire_debug_preview(value, max_chars=max_chars)


def capture_codex_wire_debug(
    event: str,
    *,
    request_id: str | None = None,
    session_id: str | None = None,
    transport: str,
    direction: str,
    method: str | None = None,
    url: str | None = None,
    headers: dict[str, Any] | None = None,
    body: Any = None,
    raw_text: str | None = None,
    status_code: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path | None:
    """Write an opt-in redacted Codex wire snapshot to disk.

    This is intentionally file-based rather than log-based: real Codex
    requests can be large, and operators need the exact envelope shape without
    mixing it into normal proxy logs. Header/body secret-looking keys are
    redacted, but request content is otherwise preserved because this mode is
    explicitly for local debugging.
    """

    if not codex_wire_debug_enabled():
        return None

    try:
        out_dir = _codex_wire_debug_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        ts_ns = time.time_ns()
        req = request_id or "no_request"
        safe_req = _safe_event_name(req)
        safe_event = _safe_event_name(event)
        path = out_dir / f"{ts_ns}_{safe_req}_{safe_event}.json"
        payload = {
            "event": event,
            "timestamp_ns": ts_ns,
            "request_id": request_id,
            "session_id": session_id,
            "transport": transport,
            "direction": direction,
            "method": method,
            "url": url,
            "status_code": status_code,
            "headers": loggable_headers(headers),
            "body": redact_for_wire_debug(body),
            "raw_text": raw_text,
            "metadata": redact_for_wire_debug(metadata or {}),
        }
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        logger.info(
            "event=codex_wire_debug_capture path=%s request_id=%s wire_event=%s",
            path,
            request_id or "",
            event,
        )
        preview_source = redact_for_wire_debug(body) if body is not None else raw_text
        preview = _wire_debug_preview(preview_source)
        meta_keys = ",".join(sorted((metadata or {}).keys()))
        logger.info(
            "event=codex_wire_debug_frame request_id=%s session_id=%s wire_event=%s "
            "transport=%s direction=%s status_code=%s meta_keys=%s preview=%s",
            request_id or "",
            session_id or "",
            event,
            transport,
            direction,
            status_code if status_code is not None else "",
            meta_keys,
            preview,
        )
        return path
    except Exception as exc:  # pragma: no cover - debug path must never break traffic
        logger.warning("event=codex_wire_debug_capture_failed error=%s", exc)
        return None


# Memory injection mode (P0-1 fix in PR-A2).
#
# Values:
#   - "live_zone_tail" (default): Memory context appends to the first text block
#     of the latest non-frozen user message. Cache hot zone (system + frozen
#     prefix) is never mutated.
#   - "disabled": Memory context lookup is skipped entirely; the request
#     forwards untouched.
#   - "tool": Auto-injection of context is off, but the memory tools are still
#     registered; the agent calls them explicitly (``search_and_format_context``
#     returns None in this mode).
#
# Configurable via HEADROOM_MEMORY_INJECTION_MODE env var. There is no
# "system_prompt" option — that path is permanently retired by I2 (cache hot
# zone never modified). See REALIGNMENT/02-architecture.md §2.2.
_MEMORY_INJECTION_MODE_ENV = memory_injection_mode_policy.MEMORY_INJECTION_MODE_ENV
MemoryInjectionMode = memory_injection_mode_policy.MemoryInjectionMode


def get_memory_injection_mode() -> MemoryInjectionMode:
    """Return the active memory-injection routing mode.

    Read at request time so the env var can be flipped without restart for
    smoke tests. Unknown values are rejected loudly (no silent fallback).
    """
    return memory_injection_mode_policy.resolve_memory_injection_mode(
        os.environ.get(_MEMORY_INJECTION_MODE_ENV)
    )


def project_key_strategy_from_config(config: Any) -> ProjectKeyStrategy | None:
    """Read the memory project-key strategy off a ``ProxyConfig``-like.

    GH #4712: ``--memory-project-key=git`` keys a project on its git
    repository instead of its directory. Returns ``None`` (meaning the
    resolver default, ``cwd``) when unset or the config object predates
    the field — handlers pass this to ``RequestContext`` so CCR scoping,
    Codex resolution, and the memory router agree on one key.
    """
    raw = getattr(config, "memory_project_key_strategy", "") or ""
    raw = str(raw).strip().lower()
    if not raw or raw == "cwd":
        return None
    return ProjectKeyStrategy(mode=raw)


def memory_storage_root_from_config(config: Any) -> str:
    """Directory that holds the per-project memory stores, or "" for the default.

    ``--memory-storage-root`` wins outright. An explicit ``--memory-db-path`` is
    also the operator's choice of seed, so derive ``<db_dir>/memories`` from it:
    git keying used to drop the flag and strand memories in
    ``~/.headroom/memory`` (GH #4712 review). "" leaves the strategy default,
    which git mode makes host-wide.

    Paths are taken literally: a configured root or DB path with leading or
    trailing spaces names that directory, so stripping is never applied here.
    """
    explicit = str(getattr(config, "memory_storage_root", "") or "")
    if explicit:
        return explicit
    db_path = str(getattr(config, "memory_db_path", "") or "")
    if db_path:
        return str(Path(db_path).resolve().parent / "memories")
    return ""


def hash_query_for_log(query: str) -> str:
    """Stable short hash of a memory-context query, safe to log.

    Uses BLAKE2b truncated to 16 hex chars. Never logs the raw query content.
    """
    return query_log_policy.hash_query_for_log(query)


def extract_tags(headers: Any) -> dict[str, str]:
    """Extract ``x-headroom-*`` tags from inbound headers.

    Pure function (no I/O, no state). Used by every handler at request
    entry to capture operator slicing tags into the per-request
    ``RequestOutcome.tags``. Free function rather than a mixin method so
    handler mixins instantiated in isolation (tests using
    ``object.__new__(OpenAIHandlerMixin)``) don't need a shim
    implementation.

    Header name match is case-insensitive; the returned key has the
    ``x-headroom-`` prefix stripped.

    Credential-bearing headers and reserved ``_headroom_*`` internal tag keys
    (such as ``_headroom_session_id``, ``_headroom_savings_attribution``,
    ``_headroom_stage_timing``, and ``_headroom_turn``) are never extracted
    from inbound headers. ``x-headroom-proxy-token`` is the proxy's own bearer
    and gateways (Kong, Envoy, LiteLLM) send it on every turn; before this
    filter it landed in ``RequestOutcome.tags`` and from there in the request
    log, dashboard facets and every export that carries tags. The credential
    rule lives in :mod:`internal_header_policy` so producers and consumers of
    tags agree on it.
    """
    from headroom.proxy.internal_header_policy import is_credential_header
    from headroom.proxy.savings_attribution import SAVINGS_ATTRIBUTION_TAG, STAGE_TIMING_TAG
    from headroom.proxy.session_policy import SESSION_TAG
    from headroom.telemetry.turns import TURN_TAG

    reserved = frozenset({SESSION_TAG, SAVINGS_ATTRIBUTION_TAG, STAGE_TIMING_TAG, TURN_TAG})
    tags: dict[str, str] = {}
    for k, v in headers.items():
        lowered = str(k).lower()
        if not lowered.startswith("x-headroom-") or is_credential_header(lowered):
            continue
        tag_key = lowered.removeprefix("x-headroom-")
        stripped = tag_key.strip()
        if not stripped or stripped in reserved or stripped.startswith("_headroom_"):
            continue
        tags[tag_key] = v
    return tags


MODEL_CONTEXT_HEADER = "x-headroom-model-context"

# Bounds for a client-declared input budget. Below the floor a typo would make
# every request look many times over budget and compress it as hard as
# possible; above the ceiling the value is not a real model window.
_MIN_CLIENT_CONTEXT_LIMIT = 1024
_MAX_CLIENT_CONTEXT_LIMIT = 100_000_000


def client_context_limit(headers: Any) -> int | None:
    """Return the input budget the client declared for this request's model, or None.

    Gateway aliases such as OpenCode's ``*-free`` models are unknown to the
    built-in tables and to LiteLLM, which can also answer wrongly for them, so
    the proxy would fall back to a 128K default for a 1M window. The client
    already knows the window: the OpenCode plugin sends it as
    ``x-headroom-model-context``. A value that is not a plain decimal integer
    inside the bounds above is ignored, and the registry lookup is used.
    """
    if headers is None:
        return None
    raw = headers.get(MODEL_CONTEXT_HEADER)
    if raw is None:
        return None
    value = str(raw).strip()
    if not value.isascii() or not value.isdigit():
        return None
    # Bound the length before int(): Python refuses to convert a decimal
    # string past its digit limit (4,300 by default) and the ValueError would
    # fail the request instead of ignoring the header.
    significant = value.lstrip("0")
    if len(significant) > len(str(_MAX_CLIENT_CONTEXT_LIMIT)):
        return None
    limit = int(significant or "0")
    if not _MIN_CLIENT_CONTEXT_LIMIT <= limit <= _MAX_CLIENT_CONTEXT_LIMIT:
        return None
    return limit


def resolve_context_limit(provider: Any, model: str, headers: Any) -> int:
    """The model's input budget: the client-declared one when valid, else the provider's."""
    declared = client_context_limit(headers)
    if declared is not None:
        return declared
    return int(provider.get_context_limit(model))


def refuse_if_over_budget(cost_tracker: Any) -> None:
    """Raise 429 when the spend budget is exhausted (as the generation routes do).

    A free function so every handler mixin can reach it without depending on
    another mixin being composed into the same class.
    """
    from fastapi import HTTPException

    if cost_tracker:
        allowed, _ = cost_tracker.check_budget()
        if not allowed:
            raise HTTPException(status_code=429, detail=cost_tracker.budget_denial_detail())


def _headroom_bypass_enabled(headers: Any) -> bool:
    """Return True when inbound headers request full Headroom passthrough.

    This is transport-neutral policy: HTTP and WebSocket handlers both call
    it on original inbound headers before request-body mutation.
    """

    try:
        bypass = str(headers.get("x-headroom-bypass", "")).strip().lower() == "true"
        passthrough = str(headers.get("x-headroom-mode", "")).strip().lower() == "passthrough"
    except AttributeError:
        return False
    return bypass or passthrough


# Response headers that describe how the *upstream* framed its body on the
# wire, not what the payload means. Every one of them is invalid to replay:
# Starlette recomputes content-length, and uvicorn owns the connection
# framing. Forwarding a stale ``transfer-encoding: chunked`` onto a
# fixed-length body is the worst of them — RFC 9112 §6.1 makes
# Transfer-Encoding override Content-Length, so the client tries to parse a
# plain JSON body as chunked frames, finds no valid chunk-size line, and
# reads an empty body out of an HTTP 200 (#3019).
FRAMING_RESPONSE_HEADERS: tuple[str, ...] = (
    "content-encoding",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "trailer",
    "upgrade",
    "server",
)


def sanitize_forwarded_response_headers(
    headers: Any,
    *extra_names: str,
) -> dict[str, str]:
    """Drop wire-framing headers before replaying an upstream response.

    Pass any additional header names to strip as ``extra_names`` (for
    example ``"content-type"`` when the caller sets its own media type).

    Header names listed in the ``Connection`` value are connection-local
    (RFC 9110 section 7.6.1) and are dropped too.

    Matching is case-insensitive, but the casing of the headers that
    survive is left untouched.
    """
    items = dict(headers)
    drop = {name.lower() for name in (*FRAMING_RESPONSE_HEADERS, *extra_names)}
    for key, value in items.items():
        if key.lower() == "connection":
            drop.update(token.strip().lower() for token in str(value).split(",") if token.strip())
    return {key: value for key, value in items.items() if key.lower() not in drop}


def _path_for_log(path: str) -> str:
    """Drop the query string, fragment and userinfo from an outbound URL.

    Callers pass the full upstream URL, and Google routes put the API key in
    the query (``?key=...``), so logging it verbatim writes the key to disk.
    Scheme, host and path are enough to tell forwarder calls apart.
    """
    try:
        parts = urlsplit(path)
        port = parts.port
    except ValueError:
        return "<unparseable>"
    host = parts.hostname or ""
    # ``hostname`` drops the brackets around an IPv6 literal; put them back
    # so the logged URL still names the upstream that was contacted.
    netloc = f"[{host}]" if ":" in host else host
    if port:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def log_outbound_request(
    *,
    forwarder: str,
    method: str,
    path: str,
    body_bytes_count: int,
    body_mutated: bool,
    mutation_reasons: list[str],
    request_id: str | None,
    source: str,
    dropped_mutation_reasons: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Structured log line for every outbound forwarder call.

    Per realignment build constraints: every cache-affecting decision is
    logged. Never includes ``Authorization``/``x-api-key`` content, the URL
    query string (where Google puts ``key=``) or full body bytes.

    ``dropped_mutation_reasons`` records edits that byte-faithful passthrough
    discarded before the wire. That is a WARNING, not a detail: the line above
    reports the transforms Headroom *decided* on, and without this the operator
    reads savings and injections that the upstream never saw.
    """
    logger.info(
        "event=outbound_request forwarder=%s method=%s path=%s body_bytes=%d "
        "body_mutated=%s mutation_reasons=%s source=%s request_id=%s",
        forwarder,
        method,
        _path_for_log(path),
        body_bytes_count,
        "true" if body_mutated else "false",
        ",".join(mutation_reasons) if mutation_reasons else "",
        source,
        request_id or "",
    )
    if dropped_mutation_reasons:
        logger.warning(
            "event=outbound_body_mutations_dropped forwarder=%s source=%s "
            "dropped_mutation_reasons=%s request_id=%s (signed thinking blocks force "
            "byte-faithful passthrough, so these body edits did NOT reach upstream)",
            forwarder,
            source,
            ",".join(dropped_mutation_reasons),
            request_id or "",
        )


def count_cache_breakpoints(
    system: Any,
    messages: Any,
    tools: Any,
) -> dict[str, int]:
    """Count client ``cache_control`` breakpoints per request section.

    Besides raw counts, records how far from the END of the message list the
    last marker sits (``last_marker_tail`` = messages after the last marked
    one). A dropped or backward-moved final breakpoint — the signature of a
    "large uncached tail next to a healthy cache read" billing regression —
    shows up as ``last_marker_tail`` growing between inbound and outbound.
    Nested markers inside ``tool_result`` list content are counted too, so a
    transform that rewrites sub-blocks can't lose one invisibly.
    """
    system_count = 0
    if isinstance(system, list):
        system_count = sum(1 for b in system if isinstance(b, dict) and "cache_control" in b)

    tools_count = 0
    if isinstance(tools, list):
        tools_count = sum(1 for t in tools if isinstance(t, dict) and "cache_control" in t)

    message_count = 0
    messages_total = 0
    last_marker_index = -1
    if isinstance(messages, list):
        message_count = len(messages)
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            found = 1 if "cache_control" in msg else 0
            # OpenAI chat shape: markers on an assistant's tool_calls entries.
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                found += sum(
                    1 for tc in tool_calls if isinstance(tc, dict) and "cache_control" in tc
                )
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if "cache_control" in block:
                        found += 1
                    inner = block.get("content")
                    if isinstance(inner, list):
                        found += sum(
                            1 for sub in inner if isinstance(sub, dict) and "cache_control" in sub
                        )
            if found:
                messages_total += found
                last_marker_index = i

    last_marker_tail = message_count - 1 - last_marker_index if last_marker_index >= 0 else -1
    return {
        "system": system_count,
        "tools": tools_count,
        "messages": messages_total,
        "total": system_count + tools_count + messages_total,
        "message_count": message_count,
        "last_marker_tail": last_marker_tail,
    }


# --------------------------------------------------------------------------
# cache_control TTL lanes (issues #2939, #2767).
#
# Anthropic reads cache breakpoints in ONE global walk -- `tools`, then
# `system`, then `messages` -- and requires every ``ttl="1h"`` marker to appear
# before every 5-minute one. A bare ``{"type": "ephemeral"}`` marker IS 5m. Get
# it wrong and the whole turn dies with
#
#   messages.15.content.1.cache_control.ttl: a ttl='1h' cache_control block must
#   not come after a ttl='5m' cache_control block.
#
# The rule is already modelled in ``crates/headroom-core/src/cache_control.rs``
# (``TtlOrderingWalk``), but that walker is instantiated once per field list, so
# it only sees violations *within* `tools`, `system` or `messages` -- never
# across them -- and it only warns. The helpers below are the cross-section
# Python counterpart, and they repair rather than warn, because by the time the
# body reaches the forwarder any violation in it is one Headroom introduced.
#
# No Headroom code ever invents a ``ttl`` value: every marker we re-place is
# copied from some client marker. So an outbound 1h marker on a request whose
# client sent none can only have leaked in from an EARLIER turn (via
# ``overlay_cached_prefix`` replaying the previous turn's forwarded bytes), and
# the fix is to drop the leaked ttl rather than to spread it.
# --------------------------------------------------------------------------

CACHE_TTL_1H = "1h"
CACHE_TTL_5M = "5m"
#: Any other ``ttl`` value is a lane we don't model; markers carrying one are
#: reported but never rewritten, so a future Anthropic TTL can't be mangled by
#: guesswork here. Mirrors ``TtlOrderingWalk::observe`` in headroom-core.
CACHE_TTL_OTHER = "other"

_TTL_GUARD_ENV = "HEADROOM_CACHE_CONTROL_TTL_GUARD"


def cache_control_ttl_lane(marker: Any) -> str:
    """Return ``"1h"``, ``"5m"`` or ``"other"`` for one ``cache_control`` marker.

    A marker with no ``ttl`` key is 5m -- that is Anthropic's default lane, and
    treating it as "unknown" instead would make every ordinary Claude Code
    request look like a violation.
    """
    if not isinstance(marker, dict):
        return CACHE_TTL_OTHER
    ttl = marker.get("ttl")
    if ttl is None:
        return CACHE_TTL_5M
    ttl = str(ttl)
    return ttl if ttl in (CACHE_TTL_1H, CACHE_TTL_5M) else CACHE_TTL_OTHER


def _revisit_holder(
    holder: Any,
    section: str,
    visit: Callable[[str, dict[str, Any]], dict[str, Any] | None],
) -> tuple[Any, bool]:
    """Offer ``holder``'s marker to ``visit``; return a copy only if replaced."""
    if not isinstance(holder, dict):
        return holder, False
    marker = holder.get("cache_control")
    if not isinstance(marker, dict):
        return holder, False
    replacement = visit(section, marker)
    if replacement is None:
        return holder, False
    return {**holder, "cache_control": replacement}, True


def walk_cache_control(
    system: Any,
    messages: Any,
    tools: Any,
    visit: Callable[[str, dict[str, Any]], dict[str, Any] | None],
) -> tuple[Any, Any, Any, bool]:
    """Visit every ``cache_control`` marker in Anthropic's evaluation order.

    ``visit(section, marker)`` returns a replacement marker, or ``None`` to
    leave it alone -- so the same traversal serves both a read-only survey and a
    rewrite. Sections are rebuilt copy-on-write and the untouched originals are
    returned by identity: the forwarded body shares structure with the prefix
    tracker's snapshot of what we sent, so mutating a marker in place would
    rewrite history the next turn compares against.

    Traversal matches :func:`count_cache_breakpoints`, nested ``tool_result``
    sub-blocks included, so the guard and the diagnostic can never disagree
    about what counts as a breakpoint.
    """
    changed = False

    new_tools = tools
    if isinstance(tools, list):
        rebuilt_tools: list[Any] = []
        hit = False
        for tool in tools:
            out, did = _revisit_holder(tool, "tools", visit)
            hit = hit or did
            rebuilt_tools.append(out)
        if hit:
            new_tools = rebuilt_tools
            changed = True

    new_system = system
    if isinstance(system, list):
        rebuilt_system: list[Any] = []
        hit = False
        for block in system:
            out, did = _revisit_holder(block, "system", visit)
            hit = hit or did
            rebuilt_system.append(out)
        if hit:
            new_system = rebuilt_system
            changed = True

    new_messages = messages
    if isinstance(messages, list):
        rebuilt_messages: list[Any] = []
        any_message_hit = False
        for msg in messages:
            if not isinstance(msg, dict):
                rebuilt_messages.append(msg)
                continue
            # Message-level markers are non-standard but Headroom's own
            # diagnostics count them, so keep the two traversals in step.
            new_msg, message_hit = _revisit_holder(msg, "messages", visit)
            content = new_msg.get("content")
            if isinstance(content, list):
                rebuilt_blocks: list[Any] = []
                block_hit = False
                for block in content:
                    new_block, did = _revisit_holder(block, "messages", visit)
                    inner = new_block.get("content") if isinstance(new_block, dict) else None
                    if isinstance(inner, list):
                        rebuilt_inner: list[Any] = []
                        inner_hit = False
                        for sub in inner:
                            new_sub, sub_did = _revisit_holder(sub, "messages", visit)
                            inner_hit = inner_hit or sub_did
                            rebuilt_inner.append(new_sub)
                        if inner_hit:
                            new_block = {**new_block, "content": rebuilt_inner}
                            did = True
                    block_hit = block_hit or did
                    rebuilt_blocks.append(new_block)
                if block_hit:
                    new_msg = {**new_msg, "content": rebuilt_blocks}
                    message_hit = True
            any_message_hit = any_message_hit or message_hit
            rebuilt_messages.append(new_msg)
        if any_message_hit:
            new_messages = rebuilt_messages
            changed = True

    return new_system, new_messages, new_tools, changed


def cache_control_ttl_lanes(system: Any, messages: Any, tools: Any) -> set[str]:
    """Return the distinct TTL lanes the request's markers ask for."""
    lanes: set[str] = set()

    def _survey(_section: str, marker: dict[str, Any]) -> None:
        lanes.add(cache_control_ttl_lane(marker))
        return None

    walk_cache_control(system, messages, tools, _survey)
    return lanes


def enforce_cache_control_ttl_order(
    system: Any,
    messages: Any,
    tools: Any,
    *,
    client_uses_1h: bool,
    request_id: str = "",
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Make the outbound body satisfy Anthropic's cache_control TTL ordering.

    Two repairs, in this order:

    1. **Lane containment.** When the client's own request carried no 1h marker
       anywhere (``client_uses_1h`` is False), strip ``ttl`` from every outbound
       1h marker. Headroom never authors a ttl, so such a marker is a previous
       turn's value replayed into this one -- and a client that did not ask for
       the 1h lane has not sent the ``extended-cache-ttl`` beta header either,
       so promoting the rest of the request to match it is not an option. This
       is the ``/btw`` case in #2939: Claude Code forks a side question into the
       5m lane, and the replayed prefix drags a 1h marker in behind the fork's
       own 5m ``tools``/``system`` breakpoints.
    2. **Ordering.** Any 5m marker still sitting before the last 1h marker is
       promoted to 1h. Here the client *is* in the 1h lane, so the beta header
       is present and the promotion is safe. This covers the mirror-image bug
       where a transform downgrades an early breakpoint -- e.g.
       ``inject_tool_search_deferral`` losing a 1h marker off a deferred tool
       (#2767) -- leaving the client's later 1h message breakpoints illegal.

    Demoting the later 1h instead would also make the request legal, but it
    throws away 1h caching the client asked and paid for, which is the exact
    regression #2375 / #2382 / #2651 were filed to stop.

    Returns ``(system, messages, tools, stats)``. When nothing needed repairing
    the three sections are the objects that were passed in.
    """
    stats: dict[str, Any] = {
        "violation": False,
        "demoted": 0,
        "promoted": 0,
        "first_short_section": "",
        "first_long_section": "",
    }
    if os.environ.get(_TTL_GUARD_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return system, messages, tools, stats

    if not client_uses_1h:

        def _contain(section: str, marker: dict[str, Any]) -> dict[str, Any] | None:
            if cache_control_ttl_lane(marker) != CACHE_TTL_1H:
                return None
            stats["demoted"] += 1
            if not stats["first_long_section"]:
                stats["first_long_section"] = section
            return {k: v for k, v in marker.items() if k != "ttl"}

        system, messages, tools, contained = walk_cache_control(system, messages, tools, _contain)
        if contained:
            stats["violation"] = True
            logger.warning(
                "event=cache_control_ttl_order request_id=%s repair=lane_containment "
                "demoted=%d leaked_from_section=%s; the client sent no 1h marker, so a "
                "replayed 1h breakpoint would have been rejected upstream",
                request_id,
                stats["demoted"],
                stats["first_long_section"],
            )
        return system, messages, tools, stats

    # Ordering pass. Survey first so we know how far the violation reaches, then
    # rewrite only the markers ahead of the last 1h one.
    lanes: list[tuple[int, str, str]] = []
    index = 0

    def _survey(section: str, marker: dict[str, Any]) -> None:
        nonlocal index
        lanes.append((index, section, cache_control_ttl_lane(marker)))
        index += 1
        return None

    walk_cache_control(system, messages, tools, _survey)

    last_long = max((i for i, _s, lane in lanes if lane == CACHE_TTL_1H), default=-1)
    offenders = [
        (i, section) for i, section, lane in lanes if lane == CACHE_TTL_5M and i < last_long
    ]
    if not offenders:
        return system, messages, tools, stats

    stats["violation"] = True
    stats["first_short_section"] = offenders[0][1]
    stats["first_long_section"] = next(s for i, s, lane in lanes if lane == CACHE_TTL_1H)
    offending_indices = {i for i, _section in offenders}
    cursor = 0

    def _promote(_section: str, marker: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal cursor
        position = cursor
        cursor += 1
        if position not in offending_indices:
            return None
        stats["promoted"] += 1
        return {**marker, "ttl": CACHE_TTL_1H}

    system, messages, tools, _ = walk_cache_control(system, messages, tools, _promote)
    logger.warning(
        "event=cache_control_ttl_order request_id=%s repair=promote_to_1h promoted=%d "
        "first_short_section=%s first_long_section=%s; a 5m breakpoint preceded a 1h one, "
        "which Anthropic rejects outright",
        request_id,
        stats["promoted"],
        stats["first_short_section"],
        stats["first_long_section"],
    )
    return system, messages, tools, stats


#: Anthropic rejects a request with more than this many cache_control blocks
#: across tools, system and messages ("A maximum of 4 blocks with
#: cache_control may be provided").
ANTHROPIC_MAX_CACHE_BREAKPOINTS = 4


def enforce_cache_breakpoint_budget(
    system: Any,
    messages: Any,
    tools: Any,
    *,
    client_messages: Any = None,
    limit: int = ANTHROPIC_MAX_CACHE_BREAKPOINTS,
    request_id: str = "",
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Last-stop guard: never forward more ``cache_control`` blocks than allowed.

    A request over the limit is a guaranteed 400, and the client cannot have
    caused it with its own markers, so whatever pushed it over was added on
    the way through. Repairs in the order that costs the least caching:

    1. Re-place message markers at the client's own positions
       (:func:`~headroom.cache.prefix_tracker.normalize_message_cache_control`),
       which drops markers a replay or transform carried in.
    2. If still over, drop the OLDEST message markers first: the newest one is
       the client's write anchor for the growing tail, and system/tools
       markers cover the hottest, longest-lived prefix.
    3. If still over, drop system markers, then tools markers, earliest first.

    Returns ``(system, messages, tools, stats)``; the inputs come back by
    identity when nothing needed repairing. Logs one WARNING per repair with
    the per-section counts so the source of the extra marker is traceable.
    """
    before = count_cache_breakpoints(system, messages, tools)
    stats: dict[str, Any] = {"repaired": False, "before": before, "after": before}
    if before["total"] <= limit:
        return system, messages, tools, stats

    if isinstance(messages, list) and client_messages is not None:
        from headroom.cache.prefix_tracker import normalize_message_cache_control

        messages = normalize_message_cache_control(messages, None, client_messages=client_messages)

    for section in ("messages", "system", "tools"):
        excess = count_cache_breakpoints(system, messages, tools)["total"] - limit
        if excess <= 0:
            break
        budget = {"left": excess}
        # Removal, oldest first in Anthropic's evaluation order. Copy-on-write:
        # the forwarded body shares structure with the session snapshot.
        if section == "messages" and isinstance(messages, list):
            rebuilt: list[Any] = []
            for msg in messages:
                if budget["left"] <= 0 or not isinstance(msg, dict):
                    rebuilt.append(msg)
                    continue
                content = msg.get("content")
                if isinstance(content, list):
                    new_blocks = []
                    for block in content:
                        if budget["left"] > 0 and isinstance(block, dict):
                            inner = block.get("content")
                            if isinstance(inner, list):
                                new_inner = []
                                for sub in inner:
                                    if (
                                        budget["left"] > 0
                                        and isinstance(sub, dict)
                                        and "cache_control" in sub
                                    ):
                                        sub = {k: v for k, v in sub.items() if k != "cache_control"}
                                        budget["left"] -= 1
                                    new_inner.append(sub)
                                block = {**block, "content": new_inner}
                            if budget["left"] > 0 and "cache_control" in block:
                                block = {k: v for k, v in block.items() if k != "cache_control"}
                                budget["left"] -= 1
                        new_blocks.append(block)
                    msg = {**msg, "content": new_blocks}
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list) and budget["left"] > 0:
                    new_calls = []
                    for tc in tool_calls:
                        if budget["left"] > 0 and isinstance(tc, dict) and "cache_control" in tc:
                            tc = {k: v for k, v in tc.items() if k != "cache_control"}
                            budget["left"] -= 1
                        new_calls.append(tc)
                    if new_calls != tool_calls:
                        msg = {**msg, "tool_calls": new_calls}
                if budget["left"] > 0 and "cache_control" in msg:
                    msg = {k: v for k, v in msg.items() if k != "cache_control"}
                    budget["left"] -= 1
                rebuilt.append(msg)
            messages = rebuilt
        elif section in ("system", "tools"):
            holders = system if section == "system" else tools
            if isinstance(holders, list):
                rebuilt_h = []
                for holder in holders:
                    if (
                        budget["left"] > 0
                        and isinstance(holder, dict)
                        and "cache_control" in holder
                    ):
                        holder = {k: v for k, v in holder.items() if k != "cache_control"}
                        budget["left"] -= 1
                    rebuilt_h.append(holder)
                if section == "system":
                    system = rebuilt_h
                else:
                    tools = rebuilt_h

    after = count_cache_breakpoints(system, messages, tools)
    stats.update({"repaired": True, "after": after})
    logger.warning(
        "event=cache_breakpoint_budget request_id=%s limit=%d "
        "before_total=%d before_system=%d before_tools=%d before_messages=%d "
        "after_total=%d after_system=%d after_tools=%d after_messages=%d; "
        "the outbound request carried more cache_control blocks than the provider accepts",
        request_id,
        limit,
        before["total"],
        before["system"],
        before["tools"],
        before["messages"],
        after["total"],
        after["system"],
        after["tools"],
        after["messages"],
    )
    return system, messages, tools, stats


def log_cache_breakpoints(
    *,
    request_id: str | None,
    inbound: dict[str, int],
    outbound: dict[str, int],
) -> None:
    """One structured line per request: client breakpoints in vs forwarded out.

    Per realignment build constraints: every cache-affecting decision is
    logged. Escalates to WARNING when the forwarded request has fewer
    breakpoints than the client sent, or the last marker moved further from
    the end of the message list — either one silently un-caches the tail.
    """
    dropped = outbound["total"] < inbound["total"]
    tail_grew = (
        inbound["last_marker_tail"] >= 0
        and outbound["last_marker_tail"] != inbound["last_marker_tail"]
        and (
            outbound["last_marker_tail"] < 0
            or outbound["last_marker_tail"] > inbound["last_marker_tail"]
        )
    )
    log = logger.warning if (dropped or tail_grew) else logger.info
    log(
        "event=cache_breakpoints request_id=%s "
        "in_total=%d out_total=%d in_system=%d out_system=%d "
        "in_tools=%d out_tools=%d in_messages=%d out_messages=%d "
        "in_msg_count=%d out_msg_count=%d in_last_tail=%d out_last_tail=%d "
        "dropped=%s tail_grew=%s",
        request_id or "",
        inbound["total"],
        outbound["total"],
        inbound["system"],
        outbound["system"],
        inbound["tools"],
        outbound["tools"],
        inbound["messages"],
        outbound["messages"],
        inbound["message_count"],
        outbound["message_count"],
        inbound["last_marker_tail"],
        outbound["last_marker_tail"],
        "true" if dropped else "false",
        "true" if tail_grew else "false",
    )


def log_memory_injection(
    *,
    request_id: str,
    session_id: str | None,
    decision: str,
    bytes_injected: int,
    query: str | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Emit a structured log line for every memory-context routing decision.

    Per realignment build constraints: log every cache-affecting decision.
    Never log raw query content or Authorization header — only a stable
    hash of the query.
    """
    if tags is not None and bytes_injected > 0:
        tags["memory_injected"] = "true"
    query_hash = hash_query_for_log(query) if query else ""
    logger.info(
        "event=memory_injection request_id=%s session_id=%s decision=%s "
        "bytes_injected=%d query_hash=%s",
        request_id,
        session_id or "",
        decision,
        bytes_injected,
        query_hash,
    )


def append_text_to_latest_user_chat_message(
    messages: list[dict[str, Any]],
    context_text: str,
) -> tuple[list[dict[str, Any]], int]:
    """Append context text to the first text block of the latest user chat message.

    OpenAI Chat Completions ``body["messages"]`` shape: each message is
    ``{"role": ..., "content": str | list[{"type": "text"|"input_text", "text": ...}]}``.

    This is the OpenAI Chat Completions analog of
    ``_append_context_to_latest_non_frozen_user_turn`` (Anthropic) and
    ``append_text_to_latest_user_input_item`` (OpenAI Responses). Used by
    PR-A3 to retire the legacy system-prepend memory-injection path
    (P0-equivalent for /v1/chat/completions).

    Returns ``(new_messages, bytes_appended)``. ``bytes_appended == 0``
    when no eligible user message was found (no mutation occurred).
    """
    if not messages or not context_text:
        return messages, 0

    new_messages = list(messages)
    for idx in range(len(new_messages) - 1, -1, -1):
        msg = new_messages[idx]
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue

        content = msg.get("content")
        if isinstance(content, str):
            updated_msg = {**msg, "content": content + "\n\n" + context_text}
            new_messages[idx] = updated_msg
            return new_messages, len(context_text)

        if isinstance(content, list) and content:
            new_content: list[dict[str, Any]] = []
            appended = False
            for part in content:
                if (
                    not appended
                    and isinstance(part, dict)
                    and part.get("type") in ("text", "input_text")
                ):
                    existing_text = part.get("text", "")
                    new_part = {**part, "text": existing_text + "\n\n" + context_text}
                    new_content.append(new_part)
                    appended = True
                else:
                    new_content.append(part)
            if appended:
                updated_msg = {**msg, "content": new_content}
                new_messages[idx] = updated_msg
                return new_messages, len(context_text)

        # User message but no eligible text block — leave untouched and stop.
        return messages, 0

    return messages, 0


# Anthropic wire contract: the system prompt lives in the top-level ``system``
# parameter; a ``role="system"`` entry inside ``messages`` is rejected with a
# 400 ("messages.0: use the top-level 'system' parameter ..."). ``role`` /
# ``content`` / ``type`` are bare wire keys used throughout this module; only
# the load-bearing values are named here.
_ROLE_SYSTEM = "system"
_TEXT_BLOCK_TYPE = "text"


def _coerce_system_block(block: dict[str, Any]) -> dict[str, Any] | None:
    """Return a block representable by Anthropic's top-level ``system`` field."""
    text = block.get("text")
    if isinstance(text, str) and text:
        # Anthropic TextBlockParam accepts these fields only. Image sources
        # and tool IDs/inputs remain invalid even after changing ``type``.
        coerced = {
            key: value
            for key, value in block.items()
            if key in {"type", "text", "cache_control", "citations"}
        }
        coerced["type"] = _TEXT_BLOCK_TYPE
        return coerced
    return None


def _system_message_to_blocks(message: dict[str, Any]) -> list[Any]:
    """Convert a ``role="system"`` message into Anthropic system content blocks."""
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": _TEXT_BLOCK_TYPE, "text": content}] if content else []
    if isinstance(content, list):
        blocks: list[Any] = []
        for block in content:
            if isinstance(block, dict):
                blocks.append(block)
            elif isinstance(block, str) and block:
                blocks.append({"type": _TEXT_BLOCK_TYPE, "text": block})
        return blocks
    return []


def is_third_party_model(model: str | None, *, third_party_upstream: bool) -> bool:
    """Whether a request is for a non-Claude model on an upstream Headroom does not own.

    Headroom has no wire contract for such a model (a vLLM or GLM endpoint
    speaking the Anthropic Messages format), and the client already sends its
    mid-conversation system sections there directly. A Claude-named model
    behind a gateway may still reach a provider without that feature, so it is
    not one.
    """
    return third_party_upstream and "claude" not in str(model or "").lower()


def relocate_system_messages_to_top_level(
    messages: list[dict[str, Any]],
    system: Any,
    model: str | None = None,
    *,
    third_party_model: bool = False,
) -> tuple[list[dict[str, Any]], Any, bool]:
    """Relocate only system messages invalid for the selected Anthropic model.

    Supported models accept mid-conversation system sections after a user turn
    (or an assistant server-tool result) when followed by an assistant turn or
    placed at the end. Hoisting those changes semantics and invalidates the
    cached prefix. The initial/invalid forms are still moved to the top-level
    field as the issue-765 last-line wire-contract guard.

    ``third_party_model`` (see :func:`is_third_party_model`) treats the model as
    supported: the client's sections stay where it put them. Hoisting them
    there would append to the top-level ``system`` whenever a turn adds a
    section, so the upstream's prefix cache would miss the whole conversation
    on every such turn.

    The relocated content is appended after any existing top-level ``system``
    so wire order (system prompt, then conversation) is preserved. Only
    text-shaped content moves: non-text blocks (images, documents) stay in a
    mid-conversation system section at their original position, because
    top-level `system` accepts text blocks only (issue #3552). A leading system
    section cannot stay in ``messages[0]``; non-text blocks there are dropped
    with a warning because they cannot be represented in either valid location.

    Returns ``(clean_messages, new_system, changed)``. When no system-role
    message is present the inputs pass through unchanged (``changed=False``) so
    the common path is untouched.
    """
    model_id = str(model or "").lower()
    supports_mid_conversation = third_party_model or any(
        family in model_id
        for family in (
            "claude-fable-5",
            "claude-haiku-5",
            "claude-mythos-5",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
        )
    )

    def _assistant_ends_in_server_tool_result(message: object) -> bool:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            return False
        content = message.get("content")
        if not isinstance(content, list) or not content:
            return False
        final = content[-1]
        if not isinstance(final, dict):
            return False
        block_type = str(final.get("type") or "")
        return block_type == "server_tool_use" or block_type.endswith("_tool_result")

    system_indices: set[int] = set()
    index = 0
    while index < len(messages):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != _ROLE_SYSTEM:
            index += 1
            continue

        section_start = index
        while (
            index + 1 < len(messages)
            and isinstance(messages[index + 1], dict)
            and messages[index + 1].get("role") == _ROLE_SYSTEM
        ):
            index += 1
        section_end = index

        previous = messages[section_start - 1] if section_start > 0 else None
        following = messages[section_end + 1] if section_end + 1 < len(messages) else None
        valid_previous = (
            isinstance(previous, dict) and previous.get("role") == "user"
        ) or _assistant_ends_in_server_tool_result(previous)
        valid_following = following is None or (
            isinstance(following, dict) and following.get("role") == "assistant"
        )
        if not (supports_mid_conversation and valid_previous and valid_following):
            system_indices.update(range(section_start, section_end + 1))
        index += 1
    if not system_indices:
        return messages, system, False

    relocated_blocks: list[Any] = []
    retained: dict[int, dict[str, Any]] = {}
    leading_system_indices: set[int] = set()
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != _ROLE_SYSTEM:
            break
        leading_system_indices.add(index)
    for i in sorted(system_indices):
        message = messages[i]
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            # Only text-shaped content may move into the top-level ``system``
            # parameter (text blocks and bare strings). Non-text blocks such as
            # images or documents stay in mid-conversation sections so nothing
            # is dropped and upstreams that reject non-text system blocks keep
            # working (issue #3552). A leading section cannot remain there
            # without violating Anthropic's message contract.
            hoisted_from_list: list[Any] = []
            leftovers: list[Any] = []
            for block in content:
                if isinstance(block, dict):
                    if i in leading_system_indices:
                        coerced = _coerce_system_block(block)
                        if coerced is not None:
                            hoisted_from_list.append(coerced)
                        else:
                            logger.warning(
                                "event=system_relocation_block_dropped block_type=%s "
                                "reason=not_representable_as_text",
                                block.get("type", "missing"),
                            )
                    elif block.get("type") == _TEXT_BLOCK_TYPE:
                        hoisted_from_list.append(block)
                    else:
                        leftovers.append(block)
                elif isinstance(block, str) and block:
                    hoisted_from_list.append({"type": _TEXT_BLOCK_TYPE, "text": block})
                else:
                    if i in leading_system_indices:
                        logger.warning(
                            "event=system_relocation_block_dropped block_type=%s "
                            "reason=not_representable_as_text",
                            "string" if isinstance(block, str) else type(block).__name__,
                        )
                    else:
                        leftovers.append(block)
            relocated_blocks.extend(hoisted_from_list)
            if leftovers and i not in leading_system_indices:
                retained[i] = {**message, "content": leftovers}
        else:
            # String (and other) content converts losslessly to text blocks.
            relocated_blocks.extend(_system_message_to_blocks(message))

    if not relocated_blocks:
        if retained:
            # Nothing text-shaped to relocate: the sections stay as they are.
            return messages, system, False
        # System message(s) carried no content — drop the empty entries only.
        clean_messages = [m for i, m in enumerate(messages) if i not in system_indices]
        return clean_messages, system, True

    clean_messages = []
    for i, message in enumerate(messages):
        if i in system_indices:
            trimmed = retained.get(i)
            if trimmed is not None:
                clean_messages.append(trimmed)
            continue
        clean_messages.append(message)

    if system is None or system == "" or system == []:
        new_system: Any = relocated_blocks
    elif isinstance(system, str):
        new_system = [{"type": _TEXT_BLOCK_TYPE, "text": system}, *relocated_blocks]
    elif isinstance(system, list):
        new_system = [*system, *relocated_blocks]
    else:
        # Unexpected shape — wrap rather than drop (safety-first: never lose content).
        new_system = [system, *relocated_blocks]

    return clean_messages, new_system, True


def append_text_to_latest_user_input_item(
    body_input: list[dict[str, Any]],
    context_text: str,
) -> tuple[list[dict[str, Any]], int]:
    """Append context text to the first text block of the latest user input item.

    Mirrors ``_append_context_to_latest_non_frozen_user_turn`` but for the
    OpenAI Responses API ``body["input"]`` shape, which uses a flat item list
    where each user item's content is a list like
    ``[{"type": "input_text", "text": "..."}]``.

    Returns a tuple ``(new_input, bytes_appended)`` where ``bytes_appended``
    is 0 when the item list was unchanged (no eligible user item).
    """
    if not body_input or not context_text:
        return body_input, 0

    new_input = list(body_input)

    for idx in range(len(new_input) - 1, -1, -1):
        item = new_input[idx]
        if not isinstance(item, dict):
            continue
        if item.get("role") != "user":
            continue

        content = item.get("content")
        if isinstance(content, str):
            updated_item = {**item, "content": content + "\n\n" + context_text}
            new_input[idx] = updated_item
            return new_input, len(context_text)

        if isinstance(content, list) and content:
            new_content: list[dict[str, Any]] = []
            appended = False
            for part in content:
                if (
                    not appended
                    and isinstance(part, dict)
                    and part.get("type") in ("input_text", "text")
                ):
                    existing_text = part.get("text", "")
                    new_part = {**part, "text": existing_text + "\n\n" + context_text}
                    new_content.append(new_part)
                    appended = True
                else:
                    new_content.append(part)
            if appended:
                updated_item = {**item, "content": new_content}
                new_input[idx] = updated_item
                return new_input, len(context_text)

        # User item but no eligible text block — leave untouched and stop.
        return body_input, 0

    return body_input, 0


# Bound the entire history before JSON parsing or compression. Larger image-heavy
# bodies can amplify far beyond their wire size during preprocessing (#4139).
MAX_REQUEST_BODY_SIZE = request_limit_policy.resolve_request_body_max_bytes(
    os.environ.get(request_limit_policy.REQUEST_BODY_MAX_BYTES_ENV)
)

# A *decompressed* body obeys the same ceiling as an uncompressed one. The
# Content-Length gate at the handlers only ever saw the compressed wire size, so
# a client could buy unlimited extra capacity with a compression ratio: ~2MB of
# zeros expands to 2GB and the process dies allocating it (#3284). Same number,
# deliberately: nobody should get more room by arriving gzipped.
MAX_DECOMPRESSED_BODY_SIZE = MAX_REQUEST_BODY_SIZE

# How much decompressed output to pull per step. The cap is re-checked after
# every chunk, so the peak allocation is the limit plus one chunk — never the
# full expansion of a bomb.
_DECOMPRESS_CHUNK_SIZE = 64 * 1024

# Maximum SSE buffer size (10MB - prevents memory exhaustion from malformed streams)
MAX_SSE_BUFFER_SIZE = 10 * 1024 * 1024

# Well-known OpenAI-compatible upstreams, matched by host against the
# configured ``--openai-api-url``. Used only to label the dashboard/stats
# display provider — the internal provider key stays ``openai`` so pricing
# and request formatting are unaffected (issue #1533).
_OPENAI_COMPATIBLE_HOSTS: tuple[tuple[str, str], ...] = (
    ("openrouter.ai", "OpenRouter"),
    ("api.groq.com", "Groq"),
    ("api.together.xyz", "Together AI"),
    ("api.fireworks.ai", "Fireworks AI"),
    ("api.deepseek.com", "DeepSeek"),
    ("api.mistral.ai", "Mistral"),
    ("api.perplexity.ai", "Perplexity"),
    ("openai.azure.com", "Azure OpenAI"),
    ("api.openai.com", "OpenAI"),
)


def classify_openai_upstream(url: str | None) -> str | None:
    """Map a custom ``--openai-api-url`` to a well-known provider display name.

    Matches the URL host against :data:`_OPENAI_COMPATIBLE_HOSTS` (exact or
    subdomain). Returns ``None`` when no URL is set or the host is unrecognized
    (callers then fall back to an explicit ``--provider-name`` or the raw
    ``openai`` label).
    """
    if not url:
        return None
    from urllib.parse import urlparse

    try:
        host = (urlparse(url).hostname or "").lower()
    except (ValueError, TypeError):
        return None
    if not host:
        return None
    for needle, name in _OPENAI_COMPATIBLE_HOSTS:
        if host == needle or host.endswith("." + needle):
            return name
    return None


def resolve_display_provider(
    raw_provider: str | None,
    *,
    openai_api_url: str | None = None,
    provider_name: str | None = None,
) -> str:
    """Resolve the dashboard display provider for a logged request.

    Only requests whose internal provider is ``openai`` are reclassified;
    Anthropic/Bedrock/Gemini keep their own labels. This affects the display
    label only — pricing and request formatting still key on ``openai``.
    Precedence: explicit ``--provider-name`` > host detection > raw provider.
    """
    raw = (raw_provider or "").strip()
    if raw.lower() != "openai":
        return raw or "unknown"
    if provider_name:
        return provider_name
    return classify_openai_upstream(openai_api_url) or raw


# Body-too-large status code (PR-A8 / P5-59). Default 413 (RFC 7231 §6.5.11).
# Configurable via HEADROOM_PROXY_BODY_TOO_LARGE_STATUS for operators who need
# to override (no expected production use; documentation knob).
_BODY_TOO_LARGE_STATUS_ENV = request_limit_policy.BODY_TOO_LARGE_STATUS_ENV


def get_body_too_large_status() -> int:
    """Return the HTTP status code for body-too-large rejections."""
    return request_limit_policy.resolve_body_too_large_status(
        os.environ.get(_BODY_TOO_LARGE_STATUS_ENV)
    )


def upstream_text_for_log(text: str) -> str:
    """Upstream error text for a log line, or only its size when it may not be logged.

    Below ``HEADROOM_STATE=full`` an upstream error body can echo request
    content, so logs carry its length instead (see ``paths.logs_content``).
    """
    from headroom.paths import logs_content

    return text if logs_content() else f"<{len(text)} chars withheld>"


def safe_decode_for_logging(raw: bytes, *, max_bytes: int | None = None) -> str:
    """Decode bytes to a string for **log/diagnostic display only**.

    PR-A8 / P1-8: the SSE wire path forbids ``errors="ignore"`` /
    ``errors="replace"`` because corrupting bytes silently busts cache
    safety. Diagnostic logs (e.g. error response bodies) are fine to
    show with a replacement character because the bytes are already
    discarded; this helper centralizes that single legitimate use of
    the lossy decoder so a project-wide grep stays clean.

    Use ``parse_sse_events_from_byte_buffer`` for SSE parsing instead.
    """
    return diagnostic_decode_policy.safe_decode_for_logging(raw, max_bytes=max_bytes)


def parse_sse_events_from_byte_buffer(
    buf: bytearray,
    scan_state: dict[str, Any] | None = None,
    *,
    max_event_size: int | None = None,
) -> list[tuple[str | None, str]]:
    """Drain complete ``event:`` + ``data:`` events from a bytes buffer.

    Returns list of ``(event_name, data_str)`` tuples for complete events.
    Mutates ``buf`` in-place to leave only partial-event tail bytes.

    Operates on bytes; only decodes complete events as UTF-8 (raises if a
    *complete* event has invalid UTF-8 — that's an upstream protocol bug
    we want loud, not silent).

    Per PR-A8 / P1-8: this is the canonical SSE event splitter. NEVER use
    ``decode("utf-8", errors="ignore")`` on a partial buffer; UTF-8
    multi-byte characters split across TCP reads will corrupt content.
    """
    return sse_byte_buffer_policy.parse_sse_events_from_byte_buffer(
        buf, scan_state, max_event_size=max_event_size
    )


# Maximum message array length (prevents DoS from deeply nested payloads)
MAX_MESSAGE_ARRAY_LENGTH = 10000


def _warn_invalid_env_number(name: str, default: float) -> None:
    """Say which numeric knob was ignored, so a typo does not silently revert it."""
    logger.warning("Ignoring invalid %s=%r; using %s", name, os.environ.get(name), default)


# Compression pipeline timeout in seconds. Override via the
# HEADROOM_COMPRESSION_TIMEOUT_SECONDS env var for slow CPUs or long Claude Code
# conversations (GH #946). Falls back to 30 on an unparseable value.
try:
    COMPRESSION_TIMEOUT_SECONDS = float(
        os.environ.get("HEADROOM_COMPRESSION_TIMEOUT_SECONDS", "30")
    )
except ValueError:
    COMPRESSION_TIMEOUT_SECONDS = 30.0
    _warn_invalid_env_number("HEADROOM_COMPRESSION_TIMEOUT_SECONDS", COMPRESSION_TIMEOUT_SECONDS)

# Cold-start fast-pass timeout in seconds. When background compression defers
# a cold-start-large request, the handler still runs the pipeline synchronously
# with skip_kompress=True (everything except the ML stage) under this budget so
# the FORWARDED — and therefore provider-cached and byte-identically frozen —
# form carries the cheap savings instead of the raw transcript. Without the ML
# stage the pass is bounded by routing + statistical crushers (seconds, not the
# 30s Kompress budget). Fail-open: on timeout the request forwards as before.
try:
    COLD_START_FAST_PASS_TIMEOUT_SECONDS = float(
        os.environ.get("HEADROOM_COLD_START_FAST_PASS_TIMEOUT_SECONDS", "10")
    )
except ValueError:
    COLD_START_FAST_PASS_TIMEOUT_SECONDS = 10.0
    _warn_invalid_env_number(
        "HEADROOM_COLD_START_FAST_PASS_TIMEOUT_SECONDS", COLD_START_FAST_PASS_TIMEOUT_SECONDS
    )

# Eager startup preload timeout in seconds. The preload (compressor/parser models,
# cache-only, allow_download=False) runs off the event loop during startup; this
# bound only fires on a true hang or an uncatchable native stall so the proxy still
# binds its port instead of never opening (GH #790). Override via
# HEADROOM_EAGER_PRELOAD_TIMEOUT_SECONDS. Falls back to 120 on an unparseable value.
try:
    EAGER_PRELOAD_TIMEOUT_SECONDS = float(
        os.environ.get("HEADROOM_EAGER_PRELOAD_TIMEOUT_SECONDS", "120")
    )
except ValueError:
    EAGER_PRELOAD_TIMEOUT_SECONDS = 120.0
    _warn_invalid_env_number(
        "HEADROOM_EAGER_PRELOAD_TIMEOUT_SECONDS", EAGER_PRELOAD_TIMEOUT_SECONDS
    )

# Maximum compression cache sessions (prevents unbounded memory growth).
# Overridable via HEADROOM_COMPRESSION_CACHE_MAX_SESSIONS for gateway
# deployments (e.g. Kong sidecars) that fan many concurrent sessions into one
# proxy process. Falls back to 500 on an unparseable value; floor of 1.
try:
    MAX_COMPRESSION_CACHE_SESSIONS = max(
        1, int(os.environ.get("HEADROOM_COMPRESSION_CACHE_MAX_SESSIONS", "500"))
    )
except ValueError:
    MAX_COMPRESSION_CACHE_SESSIONS = 500
    _warn_invalid_env_number(
        "HEADROOM_COMPRESSION_CACHE_MAX_SESSIONS", MAX_COMPRESSION_CACHE_SESSIONS
    )

# Idle TTL for per-session compression caches. Eviction is bust-free only
# once the provider's own prompt cache has lapsed, so this must exceed the
# LONGEST provider cache TTL Headroom serves — Anthropic's 1h extended
# breakpoint (3600s), not just the common 5m ephemeral cache. Evicting
# earlier would itself cause the bust this state exists to prevent: the
# session returns, the provider still holds the old bytes, but the map that
# replays them is gone. The cache must also outlive the prefix TRACKER's
# session TTL (600s): after the tracker expires, `apply_cached`'s
# byte-identical swap is the only thing still protecting the provider
# prefix. Default 3900s = 1h + 5m grace. Deployments that never opt into
# the 1h breakpoint can lower it via HEADROOM_COMPRESSION_CACHE_TTL_SECONDS.
try:
    # Floor of 600s: never below the prefix tracker's session TTL, or the
    # sweep could reclaim the byte-identical swap map while it is the only
    # remaining protection for a still-live provider prefix (see above).
    # Non-finite floats ("nan"/"inf") parse but poison every idle comparison,
    # so they are rejected like any other unparseable value.
    _ttl_env = float(os.environ.get("HEADROOM_COMPRESSION_CACHE_TTL_SECONDS", "3900"))
    if _ttl_env != _ttl_env or _ttl_env in (float("inf"), float("-inf")):
        raise ValueError("non-finite TTL")
    COMPRESSION_CACHE_TTL_SECONDS = max(600.0, _ttl_env)
except ValueError:
    COMPRESSION_CACHE_TTL_SECONDS = 3900.0
    _warn_invalid_env_number(
        "HEADROOM_COMPRESSION_CACHE_TTL_SECONDS", COMPRESSION_CACHE_TTL_SECONDS
    )

# Entries per session compression cache. 10k covers a single conversation with
# ~2x headroom even at a 1M-token context (a compressible tool_result is at
# least a few hundred tokens, so at most ~5k can be live at once). Raise via
# HEADROOM_COMPRESSION_CACHE_MAX_ENTRIES only for workloads that fan many
# concurrent conversations into ONE session id (shared fallback ids, heavy
# subagent fan-out) — entry LRU is hit-refreshed, so an undersized cap shows
# up as misses on still-live entries, i.e. prefix-cache busts. Floor of 100.
try:
    COMPRESSION_CACHE_MAX_ENTRIES = max(
        100, int(os.environ.get("HEADROOM_COMPRESSION_CACHE_MAX_ENTRIES", "10000"))
    )
except ValueError:
    COMPRESSION_CACHE_MAX_ENTRIES = 10000
    _warn_invalid_env_number(
        "HEADROOM_COMPRESSION_CACHE_MAX_ENTRIES", COMPRESSION_CACHE_MAX_ENTRIES
    )


# ---------------------------------------------------------------------------
# Compression-failure escape hatch
# ---------------------------------------------------------------------------
# When the proxy's compression stage fails (timeout, exception) on a frame
# Headroom thought was large enough to compress, the legacy behaviour was to
# fall through and forward the *original* uncompressed frame to the upstream.
# That fail-open turned a recoverable timeout into a context-window overflow
# downstream: Codex's auto-compaction reads ``total_usage_tokens`` from
# upstream (which Headroom's earlier successful compressions shrunk), then
# the un-compressed retry overflows the model context and the client
# locks up.
#
# Default behaviour is now fail-CLOSED: refuse to forward, close the client
# WS with code 1009 (or return HTTP 413) so the client knows to compact and
# retry. Operators who want the old behaviour can set
# ``HEADROOM_WS_FAIL_OPEN_ON_COMPRESSION_FAILURE=1``. The oversize threshold
# below which transient errors still fall through to passthrough is
# configurable via ``HEADROOM_WS_COMPRESSION_FAIL_THRESHOLD_BYTES``
# (default 256 KiB ≈ 64K tokens).
WS_COMPRESSION_FAIL_OPEN_ENV = "HEADROOM_WS_FAIL_OPEN_ON_COMPRESSION_FAILURE"
WS_COMPRESSION_OVERSIZE_BYTES_ENV = "HEADROOM_WS_COMPRESSION_FAIL_THRESHOLD_BYTES"
WS_COMPRESSION_OVERSIZE_BYTES_DEFAULT = 256 * 1024


@dataclass(frozen=True)
class CompressionFailureAction:
    """Decision returned by :func:`decide_compression_failure_action`."""

    refuse: bool
    """If True, the caller MUST NOT forward the original frame. Close the
    client connection with a clear error code instead."""

    reason: str
    """Short machine-readable label for telemetry. One of:
    ``timeout``, ``oversize:bytes=<n>>threshold=<m>``,
    ``small_frame_transient``, ``client_override:codex``, or
    ``env_override:fail_open``."""

    frame_bytes: int
    """Original frame size in bytes (for logging / metrics)."""


def decide_compression_failure_action(
    exception: BaseException,
    frame_bytes: int,
    *,
    client: str | None = None,
) -> CompressionFailureAction:
    """Decide whether to refuse-and-close vs forward-original after the
    proxy's compression pipeline fails on a Realtime WebSocket frame
    (or analogous HTTP body).

    Decision matrix:

    * env :data:`WS_COMPRESSION_FAIL_OPEN_ENV` truthy → forward (legacy
      behaviour, opt-in for debugging or strict compatibility).
    * Codex client compression timeout → forward. Codex currently treats
      the proxy's 1009/413 refusal path as a hard connection failure, so
      fail-open is safer for Codex sessions even when the proxy is run
      standalone rather than through ``headroom wrap codex``.
    * exception is :class:`asyncio.TimeoutError` → refuse (the compression
      stage hit its own timeout, which only fires on frames Headroom
      thought were big enough to need compression in the first place).
    * ``frame_bytes`` > :data:`WS_COMPRESSION_OVERSIZE_BYTES_ENV`
      (default 256 KiB) → refuse (large + any compression failure is a
      strong signal the upstream will reject the original).
    * otherwise → forward (a transient pipeline error on a small frame
      shouldn't break the request).
    """
    fail_open = os.environ.get(WS_COMPRESSION_FAIL_OPEN_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if fail_open:
        return CompressionFailureAction(
            refuse=False,
            reason="env_override:fail_open",
            frame_bytes=frame_bytes,
        )

    if (client or "").strip().lower() == "codex" and isinstance(exception, asyncio.TimeoutError):
        return CompressionFailureAction(
            refuse=False,
            reason="client_override:codex",
            frame_bytes=frame_bytes,
        )

    threshold = WS_COMPRESSION_OVERSIZE_BYTES_DEFAULT
    raw_threshold = os.environ.get(WS_COMPRESSION_OVERSIZE_BYTES_ENV, "").strip()
    if raw_threshold:
        try:
            parsed = int(raw_threshold)
            if parsed > 0:
                threshold = parsed
        except ValueError:
            # Operator typo'd the env value — keep the default rather than
            # raise on every WS frame. Loud warning instead.
            logger.warning(
                "Ignoring non-integer %s=%r; using default %d",
                WS_COMPRESSION_OVERSIZE_BYTES_ENV,
                raw_threshold,
                WS_COMPRESSION_OVERSIZE_BYTES_DEFAULT,
            )

    if isinstance(exception, asyncio.TimeoutError):
        return CompressionFailureAction(refuse=True, reason="timeout", frame_bytes=frame_bytes)
    if frame_bytes > threshold:
        return CompressionFailureAction(
            refuse=True,
            reason=f"oversize:bytes={frame_bytes}>threshold={threshold}",
            frame_bytes=frame_bytes,
        )
    return CompressionFailureAction(
        refuse=False, reason="small_frame_transient", frame_bytes=frame_bytes
    )


def jitter_delay_ms(base_ms: int, max_ms: int, attempt: int) -> float:
    """Exponential backoff with 50-150% jitter.

    Returns ``min(base_ms * 2**attempt, max_ms) * (0.5 + random())`` — the
    canonical formula used across proxy retry loops. Extracted so every
    retry site shares one implementation.
    """
    capped: float = min(base_ms * (2**attempt), max_ms)
    return capped * (0.5 + random.random())


def retry_after_ms(response: httpx.Response, max_ms: int) -> float | None:
    """Parse an HTTP ``Retry-After`` header into a millisecond delay, capped at ``max_ms``.

    Returns the delay in ms for a numeric ``seconds`` value or an HTTP-date, or
    ``None`` when the header is absent or unparseable so the caller falls back to
    exponential backoff. Anthropic sends integer seconds; the HTTP-date branch
    covers other upstreams. Fails open on any parse error.
    """
    seconds = _retry_after_seconds(response)
    if seconds is None:
        return None
    return min(seconds * 1000.0, float(max_ms))


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Uncapped, non-negative ``Retry-After`` in seconds, or ``None`` if absent/unparseable."""
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            from datetime import datetime
            from email.utils import parsedate_to_datetime

            retry_at = parsedate_to_datetime(value)
            seconds = (retry_at - datetime.now(retry_at.tzinfo)).total_seconds()
        except (TypeError, ValueError):
            return None
    return max(seconds, 0.0)


def overload_retry_is_futile(response: httpx.Response, max_ms: int, retries_left: int = 1) -> bool:
    """True when retrying a 429/529 cannot succeed within the proxy's backoff.

    Upstream says so explicitly with ``x-should-retry: false``, or implicitly with a
    ``Retry-After`` beyond every wait still available: each of the ``retries_left``
    retries sleeps at most ``max_ms``, so a reset further out than
    ``retries_left * max_ms`` is never reached and the retries only delay the same
    error (an exhausted subscription window answers with a reset hours away).
    Forwarding it at once lets the client, or a credential-rotating proxy in front,
    act on it. A reset within that window stays retryable: later 429s carry a
    shorter Retry-After as the reset approaches.
    """
    if response.headers.get("x-should-retry", "").strip().lower() == "false":
        return True
    seconds = _retry_after_seconds(response)
    return seconds is not None and seconds * 1000.0 > max(retries_left, 0) * max_ms


# Transient upstream statuses worth retrying with backoff: 429 (rate limit) and
# 529 (Anthropic ``overloaded_error``). Both mean "the server is temporarily
# limiting/overloaded — try again shortly", unlike other 4xx which signal a
# problem with the request itself. Single source of truth so the streaming and
# non-streaming forwarders agree on what is retriable.
RETRYABLE_OVERLOAD_STATUSES: frozenset[int] = frozenset({429, 529})


class RequestWriteTrace:
    """httpcore ``trace`` extension that records a failed request write.

    httpcore maps an ``ssl.SSLError`` to ``ConnectError`` only during the
    handshake. Later, a corrupt TLS record surfaces as a raw ``ssl.SSLError``
    that says nothing about whether upstream received the request. It is safe
    to retry only when it was raised while the request was still being written
    (``send_request_headers`` / ``send_request_body`` failed): upstream then
    never had a complete request to run. Raised after the write, upstream may
    already have accepted, and billed, the POST, so it is not replayed.

    The same holds for an upstream watchdog expiry after the request headers
    went out (its ``response``/``body`` phases): upstream may be running the
    request, and the client it waited on is not recycled for those phases, so a
    retry would wait on the same connection. Only a ``send``-phase expiry, which
    the request never got past, is retried.
    """

    def __init__(self) -> None:
        self.write_failed = False

    async def __call__(self, event: str, info: dict[str, Any]) -> None:
        if event.endswith((".send_request_headers.failed", ".send_request_body.failed")):
            self.write_failed = True

    def forbids_retry(self, exc: BaseException) -> bool:
        """True when upstream may already hold the request, so replaying it is unsafe."""
        from headroom.proxy.upstream_watchdog import PHASE_SEND, UpstreamWatchdogTimeout

        if isinstance(exc, UpstreamWatchdogTimeout):
            return exc.phase != PHASE_SEND
        return isinstance(exc, ssl.SSLError) and not self.write_failed


async def request_with_transient_retry(
    client: httpx.AsyncClient,
    *,
    request_id: str | None = None,
    max_retries: int = 1,
    **request_kwargs: Any,
) -> httpx.Response:
    """Issue a buffered httpx request, retrying once on a transient close.

    ``httpx.RemoteProtocolError`` ("peer closed connection without sending
    complete message body (incomplete chunked read)") is raised when an
    upstream closes a pooled keep-alive connection that httpx then reuses for
    the next request. A direct ``curl`` never hits this because it opens a
    fresh connection per call; Headroom reuses pooled connections, so the
    first request issued on a stale connection fails even though the upstream
    is healthy (it answers a fresh connection with 200). Retrying opens a new
    connection and succeeds, mirroring curl's behaviour. See GH #1112.

    Only ``httpx.RemoteProtocolError`` is retried — the specific stale
    keep-alive symptom; every other exception (``ConnectError``, timeouts,
    HTTP status errors) propagates immediately so existing handling is
    unchanged. Use this for buffered (non-streaming) requests only: a streamed
    response cannot be safely replayed once bytes have reached the client.
    """
    import httpx

    attempt = 0
    while True:
        try:
            return await client.request(**request_kwargs)
        except httpx.RemoteProtocolError as exc:
            if attempt >= max_retries:
                raise
            attempt += 1
            logger.warning(
                "Upstream closed connection mid-response (%s); retrying on a "
                "fresh connection (attempt %d/%d)%s",
                exc,
                attempt,
                max_retries,
                f" [{request_id}]" if request_id else "",
            )


# Image compression availability (do not retain a global compressor instance)
_image_compressor_available: bool | None = None
_image_compressor_instance: Any = None


def _get_image_compressor():
    """Return the process-wide image compressor, or None if unavailable.

    The compressor caches heavyweight models; creating a new one per request
    (and a new ONNX router per image) accumulated native memory and grew RSS
    unboundedly (#2513). Reuse a single shared instance. It is marked a
    singleton so a caller's per-request ``close()`` is a no-op and the models
    stay loaded. The main-process handlers only call ``has_images()`` on it (the
    heavy compression runs in the isolation worker), but sharing still avoids a
    fresh object per request.
    """
    global _image_compressor_available, _image_compressor_instance
    if _image_compressor_available is False:
        return None
    if _image_compressor_instance is not None:
        return _image_compressor_instance

    try:
        from headroom.image import ImageCompressor

        instance = ImageCompressor()
        instance._is_singleton = True
        if _image_compressor_available is None:
            logger.info("Image compression enabled (model: chopratejas/technique-router)")
        _image_compressor_available = True
        _image_compressor_instance = instance
        return instance
    except ImportError as e:
        if _image_compressor_available is not False:
            logger.warning(f"Image compression not available: {e}")
        _image_compressor_available = False
        return None


# Always-on file logging to the workspace logs directory for `headroom perf` analysis.
# Resolved lazily so HEADROOM_WORKSPACE_DIR env-var changes are honored.


def _headroom_log_dir() -> Path:
    return _paths.log_dir()


_PROXY_LOG_HANDLER_NAME = "headroom.proxy.file"


class _OwnerOnlyRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler whose log file is only readable by its owner.

    ``logging`` opens the stream itself — once at construction and again for
    every rollover — so the process umask would otherwise decide the mode, and
    there is no hook to pass one. ``_open`` is replaced outright (rather than
    pre-creating the file and delegating) so that the descriptor the handler
    writes through is the same one the mode was applied to, and so that
    ``O_NOFOLLOW`` is in force on the open the stream actually uses.

    Three paths, all of which have to hold the guarantee:

    * first open — created 0600 instead of at the umask;
    * an existing log — ``O_CREAT``'s mode does not apply to a file that
      already exists, so the descriptor is tightened with ``fchmod``;
    * rollover — ``_open`` runs again for the new base file, and ``rotate``
      re-applies the mode to each backup, so ``proxy-8000.log.1`` is no more
      readable than ``proxy-8000.log``. Backups left behind by an older,
      unhardened build are tightened when the handler is constructed.

    The mode bits carry this only on POSIX; see :mod:`headroom.fileperms` for
    what is and is not claimed on Windows.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._restrict_existing_backups()

    def _restrict_existing_backups(self) -> None:
        for index in range(1, (self.backupCount or 0) + 1):
            _fileperms.restrict_path_to_owner(
                self.rotation_filename(f"{self.baseFilename}.{index}")
            )

    def _open(self):  # type: ignore[no-untyped-def]
        return _fileperms.open_owner_only(
            self.baseFilename,
            self.mode,
            encoding=self.encoding,
            errors=getattr(self, "errors", None),
        )

    def rotate(self, source: str, dest: str) -> None:
        super().rotate(source, dest)
        # os.rename carries the mode across, but a configured ``rotator`` (or a
        # copy-based one) need not, so the invariant is asserted on the result
        # rather than assumed from how it got there.
        _fileperms.restrict_path_to_owner(dest)


_owner_only_warning_emitted = False


def _warn_once_if_not_protected(log_path: Path) -> None:
    """Say plainly, once per process, when the file is not actually owner-only.

    Checks the file itself (:func:`headroom.fileperms.verify_owner_only`)
    rather than assuming from the platform: on Windows the ACL restriction
    (:mod:`headroom._fileperms_windows`) usually succeeds, in which case this
    stays silent, but it can fail for reasons that have nothing to do with
    Headroom's own code — a non-NTFS volume, a missing privilege — and a
    control that quietly does nothing is worse than no control.
    """
    global _owner_only_warning_emitted
    if _owner_only_warning_emitted or _fileperms.verify_owner_only(log_path):
        return
    _owner_only_warning_emitted = True
    logger.warning(
        "Headroom could not restrict %s to the current user — other accounts "
        "on this machine may be able to read it. The runtime log can contain "
        "request and response content (--log-messages, wire debug, "
        "HEADROOM_LOG_PAYLOAD_PREVIEW); move HEADROOM_WORKSPACE_DIR somewhere "
        "only you can access, or restrict the containing directory yourself.",
        log_path,
    )


def _headroom_log_level() -> int:
    """Level for the ``headroom`` logger and the proxy.log handler.

    ``HEADROOM_LOG_LEVEL=debug`` (or ``trace``) turns on Headroom's own debug
    lines as well as uvicorn's; anything else keeps the INFO default, so the
    default (``warning``, which only quiets uvicorn) never hides Headroom's
    INFO events.
    """
    raw = os.environ.get("HEADROOM_LOG_LEVEL", "").strip().lower()
    return logging.DEBUG if raw in ("debug", "trace") else logging.INFO


class _HeadroomDebugStaysInProxyLog(logging.Filter):
    """Drop ``headroom.*`` DEBUG records on every handler except proxy.log.

    Headroom's debug lines can carry request-derived data (error messages that
    quote a request; with HEADROOM_DEBUG_DUMP=full, the tool output the router
    compresses). proxy.log is owner-only; stdout, container logs
    and wrap's stdio capture are not, so debug stays out of them, exactly as
    when debug was unreachable.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.INFO:
            return True
        return record.name != "headroom" and not record.name.startswith("headroom.")


def _keep_headroom_debug_out_of_other_handlers() -> None:
    """Filter every handler that can see ``headroom.*`` records except proxy.log.

    That is the root handlers, plus any handler already attached to ``headroom``
    or a child logger (e.g. an extension's). Records stop at proxy.log only.
    """
    loggers: list[logging.Logger] = [logging.getLogger(), logging.getLogger("headroom")]
    loggers += [
        candidate
        for name, candidate in logging.Logger.manager.loggerDict.items()
        if name.startswith("headroom.") and isinstance(candidate, logging.Logger)
    ]
    for each in loggers:
        for handler in each.handlers:
            if handler.get_name() == _PROXY_LOG_HANDLER_NAME:
                continue
            if not any(isinstance(f, _HeadroomDebugStaysInProxyLog) for f in handler.filters):
                handler.addFilter(_HeadroomDebugStaysInProxyLog())


def _setup_file_logging(
    port: int | None = None,
    *,
    process_id: int | None = None,
) -> None:
    """Add a RotatingFileHandler to the headroom root logger.

    Writes to a per-port log, with a PID suffix in multi-worker mode:
    - Rotates at 10 MB
    - Keeps 5 backups (~50 MB max)

    The file is keyed by *port* so concurrent instances rotate separate logs.
    Multi-worker callers also pass *process_id* so same-port workers cannot
    race during rollover. When *port* is omitted the legacy shared name is used.

    The log is **always** created owner-only, and so are its rotated backups —
    not only when ``HEADROOM_LOG_PAYLOAD_PREVIEW`` is on. Payload previews are
    one of several sources of request content in this file: ``--log-messages``
    bodies, wire debug dumps and query logging land here too, each behind its
    own switch, so keying the file's permissions off any one of them leaves the
    others writing a sensitive file at the umask. On POSIX that is enforced;
    on Windows it is not — see :mod:`headroom.fileperms`.
    """
    handler_cls = _OwnerOnlyRotatingFileHandler

    try:
        log_dir = _headroom_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = _paths.proxy_log_path(port, process_id=process_id)
        if log_path.is_symlink():
            # Fail closed. A symlink at the log path redirects both the write
            # and the mode we set on it, so whoever planted it chooses where
            # request content lands and who can read it. O_NOFOLLOW catches
            # this in _open too; the explicit check is what carries the
            # refusal on platforms without that flag, and lets us say why.
            logger.warning(
                "Refusing to write the Headroom runtime log: %s is a symlink. "
                "Remove it (or point HEADROOM_WORKSPACE_DIR elsewhere) to restore logging.",
                log_path,
            )
            return
        # Attach to the headroom root logger so all sub-loggers are captured.
        # Keep root propagation enabled for container stdout/stderr while
        # this handler writes the separate port/worker-specific proxy log.
        headroom_logger = logging.getLogger("headroom")
        level = _headroom_log_level()
        headroom_logger.setLevel(level)
        # Decide BEFORE constructing the handler: constructing a
        # RotatingFileHandler opens (creates) the file, so building one only to
        # discard it would leave an empty stray worker log and leak
        # its fd. Reuse an already-attached handler for the same file; if one
        # points at a different port during sequential app creation, replace
        # and close it so later records use the newly selected path.
        existing = [
            h
            for h in headroom_logger.handlers
            if isinstance(h, RotatingFileHandler) and h.name == _PROXY_LOG_HANDLER_NAME
        ]
        if level == logging.DEBUG:
            _keep_headroom_debug_out_of_other_handlers()
        reused = [h for h in existing if Path(h.baseFilename) == log_path]
        if reused:
            for h in reused:
                h.setLevel(level)
            return
        handler = handler_cls(
            log_path,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        handler.set_name(_PROXY_LOG_HANDLER_NAME)
        handler.setLevel(level)
        handler.setFormatter(SingleLineFormatter(LOG_FORMAT))
        for stale in existing:
            headroom_logger.removeHandler(stale)
            stale.close()
        headroom_logger.addHandler(handler)
        # After, not before: the handler's _open() is what actually attempts
        # the protection (mode bits on POSIX, the ACL call on Windows), so
        # only now is there something real to verify rather than a platform
        # guess.
        _warn_once_if_not_protected(log_path)
        if level == logging.DEBUG:
            logger.warning(
                "Headroom debug logging is on (HEADROOM_LOG_LEVEL). %s now records "
                "request-derived data such as error messages that can quote requests; the "
                "file is owner-only and debug lines stay out of stdout. Full tool-output "
                "dumps also need HEADROOM_DEBUG_DUMP=full. Unset HEADROOM_LOG_LEVEL when "
                "you finish diagnosing.",
                log_path,
            )
    except OSError as exc:
        # Non-fatal: can't write logs (read-only fs, permissions, etc.). Say so,
        # or the missing proxy.log is the only clue. str(exc) embeds repr(filename),
        # which doubles backslashes on Windows -- exc.filename is the raw path.
        logger.warning(
            "Headroom runtime log disabled: cannot write the log file: %s: %s. "
            "Point HEADROOM_WORKSPACE_DIR at a writable directory to restore proxy.log.",
            exc.filename or log_dir,
            exc.strerror or exc,
        )


def is_anthropic_auth(headers: dict[str, str]) -> bool:
    """Detect Anthropic auth signals in request headers.

    .. deprecated::
        Request routing does not use this. It uses the classifier in
        ``headroom.providers.registry``, which also recognises Claude Code's
        user-agent.
    """
    warnings.warn(
        "is_anthropic_auth is deprecated and will be removed in a future release; "
        "request routing uses the auth classifier in headroom.providers.registry.",
        DeprecationWarning,
        stacklevel=2,
    )
    if headers.get("x-api-key") or headers.get("anthropic-version"):
        return True
    auth = headers.get("authorization", "")
    if auth.startswith("Bearer sk-ant-"):
        return True
    return False


# ---------------------------------------------------------------------------
# Internal-header stripping (PR-A5 — fixes P5-49).
# ---------------------------------------------------------------------------
#
# `x-headroom-*` request headers (e.g. ``x-headroom-bypass``,
# ``x-headroom-mode``, ``x-headroom-user-id``, ``x-headroom-stack``,
# ``x-headroom-base-url``) are internal control flags consumed by the
# proxy itself. They MUST NOT leak upstream — leaking them would (a)
# fingerprint the proxy to subscription enforcers and (b) expose the
# user-id/stack/base-url internals to whichever vendor terminates the
# request.
#
# Inbound read paths (bypass gating, ``_extract_tags`` reading
# ``x-headroom-*``, memory ``x-headroom-user-id`` lookup) keep using
# the original dict / ``request.headers``. The stripped copy is what
# every upstream-bound forwarder receives.
#
# Note: response-side ``X-Headroom-*`` injection (e.g.
# ``x-headroom-tokens-saved``) is unrelated — the proxy is allowed to
# tell its client about its own work. This helper only filters
# request-side headers.

_STRIP_INTERNAL_HEADERS_ENV = STRIP_INTERNAL_HEADERS_ENV


def get_strip_internal_headers_mode() -> StripInternalHeadersMode:
    """Return the active internal-header strip mode.

    Read at request time so operators can flip behaviour without a
    restart. Unknown values raise loudly per the no-silent-fallback
    build constraint.
    """
    return resolve_strip_internal_headers_mode(os.environ.get(_STRIP_INTERNAL_HEADERS_ENV))


def _strip_internal_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of ``headers`` with internal ``x-headroom-*`` keys stripped.

    Used at every upstream call site to prevent fingerprinting / leakage of
    internal flags like ``x-headroom-bypass``, ``x-headroom-mode``,
    ``x-headroom-user-id``, ``x-headroom-stack``, ``x-headroom-base-url``.
    Case-insensitive on the prefix. Returns a NEW dict; never mutates the
    caller's mapping. Pure function. No regex.

    When the operator opt-in ``HEADROOM_STRIP_INTERNAL_HEADERS=disabled``
    is set, returns a shallow copy unchanged. That mode is for diagnostic
    shadow tracing only and is documented as a per-deploy choice.
    """
    mode = get_strip_internal_headers_mode()
    if mode == "disabled":
        # A copy without the Headroom credentials (NEVER_FORWARDED_HEADERS).
        return strip_internal_headers(headers, mode=mode)
    from headroom.proxy.tenant_key import (
        DEFAULT_TENANT_KEY_HEADER,
        TENANT_KEY_HEADER_ENV_VAR,
    )

    tenant_header = os.environ.get(TENANT_KEY_HEADER_ENV_VAR, DEFAULT_TENANT_KEY_HEADER)
    tenant_header_lower = tenant_header.lower()
    stripped = strip_internal_headers(headers, mode=mode)
    return {k: v for k, v in stripped.items() if k.lower() != tenant_header_lower}


def merge_extra_headers(
    headers: dict[str, str],
    extra: dict[str, str] | None,
    *,
    upstream_url: str | None,
    config: Any = None,
    provider: str | None = None,
) -> dict[str, str]:
    """Merge configured extra headers into ``headers``, overriding same-named keys.

    ``extra`` comes from ``ProxyConfig.anthropic_extra_headers``/``openai_extra_headers``
    (settings-panel/CLI-configured, for gateways that need one extra header alongside the
    client's own auth). Returns ``headers`` unchanged (no copy) when nothing is configured.

    ``upstream_url`` is where these headers are about to be sent, and it is
    **required** rather than optional on purpose. These values are secrets, and
    several handlers accept a per-request upstream from the ``x-headroom-base-url``
    request header; merging before the destination was known is what let a client
    redirect the operator's gateway key to a host of its choosing. Making the
    destination part of the signature means a new forwarder cannot merge a secret
    without saying where it goes, so this cannot silently regress.

    Pass ``None`` when the caller is going to its configured target with no
    per-request override. Anything else is checked against
    ``upstream_trust.is_trusted_upstream``; an undesignated host still gets its
    request proxied, just without these headers. ``provider`` (``"openai"`` or
    ``"anthropic"``) limits the designated origins to that provider's own, so
    one provider's extras never go to the other's API.
    """
    if not extra:
        return headers
    if upstream_url is not None:
        from headroom.proxy.upstream_trust import is_trusted_upstream, warn_untrusted_once

        if not is_trusted_upstream(upstream_url, config, provider):
            warn_untrusted_once(upstream_url)
            return headers
    # HTTP header names are case-insensitive: drop any existing key that
    # case-insensitively collides with a configured extra so the extra wins.
    # A plain {**headers, **extra} would emit both casings upstream.
    lowered = {k.lower() for k in extra}
    merged = {k: v for k, v in headers.items() if k.lower() not in lowered}
    merged.update(extra)
    return merged


@functools.cache
def _warn_openai_api_key_unset_once() -> None:
    logger.warning(
        "OpenAI request has no Authorization or api-key header and OPENAI_API_KEY is "
        "not set; the upstream will likely reject it with 401. Send a key from the "
        "client or set OPENAI_API_KEY in the proxy environment."
    )


def apply_openai_api_key_fallback(
    headers: dict[str, str],
    *,
    upstream_url: str | None,
    config: Any = None,
    request_id: str | None = None,
) -> dict[str, str]:
    """Add the process OpenAI key only for a configured HTTPS OpenAI upstream.

    The WebSocket OpenAI handshake has always used ``OPENAI_API_KEY`` as a
    fallback. Keep the HTTP behavior aligned, but only send the process key to
    the configured OpenAI target. A request-controlled custom base URL must not
    redirect that credential to another provider or a plaintext HTTP endpoint.
    """
    if any(key.lower() in {"authorization", "api-key"} for key in headers):
        return headers

    from headroom.proxy.upstream_trust import is_trusted_openai_upstream

    if not is_trusted_openai_upstream(upstream_url, config):
        return headers

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        _warn_openai_api_key_unset_once()
        return headers

    authenticated = dict(headers)
    authenticated["Authorization"] = f"Bearer {api_key}"
    logger.debug(
        "[%s] applied OPENAI_API_KEY fallback for trusted HTTP upstream",
        request_id or "",
    )
    return authenticated


def log_outbound_headers(
    *,
    forwarder: str,
    stripped_count: int,
    request_id: str | None,
) -> None:
    """Structured log line for every upstream forwarder header strip.

    Emitted once per outbound request (paired with ``log_outbound_request``).
    Per realignment build constraint #8 we log every cache-affecting
    decision; per #8/#11 we never log header values, only the count of
    stripped internal headers.
    """
    logger.info(
        "event=outbound_headers forwarder=%s stripped_count=%d request_id=%s",
        forwarder,
        stripped_count,
        request_id or "",
    )


# ---------------------------------------------------------------------------
# Beta-header merge + per-session stickiness (PR-A6 — fixes P5-50; preps P0-6).
# ---------------------------------------------------------------------------
#
# Anthropic's `anthropic-beta` and OpenAI's `OpenAI-Beta` request headers
# carry a comma-separated list of opt-in beta tokens. Two cache-killer
# patterns motivated PR-A6:
#
#   1. Mid-session mutation: when memory is enabled the proxy historically
#      did an ad-hoc concat of `context-management-2025-06-27` onto the
#      client value (anthropic.py:1244-1248) — every variant produced a
#      different byte sequence and the order was undefined when the same
#      client value already contained a Headroom-required token.
#
#   2. Token drop-out across turns: clients (Claude Code, Codex CLI) MAY
#      drop a beta token between turn N and turn N+1 even when the proxy
#      mutated turn N to add it. The cache hot zone is positional, so the
#      next turn's prefix bytes hash differently and the prefix-cache
#      read misses.
#
# PR-A6 introduces:
#   * `merge_anthropic_beta` / `merge_openai_beta`: deterministic, pure,
#     order-preserving merge. Client tokens first (in their original order),
#     then Headroom-required tokens (in the order passed). Dedupe is
#     case-insensitive but preserves original casing of first occurrence.
#     Per Anthropic guide §6.3 #6: sticky-on means we add but never reorder.
#
#   * `SessionBetaTracker`: bounded LRU cache keyed by `(provider,
#     session_id)` tracking every beta token observed for that session.
#     On every request we union the client value with previously-seen
#     tokens and update the seen set — so a beta seen in turn N is
#     present in turn N+1 even if the client drops it. LRU bound (default
#     1000 sessions) prevents unbounded growth. Reentrant lock so future
#     callers from inside another locked method don't self-deadlock.
#
# Operator opt-in `HEADROOM_BETA_HEADER_STICKY=disabled` short-circuits
# the tracker (returns the client value verbatim). That mode is loud and
# explicit per realignment build constraint #4 — NOT a silent fallback.

_BETA_HEADER_STICKY_ENV = BETA_HEADER_STICKY_ENV
_BETA_TRACKER_MAX_SESSIONS_ENV = BETA_TRACKER_MAX_SESSIONS_ENV


def get_beta_header_sticky_mode() -> BetaHeaderStickyMode:
    """Return the active beta-header stickiness mode.

    Read at request time so operators can flip behaviour without a
    restart. Unknown values raise loudly per the no-silent-fallback
    build constraint.
    """
    return resolve_beta_header_sticky_mode(os.environ.get(_BETA_HEADER_STICKY_ENV))


def get_beta_tracker_max_sessions() -> int:
    """Return the LRU bound for `SessionBetaTracker` (sessions cap)."""
    return resolve_beta_tracker_max_sessions(os.environ.get(_BETA_TRACKER_MAX_SESSIONS_ENV))


_split_beta_tokens = split_beta_tokens


class SessionBetaTracker:
    """Bounded LRU tracker of beta-header tokens observed per (provider, session).

    On every request:
      * Read the client's beta-header value.
      * Union with previously-seen tokens for this session (sticky-on).
      * Update the session's seen set.
      * Return the union (preserving first-seen order).

    Bounded by `max_sessions` (default 1000) via `OrderedDict` LRU
    eviction: hits move-to-end; overflow pops oldest. Reentrant lock so
    future callers from inside another locked method don't self-deadlock
    (mirrors `CompressionCache` pattern).

    The tracker is provider-aware: the same `session_id` for Anthropic
    and OpenAI keeps independent token sets (clients/upstreams differ on
    which tokens are valid).
    """

    def __init__(self, max_sessions: int | None = None) -> None:
        if max_sessions is None:
            max_sessions = get_beta_tracker_max_sessions()
        if max_sessions <= 0:
            raise ValueError("max_sessions must be > 0")
        self._max_sessions: int = max_sessions
        # OrderedDict per `compression_cache.py` LRU pattern. Entries
        # store the per-session ordered token list (preserving first-seen
        # order). RLock allows future callers from inside another locked
        # method to enter without self-deadlock.
        self._lock = threading.RLock()
        self._sessions: OrderedDict[tuple[str, str], list[str]] = OrderedDict()

    @property
    def active_sessions(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _key(self, provider: str, session_id: str) -> tuple[str, str]:
        return (provider, session_id)

    def record_and_get_sticky_betas(
        self,
        provider: str,
        session_id: str,
        client_value: str | None,
    ) -> str:
        """Union client tokens with session-seen tokens; update; return.

        ``provider`` is the upstream identifier (``anthropic`` /
        ``openai``). ``session_id`` is the proxy's per-conversation ID
        (e.g. `SessionTrackerStore.compute_session_id` output for the
        HTTP path; the WS handler's per-connection UUID for the WS
        path — note WS sessions are short-lived and won't accumulate
        cross-turn).

        When `HEADROOM_BETA_HEADER_STICKY=disabled` returns the client
        value verbatim (operator diagnostic opt-in; documented as a
        per-deploy choice, NOT a silent fallback).

        Returns the merged comma-separated value (possibly empty).
        """
        if not provider:
            raise ValueError("provider must be non-empty")
        if not session_id:
            raise ValueError("session_id must be non-empty")

        if get_beta_header_sticky_mode() == "disabled":
            # Diagnostic mode — return the client value verbatim, do not
            # touch tracker state. This is loud (operators read the env
            # var) and per-deploy.
            return (client_value or "").strip()

        client_tokens = _split_beta_tokens(client_value)
        key = self._key(provider, session_id)

        with self._lock:
            previous = self._sessions.get(key)
            if previous is None:
                merged_list: list[str] = []
                seen_lower: set[str] = set()
            else:
                # Move-to-end on hit (LRU touch).
                self._sessions.move_to_end(key)
                merged_list = list(previous)
                seen_lower = {t.lower() for t in merged_list}

            # Append client tokens preserving order; first-seen casing wins.
            for token in client_tokens:
                lower = token.lower()
                if lower in seen_lower:
                    continue
                seen_lower.add(lower)
                merged_list.append(token)

            self._sessions[key] = merged_list
            self._sessions.move_to_end(key)

            # Bound: evict oldest until at-or-below cap.
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

            return ",".join(merged_list)

    def reset(self) -> None:
        """Clear all session state (test helper)."""
        with self._lock:
            self._sessions.clear()


# Process-wide singleton. Lazily replaced by tests via `reset` /
# `_reset_session_beta_tracker_for_test`. One tracker for both providers
# — the (provider, session_id) key keeps namespaces independent.
_session_beta_tracker_lock = threading.Lock()
_session_beta_tracker: SessionBetaTracker | None = None


def get_session_beta_tracker() -> SessionBetaTracker:
    """Return the process-wide `SessionBetaTracker` singleton.

    Lazily constructed so the env-var bound (`HEADROOM_BETA_TRACKER_MAX_SESSIONS`)
    is honored at first use. Tests use `_reset_session_beta_tracker_for_test`.
    """
    global _session_beta_tracker
    with _session_beta_tracker_lock:
        if _session_beta_tracker is None:
            _session_beta_tracker = SessionBetaTracker()
        return _session_beta_tracker


def _reset_session_beta_tracker_for_test() -> None:
    """Clear the process-wide tracker (test-only)."""
    global _session_beta_tracker
    with _session_beta_tracker_lock:
        _session_beta_tracker = None


def log_beta_header_merge(
    *,
    provider: str,
    session_id: str | None,
    client_betas_count: int,
    sticky_betas_count: int,
    headroom_added: list[str],
    request_id: str | None,
) -> None:
    """Structured log for every cache-affecting beta-header merge.

    `headroom_added` is a list of public, documented beta tokens
    (e.g. ``context-management-2025-06-27``,
    ``responses_websockets=2026-02-06``) — safe to log. We intentionally
    do NOT log the raw client value because beta tokens, while public,
    can carry experiment IDs the user has not opted to share with
    Headroom logs. Emitting counts only makes the decision auditable.
    """
    logger.info(
        "event=beta_header_merge provider=%s session_id=%s "
        "client_betas=%d sticky_betas=%d headroom_added=%s request_id=%s",
        provider,
        session_id or "",
        client_betas_count,
        sticky_betas_count,
        ",".join(headroom_added) if headroom_added else "",
        request_id or "",
    )


# ---------------------------------------------------------------------------
# Memory-tool injection session-stickiness (PR-A7 — closes P0-6).
# ---------------------------------------------------------------------------
#
# Memory adds `memory_save` / `memory_search` tool definitions to
# `body["tools"]` when memory is enabled for a request. The cache-killer
# pattern motivated by guide §6.3 #2 ("tool list change → cache bust"):
#
#   * Mid-session toggle: memory is enabled in turn N (tool definitions
#     injected) and disabled in turn N+1 (tool list shrinks). The next
#     turn's prefix bytes hash differently, prefix-cache misses, and the
#     full prompt re-runs at provider cost.
#
#   * Tool definition drift: memory adds the SAME logical tool but the
#     bytes differ across turns (insertion order, dict key order, schema
#     drift between deploys, etc.). Even with the tool list intact the
#     prefix bytes change.
#
# PR-A7 introduces:
#
#   * `SessionToolTracker`: bounded LRU keyed by (provider, session_id)
#     storing the GOLDEN tool-definition bytes injected on the first
#     turn. Subsequent turns of that session always inject the same
#     bytes — even if memory is disabled mid-session (sticky-on per
#     guide §6.3 #2). Provider-aware so the same `session_id` under
#     two providers keeps independent state.
#
# The golden bytes are produced by `serialize_body_canonical` of the
# tool definition object so they are deterministic across deploys
# regardless of dict insertion ordering quirks.
#
# Operator opt-in `HEADROOM_TOOL_INJECTION_STICKY=disabled` short-
# circuits the tracker; per-turn decision flows through unchanged. That
# mode is loud and explicit per realignment build constraint #4 — NOT a
# silent fallback. It exists for diagnostic shadow tracing / emergency
# rollback only.


def get_tool_injection_sticky_mode() -> ToolInjectionStickyMode:
    """Return the active memory-tool stickiness mode.

    Read at request time so operators can flip behaviour without a
    restart. Unknown values raise loudly per the no-silent-fallback
    build constraint.
    """
    return _get_tool_injection_sticky_mode()


def get_ccr_tool_injection_mode() -> CcrToolInjectionMode:
    """Return when the CCR retrieval tool enters the tools array.

    Read at request time so operators can flip behaviour without a restart.
    Unknown values raise loudly per the no-silent-fallback build constraint.
    """
    return _get_ccr_tool_injection_mode()


def get_tool_tracker_max_sessions() -> int:
    """Return the LRU bound for `SessionToolTracker` (sessions cap)."""
    return _get_tool_tracker_max_sessions()


def serialize_tool_definition_canonical(tool_definition: dict[str, Any]) -> bytes:
    """Deterministic byte serialization of a single memory tool definition.

    Uses ``serialize_body_canonical`` semantics (compact separators, UTF-8,
    no ASCII escaping). Python 3.7+ dict insertion order is preserved by
    ``json.dumps`` so callers must construct the tool definition with a
    stable key order — which the static schemas in
    ``headroom/proxy/memory_handler.py`` already do.

    Returned bytes pin the golden tool definition for a session: every
    follow-up turn must inject byte-equal output to keep the prefix
    cache hot.
    """
    return _serialize_tool_definition_canonical(tool_definition)


class SessionToolTracker(_SessionToolTracker):
    """Env-aware compatibility wrapper for the pure session tool tracker."""

    def __init__(self, max_sessions: int | None = None) -> None:
        if max_sessions is None:
            max_sessions = get_tool_tracker_max_sessions()
        super().__init__(max_sessions=max_sessions)


# Process-wide singleton. Lazily replaced by tests via
# `_reset_session_tool_tracker_for_test`.
_session_tool_tracker_lock = threading.Lock()
_session_tool_tracker: SessionToolTracker | None = None


def get_session_tool_tracker() -> SessionToolTracker:
    """Return the process-wide `SessionToolTracker` singleton.

    Lazily constructed so the env-var bound
    (`HEADROOM_TOOL_TRACKER_MAX_SESSIONS`) is honored at first use.
    Tests use ``_reset_session_tool_tracker_for_test``.
    """
    global _session_tool_tracker
    with _session_tool_tracker_lock:
        if _session_tool_tracker is None:
            _session_tool_tracker = SessionToolTracker()
        return _session_tool_tracker


def _reset_session_tool_tracker_for_test() -> None:
    """Clear the process-wide tracker (test-only)."""
    global _session_tool_tracker
    with _session_tool_tracker_lock:
        _session_tool_tracker = None


def log_tool_injection_decision(
    *,
    provider: str,
    session_id: str | None,
    decision: ToolInjectionDecision,
    tool_definition_bytes_count: int,
    request_id: str | None,
) -> None:
    """Structured log for every cache-affecting tool-injection decision.

    Per realignment build constraint #8 we log every cache-affecting
    decision. ``tool_definition_bytes_count`` is the per-tool byte count
    summed across all memory tools injected this turn. We do NOT log the
    tool definition contents (might contain user-specific schemas) per
    constraint #11.
    """
    _log_tool_injection_decision(
        logger=logger,
        provider=provider,
        session_id=session_id,
        decision=decision,
        tool_definition_bytes_count=tool_definition_bytes_count,
        request_id=request_id,
    )


def _extract_tool_name(tool_definition: dict[str, Any]) -> str | None:
    """Extract a stable tool name from a memory tool definition.

    Handles three formats:
      * Anthropic custom: ``{"name": "memory_save", ...}``
      * Anthropic native: ``{"type": "memory_20250818", "name": "memory"}``
      * OpenAI function: ``{"type": "function", "function": {"name": "memory_save", ...}}``
    """
    return extract_tool_name(tool_definition)


def apply_session_sticky_memory_tools(
    *,
    provider: Literal["anthropic", "openai"],
    session_id: str | None,
    request_id: str | None,
    existing_tools: list[dict[str, Any]] | None,
    memory_tools_to_inject: list[dict[str, Any]],
    inject_this_turn: bool,
    client_declared_tools: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Apply sticky-on memory tool injection per `SessionToolTracker`.

    The single coordination point for all memory-tool injection sites
    (Anthropic custom tools, Anthropic native tool, OpenAI function tools).

    Logic (guide §6.3 #2):

      * If ``HEADROOM_TOOL_INJECTION_STICKY=disabled``: bypass tracker,
        inject only when ``inject_this_turn`` is True. Diagnostic mode.

      * If session previously injected and tracker has golden bytes:
        ALWAYS inject the golden bytes verbatim (sticky-on). Memory-this-
        turn flag is irrelevant — once injected, always injected.

      * If session has NOT previously injected:
          - ``inject_this_turn=True``: serialize ``memory_tools_to_inject``,
            record golden bytes, append to tools list.
          - ``inject_this_turn=False``: skip; no future replay obligation.

    Memory tools whose names already appear in ``existing_tools`` are
    NOT re-appended (the client owns the canonical definition then).

    ``session_id`` may be ``None`` (e.g. WS path with no per-turn
    session); in that case the tracker is bypassed and the caller's
    ``inject_this_turn`` flag drives the decision verbatim. We log the
    bypass once so operators can see it.

    ``client_declared_tools`` is False when the inbound request omitted
    tools or explicitly sent an empty list. In that case memory tools are
    never added, including sticky replay, because the client cannot service
    them.

    Returns ``(updated_tools, was_injected)``. The returned list is a
    fresh list (caller-safe). ``was_injected`` is True iff at least one
    memory tool was added to the list.
    """
    if provider not in ("anthropic", "openai"):
        raise ValueError(f"unsupported provider: {provider!r}")

    tools_out: list[dict[str, Any]] = list(existing_tools) if existing_tools else []
    if not client_declared_tools:
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="skip_no_client_tools",
            tool_definition_bytes_count=0,
            request_id=request_id,
        )
        return tools_out, False

    existing_names: set[str] = set()
    for t in tools_out:
        n = _extract_tool_name(t)
        if n:
            existing_names.add(n)

    # Diagnostic / rollback path.
    if get_tool_injection_sticky_mode() == "disabled":
        if not inject_this_turn:
            log_tool_injection_decision(
                provider=provider,
                session_id=session_id,
                decision="skip_disabled_via_env",
                tool_definition_bytes_count=0,
                request_id=request_id,
            )
            return tools_out, False
        # Disabled mode + inject_this_turn=True: append the definitions
        # verbatim without recording golden bytes (per-turn decision
        # passes through as the broken behavior — explicit operator
        # opt-in only). Skip names already in the list.
        added_bytes = 0
        for tool_def in memory_tools_to_inject:
            tn = _extract_tool_name(tool_def)
            if tn is None or tn in existing_names:
                continue
            tools_out.append(tool_def)
            existing_names.add(tn)
            added_bytes += len(serialize_memory_tool_definition_canonical(tool_def))
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="skip_disabled_via_env",
            tool_definition_bytes_count=added_bytes,
            request_id=request_id,
        )
        return tools_out, added_bytes > 0

    # Sticky path requires a session_id. None means we cannot track —
    # fall back to the caller's per-turn decision (loud, single log line)
    # so WS handlers / pre-session paths remain functional.
    if not session_id:
        if not inject_this_turn:
            log_tool_injection_decision(
                provider=provider,
                session_id=None,
                decision="skip",
                tool_definition_bytes_count=0,
                request_id=request_id,
            )
            return tools_out, False
        added_bytes = 0
        for tool_def in memory_tools_to_inject:
            tn = _extract_tool_name(tool_def)
            if tn is None or tn in existing_names:
                continue
            tools_out.append(tool_def)
            existing_names.add(tn)
            added_bytes += len(serialize_memory_tool_definition_canonical(tool_def))
        log_tool_injection_decision(
            provider=provider,
            session_id=None,
            decision="inject_first_time",
            tool_definition_bytes_count=added_bytes,
            request_id=request_id,
        )
        return tools_out, added_bytes > 0

    tracker = get_session_tool_tracker()
    previously_injected = tracker.should_inject(provider, session_id)

    if previously_injected:
        # Sticky replay: always inject the golden bytes. inject_this_turn
        # flag is intentionally ignored (memory may be disabled this turn
        # but the cache prefix demands the same tool list as before).
        golden = tracker.get_golden_definitions(provider, session_id) or []
        replay_bytes = 0
        for tool_name, golden_bytes in golden:
            if tool_name in existing_names:
                # Client also has a tool by this name — don't double up.
                # Their bytes win (the client's choice, not ours to gate).
                continue
            try:
                replay = replay_golden_memory_tool_definition(
                    tool_name=tool_name,
                    golden_tool_bytes=golden_bytes,
                )
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                logger.error(
                    "corrupt golden tool bytes for session %s tool %s: %s — skipping tool injection",
                    session_id,
                    tool_name,
                    exc,
                    exc_info=True,
                )
                continue
            tools_out.append(replay.tool_definition)
            existing_names.add(replay.tool_name)
            replay_bytes += len(replay.canonical_bytes)
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="inject_sticky_replay",
            tool_definition_bytes_count=replay_bytes,
            request_id=request_id,
        )
        return tools_out, replay_bytes > 0

    # Fresh session.
    if not inject_this_turn:
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="skip",
            tool_definition_bytes_count=0,
            request_id=request_id,
        )
        return tools_out, False

    # First-time inject: serialize, record, append.
    added_bytes = 0
    for tool_def in memory_tools_to_inject:
        tn = _extract_tool_name(tool_def)
        if tn is None or tn in existing_names:
            continue
        golden_bytes = serialize_memory_tool_definition_canonical(tool_def)
        tracker.record_injection(
            provider=provider,
            session_id=session_id,
            tool_name=tn,
            tool_definition_bytes=golden_bytes,
        )
        tools_out.append(tool_def)
        existing_names.add(tn)
        added_bytes += len(golden_bytes)
    log_tool_injection_decision(
        provider=provider,
        session_id=session_id,
        decision="inject_first_time",
        tool_definition_bytes_count=added_bytes,
        request_id=request_id,
    )
    return tools_out, added_bytes > 0


# ─── Session-sticky CCR tool injection (PR-B7) ─────────────────────────
#
# Per realignment plan PR-B7 (`REALIGNMENT/04-phase-B-live-zone.md`):
# once a session has performed any CCR compression, the
# `headroom_retrieve` tool stays registered in `body["tools"]` for every
# subsequent request in that session — never toggled off.
#
# The legacy `CCRToolInjector.has_compressed_content` flips on/off based
# on whether the *latest request* contained compression markers, which
# bust the prompt cache every time the flag flips. Sticky-on means the
# tool list bytes stay byte-stable across turns once injected.


class SessionCcrTracker(_SessionCcrTracker):
    """Env-aware compatibility wrapper for the pure CCR session tracker."""

    def __init__(self, max_sessions: int | None = None) -> None:
        if max_sessions is None:
            max_sessions = get_tool_tracker_max_sessions()
        super().__init__(max_sessions=max_sessions)


# Process-wide singleton.
_session_ccr_tracker_lock = threading.Lock()
_session_ccr_tracker: SessionCcrTracker | None = None


def get_session_ccr_tracker() -> SessionCcrTracker:
    """Return the process-wide :class:`SessionCcrTracker` singleton."""
    global _session_ccr_tracker
    with _session_ccr_tracker_lock:
        if _session_ccr_tracker is None:
            _session_ccr_tracker = SessionCcrTracker()
        return _session_ccr_tracker


def _reset_session_ccr_tracker_for_test() -> None:
    """Clear the process-wide CCR tracker (test-only)."""
    global _session_ccr_tracker
    with _session_ccr_tracker_lock:
        _session_ccr_tracker = None


def has_new_ccr_markers(
    *,
    current_detected_hashes: list[str],
    previous_forwarded_messages: list[dict[str, Any]] | None,
    provider: Literal["anthropic", "openai", "google"],
) -> bool:
    """Whether the about-to-forward content carries CCR markers NOT already forwarded.

    ``overlay_cached_prefix`` (#1850) replays the previously-forwarded (compressed)
    prefix byte-identical to keep the prompt cache warm — which reintroduces the
    ``hash=…`` markers that prefix already carried. Those markers are *historical*:
    the agent saw them last turn and the retrieve-tool state was already settled
    for them. Only markers that are genuinely NEW this turn justify overriding the
    tool-injection deferral (#1006); counting the replayed ones would re-inject the
    tool on every frozen turn and bust the *tools* cache segment (undoing the very
    cache-safety the overlay provides).

    Returns True iff ``current_detected_hashes`` contains a hash that is not present
    in ``previous_forwarded_messages``.
    """
    return _has_new_ccr_markers(
        current_detected_hashes=current_detected_hashes,
        previous_forwarded_messages=previous_forwarded_messages,
        provider=provider,
    )


def history_references_ccr_tool(messages: Any) -> bool:
    """True when the request history already contains a ``headroom_retrieve`` call.

    Anthropic emits it as an assistant ``tool_use`` content block; OpenAI as an
    assistant ``tool_calls[].function.name``; Responses as a ``function_call``
    input item. When such a reference is present in
    history but the tool is not re-declared in ``tools``, the provider rejects
    the whole request (``400 Tool reference 'headroom_retrieve' not found``,
    #2440). Used to force sticky re-injection on the sessionless path.
    """
    from headroom.ccr.tool_injection import CCR_TOOL_NAME

    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("type") == "function_call" and msg.get("name") == CCR_TOOL_NAME:
            return True
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and block.get("name") == CCR_TOOL_NAME
                ):
                    return True
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
                if name == CCR_TOOL_NAME:
                    return True
    return False


def apply_session_sticky_ccr_tool(
    *,
    provider: Literal["anthropic", "openai", "openai_responses", "google"],
    session_id: str | None,
    request_id: str | None,
    existing_tools: list[dict[str, Any]] | None,
    has_compressed_content_this_turn: bool,
    history_has_ccr_reference: bool = False,
    allow_eager: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Apply sticky-on CCR retrieval-tool injection per :class:`SessionCcrTracker`.

    Coordination point for both Anthropic and OpenAI handlers — replaces
    the legacy ``CCRToolInjector.inject_tool_definition`` "flip on, flip
    off" behaviour.

    Logic:

      * If ``session_id`` is None: tracker is bypassed and the per-turn
        ``has_compressed_content_this_turn`` flag drives the decision
        verbatim (matching legacy behaviour for WS / pre-session paths).
      * If the session has previously done CCR (``has_done_ccr``):
        ALWAYS inject the recorded golden bytes — even if this turn has
        no fresh compression. That is the load-bearing PR-B7 fix.
      * Otherwise, inject only when this turn produced compressed content.
        The first injection records the golden bytes for future turns.

    Tools registered under ``CCR_TOOL_NAME`` or a supported client/MCP alias
    are not re-appended; the client's executable name and definition win.

    Returns ``(updated_tools, was_injected)``. ``updated_tools`` is a
    fresh list (caller-safe).
    """
    from headroom.ccr.tool_calls import client_retrieval_tool_name

    if provider not in ("anthropic", "openai", "openai_responses", "google"):
        raise ValueError(f"unsupported provider: {provider!r}")

    if existing_tools and not isinstance(existing_tools, list):
        return existing_tools, False  # malformed: the provider's to reject

    tools_out: list[dict[str, Any]] = list(existing_tools) if existing_tools else []
    # Only default Headroom aliases claim ownership, not arbitrary MCP servers.
    if client_retrieval_tool_name(tools_out):
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="skip",
            tool_definition_bytes_count=0,
            request_id=request_id,
        )
        return tools_out, False

    # No session_id (e.g. WS path): the per-turn flag drives the decision, but
    # a headroom_retrieve tool_use already sitting in history must ALSO force
    # re-injection. Without a session the tracker can't remember a prior turn's
    # CCR, so a later turn with no fresh compression would drop the tool
    # definition and the provider rejects the request because history still
    # references it (#2440).
    if not session_id:
        # See the fresh-session branch below for what gates eager injection.
        eager = allow_eager and bool(tools_out) and get_ccr_tool_injection_mode() == "eager"
        if not (eager or has_compressed_content_this_turn or history_has_ccr_reference):
            log_tool_injection_decision(
                provider=provider,
                session_id=None,
                decision="skip",
                tool_definition_bytes_count=0,
                request_id=request_id,
            )
            return tools_out, False
        replay = create_fresh_ccr_tool_definition(provider)
        tools_out.append(replay.tool_definition)
        log_tool_injection_decision(
            provider=provider,
            session_id=None,
            decision="inject_first_time"
            if has_compressed_content_this_turn
            else ("inject_history_reference" if history_has_ccr_reference else "inject_eager"),
            tool_definition_bytes_count=len(replay.canonical_bytes),
            request_id=request_id,
        )
        return tools_out, True

    tracker = get_session_ccr_tracker()
    previously_done = tracker.has_done_ccr(provider, session_id)

    if previously_done:
        # Sticky replay path. Always inject — even if this turn had no
        # fresh CCR compression. Prefer the recorded golden bytes; fall
        # back to a freshly serialized definition if (somehow) the
        # tracker lost them. Loud per build constraint #4: we log the
        # path taken either way.
        golden = tracker.get_golden_tool_bytes(provider, session_id)
        if golden is not None:
            try:
                replay = replay_golden_ccr_tool_definition(golden)
                tools_out.append(replay.tool_definition)
                log_tool_injection_decision(
                    provider=provider,
                    session_id=session_id,
                    decision="inject_sticky_replay",
                    tool_definition_bytes_count=len(replay.canonical_bytes),
                    request_id=request_id,
                )
                return tools_out, True
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                logger.error(
                    "corrupt golden CCR tool bytes for session %s: %s — regenerating fresh definition",
                    session_id,
                    exc,
                    exc_info=True,
                )
                # Fall through to fresh creation below
        # Tracker says "done CCR" but has no golden bytes (or they were corrupt). Pin
        # them now so future turns are stable.
        replay = create_fresh_ccr_tool_definition(provider)
        tracker.record_ccr_done(provider, session_id, replay.canonical_bytes)
        tools_out.append(replay.tool_definition)
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="inject_sticky_replay",
            tool_definition_bytes_count=len(replay.canonical_bytes),
            request_id=request_id,
        )
        return tools_out, True

    # Fresh session. `tools` is the head of Anthropic's cache key, so the
    # moment this tool enters the array decides what it costs. Waiting for the
    # first compression means entering against a fully warm prefix and
    # invalidating all of it — measured on a customer session at 113,888 tokens
    # of cache write to save 2,205 tokens of content, a ~594-turn payback that
    # no session reaches. The definition is ~119 tokens; injecting it on the
    # first request instead folds that cost into the cache write the session
    # was always going to pay, and the array never changes again.
    #
    # The historical gate is still reachable via HEADROOM_CCR_TOOL_INJECTION=lazy
    # for operators who would rather keep the tool out of conversations that
    # never compress. A spurious call costs a round trip, not an error: an
    # unknown hash resolves to a structured {"status": "missing"} tool result
    # (see CCRResponseHandler._execute_retrieval), not an exception or a 400.
    #
    # Eager injection needs three things to be true, because it is the one path
    # that touches the tools array before anything has been compressed:
    #
    #   allow_eager -- the caller confirms it may rewrite this request's tools
    #     at all. Under `--no-optimize` or a bypass header nothing will ever be
    #     compressed, so the tool would be permanently unredeemable; the old
    #     gate got this for free because no compression meant no injection.
    #   a non-empty client tools array -- adding the first entry would turn a
    #     no-tools request into a tools request and let the model emit tool_use
    #     blocks the client never expected (#728). Such a client also has no
    #     tool results to compress, so there is no warm tools segment to
    #     protect. The cache problem is a harness problem, and harnesses always
    #     send tools.
    #   the eager mode -- operators can restore the historical gate.
    eager = allow_eager and bool(tools_out) and get_ccr_tool_injection_mode() == "eager"
    if not (eager or has_compressed_content_this_turn):
        log_tool_injection_decision(
            provider=provider,
            session_id=session_id,
            decision="skip",
            tool_definition_bytes_count=0,
            request_id=request_id,
        )
        return tools_out, False

    replay = create_fresh_ccr_tool_definition(provider)
    tracker.record_ccr_done(provider, session_id, replay.canonical_bytes)
    tools_out.append(replay.tool_definition)
    log_tool_injection_decision(
        provider=provider,
        session_id=session_id,
        decision="inject_first_time" if has_compressed_content_this_turn else "inject_eager",
        tool_definition_bytes_count=len(replay.canonical_bytes),
        request_id=request_id,
    )
    return tools_out, True


class RequestBodyTooLarge(ValueError):
    """A raw or decompressed request body exceeded its size ceiling.

    Subclasses ``ValueError`` so every existing ``except ValueError`` call site
    keeps answering 400 unchanged, while giving a caller that would rather
    answer 413 a type to branch on.
    """


class RequestBodyNotObject(ValueError):
    """The request body parsed as JSON but is not an object (e.g. a list)."""


def invalid_request_body_message(exc: Exception) -> str:
    """Client-facing text for a request body that failed to read or parse.

    Fixed strings only, chosen by exception type. The exception's own text can
    carry decoder internals and request metadata, and echoing it back is what
    CodeQL's ``py/stack-trace-exposure`` flags. The type is logged so a 400 can
    still be diagnosed from the proxy side.
    """
    logger.info("rejected request body (%s)", type(exc).__name__)
    if isinstance(exc, RequestBodyTooLarge):
        return "Invalid request body: too large"
    if isinstance(exc, RequestBodyNotObject):
        return "Invalid request body: must be a JSON object"
    if isinstance(exc, json.JSONDecodeError):
        return "Invalid request body: malformed JSON"
    if isinstance(exc.__cause__, UnicodeDecodeError):
        return "Invalid request body: not valid UTF-8 (possibly compressed?)"
    return "Invalid request body"


def _inflate_bounded(raw: bytes, *, wbits: int, label: str, multi_member: bool = False) -> bytes:
    """Incrementally inflate ``raw``, stopping the instant output passes the cap.

    ``zlib.decompress``/``gzip.decompress`` materialize the whole expansion
    before anything can inspect it, which is what makes a bomb fatal. Feeding
    the stream through ``decompressobj`` with a ``max_length`` keeps unproduced
    output in ``unconsumed_tail`` instead of memory, so the check below runs
    before the allocation rather than after it.
    """
    import zlib

    out = bytearray()
    pending = raw
    first_member = True
    while True:
        if multi_member and not first_member:
            # gzip is a *sequence* of members and CPython's reader skips NUL
            # padding between and after them — real clients emit it, and
            # `gzip.decompress(member + b"\x00" * 16)` returns the payload
            # rather than raising. Parsing that padding as a fresh member
            # would reject bodies the one-shot call accepted.
            pending = pending.lstrip(b"\x00")
        if multi_member and not pending:
            # Either an empty body (`gzip.decompress(b"")` == b"") or a clean
            # end after the last member. A body that is *only* padding never
            # reaches here: `first_member` is still True, so it falls through
            # to the header parse below and fails there, as CPython does.
            break
        decompressor = zlib.decompressobj(wbits)
        while True:
            chunk = decompressor.decompress(pending, _DECOMPRESS_CHUNK_SIZE)
            out += chunk
            if len(out) > MAX_DECOMPRESSED_BODY_SIZE:
                raise RequestBodyTooLarge(
                    f"Decompressed {label} request body exceeds "
                    f"{MAX_DECOMPRESSED_BODY_SIZE // (1024 * 1024)}MB"
                )
            pending = decompressor.unconsumed_tail
            if decompressor.eof or not pending:
                break
            if not chunk:
                # Input left over but nothing produced: the stream cannot
                # advance, and looping again would spin forever.
                raise ValueError(f"Failed to decompress {label} request body: stalled stream")
        out += decompressor.flush()
        if len(out) > MAX_DECOMPRESSED_BODY_SIZE:
            raise RequestBodyTooLarge(
                f"Decompressed {label} request body exceeds "
                f"{MAX_DECOMPRESSED_BODY_SIZE // (1024 * 1024)}MB"
            )
        if not decompressor.eof:
            raise ValueError(f"Failed to decompress {label} request body: truncated stream")
        # gzip streams may carry several members; `gzip.decompress` concatenates
        # them, so restart on the trailer to keep that behavior.
        pending = decompressor.unused_data
        first_member = False
        if not multi_member:
            break
    return bytes(out)


def _zstd_bounded(raw: bytes) -> bytes:
    """Read a zstd frame in chunks so a high-ratio frame cannot outrun the cap."""
    import zstandard

    out = bytearray()
    dctx = zstandard.ZstdDecompressor()
    with dctx.stream_reader(raw) as reader:
        while True:
            chunk = reader.read(_DECOMPRESS_CHUNK_SIZE)
            if not chunk:
                break
            out += chunk
            if len(out) > MAX_DECOMPRESSED_BODY_SIZE:
                raise RequestBodyTooLarge(
                    f"Decompressed zstd request body exceeds "
                    f"{MAX_DECOMPRESSED_BODY_SIZE // (1024 * 1024)}MB"
                )
    return bytes(out)


def _brotli_bounded(raw: bytes) -> bytes:
    """Feed brotli input in slices, pulling at most one chunk of output per step."""
    import brotli

    decompressor_cls = getattr(brotli, "Decompressor", None)
    if decompressor_cls is None:
        # Fail closed rather than fall back to the unbounded one-shot call: an
        # old library is not a reason to reopen the hole.
        raise ValueError(
            "Installed 'brotli' is too old for incremental decompression "
            "(needs brotli.Decompressor); upgrade it to accept br request bodies."
        )

    decompressor = decompressor_cls()
    can_accept_more = getattr(decompressor, "can_accept_more_data", None)
    if can_accept_more is None:
        # Before brotli 1.2.0, process() has no output limit: one small input
        # slice can expand without bound before the size check runs.
        raise ValueError(
            "Installed 'brotli' cannot bound decompressed output "
            "(needs brotli>=1.2.0); upgrade it to accept br request bodies."
        )
    out = bytearray()

    def pull(data: bytes) -> bytes:
        chunk: bytes = decompressor.process(data, output_buffer_limit=_DECOMPRESS_CHUNK_SIZE)
        out.extend(chunk)
        if len(out) > MAX_DECOMPRESSED_BODY_SIZE:
            raise RequestBodyTooLarge(
                f"Decompressed brotli request body exceeds "
                f"{MAX_DECOMPRESSED_BODY_SIZE // (1024 * 1024)}MB"
            )
        return chunk

    for start in range(0, len(raw), _DECOMPRESS_CHUNK_SIZE):
        pull(raw[start : start + _DECOMPRESS_CHUNK_SIZE])
        # While the decompressor holds unprocessed input it accepts only empty
        # input; drain its output before feeding the next slice.
        while not can_accept_more() and pull(b""):
            pass
    # All input is in, but output beyond the per-call limit is still pending.
    while not decompressor.is_finished() and pull(b""):
        pass
    if not decompressor.is_finished():
        raise ValueError("Failed to decompress brotli request body: truncated stream")
    return bytes(out)


def _decompress_bounded(raw: bytes, encoding: str) -> bytes:
    """Decode a ``Content-Encoding:``-compressed body off the event loop.

    One dispatch point for the four bounded decompressors below, run inside
    a worker thread by :func:`_read_request_body_bytes`. Message behavior is
    identical to the previous inline branches: ``ValueError`` (including the
    ``RequestBodyTooLarge`` subclass and the "Failed to decompress ..."
    diagnostics, which also cover a missing optional codec — a zstd/br
    ``ImportError`` is reworded, never let through raw) propagates
    verbatim; any other error type is reworded into a decompression
    ``ValueError`` with the codec named.
    """
    if encoding in ("zstd", "zstandard"):
        try:
            return _zstd_bounded(raw)
        except ValueError:
            # Covers RequestBodyTooLarge and the explicit stream diagnostics.
            raise
        except ImportError:
            raise ValueError(
                "Request body is zstd-compressed but the 'zstandard' package is not installed. "
                "Install it with: pip install zstandard"
            ) from None
        except Exception as exc:
            raise ValueError(f"Failed to decompress zstd request body: {exc}") from exc
    if encoding == "gzip":
        import zlib

        try:
            return _inflate_bounded(raw, wbits=16 + zlib.MAX_WBITS, label="gzip", multi_member=True)
        except ValueError:
            # Covers RequestBodyTooLarge and the explicit stream diagnostics,
            # both already carrying the message we want.
            raise
        except Exception as exc:
            raise ValueError(f"Failed to decompress gzip request body: {exc}") from exc
    if encoding == "deflate":
        import zlib

        try:
            return _inflate_bounded(raw, wbits=zlib.MAX_WBITS, label="deflate")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to decompress deflate request body: {exc}") from exc
    if encoding == "br":
        try:
            return _brotli_bounded(raw)
        except ValueError:
            raise
        except ImportError:
            raise ValueError(
                "Request body is brotli-compressed but the 'brotli' package is not installed."
            ) from None
        except Exception as exc:
            raise ValueError(f"Failed to decompress brotli request body: {exc}") from exc
    raise ValueError(f"Unsupported Content-Encoding: {encoding}")


async def _read_request_body_bytes(request: Request) -> bytes:
    """Read and (if needed) decompress the request body, returning raw UTF-8 bytes.

    Mirrors ``_read_request_json`` but returns the bytes pre-parse so
    forwarders can implement byte-faithful passthrough (PR-A3, fixes P0-2).
    Raises the :class:`RequestBodyTooLarge` ``ValueError`` subclass if the
    wire-size body itself exceeds :data:`MAX_REQUEST_BODY_SIZE` (checked while
    streaming, before the full body is buffered) or if the *decompressed*
    body would exceed :data:`MAX_DECOMPRESSED_BODY_SIZE`. Raises plain
    ``ValueError`` on any other decompression failure.
    """
    encoding = (request.headers.get("content-encoding") or "").lower().strip()

    # Content-Length is an optimization only, not the enforcement boundary: it
    # can be absent, understated, or belong to a chunked transfer (the
    # original gap this fixes, #3326). The streaming loop below is what
    # actually bounds every case, chunked or not (#3479).
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            declared = None
        if declared is not None and declared > MAX_REQUEST_BODY_SIZE:
            raise RequestBodyTooLarge(
                f"Request body exceeds {MAX_REQUEST_BODY_SIZE // (1024 * 1024)}MB "
                f"(Content-Length: {declared})"
            )

    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > MAX_REQUEST_BODY_SIZE:
            raise RequestBodyTooLarge(
                f"Request body exceeds {MAX_REQUEST_BODY_SIZE // (1024 * 1024)}MB"
            )
    raw: bytes = bytes(chunks)
    # Cache like Starlette's own body() would, so any other .body() caller on
    # this request (e.g. a handler's except-branch falling open to a verbatim
    # forward after a decode failure) sees the bytes already read rather than
    # a consumed stream.
    request._body = raw

    # Every branch below decompresses incrementally against
    # MAX_DECOMPRESSED_BODY_SIZE. RequestBodyTooLarge is re-raised ahead of the
    # generic handlers so the size refusal is not reworded into a vague
    # "failed to decompress" (#3284).
    #
    # The decode itself is offloaded to a worker thread: it is the CPU-heavy
    # part of this function (a gzip/zstd/br body can be megabytes of
    # decompressed JSON) and running it inline on the event loop stalls every
    # other in-flight request for its duration (#1701 pattern, see
    # _run_compression_in_executor). The bounded decompressors keep every
    # intermediate allocation capped, so the thread cannot OOM the process;
    # exceptions propagate verbatim across asyncio.to_thread.
    if encoding in (
        "zstd",
        "zstandard",
        "gzip",
        "deflate",
        "br",
    ):
        try:
            raw = await asyncio.to_thread(
                _decompress_bounded,
                raw,
                encoding,
            )
        except ValueError:
            # RequestBodyTooLarge is a ValueError subclass; the bounded
            # decompressors raise ValueError with their own message on a
            # truncated/stalled stream. Re-raise unchanged — the wrapping
            # below would reword a size refusal into a vague failure.
            raise
        except ImportError:
            # _decompress_bounded rewords every codec ImportError into a
            # ValueError, so this clause is defensive (the to_thread hop
            # cannot turn one into the other) — kept so a codec-import
            # failure can never surface as a raw 500.
            raise ValueError(
                "Failed to decompress request body: optional codec unavailable"
            ) from None
    elif encoding and encoding != "identity":
        raise ValueError(f"Unsupported Content-Encoding: {encoding}")

    return cast(bytes, raw)


# ---------------------------------------------------------------------------
# Output-only content blocks
# ---------------------------------------------------------------------------
# The Anthropic *response* schema can emit signaling blocks that the *request*
# schema (messages[].content[]) does not accept. The primary case is the
# server-side refusal fallback notification introduced with the
# ``server-side-fallback-2026-06-01`` beta::
#
#     {"type": "fallback",
#      "from": {"model": "claude-fable-5"},
#      "to":   {"model": "claude-opus-4-8"}}
#
# The API returns it inside an assistant turn to signal that a refused request
# was transparently re-served by the fallback model. When a client replays that
# assistant turn on the next call, the request validator rejects it::
#
#     400 invalid_request_error: messages.N.content.0: Input tag 'fallback'
#     found using 'type' does not match any of the expected tags
#
# These blocks are output-only and carry no state the model needs on input, so
# they are safe to drop before forwarding.
OUTPUT_ONLY_REQUEST_BLOCK_TYPES: frozenset[str] = frozenset({"fallback"})


def strip_output_only_request_blocks(messages: Any) -> bool:
    """Remove output-only content blocks from request ``messages`` in place.

    Returns ``True`` if any block was removed. If stripping empties a message's
    ``content`` list it is backfilled with a single benign text block, because
    the API also rejects an empty ``content`` array. Idempotent.
    """
    if not isinstance(messages, list):
        return False
    changed = False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        kept = [
            block
            for block in content
            if not (
                isinstance(block, dict) and block.get("type") in OUTPUT_ONLY_REQUEST_BLOCK_TYPES
            )
        ]
        if len(kept) != len(content):
            changed = True
            if not kept:
                kept = [{"type": "text", "text": "(model fallback)"}]
            msg["content"] = kept
    return changed


async def _read_request_json(request: Request) -> dict[str, Any]:
    """Read and parse JSON from a request, handling compressed bodies.

    Clients like OpenAI Codex may send zstd, gzip, or deflate-compressed
    request bodies.  Starlette's ``request.json()`` does not decompress
    automatically, causing a UnicodeDecodeError on compressed bytes.

    This helper inspects ``Content-Encoding``, decompresses if needed,
    then JSON-decodes the result.  It raises ``ValueError`` on any
    decompression or parse failure so callers can return a clean 400.
    """
    raw = await _read_request_body_bytes(request)
    body = _parse_request_json(raw)
    await apply_context_mode(raw, body)
    return body


def _parse_request_json(raw: bytes) -> dict[str, Any]:
    """Parse and clean a decoded request body; see :func:`_read_request_json`."""
    # Decode and parse JSON
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Request body is not valid UTF-8 (possibly compressed?): {exc}") from exc

    result = json.loads(text)
    if not isinstance(result, dict):
        raise RequestBodyNotObject(
            "Request body must be a JSON object, not " + type(result).__name__
        )

    # Drop output-only blocks the request schema rejects (see
    # ``strip_output_only_request_blocks``). Callers of this bytes-less reader
    # (e.g. the Gemini path) re-serialize ``result`` themselves.
    if strip_output_only_request_blocks(result.get("messages")):
        logger.warning(
            "removed output-only content block(s) (%s) from request messages "
            "(not valid on the request path)",
            ",".join(sorted(OUTPUT_ONLY_REQUEST_BLOCK_TYPES)),
        )

    # Canonicalize streaming-only ``index`` keys here too, so every parsed
    # request (both body readers) is schema-valid before any handler
    # snapshots or forwards it. Idempotent and a no-op for well-formed
    # requests.
    from headroom.utils import strip_streaming_only_content_fields_in_place

    strip_streaming_only_content_fields_in_place(result.get("messages"))

    return result


async def apply_context_mode(raw: bytes, body: dict[str, Any]) -> bool:
    """In CCR context mode, note the request and replace dead references.

    True when ``body`` was changed.
    """
    from headroom.ccr import context_mode

    if context_mode.current() is None:
        return False
    context_mode.note_request(raw, body)
    if b"ccr:" not in raw and b"hash=" not in raw:
        return False
    from headroom.ccr.dead_ids import drop_dead_references

    changed = await asyncio.to_thread(
        drop_dead_references, body, lambda key: context_mode.SAVED.get(key) is not None
    )
    if changed:
        logger.info("CCR: replaced unanswerable references in %d message(s)", changed)
    return bool(changed)


async def read_request_json_with_bytes(request: Request) -> tuple[dict[str, Any], bytes]:
    """Read JSON body AND return the original (decompressed) bytes.

    Returned bytes are post-content-decoding (zstd/gzip/deflate/br are
    decompressed) so they represent the body as the upstream API will
    receive it. Forwarders pair this with a ``BodyMutationTracker`` to
    decide between passthrough and canonical re-serialization.
    """
    raw = await _read_request_body_bytes(request)

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Request body is not valid UTF-8 (possibly compressed?): {exc}") from exc

    result = json.loads(text)
    if not isinstance(result, dict):
        raise RequestBodyNotObject(
            "Request body must be a JSON object, not " + type(result).__name__
        )

    # Large histories are routed from their envelope only. Leave their content
    # untouched for the soft-limit passthrough, before any normalization/copies.
    if len(raw) > request_limit_policy.COMPRESSION_BODY_MAX_BYTES:
        return result, raw

    # Drop output-only blocks (see ``strip_output_only_request_blocks``) before
    # any downstream deepcopy / compression / 400-retry path. This is the shared
    # reader for the Anthropic, OpenAI, and Bedrock handlers, so one guard here
    # covers every client that routes through the proxy. When a block is removed
    # we re-encode ``raw`` so a byte-faithful passthrough forwarder cannot leak
    # the pre-strip body; unchanged requests keep their exact original bytes.
    if strip_output_only_request_blocks(result.get("messages")):
        raw = json.dumps(result, ensure_ascii=False).encode("utf-8")
        logger.warning(
            "removed output-only content block(s) (%s) from request messages "
            "before forwarding (not valid on the request path)",
            ",".join(sorted(OUTPUT_ONLY_REQUEST_BLOCK_TYPES)),
        )

    # Canonicalize streaming-only ``index`` keys on every parsed request, in
    # place, before any handler deep-copies ``messages``: the snapshot the
    # handler takes (the ``original_client_messages`` deepcopy) must be
    # schema-valid for session-id hashing and prefix replay, and re-running
    # the strip later in a single handler only would leave the snapshot (and
    # the replayed prefix) carrying keys the upstream rejects with a 400.
    # Idempotent and a no-op for well-formed requests, so existing behavior
    # is unchanged.
    from headroom.utils import strip_streaming_only_content_fields_in_place

    strip_streaming_only_content_fields_in_place(result.get("messages"))

    if await apply_context_mode(raw, result):
        raw = json.dumps(result, ensure_ascii=False).encode("utf-8", "surrogatepass")
    return result, raw


def _strip_per_call_annotations(obj: Any) -> Any:
    """Remove annotations that clients mutate between calls in one agent loop.

    ``cache_control`` is the main offender: clients (notably Claude Code)
    move the cache breakpoint to the newest message on each call, which
    means the exact same user-text message carries ``cache_control`` on
    call 1 and not on call 2. Hashing the raw message dicts therefore
    produces a different turn_id for every iteration of a single agent
    loop, collapsing ``turn_id`` to effectively ``request_id`` and
    breaking prompt-level aggregation downstream.
    """
    if isinstance(obj, dict):
        return {k: _strip_per_call_annotations(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_per_call_annotations(item) for item in obj]
    return obj


def compute_turn_id(
    model: str,
    system: Any,
    messages: list[dict[str, Any]] | None,
) -> str | None:
    """Group all agent-loop API calls triggered by a single user prompt.

    A turn spans the user's text prompt plus every assistant tool-use and
    user tool-result message the agent appends while executing that prompt.
    Hashing the prefix up to and including the last user *text* message yields
    an id that is stable across the turn but rolls over when the user sends a
    new prompt.

    Returns None when no user-text message is present (nothing to identify).
    """
    if not messages:
        return None

    last_text_user_idx: int | None = None
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            last_text_user_idx = i
            break
        if isinstance(content, list):
            has_text = any(
                isinstance(block, dict) and block.get("type") == "text" for block in content
            )
            has_tool_result = any(
                isinstance(block, dict) and block.get("type") == "tool_result" for block in content
            )
            # An agent-loop continuation carries tool_result blocks; only a
            # fresh user turn is text-only.
            if has_text and not has_tool_result:
                last_text_user_idx = i
                break

    if last_text_user_idx is None:
        return None

    prefix = _strip_per_call_annotations(messages[: last_text_user_idx + 1])
    try:
        prefix_json = json.dumps(prefix, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None

    h = hashlib.sha256()
    h.update(model.encode("utf-8", errors="replace"))
    h.update(b"\0")
    if isinstance(system, str):
        h.update(system.encode("utf-8", errors="replace"))
    elif system is not None:
        try:
            normalized_system = _strip_per_call_annotations(system)
            h.update(json.dumps(normalized_system, sort_keys=True, default=str).encode("utf-8"))
        except (TypeError, ValueError):
            pass
    h.update(b"\0")
    h.update(prefix_json.encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Issue #746: Claude Code on-demand tool loading (deferral) detection
#
# When Claude Code points at a custom ``ANTHROPIC_BASE_URL`` (the proxy) with
# ``ENABLE_TOOL_SEARCH`` unset, it stops deferring MCP/system tool schemas
# behind the server-side Tool Search Tool and materializes them all into its
# local context window — tens of K tokens. That decision is made client-side
# before the request reaches us, so the proxy cannot reverse it; the only
# remedy is the ``ENABLE_TOOL_SEARCH`` env var (set automatically by
# ``headroom wrap claude``). For users who run ``claude`` manually we cannot
# touch their environment, so the proxy emits a single actionable hint.
# ---------------------------------------------------------------------------

_TOOL_SEARCH_TOOL_TYPE_PREFIX = "tool_search_tool_"
# Every wire spelling of "this client is already deferring its tool schemas".
# Deferral is no longer an Anthropic-only feature: Codex and the Responses API
# use a bare ``tool_search`` type that carries no ``name`` at all, GitHub
# Copilot CLI ships ``tool_search_tool``, VS Code Copilot and Kiro use
# ``tool_search``, and Codebuff uses ``composio_search_tools``. Matching only
# Anthropic's versioned ``tool_search_tool_*`` prefix misses all of them --
# including the exact string ``tool_search_tool``, which does not start with
# ``tool_search_tool_``.
_RESPONSES_TOOL_SEARCH_TYPE = "tool_search"
_TOOL_SEARCH_META_TOOL_NAMES = frozenset(
    {
        _RESPONSES_TOOL_SEARCH_TYPE,
        "tool_search_tool",
        "tool_search_tool_regex",
        "composio_search_tools",
    }
)
# Responses lets a client group tools under one entry that carries the real
# tools in a nested ``tools`` array; Codex ships its MCP servers that way.
_NAMESPACE_TOOL_TYPE = "namespace"
# Substrings of the ``anthropic-beta`` tokens that gate tool search:
# ``advanced-tool-use-2025-11-20`` (firstParty/foundry) and
# ``tool-search-tool-2025-10-19`` (vertex/bedrock/mantle/gateway).
_TOOL_SEARCH_BETA_MARKERS = ("advanced-tool-use", "tool-search-tool")

_tool_search_hint_lock = threading.Lock()
#: Re-arm interval for the tool-search-disabled warning. It used to fire exactly
#: once per process, which on a proxy that stays up for weeks means one line in
#: the log at startup and silence thereafter — the condition it reports persists
#: for the whole life of the deployment and costs tokens on every single request,
#: so a single line is not proportionate to it. Hourly is frequent enough that an
#: operator tailing logs will see it, rare enough that it is not noise.
_TOOL_SEARCH_HINT_INTERVAL_S = 3600.0
_tool_search_hint_last: float | None = None
# Module-level indirection over the clock so tests can drive it without
# monkeypatching stdlib ``time.monotonic``, which would freeze it for every
# other thread in the process. Same pattern as savings_tracker.
_monotonic = time.monotonic


def claude_code_tool_search_inactive(
    *,
    client: str | None,
    tools: Any,
    anthropic_beta: str | None,
) -> bool:
    """Return ``True`` when a Claude Code request is *not* deferring tools.

    Detected from request shape alone — no token thresholds, so it scales to
    any tool surface:

    * the request is from Claude Code (``client == "claude-code"``),
    * it carries one or more tool definitions, yet
    * it includes neither a ``tool_search_tool_*`` tool nor a tool-search
      ``anthropic-beta`` token.

    In that combination Claude Code has eagerly materialized every tool schema
    into its local context window (issue #746).
    """
    if client != "claude-code":
        return False
    if not isinstance(tools, list) or not tools:
        return False
    if request_already_defers_tools(tools):
        return False
    beta = (anthropic_beta or "").lower()
    return not any(marker in beta for marker in _TOOL_SEARCH_BETA_MARKERS)


def format_tool_search_disabled_hint(tools: list[Any]) -> str:
    """Build the one-time, actionable hint for issue #746.

    Reports factual, directional numbers (tool count and serialized schema
    size) rather than a derived token estimate, which avoids implying a
    precision the proxy cannot measure for the client's tokenizer.
    """
    try:
        schema_kb = len(json.dumps(tools, separators=(",", ":"), default=str)) / 1024
    except (TypeError, ValueError):
        schema_kb = 0.0
    return (
        f"Claude Code is sending all {len(tools)} tool definitions eagerly "
        f"(~{schema_kb:.0f} KB of tool schema in local context) because "
        "ENABLE_TOOL_SEARCH is unset with a custom ANTHROPIC_BASE_URL. Set "
        "ENABLE_TOOL_SEARCH=true (or auto) to keep on-demand tool loading active, "
        "or launch via `headroom wrap claude` (which sets it automatically). "
        "See https://github.com/headroomlabs-ai/headroom/issues/746"
    )


def tool_search_hint_pending() -> bool:
    """Cheap, lock-free check of whether the detection scan may run now.

    Lets the request hot path skip the O(number-of-tools) scan while the hint
    is throttled. A benign race here only costs one extra scan, never a
    duplicate warning — the rate limit itself lives in
    :func:`take_tool_search_scan_slot`.
    """
    last = _tool_search_hint_last
    return last is None or (_monotonic() - last) >= _TOOL_SEARCH_HINT_INTERVAL_S


def take_tool_search_scan_slot() -> bool:
    """Claim the right to run the detection scan, at most once per interval.

    The window governs SCANS, not emissions, and that distinction is
    load-bearing. Stamping only when the hint actually fires means that once the
    operator FIXES the condition the stamp stops advancing, ``pending`` stays
    true forever, and every subsequent request pays the full scan over the
    client's tool array for the life of the process — the opposite of the gate's
    purpose, and worst on exactly the large tool surfaces this targets.

    Claiming the slot before the scan also collapses the old two-call protocol
    into one, so there is no window in which two threads both scan and both
    emit.
    """
    global _tool_search_hint_last
    if not tool_search_hint_pending():
        return False
    with _tool_search_hint_lock:
        if not tool_search_hint_pending():
            return False
        _tool_search_hint_last = _monotonic()
        return True


def reset_tool_search_hint_state() -> None:
    """Reset the hint rate limit. Test helper only."""
    global _tool_search_hint_last
    with _tool_search_hint_lock:
        _tool_search_hint_last = None


# ---------------------------------------------------------------------------
# Server-side Tool Search injection (opencode / non-Claude-Code clients).
#
# Clients that eagerly materialize every tool schema (opencode ships ~135 tool
# defs ≈ 28k tokens on EVERY request) never opt into Anthropic's Tool Search
# Tool themselves. Unlike the Claude Code case above — where the schemas are
# already in the client's own context and the proxy can't reverse it — a plain
# API client's tools live only in the request body, so the proxy CAN defer them:
# mark the non-core tools ``defer_loading: true`` and inject a tool_search tool.
# Anthropic then excludes deferred tools from the context window (they stop
# counting as input tokens until the model searches for one), while every tool
# stays callable. Deterministic output → the tools prefix still prompt-caches.
# ---------------------------------------------------------------------------

# Resident no matter what the operator's override says. The client's own
# tool-search tool is the one thing that must never be deferred: it is what
# loads the tools it resolves, and Claude Code uses it to reach tools held in a
# local registry (TaskCreate, WebFetch, ...) that nothing else can reach. An
# override says which ORDINARY tools stay inline, so letting it drop this would
# silently orphan a whole category rather than defer it.
_CLIENT_SIDE_SEARCH_FLOOR = frozenset({"toolsearch"})

# Core coding tools kept non-deferred so routine edit/read/run loops never pay a
# search round-trip. Everything else (Slack/Linear/Sentry/Notion/Snowflake/…) is
# deferred and loaded on demand. Anthropic recommends keeping the 3–5 (here a few
# more) most frequent tools resident.
_TOOL_SEARCH_CORE_TOOLS = frozenset(
    {
        "bash",
        "bash_background",
        "bash_background_output",
        "bash_background_wait",
        "bash_background_kill",
        "read",
        "write",
        "edit",
        "multiedit",
        "apply_patch",
        "glob",
        "grep",
        "task",
        # The subagent tool: ``task`` in some clients, ``Agent`` in others.
        "agent",
        "todowrite",
        "todoread",
        "webfetch",
        "question",
        "skill",
        # A client's own tool-search/schema-fetch tool (Claude Code's ``ToolSearch``).
        # It resolves tools the client keeps in its local registry and never puts in
        # the request body (TaskCreate, WebFetch, …), so deferring it hides the only
        # tool that can load them and they become permanently unreachable.
        "toolsearch",
    }
)


#: Canonical name for the resident-tool override, and the legacy name the
#: tool-search plugin shipped for the same idea. Two variables for one knob is a
#: trap: an operator sets the one they know, the other path silently keeps its
#: own list, and the two providers disagree about which tools are visible. Both
#: are read here so either spelling works everywhere; the canonical one wins.
CORE_TOOLS_ENV = "HEADROOM_TOOL_SEARCH_CORE_TOOLS"
CORE_TOOLS_ENV_LEGACY = "HEADROOM_TOOL_SEARCH_CORE"

_core_tools_legacy_lock = threading.Lock()
_core_tools_legacy_warned = False


def _core_tools_override() -> str | None:
    """Return the resident-tool override from either env var, canonical first."""
    global _core_tools_legacy_warned
    raw = os.environ.get(CORE_TOOLS_ENV)
    if raw is not None:
        return raw
    legacy = os.environ.get(CORE_TOOLS_ENV_LEGACY)
    should_warn = False
    if legacy is not None:
        # Check-and-set under the lock: unguarded, two threads racing on their
        # first request could both warn.
        with _core_tools_legacy_lock:
            if not _core_tools_legacy_warned:
                _core_tools_legacy_warned = True
                should_warn = True
    if should_warn:
        logger.warning(
            "event=tool_search_core_env_legacy old=%s new=%s "
            "hint=honoring the legacy variable; rename it, both paths read the new one",
            CORE_TOOLS_ENV_LEGACY,
            CORE_TOOLS_ENV,
        )
    return legacy


def resolved_core_tools(extra: frozenset[str] = frozenset()) -> frozenset[str]:
    """Tools that stay resident, with a deployment override.

    ``extra`` carries a provider's own additions to the default resident set
    (the OpenAI Responses path keeps ``terminal`` resident alongside the shared
    coding loop). It is folded into the DEFAULT only. An explicit
    ``HEADROOM_TOOL_SEARCH_CORE_TOOLS`` replaces the whole set, additions
    included -- otherwise the knob would silently fail to defer a tool the
    operator had just asked to defer, and the two provider paths would honour
    the same variable differently.

    The default keeps the coding loop resident so routine edit/read/run never
    pays a search round-trip. That default is now out of step with Claude Code,
    which since v2.1.69 defers its built-ins too and thereby cuts built-in
    schema context from roughly 14-16K tokens to under 1K. Behind a proxy the
    client stops deferring, so Headroom carries those schemas in every request
    while the direct-to-Anthropic baseline does not.

    Deferring them here is NOT obviously right: our deferral is server-side, so
    each first use of a deferred tool costs a search round trip, and the
    accuracy and latency of that trade is unmeasured. The default therefore does
    not change. ``HEADROOM_TOOL_SEARCH_CORE_TOOLS`` (comma-separated, or empty
    to defer everything non-core) makes it an experiment a deployment can run
    against real traffic instead of a guess shipped as a default.
    """

    raw = _core_tools_override()
    if raw is None:
        if not extra:
            return _TOOL_SEARCH_CORE_TOOLS
        return _TOOL_SEARCH_CORE_TOOLS | {_tool_search_resident_key(name) for name in extra}
    # ``part.strip()`` before keying, not just for the emptiness test: the key
    # function lowercases and strips leading underscores but NOT spaces, so the
    # natural spelling "bash, read, terminal" used to resolve to {" read",
    # " terminal", "bash"} and defer the two tools the operator asked to pin.
    named = {_tool_search_resident_key(part.strip()) for part in raw.split(",") if part.strip()}
    # The client's own tool-search tool survives every override. Deferring it
    # hides the only thing that can load the tools it resolves -- including
    # tools the client keeps in a local registry, which nothing else can reach
    # -- so an override that omits it would silently orphan them.
    return frozenset(named | _CLIENT_SIDE_SEARCH_FLOOR)


_TOOL_SEARCH_DEFAULT_TYPE = "tool_search_tool_regex_20251119"
_TOOL_SEARCH_DEFAULT_NAME = "tool_search_tool_regex"
# Below this many tools the ~search round-trip isn't worth it (Anthropic's own
# guidance: standard calling is better under ~10 tools).
_TOOL_SEARCH_MIN_TOOLS = 12


# Model-id shapes that name a Bedrock or Vertex deployment. The chat path
# excludes those upstreams by base URL / backend (it knows where it forwards);
# on the gateway contract the gateway routes, so the model id is the only
# signal. Shared with the tool-search extension, which applies deferral on the
# gateway path.
_NON_FIRST_PARTY_MODEL_PREFIXES: tuple[str, ...] = (
    "bedrock/",
    "vertex_ai/",
    "vertex/",
    "anthropic.",  # bare Bedrock ids: anthropic.claude-3-5-sonnet-20241022-v2:0
    "us.anthropic.",
    "eu.anthropic.",
    "apac.anthropic.",
    "global.anthropic.",
)
_BEDROCK_VERSION_SUFFIX = re.compile(r"-v\d+(:\d+)?$")


def anthropic_model_is_first_party(model_name: str) -> bool:
    """Whether ``model_name`` is a first-party Claude API id (not Bedrock/Vertex).

    First-party tool search (``tool_search_tool_*`` + ``defer_loading``) is
    rejected by Bedrock and Vertex, which the chat path skips by upstream URL.
    Gateway callers name those deployments in the model id instead:
    ``bedrock/anthropic.claude-…``, ``anthropic.claude-…-v2:0``,
    ``vertex_ai/claude-…``, ``claude-sonnet-4@20250514``. A LiteLLM-style
    ``anthropic/claude-…`` prefix is first-party and stays eligible.
    """
    lowered = (model_name or "").strip().lower()
    if not lowered:
        return False
    if lowered.startswith(_NON_FIRST_PARTY_MODEL_PREFIXES):
        return False
    if "@" in lowered:  # Vertex dated ids
        return False
    return not _BEDROCK_VERSION_SUFFIX.search(lowered)


def tools_are_anthropic_shaped(tools: Any) -> bool:
    """Every dict tool is Anthropic-shaped (top-level ``name``/``input_schema``
    or a typed server tool), and none carries the OpenAI ``function`` wrapper.

    ``provider`` is inferred from the model name, and a LiteLLM-style caller
    can pair a Claude model with chat-completions tools; deferral must not
    touch those (Anthropic would never see this shape as-is anyway).
    """
    if not isinstance(tools, list) or not tools:
        return False
    saw_real_tool = False
    for tool in tools:
        if not isinstance(tool, dict):
            return False
        if "function" in tool:
            return False
        if tool.get("type"):
            continue  # typed server tool (web_search, computer, …)
        if not tool.get("name") or "input_schema" not in tool:
            return False
        saw_real_tool = True
    return saw_real_tool


def _tool_search_resident_key(name: Any) -> str:
    """Normalize a client tool name for resident-tool membership checks."""
    # Oh My Pi prefixes every built-in with ``_``. Strip only leading namespace
    # markers so internal separators such as ``mcp__server__read`` stay intact.
    return str(name or "").lower().lstrip("_")


# Deliberately EMPTY by default. A client-side tool named ``ToolSearch`` does
# NOT imply the client is deferring: Claude Code carries it to resolve tools it
# keeps in a local registry (TaskCreate, WebFetch, ...), and real traffic shows
# it riding alongside a fully inline MCP catalog. Standing down on that name
# would disable Headroom precisely when the client is sending everything
# eagerly, which is the case we exist for.
#
# When Claude Code genuinely defers, it sends the SERVER-SIDE shape
# (``tool_search_tool_regex_20251119``), which is unambiguous and is what
# ``request_already_defers_tools`` keys on. ``HEADROOM_CLIENT_TOOL_SEARCH_NAMES``
# stays as an escape hatch for a future harness that signals deferral by name.
_CLIENT_TOOL_SEARCH_NAMES: frozenset[str] = frozenset()

# Client-side search tools that can resolve ``defer_loading`` marks. Not a
# deferral signal on their own (see above), but when marks ARE present, one of
# these is what resolves them, so the request is coherent rather than orphaned.
# Claude Code sends ``ToolSearch`` with a deferred ``DeferredToolPlaceholder``
# and every tool it has loaded, still marked.
_CLIENT_DEFERRAL_RESOLVER_NAMES: frozenset[str] = frozenset({"toolsearch"})


def _client_tool_search_names() -> frozenset[str]:
    """Extra tool names that mean "the client is already deferring".

    Empty by default; see ``_CLIENT_TOOL_SEARCH_NAMES``. Comma-separated in
    ``HEADROOM_CLIENT_TOOL_SEARCH_NAMES``, normalized the same way tool names
    are, so a harness we have not seen can be handled without a release.
    """

    extra = os.environ.get("HEADROOM_CLIENT_TOOL_SEARCH_NAMES", "")
    if not extra.strip():
        return _CLIENT_TOOL_SEARCH_NAMES
    return _CLIENT_TOOL_SEARCH_NAMES | {
        _tool_search_resident_key(part.strip()) for part in extra.split(",") if part.strip()
    }


def iter_tool_entries(tools: Any) -> Iterator[dict[str, Any]]:
    """Yield every tool dict in ``tools``, descending into namespace groups.

    A Responses client may group tools under
    ``{"type": "namespace", "name": ..., "tools": [...]}`` and Codex ships its
    MCP servers that way. A scan that reads only top-level ``tools[].name``
    sees the wrapper and none of the tools inside it, so every nested tool is
    invisible to both deferral detection and the resident/defer decision --
    and a namespace is exactly where a large MCP catalog lives.

    One level is what the API defines, and that is all this descends; a nested
    ``tools`` value that is not a list is skipped rather than trusted.
    """

    if not isinstance(tools, list):
        return
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        yield tool
        if tool.get("type") != _NAMESPACE_TOOL_TYPE:
            continue
        for nested in tool.get("tools") or []:
            if isinstance(nested, dict):
                yield nested


def _is_tool_search_meta_tool(tool: dict[str, Any]) -> bool:
    """Whether one tool entry is a tool-search meta-tool, in any known spelling."""

    ttype = str(tool.get("type", ""))
    if ttype.startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX) or ttype in _TOOL_SEARCH_META_TOOL_NAMES:
        return True
    name = _tool_search_resident_key(tool.get("name"))
    return (
        name.startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX)
        or name in _TOOL_SEARCH_META_TOOL_NAMES
        or name in _client_tool_search_names()
    )


def request_already_defers_tools(tools: Any) -> bool:
    """Whether ``tools`` shows the CLIENT is already deferring tool schemas.

    Keyed on wire shape, never on a client allowlist, so it generalizes to
    harnesses we have not seen. Three independent signals, any of which is
    conclusive:

    * a tool-search meta-tool in any known spelling -- Anthropic's versioned
      ``tool_search_tool_*``, the Responses/Codex bare ``tool_search`` type
      (which carries no ``name`` at all), Copilot's ``tool_search_tool``;
    * ``defer_loading`` already set on any tool, which is the client marking
      its own catalog deferred and is shape-independent;
    * either of the above on a tool nested inside a ``namespace`` entry.

    NOT true for a bare client-side tool name such as ``ToolSearch``, which a
    client may send whether or not it is deferring -- see
    ``_CLIENT_TOOL_SEARCH_NAMES``. Paired with ``defer_loading`` marks, such a
    name is what resolves them, so that request counts as a coherent client
    deferral and does not log the orphan warning.

    Deferring on top of a client that already defers suppresses ITS mechanism
    and inlines the catalog we were trying to keep out, so a miss here costs
    real tokens. That is no longer a rare case: Codex, GitHub Copilot CLI, VS
    Code Copilot, Kiro and Codebuff all ship their own tool search, and on
    Copilot's Anthropic path the provider's server-side search can be a third
    mechanism in the same request.

    Upstream-independent on purpose: the question is what the client is doing,
    not where the request is forwarded, so the same answer holds for first-party
    Anthropic, Bedrock, Vertex and gateways. That matters because through Kong
    or Bedrock the client usually is NOT deferring, and there Headroom's
    deferral is the only one available.
    """

    deferred_without_search_tool = False
    client_resolver_present = False
    for tool in iter_tool_entries(tools):
        if _is_tool_search_meta_tool(tool):
            return True
        if tool.get("defer_loading") is True:
            deferred_without_search_tool = True
        elif _tool_search_resident_key(tool.get("name")) in _CLIENT_DEFERRAL_RESOLVER_NAMES:
            client_resolver_present = True
    if deferred_without_search_tool and client_resolver_present:
        # The client defers with its own search tool (Claude Code's
        # ``ToolSearch``): coherent, nothing to warn about.
        return True
    if deferred_without_search_tool:
        # Tools marked deferred with no meta-tool we recognize that could
        # resolve them. Two very different causes, and the operator wants to
        # know which: a harness whose search tool is spelled in a way this
        # survey missed (benign -- standing down is right, and the log names the
        # tools so the spelling can be added), or an intermediary that stripped
        # the search tool and left the marks behind, which upstream will reject.
        # Headroom's own third-party strip clears both halves precisely so it
        # cannot be the cause, so seeing this points outside us.
        _warn_deferred_without_search_tool(tools)
        return True
    return False


_DEFERRED_ORPHAN_WARN_INTERVAL_S = 3600.0
_deferred_orphan_lock = threading.Lock()
_deferred_orphan_last: float | None = None


def reset_deferred_orphan_warn_state() -> None:
    """Re-arm the orphaned-deferral warning. For tests."""
    global _deferred_orphan_last
    with _deferred_orphan_lock:
        _deferred_orphan_last = None


def _warn_deferred_without_search_tool(tools: Any) -> None:
    """Warn, at most hourly, that deferred tools have nothing to resolve them."""

    global _deferred_orphan_last
    now = time.monotonic()
    with _deferred_orphan_lock:
        last = _deferred_orphan_last
        if last is not None and (now - last) < _DEFERRED_ORPHAN_WARN_INTERVAL_S:
            return
        _deferred_orphan_last = now
    names = [
        str(t.get("name") or t.get("type") or "?")
        for t in iter_tool_entries(tools)
        if t.get("defer_loading") is True
    ]
    logger.warning(
        "event=tool_search_deferred_orphan deferred=%d names=%s hint=%s",
        len(names),
        ",".join(sorted(names)[:8]),
        "tools are marked defer_loading but no recognized tool-search tool can "
        "resolve them; Headroom is standing down. Either this harness spells its "
        "search tool in a way Headroom does not know (set "
        "HEADROOM_CLIENT_TOOL_SEARCH_NAMES to teach it) or an intermediary "
        "stripped the search tool and left the marks, which the upstream will reject",
    )


def anthropic_first_party_tool_search_supported(api_base_url: str | None) -> bool:
    """Return whether Anthropic server-side tool search is valid for this upstream.

    GitHub's Copilot API also accepts the first-party deferred shape and bills
    deferred schemas compactly, so downgrading deferral there inlines the whole
    catalog and multiplies billed prompt tokens (#4356). That holds for the
    generic host and for the plan hosts Business/Enterprise/Individual seats
    are routed to (``api.<plan>.githubcopilot.com``, #4155), so any public
    ``*.githubcopilot.com`` host qualifies. GHE data-residency hosts
    (``copilot-api.<tenant>.ghe.com``) still downgrade: nobody has verified
    that they accept the shape.
    """
    from headroom.copilot_auth import is_copilot_completions_host, is_public_copilot_api_host
    from headroom.providers.claude.runtime import (
        _gate_view_host,
        is_custom_anthropic_base_url,
    )

    # The ``proxy.*`` hosts are the inline-completions surface: nobody has measured
    # the deferred shape there.
    if is_public_copilot_api_host(
        _gate_view_host((api_base_url or "").strip())
    ) and not is_copilot_completions_host(api_base_url):
        return True

    return not is_custom_anthropic_base_url(api_base_url)


def strip_first_party_tool_search_tools_for_third_party_upstream(
    tools: Any,
    api_base_url: str | None,
) -> Any:
    """Remove first-party Anthropic tool-search tools when forwarding to a custom upstream.

    Custom upstreams reject the first-party shape: Bedrock needs a different
    beta token (``tool-search-tool-2025-10-19``, in the body's ``anthropic_beta``
    array) and a different API (InvokeModel, never Converse); Vertex and
    gateways 400 on the tool type.

    ``defer_loading`` is cleared at the same time, and that half is
    load-bearing. Removing only the search tool leaves every other tool marked
    deferred with nothing left that can resolve it: the model has no mechanism
    to load them, and a ``tool_reference`` naming one is a documented 400
    ("Tool reference 'X' not found in available tools"). A closed tool schema
    also rejects the unknown field outright ("Extra inputs are not permitted").
    Either way the half-stripped request is worse than both coherent options,
    so strip both halves and forward a plain, valid tools array.

    Reached in practice through the obvious workaround for Claude Code
    disabling its own tool search behind a custom base URL: forcing
    ``ENABLE_TOOL_SEARCH=true`` makes the client send the deferred shape.
    """

    if not isinstance(tools, list) or anthropic_first_party_tool_search_supported(api_base_url):
        return tools
    out: list[Any] = []
    changed = False
    for tool in tools:
        if not isinstance(tool, dict):
            out.append(tool)
            continue
        if str(tool.get("type", "")).startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX):
            changed = True
            continue
        if tool.get("defer_loading"):
            stripped = {k: v for k, v in tool.items() if k != "defer_loading"}
            out.append(stripped)
            changed = True
            continue
        out.append(tool)
    if not changed:
        return tools
    logger.info(
        "event=tool_search_downgraded reason=third_party_upstream tools=%d hint=%s",
        len(out),
        "client-side tool deferral cannot be forwarded to this upstream; tools are sent eagerly",
    )
    return out


def inject_tool_search_deferral(
    tools: Any,
    *,
    core_tools: frozenset[str] | None = None,
    search_type: str = _TOOL_SEARCH_DEFAULT_TYPE,
    search_name: str = _TOOL_SEARCH_DEFAULT_NAME,
) -> Any:
    """Return a new ``tools`` list with non-core tools deferred + a search tool
    injected, or the original list unchanged when injection doesn't apply.

    No-op when: not a list, fewer than ``_TOOL_SEARCH_MIN_TOOLS``, a tool_search
    tool is already present (client already defers), or nothing would be deferred.

    Invariants enforced (else Anthropic 400s): the search tool is never deferred;
    at least one tool stays non-deferred; a deferred tool never carries
    ``cache_control`` — if the client's tools cache breakpoint sat on a now-deferred
    tool, it is moved to the last non-deferred real tool so the (smaller) tools
    prefix still caches.
    """
    if core_tools is None:
        core_tools = resolved_core_tools()
    if not isinstance(tools, list) or len(tools) < _TOOL_SEARCH_MIN_TOOLS:
        return tools
    if request_already_defers_tools(tools):
        # Client already defers (server-side tool_search_tool_*, or a client-side
        # tool such as Claude Code's ToolSearch). Stand down entirely rather than
        # deferring on top of it — see _CLIENT_TOOL_SEARCH_NAMES.
        return tools

    search_tool = {"type": search_type, "name": search_name}
    out: list[Any] = [search_tool]
    deferred = 0
    dropped_cache_control = False
    dropped_marker: dict[str, Any] | None = None
    # Index into ``out``, not the tool itself: relocating the breakpoint replaces
    # that slot with a copy and never writes onto the caller's dict (#4172).
    last_resident_real_idx: int | None = None
    resident_has_cache_control = False

    # Clients disagree on casing and leading namespace markers for the same tool:
    # Claude Code sends ``Bash``, opencode sends ``bash``, and Oh My Pi sends
    # ``_bash``. Normalize both the configured names and each candidate so the
    # exemption applies consistently across clients.
    core_keys = {_tool_search_resident_key(name) for name in core_tools}

    for tool in tools:
        if (
            not isinstance(tool, dict)
            or tool.get("type")
            or _tool_search_resident_key(tool.get("name")) in core_keys
        ):
            # Non-dict, server/typed tools (web_search, computer, …), and core
            # tools stay resident and unchanged.
            out.append(tool)
            if isinstance(tool, dict) and not tool.get("type"):
                last_resident_real_idx = len(out) - 1
                resident_has_cache_control = resident_has_cache_control or bool(
                    tool.get("cache_control")
                )
            continue
        new_tool = dict(tool)
        new_tool["defer_loading"] = True
        _dropped = new_tool.pop("cache_control", None)
        if _dropped is not None:
            dropped_cache_control = True
            # Keep the marker itself, not just the fact of it: re-placing a bare
            # ephemeral would downgrade a 1h breakpoint to the 5m default.
            if isinstance(_dropped, dict):
                dropped_marker = _dropped
        out.append(new_tool)
        deferred += 1

    if deferred == 0:
        return tools  # nothing to defer → don't perturb the cache prefix
    # Preserve a tools cache breakpoint: if we stripped cache_control off a
    # deferred tool and no resident tool carries one, move it to the last
    # resident real tool (never the search tool, to keep its shape canonical).
    # The marker goes on a shallow copy so the caller's ``tools`` stay unchanged.
    if (
        dropped_cache_control
        and not resident_has_cache_control
        and last_resident_real_idx is not None
    ):
        anchored = dict(out[last_resident_real_idx])
        anchored["cache_control"] = (
            dict(dropped_marker) if dropped_marker else {"type": "ephemeral"}
        )
        out[last_resident_real_idx] = anchored
    return out


def tool_search_deferral_enabled() -> bool:
    """``HEADROOM_TOOL_SEARCH`` (default on); ``0`` opts out of core deferral."""
    return os.environ.get("HEADROOM_TOOL_SEARCH", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
        "auto",
    )


def apply_tool_search_deferral(
    tools: Any, tags: dict[str, Any], count_text: Callable[[str], int]
) -> tuple[Any, int, int]:
    """Core's Anthropic deferral plus its booking, shared by ``/v1/messages``
    and the gateway contract. The caller has already decided the upstream
    accepts the first-party shape.

    Returns ``(tools, deferred_tools, deferred_tokens)``; ``tools`` comes back
    by identity when nothing was deferred. ``tool_search_mode`` names WHO
    deferred ("client" when the client already sends the search shape,
    "headroom" when this did, "none" otherwise), so a stand-down is not
    mistaken for the feature being off.

    The saving is booked estimated, NOT realized: it is our own serialization
    of what we asked the provider to defer, not a measurement of what it
    excluded. ``usage`` carries no deferral field and ``count_tokens`` rejects
    any request containing a tool-search tool, and an intermediary that
    rebuilds the tools array (Bedrock Converse converters, gateway transforms)
    drops ``defer_loading`` silently and still returns 200.
    """
    client_defers = request_already_defers_tools(tools)
    deferred_tools = inject_tool_search_deferral(tools)
    if deferred_tools is tools:
        tags["tool_search_mode"] = "client" if client_defers else "none"
        return tools, 0, 0
    tags["tool_search_mode"] = "headroom"
    deferred = [t for t in deferred_tools if isinstance(t, dict) and t.get("defer_loading")]
    try:
        saved_tokens = int(count_text(json.dumps(deferred, default=str)))
    except Exception:  # a counter failure must not undo the deferral
        logger.debug("tool search: deferred-token count failed; booking 0", exc_info=True)
        saved_tokens = 0
    tags["tool_search_deferred_tools"] = len(deferred)
    tags["tool_search_deferred_tokens"] = saved_tokens
    from headroom.proxy.savings_attribution import record_savings

    record_savings(tags, "tool_search", tokens=saved_tokens, realized=False, estimated=True)
    return deferred_tools, len(deferred), saved_tokens


# ---------------------------------------------------------------------------
# Tool-search history repair (issue #2805).
#
# Once the deferral above is active, Anthropic answers with ``server_tool_use``
# (the search) + ``tool_search_tool_result`` (a list of ``tool_reference``
# entries) blocks, and the client writes them into its transcript permanently.
# Anthropic validates every ``tool_reference`` in the history against the
# request's ``tools`` array and 400s with
# ``Tool reference 'X' not found in available tools`` when one is missing.
#
# That is fine for a client's main loop — the proxy re-injects the same tools
# array every turn — but Claude Code also replays the SAME transcript on
# side-requests that carry a different, smaller tools array (the prompt-type
# Stop hook evaluator, /compact, …). The proxy cannot predict those tool sets,
# so instead we repair the history: when the outbound request cannot support
# the tool-search blocks, drop them. Deterministic (same request → same output,
# so the prefix still caches), stateless (no session bookkeeping), and
# self-healing for transcripts already poisoned before the fix.
# ---------------------------------------------------------------------------

_TOOL_SEARCH_RESULT_TYPE = "tool_search_tool_result"
# A client-side tool-search result (a plain ``tool_result`` carrying
# ``tool_reference`` blocks) that is left with no resolvable references keeps
# this text as its content, so its paired ``tool_use`` stays valid -- dropping
# the block outright would orphan the tool_use (which 400s on its own).
_CLIENT_TOOL_REF_PLACEHOLDER = "[tool reference no longer available]"


def _tool_entry_name(entry: dict[str, Any]) -> str | None:
    """Return the name a tool-search entry carries, or ``None``.

    Server-side blocks use ``tool_name``; be liberal about ``name``. The one
    precedence rule for this file, so every reader agrees on an entry that
    carries both keys.
    """
    name = entry.get("tool_name") or entry.get("name")
    return str(name) if name else None


def _tool_search_reference_names(content: Any) -> list[str]:
    """Return the ``tool_reference`` names carried by a tool-search result block.

    Server-side results nest them (``content.tool_references``); a client-side
    tool-search implementation returns the bare list. Accept both.
    """
    entries = content.get("tool_references") if isinstance(content, dict) else content
    if not isinstance(entries, list):
        return []
    names = []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("type") == "tool_reference":
            name = _tool_entry_name(entry)
            if name:
                names.append(name)
    return names


def referenced_tool_names(messages: Any) -> set[str]:
    """Return the tool names a ``tool_reference`` anywhere in ``messages`` loads.

    A deferred (``defer_loading``) tool is billed only once a reference to it
    is in the history. Both carriers count: Anthropic's server-side
    ``tool_search_tool_result`` block and a client-side search's plain
    ``tool_result`` (VS Code Copilot Chat). Never raises on odd shapes.
    """
    names: set[str] = set()
    if not isinstance(messages, list):
        return names
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") in (
                _TOOL_SEARCH_RESULT_TYPE,
                "tool_result",
            ):
                names.update(_tool_search_reference_names(block.get("content")))
    return names


def strip_unsupported_tool_search_references(tools: Any) -> tuple[Any, int]:
    """Drop ``tool_reference`` entries in ``tools`` that name a typed search tool.

    Anthropic occasionally returns ``tool_search_tool_regex`` as a hit inside its
    own match-all result (empty ``input``). Claude Code adds every hit to the
    session's loaded-tool set and replays it as a ``tool_reference`` in ``tools``
    on later turns, so upstream then 400s with "Tool reference
    'tool_search_tool_regex' not found in available tools" — a typed search tool
    is the search mechanism, never a reference target. The block repair below
    cannot reach this: the poison is in the tools array, not the history, which
    is why ``/compact`` does not clear it and the session stays dead.

    Scoped to the search mechanisms this request actually carries: the names are
    derived from entries whose ``type`` starts with the typed-search prefix (the
    same signal ``strip_unsupported_tool_search_blocks`` keys on), and a
    ``tool_reference`` is dropped only when its name matches one of them exactly.
    Matching on the name prefix alone would also remove a legitimate client tool
    that merely happens to be called ``tool_search_tool_*`` — a typeless deferred
    tool with such a name is a normal reference target, not a mechanism.

    Returns ``(tools, entries_removed)``, and the ORIGINAL ``tools`` object when
    nothing was removed — callers rely on identity to skip the write-back.
    """
    if not isinstance(tools, list):
        return tools, 0

    # The search mechanisms present on THIS request, identified by type. Names
    # on both sides go through _tool_entry_name, so a mechanism shaped like a
    # server-side block (``tool_name``) registers too.
    mechanism_names = {
        name
        for t in tools
        if isinstance(t, dict)
        and str(t.get("type") or "").startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX)
        and (name := _tool_entry_name(t))
    }
    if not mechanism_names:
        return tools, 0

    kept = [
        t
        for t in tools
        if not (
            isinstance(t, dict)
            and t.get("type") == "tool_reference"
            and _tool_entry_name(t) in mechanism_names
        )
    ]
    removed = len(tools) - len(kept)
    return (kept, removed) if removed else (tools, 0)


# Stand-in for a tool-search block the outbound tools array cannot support. Text
# so it is inert to every validator, short so it costs ~10 tokens, and constant so
# the repaired prefix stays byte-stable across turns (the provider cache needs the
# same bytes every time).
_TOOL_SEARCH_PLACEHOLDER_BLOCK: dict[str, Any] = {
    "type": "text",
    "text": "[tool search omitted: unavailable in this request]",
}


def strip_unsupported_tool_search_blocks(messages: Any, tools: Any) -> tuple[Any, int]:
    """Neutralize tool-search blocks this request's ``tools`` array cannot support.

    Server-side search block pairs require a matching search mechanism and
    referenced tools in the outbound tools array. Unsupported pairs are
    replaced in place. Client-side ``tool_result`` references need only their
    target definitions: missing references are removed from the nested result,
    with ``_CLIENT_TOOL_REF_PLACEHOLDER`` retaining an otherwise empty result
    so its paired ``tool_use`` is not orphaned.

    Replace in place rather than remove (#3456). The block indexes of a message
    are load-bearing: ``thinking_block_fingerprint`` keys a signed thinking block
    by ``(message_index, block_index)``, so deleting a block that sits BEFORE a
    thinking block in the same message — or deleting a whole message ahead of one —
    moves that block, ``thinking_blocks_survived_mutation`` reports False, and
    ``select_outbound_body`` then forwards the client's ORIGINAL bytes and discards
    every mutation, this repair included. The request that needed repairing is
    exactly the one that loses it, and upstream 400s on the reference we had
    already found. Swapping each block for a short text block keeps every thinking
    block at its original coordinates, so the repair survives to the wire. Same
    reasoning as the CCR sibling below.

    Returns ``(messages, blocks_repaired)``, and the ORIGINAL ``messages`` object
    when nothing changed — callers rely on identity to skip the write-back.
    """
    if not isinstance(messages, list):
        return messages, 0

    tool_list = tools if isinstance(tools, list) else []
    # Typed search tools (type starts with "tool_search_tool_") are the search
    # mechanism itself — they are never the target of a tool_reference lookup.
    # Excluding them from `available` ensures that a stale history entry that
    # references "tool_search_tool_regex" (from a turn where inject deferred a
    # typeless client tool with that name) is correctly dropped rather than
    # falsely kept because the injected typed search tool shares the same name.
    available = {
        str(t["name"])
        for t in tool_list
        if isinstance(t, dict)
        and t.get("name")
        and not str(t.get("type") or "").startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX)
    }
    has_search_tool = any(
        isinstance(t, dict) and str(t.get("type", "")).startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX)
        for t in tool_list
    )

    out: list[Any] = []
    removed = 0
    changed = False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            out.append(message)
            continue

        neutralize_indexes: set[int] = set()
        orphaned_ids: set[str] = set()
        rewrites: dict[int, Any] = {}
        for index, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            # Client-side shape: a plain tool_result carrying tool_reference
            # blocks. Keep resolvable references (deferred-but-present included);
            # drop the unsupportable ones. If none survive, swap the content for
            # a placeholder so the paired tool_use is not orphaned.
            if block_type == "tool_result" and isinstance(block.get("content"), list):
                inner = block["content"]
                if any(isinstance(b, dict) and b.get("type") == "tool_reference" for b in inner):
                    kept_inner: list[Any] = []
                    dropped = 0
                    for b in inner:
                        if isinstance(b, dict) and b.get("type") == "tool_reference":
                            # Validated against the available definitions ONLY.
                            # A built-in tool_search_tool_* is deliberately not
                            # required: Anthropic supports a custom client-side
                            # search that returns tool_reference blocks from a
                            # plain tool_use/tool_result pair, referencing the
                            # top-level tools array. Gating on the server tool
                            # deleted those valid references.
                            name = b.get("tool_name") or b.get("name")
                            if name is not None and str(name) not in available:
                                dropped += 1
                                continue
                        kept_inner.append(b)
                    if dropped:
                        new_block = dict(block)
                        new_block["content"] = kept_inner or _CLIENT_TOOL_REF_PLACEHOLDER
                        rewrites[index] = new_block
                        removed += dropped
                continue
            if block_type != _TOOL_SEARCH_RESULT_TYPE:
                continue
            names = _tool_search_reference_names(block.get("content"))
            if has_search_tool and all(name in available for name in names):
                continue
            neutralize_indexes.add(index)
            use_id = block.get("tool_use_id")
            if use_id:
                orphaned_ids.add(str(use_id))
        # The search call itself precedes its result, so pair it up in a second
        # pass. Only tool-search server calls are eligible — web_search and code
        # execution use the same block type and must survive untouched.
        for index, block in enumerate(content):
            if not isinstance(block, dict) or block.get("type") != "server_tool_use":
                continue
            is_search_call = str(block.get("name", "")).startswith(_TOOL_SEARCH_TOOL_TYPE_PREFIX)
            if str(block.get("id", "")) in orphaned_ids or (is_search_call and not has_search_tool):
                neutralize_indexes.add(index)

        if not neutralize_indexes and not rewrites:
            out.append(message)
            continue

        changed = True
        removed += len(neutralize_indexes)
        repaired = dict(message)
        repaired["content"] = [
            dict(_TOOL_SEARCH_PLACEHOLDER_BLOCK)
            if index in neutralize_indexes
            else rewrites.get(index, block)
            for index, block in enumerate(content)
        ]
        out.append(repaired)

    return (out, removed) if changed else (messages, 0)


def _ccr_result_as_text(block: dict[str, Any]) -> str:
    """Flatten a ``tool_result`` block's content to plain text, preserving what
    the model already saw. Falls back to a short placeholder when there is no
    textual content to keep."""
    content = block.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        joined = "\n".join(part for part in parts if part)
        if joined.strip():
            return joined
    return "[headroom_retrieve result omitted]"


def strip_unsupported_ccr_retrieve_blocks(messages: Any, tools: Any) -> tuple[Any, int]:
    """Neutralize ``headroom_retrieve`` history references the outbound ``tools``
    array cannot support.

    Claude Code replays one transcript across requests that carry different
    ``tools`` arrays, and Anthropic validates every history ``tool_use`` against
    the array of the request at hand. A passthrough side-request (the prompt-type
    Stop hook evaluator, ``/compact``) that the proxy forwards without declaring
    ``headroom_retrieve`` then 400s on a historical ``tool_use`` that names it --
    the CCR sibling of the tool-search history repair (#2814 / #2807). This is
    belt-and-braces with the injection-side fixes: they keep the tool available
    where it belongs; this makes the 400 structurally impossible where it cannot.

    When the request does NOT declare ``headroom_retrieve``, replace each
    ``headroom_retrieve`` ``tool_use`` block and its paired ``tool_result`` with a
    text block, so no dangling reference survives. Neutralize rather than drop:
    CCR's ``tool_use`` (an assistant turn) and its ``tool_result`` (the next user
    turn) live in DIFFERENT messages, so removing a message could leave two
    same-role messages adjacent and break Anthropic's user/assistant alternation.
    Replacing blocks in place keeps every message and role intact, and preserves
    the retrieved text the model already saw.

    Returns ``(messages, blocks_neutralized)``, and the ORIGINAL ``messages``
    object when nothing changed -- callers rely on identity to skip the write-back.
    """
    from headroom.ccr.tool_injection import CCR_TOOL_NAME

    if not isinstance(messages, list):
        return messages, 0

    tool_list = tools if isinstance(tools, list) else []
    available = {str(t["name"]) for t in tool_list if isinstance(t, dict) and t.get("name")}
    # The tool is declared this turn (e.g. the main loop, or sticky re-injection),
    # so its history references resolve. Nothing to repair.
    if CCR_TOOL_NAME in available:
        return messages, 0

    # First pass: collect the ids of headroom_retrieve tool_use blocks so their
    # paired tool_result blocks (in a later user turn) can be matched.
    retrieve_ids: set[str] = set()
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_use"
                and block.get("name") == CCR_TOOL_NAME
            ):
                use_id = block.get("id")
                if use_id:
                    retrieve_ids.add(str(use_id))

    if not retrieve_ids:
        return messages, 0

    out: list[Any] = []
    neutralized = 0
    changed = False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            out.append(message)
            continue

        new_content: list[Any] = []
        touched = False
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "tool_use" and block.get("name") == CCR_TOOL_NAME:
                    new_content.append(
                        {
                            "type": "text",
                            "text": "[headroom_retrieve call omitted: tool not available this turn]",
                        }
                    )
                    neutralized += 1
                    touched = True
                    continue
                if (
                    block.get("type") == "tool_result"
                    and str(block.get("tool_use_id", "")) in retrieve_ids
                ):
                    new_content.append({"type": "text", "text": _ccr_result_as_text(block)})
                    neutralized += 1
                    touched = True
                    continue
            new_content.append(block)

        if touched:
            changed = True
            repaired = dict(message)
            # Anthropic requires a user turn's tool_result blocks to lead its
            # content. When headroom_retrieve ran in parallel with another tool,
            # neutralizing its result in place leaves [text, tool_result(sibling)]
            # and the request 400s ("tool_use ids were found without tool_result
            # blocks immediately after"). Stable-partition so surviving
            # tool_results stay first; a no-op for assistant turns, which carry none.
            repaired["content"] = [
                b for b in new_content if isinstance(b, dict) and b.get("type") == "tool_result"
            ] + [
                b
                for b in new_content
                if not (isinstance(b, dict) and b.get("type") == "tool_result")
            ]
            out.append(repaired)
        else:
            out.append(message)

    return (out, neutralized) if changed else (messages, 0)


# ---------------------------------------------------------------------------
# Server-side Tool Search injection — OpenAI Responses API (gpt-5.4+).
#
# The OpenAI-side analogue of inject_tool_search_deferral above. OpenAI shipped
# the same idea for the Responses API on gpt-5.4+: mark a function/MCP tool
# ``defer_loading: true`` and add a ``{"type": "tool_search"}`` tool, and OpenAI
# keeps the deferred tools' heavy parameter schemas OUT of the model's context
# (only name+description remain) until the model searches for one — while every
# tool stays callable and the prompt cache is preserved. Same win as Anthropic
# (~15-25k tool-schema tokens -> ~200) for clients that ship a big tool surface
# and never opt into tool search themselves (plain API clients).
#
# Two harnesses are excluded. Codex drops deferred-call namespaces during its
# round trip, while GH #2660 reports OpenCode rejecting the injected
# `tool_search` tool as unavailable. Their tools therefore stay resident.
#
# Differences from the Anthropic path that require a separate function:
#   * Responses function tools carry ``type: "function"`` (Anthropic real tools
#     have no ``type``), so the resident/defer test is inverted — we defer
#     ``function`` (non-core) and ``mcp`` tools and keep OTHER typed/hosted tools
#     (web_search, file_search, code_interpreter, computer, image_generation, and
#     the search tool itself) resident.
#   * Model-gated: only gpt-5.4+ support it; older models 400 on the fields.
#   * No ``cache_control`` (OpenAI caches automatically), so no breakpoint move.
# ---------------------------------------------------------------------------

_OPENAI_TOOL_SEARCH_TYPE = _RESPONSES_TOOL_SEARCH_TYPE
_OPENAI_TOOL_SEARCH_MIN_TOOLS = 12
_OPENAI_TOOL_SEARCH_RESIDENT_NAMES = frozenset(
    {
        "terminal",
        "file_search",
        "web_search",
        "code_interpreter",
        "computer",
        "image_generation",
    }
)
_OPENAI_TOOL_SEARCH_UNSUPPORTED_CLIENTS = frozenset({"codex", "opencode"})
# gpt-5.4 is the first model with Responses tool_search (OpenAI docs). Version-
# gated by default; overridable per deployment via a regex in
# HEADROOM_OPENAI_TOOL_SEARCH_MODELS (matched against the model name) so new
# model families can be enabled without a code edit + release.
_OPENAI_TOOL_SEARCH_MIN_VERSION = (5, 4)
# Last malformed override pattern warned about, so a bad regex is reported once
# instead of on every request.
_openai_tool_search_bad_pattern: str | None = None


def _model_supports_openai_tool_search(model: str | None) -> bool:
    """True when an OpenAI model supports the Responses ``tool_search`` feature.

    Default gate: ``gpt-<major>.<minor>`` >= 5.4. A regex in
    ``HEADROOM_OPENAI_TOOL_SEARCH_MODELS`` (matched against the model name) wins
    when set; a malformed pattern falls back to the version gate rather than
    crashing.
    """
    global _openai_tool_search_bad_pattern
    if not model:
        return False
    override = os.environ.get("HEADROOM_OPENAI_TOOL_SEARCH_MODELS", "").strip()
    if override:
        try:
            matched = re.search(override, model) is not None
        except re.error as exc:
            # Malformed override → fall back to the version gate.
            if override != _openai_tool_search_bad_pattern and logger.isEnabledFor(logging.WARNING):
                _openai_tool_search_bad_pattern = override
                logger.warning(
                    "Ignoring invalid HEADROOM_OPENAI_TOOL_SEARCH_MODELS regex %r (%s); "
                    "using the gpt-5.4+ version gate",
                    override,
                    exc,
                )
        else:
            # A valid pattern re-arms the warning for the next bad one.
            _openai_tool_search_bad_pattern = None
            return matched
    match = re.match(r"gpt-(\d+)(?:\.(\d+))?", model.strip().lower())
    if not match:
        return False
    major, minor = int(match.group(1)), int(match.group(2) or 0)
    return (major, minor) >= _OPENAI_TOOL_SEARCH_MIN_VERSION


def openai_tool_search_client_supported(client: str | None) -> bool:
    """Return whether OpenAI tool search deferral is safe for this client."""
    normalized = client.strip().lower() if client else ""
    return normalized not in _OPENAI_TOOL_SEARCH_UNSUPPORTED_CLIENTS


def inject_tool_search_deferral_openai(
    tools: Any,
    model: str | None,
    *,
    client: str | None = None,
    core_tools: frozenset[str] | None = None,
) -> Any:
    """Return a new Responses ``tools`` list with non-core function/MCP tools
    deferred + a ``{"type": "tool_search"}`` tool injected, or the original list
    unchanged when injection doesn't apply.

    No-op for Codex and OpenCode, whose harnesses cannot safely execute the
    injected search tool. Also no-op when: the model doesn't support tool search
    (gpt-5.4+ only), ``tools``
    is not a list, there are fewer than ``_OPENAI_TOOL_SEARCH_MIN_TOOLS``, a
    tool_search tool is already present (client already defers), or nothing would
    be deferred. Core coding tools and hosted/typed tools (web_search,
    file_search, code_interpreter, computer, ...) stay resident and unchanged,
    so routine edit/read/run loops never pay a search round-trip and the request
    stays valid; the injected search tool is itself resident.
    """
    if core_tools is None:
        core_tools = resolved_core_tools(_OPENAI_TOOL_SEARCH_RESIDENT_NAMES)
    if not openai_tool_search_client_supported(client):
        return tools
    if not _model_supports_openai_tool_search(model):
        return tools
    if not isinstance(tools, list):
        return tools
    # Count nested namespace members too. A client that groups a 30-tool MCP
    # catalog under one namespace entry presents a handful of top-level entries,
    # so a top-level-only count reads it as a small tool surface and skips
    # exactly the request with the most schema to save.
    if sum(1 for _ in iter_tool_entries(tools)) < _OPENAI_TOOL_SEARCH_MIN_TOOLS:
        return tools
    if request_already_defers_tools(tools):
        # Client already defers — its own Responses tool_search, Copilot's
        # tool_search_tool, or defer_loading it set itself. Deferring on top of
        # a client that is already deferring suppresses ITS mechanism and
        # inlines the catalog we were trying to keep out.
        return tools

    out: list[Any] = [{"type": _OPENAI_TOOL_SEARCH_TYPE}]
    deferred = 0
    # Normalize for the same reason as the Anthropic path above: clients may use
    # different casing or a leading namespace marker for the same resident tool.
    # No unconditional union with _OPENAI_TOOL_SEARCH_RESIDENT_NAMES here: it is
    # folded into the default by resolved_core_tools() above, so an explicit
    # override drops it too. Unioning it in at this point would pin ``terminal``
    # resident even when the operator set the core set to something without it.
    resident_keys = {_tool_search_resident_key(name) for name in core_tools}
    for tool in tools:
        if not isinstance(tool, dict):
            out.append(tool)
            continue
        ttype = tool.get("type")
        # Deferrable: a non-core function, or an MCP server (OpenAI models are
        # trained to search namespaces / MCP servers). Everything else — core
        # coding tools and other hosted tools — stays resident.
        deferrable = (
            ttype == "function" and _tool_search_resident_key(tool.get("name")) not in resident_keys
        ) or ttype == "mcp"
        if deferrable and not tool.get("defer_loading"):
            new_tool = dict(tool)
            new_tool["defer_loading"] = True
            out.append(new_tool)
            deferred += 1
        else:
            out.append(tool)

    if deferred == 0:
        return tools  # nothing to defer → don't perturb the request / cache prefix
    return out


_KEEP_LAST_TURNS_INSTRUCTION_ROLES = frozenset({"system", "developer"})


def apply_keep_last_turns(
    messages: list[dict[str, Any]],
    n: int,
) -> tuple[list[dict[str, Any]], int]:
    """Trim ``messages`` to the last *n* conversation turns.

    A "turn" starts at a genuine user message and runs up to (but not
    including) the next one — so a tool-calling round trip stays part of
    the turn that triggered it, however many messages it spans:
    ``user -> assistant(tool_calls) -> tool -> tool -> assistant`` is one
    turn, not the two-message ``user, assistant`` pair a fixed-size slice
    would assume. A message only starts a *new* turn when its role is
    ``"user"`` AND it is not itself a tool-result continuation of the
    previous turn — Anthropic represents tool results as ``role="user"``
    messages (``content`` blocks of type ``tool_result``), so a bare
    role check would misfire on ordinary Anthropic tool use and orphan the
    tool_use/tool_result pairing exactly like the arithmetic slice did.

    ``system``/``developer`` messages are application instructions, not
    historical conversation turns — OpenAI keeps them inline in the same
    ``messages`` array a client sends, so without this they'd be silently
    dropped the moment *n* trims far enough back to reach them. They are
    never counted as, or dropped by, turn trimming, and are kept in their
    original relative position rather than hoisted to the front.

    The trailing turn (the last turn-start through the end of the list) is
    always kept in full regardless of *n* — it is the current, not-yet-
    answered request. *n* counts complete turns before that one.

    Returns ``(trimmed_messages, n_dropped)`` — the caller can log
    *n_dropped* and append ``keep_last_turns:{n}:{n_dropped}_dropped``
    to ``transforms_applied``. *n_dropped* counts only messages actually
    removed — a retained system/developer message never counts as dropped
    even though the turn-boundary cutoff logically falls past it. When
    nothing is dropped (n_dropped == 0) the original list is returned
    unchanged so callers can detect a no-op with an identity check.

    Invariants:
    - n < 0 is treated as no-op (invalid, never trim).
    - A dropped prefix always ends exactly on a turn boundary: every
      message belonging to a retained turn (including its tool_calls/
      tool_result messages) is kept, and every message belonging to a
      dropped turn is dropped — never a partial turn.
    - Every system/developer message survives, in its original order,
      regardless of *n*.
    """
    if n < 0 or not messages:
        return messages, 0
    turn_starts = [
        i
        for i, msg in enumerate(messages)
        if msg.get("role") == "user" and not _is_tool_result_message(msg)
    ]
    if not turn_starts:
        return messages, 0
    prior_turns = len(turn_starts) - 1
    if n >= prior_turns:
        return messages, 0
    tail = turn_starts[prior_turns - n]
    if tail == 0:
        return messages, 0
    result = [
        msg
        for i, msg in enumerate(messages)
        if msg.get("role") in _KEEP_LAST_TURNS_INSTRUCTION_ROLES or i >= tail
    ]
    dropped = len(messages) - len(result)
    if dropped == 0:
        return messages, 0
    return result, dropped


def snapshot_original_messages(
    messages: list[Any], *, hooks: Any = None, extensions: Any = None
) -> list[Any]:
    """The request's original messages, as later stages must see them.

    Aliasing the live list is safe only while nothing between ingress and the
    pipeline's own deepcopy can mutate it in place. A configured
    ``config.hooks`` (``pre_compress`` and friends receive the live list), an
    enabled pipeline extension or a registered turn hook (skill search folds
    message text in place) can, so in that case the snapshot is an
    independently owned deep copy; with none of them the alias is kept and
    costs nothing.
    """
    if hooks is not None or bool(getattr(extensions, "enabled", False)) or registered_turn_hooks():
        return copy.deepcopy(messages)
    return messages
